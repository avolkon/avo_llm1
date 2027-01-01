"""Единый конвейер извлечения атрибутов."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch

from avo_llm1.config import (
    CLASSIFIER_GRID_C,
    CLASSIFIER_GRID_THRESHOLD,
    DEV_SIZE,
    DEV_SIZE_FAST,
    HOLDOUT_SIZE,
    HOLDOUT_SIZE_FAST,
    LABELING_FIT_SAMPLE_ROWS,
    EXTRACT_MAX_NEW_TOKENS,
    GROUND_TEST_PREDICTIONS,
    SEED,
    SLOTS,
)
from avo_llm1.data import load_data, make_splits, print_split_report
from avo_llm1.errors import analyze_errors
from avo_llm1.evaluation import per_slot_f1
from avo_llm1.extractors import (
    BaseExtractor,
    GazetteerExtractor,
    HybridExtractor,
    LLMExtractor,
    TfidfLogRegExtractor,
    VLMExtractor,
)
from avo_llm1.labeling import (
    LabelingStats,
    compare_labeling_methods,
)
from avo_llm1.llm import GazetteerLLM, GenerationConfig, LocalLLM
from avo_llm1.prompts import vocab_ranks_from_train
from avo_llm1.reference import (
    REFERENCE_LIMITATION,
    build_llm_proxy_reference,
    build_vlm_proxy_reference,
    print_reference_info,
)
from avo_llm1.devices import cuda_count, pick_llm_device, pick_vlm_device
from avo_llm1.vlm import LocalVLM, make_vlm
from avo_llm1.submission import (
    build_submission,
    check_submission,
    write_submission,
)
from avo_llm1.timing import stage_timer

Labels = dict[str, dict[str, list[str]]]


@dataclass
class _RunContext:
    """Промежуточное состояние конвейера между этапами."""

    bundle: object
    fit: pd.DataFrame
    dev: pd.DataFrame
    holdout: pd.DataFrame
    vocabs: dict
    llm: object
    vlm: object | None
    proxy_dev_ref: Labels
    label_sets: dict[str, Labels]
    labeling_stats: list
    clf_fit_labels: Labels
    few_shot: list[dict]
    vocab_ranks: dict
    image_cache_dir: Path
    timings: dict[str, float]


@dataclass
class _DevPhaseResult:
    """Результаты этапа сравнения извлекателей на dev."""

    dev_scores: dict[str, float]
    llm_prompt_winner: int | None
    generation_compare_log: list[dict]
    tuning_log: list[dict]
    baseline_dev_f1: float
    best_name: str
    best_extractor: BaseExtractor
    candidates: list[BaseExtractor]
    clf_fit_labels: Labels
    proxy_dev_ref: Labels
    timings: dict[str, float]


@dataclass
class PipelineResult:
    """Итоги прогона конвейера."""

    chosen_extractor: str
    llm_prompt_winner: int | None
    dev_scores: dict[str, float]
    holdout_mean_f1: float
    baseline_dev_f1: float
    labeling_stats: list[dict]
    tuning_log: list[dict]
    generation_compare_log: list[dict]
    error_report: dict
    stage_timings_sec: dict[str, float]
    reference_note: str


def _evaluate_extractor(
    extractor: BaseExtractor,
    cards: pd.DataFrame,
    reference: Labels,
    vocabs: dict,
) -> tuple[float, float]:
    """Служебная функция `_evaluate_extractor`."""
    result = extractor.predict(cards, vocabs)
    _, mean_f1 = per_slot_f1(reference, result.labels)
    return mean_f1, result.elapsed_sec


def _llm_fit_labels(fit: pd.DataFrame,
                    label_sets: dict[str, Labels]) -> Labels:
    """Разметка fit для обучения классификатора — только LLM-часть."""
    llm_part = label_sets.get("llm", {})
    if not llm_part:
        return label_sets.get("combined", label_sets.get("gazetteer", {}))
    return dict(llm_part)


def _tune_classifier(
    fit_cards: pd.DataFrame,
    fit_labels: Labels,
    dev_cards: pd.DataFrame,
    reference: Labels,
    vocabs: dict,
) -> tuple[TfidfLogRegExtractor, list[dict]]:
    """Служебная функция `_tune_classifier`."""
    llm_ids = set(fit_labels)
    train_frame = fit_cards[fit_cards["id"].astype(str).isin(llm_ids)]
    log: list[dict] = []
    best: TfidfLogRegExtractor | None = None
    best_score = -1.0
    for C in CLASSIFIER_GRID_C:
        for thr in CLASSIFIER_GRID_THRESHOLD:
            t0 = time.perf_counter()
            model = TfidfLogRegExtractor(C=C, threshold=thr)
            model.fit(train_frame, fit_labels, vocabs)
            score, _ = _evaluate_extractor(model, dev_cards, reference, vocabs)
            elapsed = time.perf_counter() - t0
            log.append(
                {
                    "C": C,
                    "threshold": thr,
                    "dev_proxy_f1": score,
                    "elapsed_sec": elapsed,
                }
            )
            if score > best_score:
                best_score = score
                best = model
    assert best is not None
    return best, log


def _compare_generation_settings(
    llm,
    dev: pd.DataFrame,
    reference: Labels,
    vocab_ranks: dict[str, list[str]],
    vocabs,
    prompt_style: int,
    few_shot: list[dict] | None = None,
) -> list[dict]:
    """Сравнение настроек генерации на dev с тем же эталоном, что §9.1."""
    if not isinstance(llm, LocalLLM):
        return []
    n_cards = len(dev)
    ids = set(dev["id"].astype(str))
    ref_dev = {k: v for k, v in reference.items() if k in ids}
    shots = few_shot if prompt_style == 3 else None
    variants: list[tuple[str, GenerationConfig]] = [
        (
            "greedy_128",
            GenerationConfig(max_new_tokens=EXTRACT_MAX_NEW_TOKENS),
        ),
        (
            "greedy_64",
            GenerationConfig(max_new_tokens=64, do_sample=False),
        ),
        (
            "sample_t03_p09",
            GenerationConfig(
                max_new_tokens=EXTRACT_MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
            ),
        ),
    ]
    saved_cfg = llm.gen_config
    rows: list[dict] = []
    for label, cfg in variants:
        llm._cache.clear()
        llm.gen_config = cfg
        ext = LLMExtractor(
            llm,
            prompt_style,
            vocab_ranks=vocab_ranks,
            few_shot=shots,
        )
        if cfg.do_sample:
            torch.manual_seed(SEED)
        score, elapsed = _evaluate_extractor(
            ext, dev, ref_dev, vocabs
        )
        rows.append(
            {
                "variant": label,
                "n_cards": n_cards,
                "reference": "dev_reference",
                "do_sample": cfg.do_sample,
                "max_new_tokens": cfg.max_new_tokens,
                "temperature": cfg.temperature if cfg.do_sample else 0.0,
                "top_p": cfg.top_p if cfg.do_sample else 1.0,
                "prompt_style": prompt_style,
                "dev_proxy_f1": round(score, 4),
                "elapsed_sec": round(elapsed, 2),
            }
        )
    llm.gen_config = saved_cfg
    return rows


def _few_shot_examples(
    fit: pd.DataFrame,
    clf_fit_labels: Labels,
) -> list[dict]:
    """Собирает до двух few-shot примеров из fit."""
    few_shot: list[dict] = []
    for _, row in fit.head(100).iterrows():
        cid = str(row["id"])
        if cid not in clf_fit_labels:
            continue
        if not any(clf_fit_labels[cid].get(s) for s in SLOTS):
            continue
        few_shot.append(
            {
                "title": str(row["title"]),
                "description": str(row["description"]),
                "labels": clf_fit_labels[cid],
            }
        )
        if len(few_shot) >= 2:
            break
    return few_shot


def _pipeline_load_context(
    data_dir: Path | None,
    output_dir: Path,
    use_llm: bool,
    expect_full_size: bool,
    dev_size: int,
    holdout_size: int,
    label_sets: dict[str, Labels] | None,
    labeling_stats: list[LabelingStats] | None,
    shared_llm,
    fit_sample_rows: int,
    dev_reference: Labels | None,
    fast_mode: bool,
    use_vlm: bool,
    shared_vlm,
) -> _RunContext:
    """Загрузка данных, разметка и построение dev-эталона."""
    image_cache_dir = output_dir / "image_cache"
    timings: dict[str, float] = {}
    with stage_timer("load_data", timings):
        bundle = load_data(
            data_dir=data_dir,
            allow_download=False,
            expect_full_size=expect_full_size,
        )
    with stage_timer("splits", timings):
        fit, dev, holdout = make_splits(
            bundle.train,
            dev_size=dev_size,
            holdout_size=holdout_size,
            seed=SEED,
        )
        print_split_report(
            fit,
            dev,
            holdout,
            seed=SEED,
            dev_target=dev_size,
            holdout_target=holdout_size,
        )
    vocab_ranks = vocab_ranks_from_train(bundle.train, bundle.vocabs)
    cards_by_id = {
        str(row["id"]): row.to_dict()
        for _, row in bundle.train.iterrows()
    }
    if shared_llm is not None:
        llm = shared_llm
    elif use_llm:
        llm = LocalLLM()
    else:
        llm = GazetteerLLM(bundle.vocabs, cards_by_id)
    if label_sets is None:
        with stage_timer("labeling", timings):
            label_sets, labeling_stats = compare_labeling_methods(
                fit.head(fit_sample_rows), bundle.vocabs, llm
            )
    else:
        timings["labeling"] = 0.0
        print("stage labeling: reused (0.0s)", flush=True)
        if labeling_stats is None:
            labeling_stats = []
    clf_fit_labels = _llm_fit_labels(fit, label_sets)
    few_shot = _few_shot_examples(fit, clf_fit_labels)
    vlm = shared_vlm
    if use_vlm and vlm is None:
        vlm = make_vlm(
            use_gpu=use_llm and not fast_mode,
            vocabs=bundle.vocabs,
            cards_by_id=cards_by_id,
        )
    proxy_dev_ref = _pipeline_build_dev_reference(
        dev,
        dev_reference,
        use_vlm,
        llm,
        vlm,
        bundle,
        image_cache_dir,
        vocab_ranks,
        timings,
    )
    return _RunContext(
        bundle=bundle,
        fit=fit,
        dev=dev,
        holdout=holdout,
        vocabs=bundle.vocabs,
        llm=llm,
        vlm=vlm,
        proxy_dev_ref=proxy_dev_ref,
        label_sets=label_sets,
        labeling_stats=labeling_stats,
        clf_fit_labels=clf_fit_labels,
        few_shot=few_shot,
        vocab_ranks=vocab_ranks,
        image_cache_dir=image_cache_dir,
        timings=timings,
    )


def _pipeline_build_dev_reference(
    dev,
    dev_reference,
    use_vlm,
    llm,
    vlm,
    bundle,
    image_cache_dir,
    vocab_ranks,
    timings,
):
    """Строит VLM- или LLM-прокси-эталон для dev."""
    with stage_timer("dev_reference", timings):
        if dev_reference is not None:
            proxy_dev_ref = dev_reference
            print("stage dev_reference: reused", flush=True)
        elif use_vlm and vlm is not None:
            if isinstance(llm, LocalLLM) and (
                cuda_count() < 2 or pick_llm_device() == pick_vlm_device()
            ):
                llm.unload()
            proxy_dev_ref = build_vlm_proxy_reference(
                dev, vlm, bundle.vocabs, image_cache_dir
            )
            print_reference_info("vlm")
        else:
            proxy_dev_ref = build_llm_proxy_reference(
                dev, llm, bundle.vocabs, vocab_ranks
            )
            print_reference_info("text")
        ref_src = "reused" if dev_reference is not None else "built"
        print(
            f"dev_reference: type={ref_src}, n_cards={len(proxy_dev_ref)}",
            flush=True,
        )
    return proxy_dev_ref


def _pipeline_llm_prompt_dev(
    ctx: _RunContext,
    dev: pd.DataFrame,
    llm,
    use_llm: bool,
    timings: dict[str, float],
) -> tuple[LLMExtractor | None, dict[str, float], int | None, list[dict]]:
    """Сравнивает стили промпта LLM на dev."""
    llm_prompt_winner: int | None = None
    llm_winner: LLMExtractor | None = None
    generation_compare_log: list[dict] = []
    with stage_timer("llm_prompt_compare_dev", timings):
        if isinstance(llm, LocalLLM):
            llm._ensure_loaded()
        if use_llm or hasattr(llm, "model_name"):
            styles = ((1, None), (2, None), (3, ctx.few_shot))
            style_scores: dict[int, float] = {}
            for style, shots in styles:
                ext = LLMExtractor(
                    llm,
                    style,
                    vocab_ranks=ctx.vocab_ranks,
                    few_shot=shots,
                )
                sc, _ = _evaluate_extractor(
                    ext, dev, ctx.proxy_dev_ref, ctx.vocabs
                )
                style_scores[style] = sc
            llm_prompt_winner = max(style_scores, key=style_scores.get)
            llm_winner = LLMExtractor(
                llm,
                llm_prompt_winner,
                vocab_ranks=ctx.vocab_ranks,
                few_shot=ctx.few_shot if llm_prompt_winner == 3 else None,
            )
            dev_scores_llm = {
                f"llm_prompt_{k}": v for k, v in style_scores.items()
            }
            if isinstance(llm, LocalLLM):
                with stage_timer("generation_compare", timings):
                    generation_compare_log = _compare_generation_settings(
                        llm,
                        dev,
                        ctx.proxy_dev_ref,
                        ctx.vocab_ranks,
                        ctx.vocabs,
                        llm_prompt_winner,
                        few_shot=ctx.few_shot,
                    )
        else:
            llm_winner = LLMExtractor(llm, 1, vocab_ranks=ctx.vocab_ranks)
            dev_scores_llm = {}
    return (
        llm_winner,
        dev_scores_llm,
        llm_prompt_winner,
        generation_compare_log,
    )


def _pipeline_dev_phase(
    ctx: _RunContext,
    use_llm: bool,
    use_vlm: bool,
) -> _DevPhaseResult:
    """Сравнение извлекателей на dev и выбор лучшего."""
    timings = ctx.timings
    fit, dev = ctx.fit, ctx.dev
    llm = ctx.llm
    vlm_extractor: VLMExtractor | None = None
    if use_vlm and ctx.vlm is not None:
        vlm_extractor = VLMExtractor(ctx.vlm, ctx.image_cache_dir)
    baseline = GazetteerExtractor()
    llm_winner, dev_scores_llm, llm_prompt_winner, generation_compare_log = (
        _pipeline_llm_prompt_dev(ctx, dev, llm, use_llm, timings)
    )
    with stage_timer("classifier_tune", timings):
        clf, clf_log = _tune_classifier(
            fit,
            ctx.clf_fit_labels,
            dev,
            ctx.proxy_dev_ref,
            ctx.vocabs,
        )
    candidates: list[BaseExtractor] = [baseline, clf]
    if llm_winner is not None:
        candidates.insert(1, llm_winner)
    if vlm_extractor is not None:
        candidates.insert(0, vlm_extractor)
    dev_scores = _pipeline_eval_candidates(
        ctx, fit, dev, candidates, dev_scores_llm, timings
    )
    baseline_dev_f1 = dev_scores.get(baseline.name, 0.0)
    dev_scores, candidates = _pipeline_hybrid_slot(
        ctx, dev, candidates, dev_scores, timings
    )
    best_name = max(dev_scores, key=dev_scores.get)
    best_extractor = next(x for x in candidates if x.name == best_name)
    return _DevPhaseResult(
        dev_scores=dev_scores,
        llm_prompt_winner=llm_prompt_winner,
        generation_compare_log=generation_compare_log,
        tuning_log=clf_log,
        baseline_dev_f1=baseline_dev_f1,
        best_name=best_name,
        best_extractor=best_extractor,
        candidates=candidates,
        clf_fit_labels=ctx.clf_fit_labels,
        proxy_dev_ref=ctx.proxy_dev_ref,
        timings=timings,
    )


def _pipeline_eval_candidates(
    ctx: _RunContext,
    fit: pd.DataFrame,
    dev: pd.DataFrame,
    candidates: list[BaseExtractor],
    dev_scores_llm: dict[str, float],
    timings: dict[str, float],
) -> dict[str, float]:
    """Оценивает каждый извлекатель на dev."""
    dev_scores: dict[str, float] = dict(dev_scores_llm)
    with stage_timer("extractor_dev_eval", timings):
        for extractor in candidates:
            if extractor.name == "tfidf_logreg":
                extractor.fit(
                    fit[fit["id"].astype(str).isin(ctx.clf_fit_labels)],
                    ctx.clf_fit_labels,
                    ctx.vocabs,
                )
            else:
                extractor.fit(fit, ctx.clf_fit_labels, ctx.vocabs)
            score, _ = _evaluate_extractor(
                extractor, dev, ctx.proxy_dev_ref, ctx.vocabs
            )
            dev_scores[extractor.name] = score
    return dev_scores


def _pipeline_hybrid_slot(
    ctx: _RunContext,
    dev: pd.DataFrame,
    candidates: list[BaseExtractor],
    dev_scores: dict[str, float],
    timings: dict[str, float],
) -> tuple[dict[str, float], list[BaseExtractor]]:
    """Подбирает гибрид по слотам на dev."""
    fit = ctx.fit
    with stage_timer("hybrid_slot_pick", timings):
        per_slot_best: dict[str, BaseExtractor] = {}
        dev_pred_cache: dict[str, Labels] = {}
        for slot in SLOTS:
            slot_ref = {
                cid: {slot: ctx.proxy_dev_ref[cid].get(slot, [])}
                for cid in ctx.proxy_dev_ref
            }
            best_slot_name = None
            best_score = -1.0
            for extractor in candidates:
                if extractor.name not in dev_pred_cache:
                    dev_pred_cache[extractor.name] = extractor.predict(
                        dev, ctx.vocabs
                    ).labels
                pred = dev_pred_cache[extractor.name]
                wrapped = {
                    cid: {slot: pred[cid].get(slot, [])} for cid in pred
                }
                _, mean = per_slot_f1(slot_ref, wrapped, slots=[slot])
                if mean > best_score:
                    best_score = mean
                    best_slot_name = extractor.name
            per_slot_best[slot] = next(
                x for x in candidates if x.name == best_slot_name
            )
        hybrid = HybridExtractor(per_slot=per_slot_best)
        hybrid.fit(fit, ctx.clf_fit_labels, ctx.vocabs)
        hybrid_score, _ = _evaluate_extractor(
            hybrid, dev, ctx.proxy_dev_ref, ctx.vocabs
        )
        dev_scores[hybrid.name] = hybrid_score
        candidates.append(hybrid)
    return dev_scores, candidates


def _pipeline_holdout_and_submit(
    ctx: _RunContext,
    dev_phase: _DevPhaseResult,
    output_dir: Path,
    holdout_reference: Labels | None,
    use_vlm: bool,
) -> tuple[float, dict]:
    """Holdout, разбор ошибок и запись сабмитов."""
    timings = dev_phase.timings
    bundle = ctx.bundle
    llm = ctx.llm
    best_extractor = dev_phase.best_extractor
    with stage_timer("holdout", timings):
        if holdout_reference is not None:
            holdout_ref = holdout_reference
            ref_kind = "holdout_reference_reused"
        elif use_vlm and ctx.vlm is not None:
            holdout_ref = build_vlm_proxy_reference(
                ctx.holdout, ctx.vlm, ctx.vocabs, ctx.image_cache_dir
            )
            ref_kind = "vlm_proxy"
        else:
            holdout_ref = build_llm_proxy_reference(
                ctx.holdout, llm, ctx.vocabs, ctx.vocab_ranks
            )
            ref_kind = "llm_text_proxy"
        print(
            f"holdout_eval: n_cards={len(ctx.holdout)}, "
            f"reference={ref_kind}, extractor={best_extractor.name}",
            flush=True,
        )
        holdout_pred = best_extractor.predict(
            ctx.holdout, ctx.vocabs
        ).labels
        _, holdout_mean = per_slot_f1(holdout_ref, holdout_pred)
        print(f"holdout_mean_f1: {holdout_mean:.4f}", flush=True)
    with stage_timer("error_analysis", timings):
        error_report = analyze_errors(
            ctx.holdout,
            holdout_ref,
            holdout_pred,
            max_examples_per_slot=2,
            max_examples_total=15,
            vocabs=ctx.vocabs,
        )
    baseline = GazetteerExtractor()
    with stage_timer("test_submissions", timings):
        baseline_labels = baseline.predict(bundle.test, ctx.vocabs).labels
        final_labels = best_extractor.predict(
            bundle.test,
            ctx.vocabs,
            apply_grounding=GROUND_TEST_PREDICTIONS,
        ).labels
        print(
            "test_submissions apply_grounding=",
            GROUND_TEST_PREDICTIONS,
            flush=True,
        )
        baseline_sub = build_submission(bundle.test, baseline_labels)
        final_sub = build_submission(bundle.test, final_labels)
        write_submission(
            baseline_sub, output_dir / "submission_baseline.csv"
        )
        write_submission(final_sub, output_dir / "submission.csv")
        for path in (
            output_dir / "submission_baseline.csv",
            output_dir / "submission.csv",
        ):
            frame = pd.read_csv(path, dtype={"id": str})
            check_submission(
                path,
                frame,
                test=bundle.test,
                vocabs=ctx.vocabs,
                sample=bundle.sample_submission,
            )
    total = sum(timings.values())
    timings["total_pipeline"] = total
    print(f"stage total_pipeline: {total:.1f}s", flush=True)
    return holdout_mean, error_report


def run(
    data_dir: Path | None = None,
    output_dir: Path = Path("artifacts"),
    use_llm: bool = False,
    expect_full_size: bool = True,
    dev_size: int | None = None,
    holdout_size: int | None = None,
    label_sets: dict[str, Labels] | None = None,
    labeling_stats: list[LabelingStats] | None = None,
    shared_llm=None,
    fit_sample_rows: int = LABELING_FIT_SAMPLE_ROWS,
    dev_reference: Labels | None = None,
    holdout_reference: Labels | None = None,
    fast_mode: bool = False,
    use_vlm: bool = True,
    shared_vlm=None,
) -> PipelineResult:
    """Выполняет конвейер и сохраняет сабмиты."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if dev_size is None:
        dev_size = DEV_SIZE_FAST if fast_mode else DEV_SIZE
    if holdout_size is None:
        holdout_size = HOLDOUT_SIZE_FAST if fast_mode else HOLDOUT_SIZE
    ctx = _pipeline_load_context(
        data_dir,
        output_dir,
        use_llm,
        expect_full_size,
        dev_size,
        holdout_size,
        label_sets,
        labeling_stats,
        shared_llm,
        fit_sample_rows,
        dev_reference,
        fast_mode,
        use_vlm,
        shared_vlm,
    )
    dev_phase = _pipeline_dev_phase(ctx, use_llm, use_vlm)
    holdout_mean, error_report = _pipeline_holdout_and_submit(
        ctx,
        dev_phase,
        output_dir,
        holdout_reference,
        use_vlm,
    )
    timings = dev_phase.timings
    best_name = dev_phase.best_name
    if ctx.vlm is not None and hasattr(ctx.vlm, "unload"):
        ctx.vlm.unload()
    if isinstance(ctx.llm, LocalLLM):
        ctx.llm.unload()
    return PipelineResult(
        chosen_extractor=best_name,
        llm_prompt_winner=dev_phase.llm_prompt_winner,
        dev_scores=dev_phase.dev_scores,
        holdout_mean_f1=holdout_mean,
        baseline_dev_f1=dev_phase.baseline_dev_f1,
        labeling_stats=[asdict(s) for s in ctx.labeling_stats],
        tuning_log=dev_phase.tuning_log,
        generation_compare_log=dev_phase.generation_compare_log,
        error_report={
            slot: {
                "metrics": asdict(rep["metrics"]),
                "examples": [e.__dict__ for e in rep["examples"]],
                "note": rep.get("note", ""),
            }
            for slot, rep in error_report.items()
        },
        stage_timings_sec=timings,
        reference_note=REFERENCE_LIMITATION,
    )
