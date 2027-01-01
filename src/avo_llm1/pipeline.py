"""Единый конвейер извлечения атрибутов."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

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
from avo_llm1.data import load_data, make_splits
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
    TEXT_REFERENCE_LIMITATION,
    build_llm_proxy_reference,
    build_vlm_proxy_reference,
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
    result = extractor.predict(cards, vocabs)
    _, mean_f1 = per_slot_f1(reference, result.labels)
    return mean_f1, result.elapsed_sec


def _llm_fit_labels(fit: pd.DataFrame, label_sets: dict[str, Labels]) -> Labels:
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
    """Сравнение настроек на том же dev и эталоне, что §9.1."""
    n_cards = len(dev)
    ids = set(dev["id"].astype(str))
    ref_dev = {k: v for k, v in reference.items() if k in ids}
    rows: list[dict] = []
    for label, style, shots in (
        ("greedy_128", prompt_style, None),
        ("few_shot_128", 3, few_shot or []),
    ):
        if style == 3 and not shots:
            continue
        ext = LLMExtractor(
            llm,
            style,
            vocab_ranks=vocab_ranks,
            few_shot=shots,
        )
        if isinstance(llm, LocalLLM):
            llm.gen_config = GenerationConfig(
                max_new_tokens=EXTRACT_MAX_NEW_TOKENS
            )
        score, elapsed = _evaluate_extractor(
            ext, dev, ref_dev, vocabs
        )
        rows.append(
            {
                "variant": label,
                "n_cards": n_cards,
                "reference": "dev_reference",
                "do_sample": False,
                "max_new_tokens": EXTRACT_MAX_NEW_TOKENS,
                "prompt_style": style,
                "dev_proxy_f1": round(score, 4),
                "elapsed_sec": round(elapsed, 2),
            }
        )
    return rows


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
    """Выполняет конвейер и сохраняет сабмиты и отчёты."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_cache_dir = output_dir / "image_cache"
    timings: dict[str, float] = {}
    if dev_size is None:
        dev_size = DEV_SIZE_FAST if fast_mode else DEV_SIZE
    if holdout_size is None:
        holdout_size = HOLDOUT_SIZE_FAST if fast_mode else HOLDOUT_SIZE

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

    vlm = shared_vlm
    if use_vlm and vlm is None:
        vlm = make_vlm(
            use_gpu=use_llm and not fast_mode,
            vocabs=bundle.vocabs,
            cards_by_id=cards_by_id,
        )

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
            print(REFERENCE_LIMITATION, flush=True)
        else:
            proxy_dev_ref = build_llm_proxy_reference(
                dev, llm, bundle.vocabs, vocab_ranks
            )
            print(REFERENCE_LIMITATION, flush=True)

    vlm_extractor: VLMExtractor | None = None
    if use_vlm and vlm is not None:
        vlm_extractor = VLMExtractor(vlm, image_cache_dir)

    baseline = GazetteerExtractor()
    llm_prompt_winner: int | None = None
    llm_winner: LLMExtractor | None = None
    generation_compare_log: list[dict] = []

    with stage_timer("llm_prompt_compare_dev", timings):
        if isinstance(llm, LocalLLM):
            llm._ensure_loaded()
        if use_llm or hasattr(llm, "model_name"):
            styles = (
                (1, None),
                (2, None),
                (3, few_shot),
            )
            style_scores: dict[int, float] = {}
            for style, shots in styles:
                ext = LLMExtractor(
                    llm,
                    style,
                    vocab_ranks=vocab_ranks,
                    few_shot=shots,
                )
                sc, _ = _evaluate_extractor(
                    ext, dev, proxy_dev_ref, bundle.vocabs
                )
                style_scores[style] = sc
            llm_prompt_winner = max(style_scores, key=style_scores.get)
            llm_winner = LLMExtractor(
                llm,
                llm_prompt_winner,
                vocab_ranks=vocab_ranks,
                few_shot=few_shot if llm_prompt_winner == 3 else None,
            )
            dev_scores_llm = {
                f"llm_prompt_{k}": v for k, v in style_scores.items()
            }
            if isinstance(llm, LocalLLM):
                with stage_timer("generation_compare", timings):
                    generation_compare_log = _compare_generation_settings(
                        llm,
                        dev,
                        proxy_dev_ref,
                        vocab_ranks,
                        bundle.vocabs,
                        llm_prompt_winner,
                        few_shot=few_shot,
                    )
        else:
            llm_winner = LLMExtractor(llm, 1, vocab_ranks=vocab_ranks)
            dev_scores_llm = {}

    with stage_timer("classifier_tune", timings):
        clf, clf_log = _tune_classifier(
            fit, clf_fit_labels, dev, proxy_dev_ref, bundle.vocabs
        )

    candidates: list[BaseExtractor] = [baseline, clf]
    if llm_winner is not None:
        candidates.insert(1, llm_winner)
    if vlm_extractor is not None:
        candidates.insert(0, vlm_extractor)

    dev_scores: dict[str, float] = dict(dev_scores_llm)
    with stage_timer("extractor_dev_eval", timings):
        for extractor in candidates:
            if extractor.name == "tfidf_logreg":
                extractor.fit(
                    fit[fit["id"].astype(str).isin(clf_fit_labels)],
                    clf_fit_labels,
                    bundle.vocabs,
                )
            else:
                extractor.fit(fit, clf_fit_labels, bundle.vocabs)
            score, _ = _evaluate_extractor(
                extractor, dev, proxy_dev_ref, bundle.vocabs
            )
            dev_scores[extractor.name] = score

    baseline_dev_f1 = dev_scores.get(baseline.name, 0.0)

    with stage_timer("hybrid_slot_pick", timings):
        per_slot_best: dict[str, BaseExtractor] = {}
        dev_pred_cache: dict[str, Labels] = {}
        for slot in SLOTS:
            slot_ref = {
                cid: {slot: proxy_dev_ref[cid].get(slot, [])}
                for cid in proxy_dev_ref
            }
            best_name = None
            best_score = -1.0
            for extractor in candidates:
                if extractor.name not in dev_pred_cache:
                    dev_pred_cache[extractor.name] = extractor.predict(
                        dev, bundle.vocabs
                    ).labels
                pred = dev_pred_cache[extractor.name]
                wrapped = {
                    cid: {slot: pred[cid].get(slot, [])} for cid in pred
                }
                _, mean = per_slot_f1(slot_ref, wrapped, slots=[slot])
                if mean > best_score:
                    best_score = mean
                    best_name = extractor.name
            per_slot_best[slot] = next(
                x for x in candidates if x.name == best_name
            )

        hybrid = HybridExtractor(per_slot=per_slot_best)
        hybrid.fit(fit, clf_fit_labels, bundle.vocabs)
        hybrid_score, _ = _evaluate_extractor(
            hybrid, dev, proxy_dev_ref, bundle.vocabs
        )
        dev_scores[hybrid.name] = hybrid_score
        candidates.append(hybrid)

    best_name = max(dev_scores, key=dev_scores.get)
    best_extractor = next(x for x in candidates if x.name == best_name)

    with stage_timer("holdout", timings):
        if holdout_reference is not None:
            holdout_ref = holdout_reference
        elif use_vlm and vlm is not None:
            holdout_ref = build_vlm_proxy_reference(
                holdout, vlm, bundle.vocabs, image_cache_dir
            )
        else:
            holdout_ref = build_llm_proxy_reference(
                holdout, llm, bundle.vocabs, vocab_ranks
            )
        holdout_pred = best_extractor.predict(
            holdout, bundle.vocabs
        ).labels
        _, holdout_mean = per_slot_f1(holdout_ref, holdout_pred)

    with stage_timer("error_analysis", timings):
        error_report = analyze_errors(
            holdout, holdout_ref, holdout_pred, max_examples=5
        )

    with stage_timer("test_submissions", timings):
        baseline_labels = baseline.predict(bundle.test, bundle.vocabs).labels
        final_labels = best_extractor.predict(
            bundle.test,
            bundle.vocabs,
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
                vocabs=bundle.vocabs,
                sample=bundle.sample_submission,
            )

    total = sum(timings.values())
    timings["total_pipeline"] = total
    print(f"stage total_pipeline: {total:.1f}s", flush=True)
    if vlm is not None and hasattr(vlm, "unload"):
        vlm.unload()
    if isinstance(llm, LocalLLM):
        llm.unload()

    result = PipelineResult(
        chosen_extractor=best_name,
        llm_prompt_winner=llm_prompt_winner,
        dev_scores=dev_scores,
        holdout_mean_f1=holdout_mean,
        baseline_dev_f1=baseline_dev_f1,
        labeling_stats=[asdict(s) for s in labeling_stats],
        tuning_log=clf_log,
        generation_compare_log=generation_compare_log,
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

    (output_dir / "pipeline_report.json").write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "data_manifest.json").write_text(
        json.dumps(bundle.manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result