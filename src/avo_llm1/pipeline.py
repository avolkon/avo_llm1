"""Единый конвейер извлечения атрибутов."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from avo_llm1.config import SEED, SLOTS
from avo_llm1.data import load_data, make_splits
from avo_llm1.errors import analyze_errors
from avo_llm1.evaluation import per_slot_f1
from avo_llm1.extractors import (
    BaseExtractor,
    GazetteerExtractor,
    HybridExtractor,
    LLMExtractor,
    TfidfLogRegExtractor,
)
from avo_llm1.labeling import (
    compare_labeling_methods,
    label_gazetteer,
    label_regex,
)
from avo_llm1.llm import GazetteerLLM
from avo_llm1.submission import (
    build_submission,
    check_submission,
    write_submission,
)

Labels = dict[str, dict[str, list[str]]]


@dataclass
class PipelineResult:
    """Итоги прогона конвейера."""

    chosen_extractor: str
    dev_scores: dict[str, float]
    holdout_mean_f1: float
    labeling_stats: list[dict]
    tuning_log: list[dict]
    error_report: dict


def build_proxy_reference(
    gazetteer_labels: Labels,
    regex_labels: Labels,
) -> Labels:
    """Прокси-эталон: объединение газетира и regex (независимые способы)."""
    ids = set(gazetteer_labels) | set(regex_labels)
    reference: Labels = {}
    for card_id in ids:
        merged: dict[str, set[str]] = {slot: set() for slot in SLOTS}
        for source in (gazetteer_labels, regex_labels):
            for slot in SLOTS:
                merged[slot].update(source.get(card_id, {}).get(slot, []))
        reference[card_id] = {slot: sorted(merged[slot]) for slot in SLOTS}
    return reference


def _evaluate_extractor(
    extractor: BaseExtractor,
    cards: pd.DataFrame,
    reference: Labels,
    vocabs: dict,
) -> tuple[float, float]:
    result = extractor.predict(cards, vocabs)
    _, mean_f1 = per_slot_f1(reference, result.labels)
    return mean_f1, result.elapsed_sec


def _tune_classifier(
    fit_cards: pd.DataFrame,
    fit_labels: Labels,
    dev_cards: pd.DataFrame,
    reference: Labels,
    vocabs: dict,
) -> tuple[TfidfLogRegExtractor, list[dict]]:
    grid_c = [0.5, 1.0, 2.0]
    grid_thr = [0.3, 0.5, 0.7]
    log: list[dict] = []
    best: TfidfLogRegExtractor | None = None
    best_score = -1.0
    for C in grid_c:
        for thr in grid_thr:
            model = TfidfLogRegExtractor(C=C, threshold=thr)
            model.fit(fit_cards, fit_labels, vocabs)
            score, elapsed = _evaluate_extractor(
                model, dev_cards, reference, vocabs)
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


def run(
    data_dir: Path | None = None,
    output_dir: Path = Path("artifacts"),
    use_llm: bool = False,
    expect_full_size: bool = True,
    dev_size: int = 40,
    holdout_size: int = 40,
) -> PipelineResult:
    """Выполняет конвейер и сохраняет сабмиты и отчёты."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_data(
        data_dir=data_dir,
        allow_download=False,
        expect_full_size=expect_full_size,
    )

    fit, dev, holdout = make_splits(
        bundle.train,
        dev_size=dev_size,
        holdout_size=holdout_size,
        seed=SEED,
    )

    cards_by_id = {str(row["id"]): row.to_dict() for _, row in fit.iterrows()}
    if use_llm:
        from avo_llm1.llm import LocalLLM

        llm = LocalLLM()
    else:
        llm = GazetteerLLM(bundle.vocabs, cards_by_id)

    label_sets, labeling_stats = compare_labeling_methods(
        fit.head(2000), bundle.vocabs, llm
    )
    fit_labels = label_sets.get("combined", label_sets["gazetteer"])

    dev_ids = set(dev["id"].astype(str))
    proxy_dev_ref = build_proxy_reference(
        {k: v for k, v in label_gazetteer(
            dev, bundle.vocabs).items() if k in dev_ids},
        {k: v for k, v in label_regex(
            dev, bundle.vocabs).items() if k in dev_ids},
    )

    baseline = GazetteerExtractor()
    llm1 = LLMExtractor(llm, prompt_style=1)
    llm2 = LLMExtractor(llm, prompt_style=2)
    clf, clf_log = _tune_classifier(
        fit, fit_labels, dev, proxy_dev_ref, bundle.vocabs
    )

    candidates: list[BaseExtractor] = [baseline, llm1, llm2, clf]
    dev_scores: dict[str, float] = {}
    for extractor in candidates:
        extractor.fit(fit, fit_labels, bundle.vocabs)
        score, _ = _evaluate_extractor(
            extractor, dev, proxy_dev_ref, bundle.vocabs)
        dev_scores[extractor.name] = score

    per_slot_best: dict[str, BaseExtractor] = {}
    for slot in SLOTS:
        slot_ref = {
            cid: {slot: proxy_dev_ref[cid].get(slot, [])}
            for cid in proxy_dev_ref
        }
        best_name = None
        best_score = -1.0
        for extractor in candidates:
            pred = extractor.predict(dev, bundle.vocabs).labels
            wrapped = {cid: {slot: pred[cid].get(slot, [])} for cid in pred}
            _, mean = per_slot_f1(slot_ref, wrapped, slots=[slot])
            if mean > best_score:
                best_score = mean
                best_name = extractor.name
        per_slot_best[slot] = next(
            x for x in candidates if x.name == best_name)

    hybrid = HybridExtractor(per_slot=per_slot_best)
    hybrid.fit(fit, fit_labels, bundle.vocabs)
    hybrid_score, _ = _evaluate_extractor(
        hybrid, dev, proxy_dev_ref, bundle.vocabs)
    dev_scores[hybrid.name] = hybrid_score
    candidates.append(hybrid)

    best_name = max(dev_scores, key=dev_scores.get)
    best_extractor = next(x for x in candidates if x.name == best_name)

    holdout_ref = build_proxy_reference(
        label_gazetteer(holdout, bundle.vocabs),
        label_regex(holdout, bundle.vocabs),
    )
    holdout_pred = best_extractor.predict(holdout, bundle.vocabs).labels
    _, holdout_mean = per_slot_f1(holdout_ref, holdout_pred)

    error_report = analyze_errors(holdout, holdout_ref, holdout_pred)

    baseline_labels = baseline.predict(bundle.test, bundle.vocabs).labels
    final_labels = best_extractor.predict(bundle.test, bundle.vocabs).labels
    baseline_sub = build_submission(bundle.test, baseline_labels)
    final_sub = build_submission(bundle.test, final_labels)

    write_submission(baseline_sub, output_dir / "submission_baseline.csv")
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

    result = PipelineResult(
        chosen_extractor=best_name,
        dev_scores=dev_scores,
        holdout_mean_f1=holdout_mean,
        labeling_stats=[asdict(s) for s in labeling_stats],
        tuning_log=clf_log,
        error_report={
            slot: {
                "metrics": asdict(rep["metrics"]),
                "examples": [e.__dict__ for e in rep["examples"]],
                "note": rep.get("note", ""),
            }
            for slot, rep in error_report.items()
        },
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
