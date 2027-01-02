"""Построение собственной обучающей разметки."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import pandas as pd

from avo_llm1.config import LABELING_LLM_MAX_CARDS, SLOTS
from avo_llm1.grounding import ground_labels
from avo_llm1.prompts import labeling_vocab_hint, vocab_ranks_from_train
from avo_llm1.vocab import Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]


@dataclass
class LabelingStats:
    """Сводка по способу разметки."""

    method: str
    coverage: float
    avg_values_per_card: float
    elapsed_sec: float


def _card_text(row: pd.Series) -> str:
    """Склеивает title и description."""
    return f"{row.get('title', '')} {row.get('description', '')}".lower()


def _empty_labels() -> dict[str, list[str]]:
    """Пустой словарь меток: по каждому слоту список []."""
    return {slot: [] for slot in SLOTS}


def label_regex(cards: pd.DataFrame, vocabs: Vocabs) -> Labels:
    """Разметка регулярными выражениями для формализуемых слотов."""
    patterns: dict[str, list[re.Pattern[str]]] = {
        "size": [re.compile(r"\b(xs|s|m|l|xl|xxl)\b", re.I)],
        "length": [re.compile(r"\b(mini|midi|макси|maxi)\b", re.I)],
        "heel": [re.compile(r"\b(плоск|flat|каблук)\b", re.I)],
    }
    result: Labels = {}
    for _, row in cards.iterrows():
        text = _card_text(row)
        slots = _empty_labels()
        for slot, regexes in patterns.items():
            for token in vocabs.get(slot, []):
                if re.search(rf"\b{re.escape(token)}\b", text, re.I):
                    slots[slot].append(token)
            for rx in regexes:
                if rx.search(text):
                    for token in vocabs.get(slot, []):
                        if token.lower() in text:
                            slots[slot].append(token)
        card_id = str(row["id"])
        result[card_id] = normalize_prediction(slots, vocabs)
    return result


def _word_hits(text: str, token: str) -> bool:
    """True, если token встречается в text как отдельное слово."""
    pattern = rf"(?<!\w){re.escape(token)}(?!\w)"
    return re.search(pattern, text, re.I) is not None


def label_gazetteer(cards: pd.DataFrame, vocabs: Vocabs) -> Labels:
    """Поиск канонических значений словаря в тексте карточки."""
    result: Labels = {}
    for _, row in cards.iterrows():
        text = _card_text(row)
        slots = _empty_labels()
        for slot in SLOTS:
            for token in vocabs.get(slot, []):
                if _word_hits(text, token):
                    slots[slot].append(token)
        card_id = str(row["id"])
        result[card_id] = normalize_prediction(slots, vocabs)
    return result


def label_llm(
    cards: pd.DataFrame,
    llm,
    vocabs: Vocabs,
    max_cards: int | None = None,
    vocab_ranks: dict[str, list[str]] | None = None,
    reference_mode: bool = False,
) -> Labels:
    """Промптинг LLM; при сбое JSON используется газетир для карточки."""
    limit = LABELING_LLM_MAX_CARDS if max_cards is None else max_cards
    subset = cards.head(min(limit, len(cards)))
    ranks = vocab_ranks or vocab_ranks_from_train(cards, vocabs)
    hint = labeling_vocab_hint(vocabs, ranks, top_n=20)
    strict = (
        "Ставь значение только если оно явно следует из title/description; "
        "нет в тексте — пустой список [].\n"
        if reference_mode
        else ""
    )
    prompts = []
    ids: list[str] = []
    for _, row in subset.iterrows():
        ids.append(str(row["id"]))
        prompts.append(
            f"{strict}"
            "Извлеки атрибуты товара. Верни JSON со всеми слотами.\n"
            "Слоты и примеры значений: "
            f"{json.dumps(hint, ensure_ascii=False)}\n"
            f"Название: {row['title']}\nОписание: {row['description']}\n"
        )

    if hasattr(llm, "set_card_ids"):
        llm.set_card_ids(ids)
    responses = llm.generate(
        prompts, purpose="labeling", prompt_id="label_all"
    )
    fallback = label_gazetteer(subset, vocabs)
    result: Labels = {}
    for card_id, raw_text in zip(ids, responses):
        try:
            start = raw_text.find("{")
            end = raw_text.rfind("}")
            payload = json.loads(raw_text[start:end + 1])
            slots = _empty_labels()
            for slot in SLOTS:
                vals = payload.get(slot, [])
                if isinstance(vals, list):
                    slots[slot] = [str(v) for v in vals]
            result[card_id] = normalize_prediction(slots, vocabs)
        except (json.JSONDecodeError, ValueError):
            result[card_id] = fallback[card_id]
    if reference_mode:
        result = ground_labels(result, subset, vocabs)
    return result


def combine_labels(
    parts: list[Labels],
    vocabs: Vocabs,
    strategy: str = "union",
) -> Labels:
    """Объединяет несколько разметок (голосование / объединение)."""
    ids = sorted({cid for part in parts for cid in part})
    combined: Labels = {}
    for card_id in ids:
        slots = _empty_labels()
        for slot in SLOTS:
            bucket: set[str] = set()
            for part in parts:
                bucket.update(part.get(card_id, {}).get(slot, []))
            if strategy == "majority":
                counts: dict[str, int] = {}
                for part in parts:
                    for val in part.get(card_id, {}).get(slot, []):
                        counts[val] = counts.get(val, 0) + 1
                threshold = max(1, len(parts) // 2 + 1)
                bucket = {v for v, c in counts.items() if c >= threshold}
            slots[slot] = sorted(bucket)
        combined[card_id] = normalize_prediction(slots, vocabs)
    return combined


def summarize_labels(
    labels: Labels,
    method: str,
    elapsed_sec: float,
) -> LabelingStats:
    """Считает покрытие и среднее число значений."""
    if not labels:
        return LabelingStats(method, 0.0, 0.0, elapsed_sec)
    non_empty = 0
    total_slots = 0
    value_count = 0
    for slots in labels.values():
        for slot in SLOTS:
            total_slots += 1
            vals = slots.get(slot, [])
            if vals:
                non_empty += 1
            value_count += len(vals)
    coverage = non_empty / total_slots if total_slots else 0.0
    avg_vals = value_count / len(labels) if labels else 0.0
    return LabelingStats(method, coverage, avg_vals, elapsed_sec)


def compare_labeling_methods(
    cards: pd.DataFrame,
    vocabs: Vocabs,
    llm=None,
) -> tuple[dict[str, Labels], list[LabelingStats]]:
    """Сравнивает regex, газетир, LLM и объединение."""
    outputs: dict[str, Labels] = {}
    stats: list[LabelingStats] = []

    t0 = time.perf_counter()
    outputs["regex"] = label_regex(cards, vocabs)
    elapsed = time.perf_counter() - t0
    print(f"stage labeling_regex: {elapsed:.1f}s", flush=True)
    stats.append(summarize_labels(outputs["regex"], "regex", elapsed))

    t0 = time.perf_counter()
    outputs["gazetteer"] = label_gazetteer(cards, vocabs)
    elapsed = time.perf_counter() - t0
    print(f"stage labeling_gazetteer: {elapsed:.1f}s", flush=True)
    stats.append(
        summarize_labels(outputs["gazetteer"], "gazetteer", elapsed)
    )

    if llm is not None:
        t0 = time.perf_counter()
        raw_llm = label_llm(cards, llm, vocabs)
        outputs["llm"] = ground_labels(raw_llm, cards, vocabs)
        elapsed = time.perf_counter() - t0
        print(f"stage labeling_llm: {elapsed:.1f}s", flush=True)
        stats.append(summarize_labels(outputs["llm"], "llm", elapsed))
        t0 = time.perf_counter()
        outputs["combined"] = combine_labels(
            [outputs["regex"], outputs["gazetteer"], outputs["llm"]],
            vocabs,
            strategy="union",
        )
        elapsed = time.perf_counter() - t0
        print(f"stage labeling_combined: {elapsed:.1f}s", flush=True)
        stats.append(
            summarize_labels(outputs["combined"], "combined", elapsed)
        )

    return outputs, stats


def score_labeling_methods(
    reference: Labels,
    method_labels: dict[str, Labels],
    *,
    skip_methods: tuple[str, ...] = (),
) -> list[dict]:
    """Сравнивает способы разметки с эталоном на тех же id."""
    from avo_llm1.evaluation import per_slot_f1

    rows: list[dict] = []
    ref_ids = set(reference)
    for name, preds in method_labels.items():
        if name in skip_methods:
            continue
        subset = {k: preds[k] for k in ref_ids if k in preds}
        _, mean_f1 = per_slot_f1(reference, subset)
        rows.append({"method": name, "mean_proxy_f1": mean_f1})
    return rows
