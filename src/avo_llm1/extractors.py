"""Извлечение атрибутов товара."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from avo_llm1.config import (
    CLASSIFIER_FIT_MAX_ROWS,
    CLASSIFIER_MIN_CLASS_EXAMPLES,
    CLASSIFIER_RELATIVE_TO_MAX,
    CLASSIFIER_TOP_K,
    SLOTS,
)
from avo_llm1.grounding import ground_labels
from avo_llm1.labeling import label_gazetteer
from avo_llm1.prompts import (
    EXTRACT_SLOT_GROUPS,
    compact_vocab_slice,
    vocab_ranks_from_train,
)
from avo_llm1.vocab import Vocabs, normalize_prediction

Labels = dict[str, dict[str, list[str]]]


@dataclass
class ExtractorResult:
    """Результат предсказания и время работы."""

    labels: Labels
    elapsed_sec: float


class BaseExtractor(ABC):
    """Единый интерфейс извлекателей."""

    name: str = "base"

    def fit(
        self,
        fit_cards: pd.DataFrame,
        fit_labels: Labels,
        vocabs: Vocabs,
    ) -> None:
        """Обучает извлекатель."""
        del fit_cards, fit_labels, vocabs

    @abstractmethod
    def predict(self, cards: pd.DataFrame, vocabs: Vocabs) -> ExtractorResult:
        """Предсказывает атрибуты карточек."""
        raise NotImplementedError


class GazetteerExtractor(BaseExtractor):
    """Базовый извлекатель по газетиру."""

    name = "baseline_gazetteer"

    def predict(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        *,
        apply_grounding: bool = True,
    ) -> ExtractorResult:
        """Предсказывает атрибуты карточек."""
        del apply_grounding
        t0 = time.perf_counter()
        labels = label_gazetteer(cards, vocabs)
        return ExtractorResult(labels, time.perf_counter() - t0)


class LLMExtractor(BaseExtractor):
    """Извлечение атрибутов промптингом LLM по группам слотов."""

    def __init__(
        self,
        llm,
        prompt_style: int = 1,
        vocab_ranks: dict[str, list[str]] | None = None,
        few_shot: list[dict] | None = None,
    ) -> None:
        """llm, номер стиля промпта (1–3) и опциональные few-shot."""
        self.llm = llm
        self.prompt_style = prompt_style
        self.vocab_ranks = vocab_ranks
        self.few_shot = few_shot or []
        self.name = f"llm_prompt_{prompt_style}"

    def _build_group_prompt(
        self,
        row: pd.Series,
        slots: tuple[str, ...],
        compact: dict[str, list[str]],
    ) -> str:
        """Промпт для группы слотов."""
        strict = (
            "Ставь значение только если оно есть в title/description; "
            "иначе [].\n"
        )
        if self.prompt_style == 1:
            header = (
                f"{strict}"
                "Верни JSON только для слотов "
                f"{list(slots)}; значения из списка.\n"
            )
        elif self.prompt_style == 2:
            header = (
                f"{strict}"
                "Пример: {'colors':['черный']}. Пустой слот = [].\n"
                f"Слоты: {list(slots)}.\n"
            )
        else:
            shots = ""
            for ex in self.few_shot[:2]:
                shot_slots = {
                    s: ex["labels"].get(s, [])
                    for s in slots
                    if ex["labels"].get(s)
                }
                shots += (
                    f"Пример: title={ex['title'][:80]!r} → "
                    f"{json.dumps(shot_slots, ensure_ascii=False)}\n"
                )
            header = f"{strict}{shots}"
        return (
            f"{header}"
            f"Словарь: {json.dumps(compact, ensure_ascii=False)}\n"
            f"title: {row['title']}\ndescription: {row['description']}\n"
        )

    def predict(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        *,
        apply_grounding: bool = True,
    ) -> ExtractorResult:
        """Предсказывает атрибуты карточек."""
        t0 = time.perf_counter()
        ranks = self.vocab_ranks or vocab_ranks_from_train(cards, vocabs)
        card_ids = [str(row["id"]) for _, row in cards.iterrows()]
        labels: Labels = {cid: {s: [] for s in SLOTS} for cid in card_ids}
        fallback = label_gazetteer(cards, vocabs)

        for group_name, slot_tuple in EXTRACT_SLOT_GROUPS:
            compact = compact_vocab_slice(vocabs, ranks, slot_tuple)
            prompts = [
                self._build_group_prompt(row, slot_tuple, compact)
                for _, row in cards.iterrows()
            ]
            if hasattr(self.llm, "set_card_ids"):
                self.llm.set_card_ids(card_ids)
            pid = f"ext_s{self.prompt_style}_{group_name}"
            responses = self.llm.generate(
                prompts, purpose="extract", prompt_id=pid
            )
            for card_id, raw in zip(card_ids, responses):
                try:
                    start = raw.find("{")
                    end = raw.rfind("}")
                    payload = json.loads(raw[start:end + 1])
                    for slot in slot_tuple:
                        vals = payload.get(slot, [])
                        if isinstance(vals, list):
                            labels[card_id][slot] = [
                                str(v) for v in vals
                            ]
                except (json.JSONDecodeError, ValueError):
                    for slot in slot_tuple:
                        labels[card_id][slot] = fallback[card_id].get(
                            slot, []
                        )

        for card_id in labels:
            labels[card_id] = normalize_prediction(labels[card_id], vocabs)
        if apply_grounding:
            labels = ground_labels(labels, cards, vocabs)
        return ExtractorResult(labels, time.perf_counter() - t0)


class TfidfLogRegExtractor(BaseExtractor):
    """TF-IDF + логистическая регрессия по слабой разметке."""

    name = "tfidf_logreg"

    def __init__(
        self,
        C: float = 1.0,
        threshold: float = 0.5,
        max_fit_rows: int = CLASSIFIER_FIT_MAX_ROWS,
    ) -> None:
        """Гиперпараметры OvR-классификатора и лимит строк fit."""
        self.C = C
        self.threshold = threshold
        self.max_fit_rows = max_fit_rows
        self.vectorizer: TfidfVectorizer | None = None
        self.models: dict[str, OneVsRestClassifier] = {}
        self.slot_values: dict[str, list[str]] = {}

    def fit(
        self,
        fit_cards: pd.DataFrame,
        fit_labels: Labels,
        vocabs: Vocabs,
    ) -> None:
        """Обучает извлекатель."""
        train_frame = fit_cards.head(self.max_fit_rows)
        texts = (
            train_frame["title"].astype(str)
            + " "
            + train_frame["description"].astype(str)
        ).tolist()
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=40_000,
        )
        matrix = self.vectorizer.fit_transform(texts)
        ids = train_frame["id"].astype(str).tolist()
        for slot in SLOTS:
            values = vocabs.get(slot, [])
            if not values:
                continue
            counts: dict[str, int] = {v: 0 for v in values}
            for card_id in ids:
                for val in fit_labels.get(card_id, {}).get(slot, []):
                    if val in counts:
                        counts[val] += 1
            active = [
                v
                for v in values
                if counts[v] >= CLASSIFIER_MIN_CLASS_EXAMPLES
            ]
            if not active:
                continue
            val_index = {v: i for i, v in enumerate(active)}
            y = np.zeros((len(ids), len(active)), dtype=int)
            for i, card_id in enumerate(ids):
                for val in fit_labels.get(card_id, {}).get(slot, []):
                    if val in val_index:
                        y[i, val_index[val]] = 1
            estimator = OneVsRestClassifier(
                LogisticRegression(C=self.C, max_iter=120, solver="lbfgs")
            )
            estimator.fit(matrix, y)
            self.models[slot] = estimator
            self.slot_values[slot] = active

    def predict(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        *,
        apply_grounding: bool = True,
    ) -> ExtractorResult:
        """Предсказывает атрибуты карточек."""
        t0 = time.perf_counter()
        if self.vectorizer is None:
            raise RuntimeError("классификатор не обучен: вызовите fit")
        texts = (
            cards["title"].astype(str)
            + " "
            + cards["description"].astype(str)
        ).tolist()
        matrix = self.vectorizer.transform(texts)
        labels: Labels = {}
        for _, row in cards.iterrows():
            labels[str(row["id"])] = {s: [] for s in SLOTS}

        for slot, model in self.models.items():
            active = self.slot_values.get(slot, [])
            if not active:
                continue
            prob = model.predict_proba(matrix)
            for row_idx, card_id in enumerate(cards["id"].astype(str)):
                scored: list[tuple[str, float]] = []
                for val_idx, val in enumerate(active):
                    score = prob[row_idx][val_idx]
                    if isinstance(score, np.ndarray):
                        score = float(
                            score[1] if score.shape else score.item())
                    else:
                        score = float(score)
                    scored.append((val, score))
                scored.sort(key=lambda x: x[1], reverse=True)
                max_p = scored[0][1] if scored else 0.0
                picked = []
                for val, score in scored[:CLASSIFIER_TOP_K]:
                    if score < self.threshold:
                        continue
                    if score < max_p * CLASSIFIER_RELATIVE_TO_MAX:
                        continue
                    picked.append(val)
                labels[card_id][slot] = normalize_prediction(
                    {slot: picked}, vocabs
                )[slot]
        if apply_grounding:
            labels = ground_labels(labels, cards, vocabs)
        return ExtractorResult(labels, time.perf_counter() - t0)


class VLMExtractor(BaseExtractor):
    """Атрибуты по фото + тексту (vision-language модель)."""

    name = "vlm_photo_text"

    def __init__(self, vlm, image_cache: Path, *,
                 reference_mode: bool = False) -> None:
        """Обёртка над LocalVLM и каталог кэша изображений."""
        self.vlm = vlm
        self.image_cache = image_cache
        self.reference_mode = reference_mode

    def predict(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        *,
        apply_grounding: bool = True,
    ) -> ExtractorResult:
        """Предсказывает атрибуты карточек."""
        del apply_grounding
        t0 = time.perf_counter()
        labels = self.vlm.label_cards(
            cards,
            vocabs,
            self.image_cache,
            reference_mode=self.reference_mode,
            purpose="extract",
            prompt_id="vlm_extract",
        )
        return ExtractorResult(labels, time.perf_counter() - t0)


class HybridExtractor(BaseExtractor):
    """Комбинирует извлекатели по слотам, выбранным на dev."""

    name = "hybrid"

    def __init__(
        self,
        per_slot: dict[str, BaseExtractor],
        fitted: dict[str, BaseExtractor] | None = None,
    ) -> None:
        """per_slot — лучший извлекатель для каждого слота после dev."""
        self.per_slot = per_slot
        self.fitted = fitted or {}

    def fit(
        self,
        fit_cards: pd.DataFrame,
        fit_labels: Labels,
        vocabs: Vocabs,
    ) -> None:
        """Обучает извлекатель."""
        seen: set[str] = set()
        for extractor in self.per_slot.values():
            if extractor.name in seen:
                continue
            seen.add(extractor.name)
            extractor.fit(fit_cards, fit_labels, vocabs)

    def predict(
        self,
        cards: pd.DataFrame,
        vocabs: Vocabs,
        *,
        apply_grounding: bool = True,
    ) -> ExtractorResult:
        """Предсказывает атрибуты карточек."""
        t0 = time.perf_counter()
        cache: dict[str, ExtractorResult] = {}
        labels: Labels = {
            str(row["id"]): {s: [] for s in SLOTS}
            for _, row in cards.iterrows()
        }
        for slot, extractor in self.per_slot.items():
            if extractor.name not in cache:
                cache[extractor.name] = extractor.predict(
                    cards,
                    vocabs,
                    apply_grounding=apply_grounding,
                )
            slot_labels = cache[extractor.name].labels
            for card_id in labels:
                labels[card_id][slot] = slot_labels[card_id].get(slot, [])
        if apply_grounding:
            labels = ground_labels(labels, cards, vocabs)
        return ExtractorResult(labels, time.perf_counter() - t0)
