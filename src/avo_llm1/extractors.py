"""Извлечение атрибутов товара."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from avo_llm1.config import SLOTS
from avo_llm1.labeling import label_gazetteer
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
        del fit_cards, fit_labels, vocabs

    @abstractmethod
    def predict(self, cards: pd.DataFrame, vocabs: Vocabs) -> ExtractorResult:
        raise NotImplementedError


class GazetteerExtractor(BaseExtractor):
    """Базовый извлекатель по газетиру."""

    name = "baseline_gazetteer"

    def predict(self, cards: pd.DataFrame, vocabs: Vocabs) -> ExtractorResult:
        t0 = time.perf_counter()
        labels = label_gazetteer(cards, vocabs)
        return ExtractorResult(labels, time.perf_counter() - t0)


class LLMExtractor(BaseExtractor):
    """Извлечение атрибутов промптингом LLM."""

    def __init__(self, llm, prompt_style: int = 1) -> None:
        self.llm = llm
        self.prompt_style = prompt_style
        self.name = f"llm_prompt_{prompt_style}"

    def _build_prompt(self, row: pd.Series, vocabs: Vocabs) -> str:
        allowed = {s: vocabs.get(s, []) for s in SLOTS}
        if self.prompt_style == 1:
            return (
                "Верни JSON со слотами; значения только из словаря.\n"
                f"Словарь: {json.dumps(allowed, ensure_ascii=False)}\n"
                f"title: {row['title']}\ndescription: {row['description']}\n"
            )
        examples = (
            "Пример: {'colors':['черный'], 'materials':['хлопок'], "
            "'length':[], 'size':[], 'category':[], 'pattern':[], "
            "'occasion':[], 'season':[], 'brand':[], 'heel':[], 'fit':[]}\n"
        )
        return (
            f"{examples}Правила: пустой слот = []. Только значения словаря.\n"
            f"Словарь: {json.dumps(allowed, ensure_ascii=False)}\n"
            f"title: {row['title']}\ndescription: {row['description']}\n"
        )

    def predict(self, cards: pd.DataFrame, vocabs: Vocabs) -> ExtractorResult:
        t0 = time.perf_counter()
        prompts = [self._build_prompt(row, vocabs)
                   for _, row in cards.iterrows()]
        card_ids = [str(row["id"]) for _, row in cards.iterrows()]
        if hasattr(self.llm, "set_card_ids"):
            self.llm.set_card_ids(card_ids)
        responses = self.llm.generate(prompts)
        fallback = label_gazetteer(cards, vocabs)
        labels: Labels = {}
        for (idx, row), raw in zip(cards.iterrows(), responses):
            card_id = str(row["id"])
            try:
                start = raw.find("{")
                end = raw.rfind("}")
                payload = json.loads(raw[start:end + 1])
                slots = {s: [] for s in SLOTS}
                for slot in SLOTS:
                    vals = payload.get(slot, [])
                    if isinstance(vals, list):
                        slots[slot] = [str(v) for v in vals]
                labels[card_id] = normalize_prediction(slots, vocabs)
            except (json.JSONDecodeError, ValueError):
                labels[card_id] = fallback[card_id]
        return ExtractorResult(labels, time.perf_counter() - t0)


class TfidfLogRegExtractor(BaseExtractor):
    """TF-IDF + логистическая регрессия по слабой разметке."""

    name = "tfidf_logreg"

    def __init__(self, C: float = 1.0, threshold: float = 0.5) -> None:
        self.C = C
        self.threshold = threshold
        self.vectorizer: TfidfVectorizer | None = None
        self.models: dict[str, OneVsRestClassifier] = {}

    def fit(
        self,
        fit_cards: pd.DataFrame,
        fit_labels: Labels,
        vocabs: Vocabs,
    ) -> None:
        texts = (
            fit_cards["title"].astype(str) + " " +
            fit_cards["description"].astype(str)
        ).tolist()
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=1
        )
        matrix = self.vectorizer.fit_transform(texts)
        ids = fit_cards["id"].astype(str).tolist()
        for slot in SLOTS:
            values = vocabs.get(slot, [])
            if not values:
                continue
            y = np.zeros((len(ids), len(values)), dtype=int)
            val_index = {v: i for i, v in enumerate(values)}
            for i, card_id in enumerate(ids):
                for val in fit_labels.get(card_id, {}).get(slot, []):
                    if val in val_index:
                        y[i, val_index[val]] = 1
            estimator = OneVsRestClassifier(
                LogisticRegression(C=self.C, max_iter=200)
            )
            estimator.fit(matrix, y)
            self.models[slot] = estimator

    def predict(self, cards: pd.DataFrame, vocabs: Vocabs) -> ExtractorResult:
        t0 = time.perf_counter()
        if self.vectorizer is None:
            raise RuntimeError("классификатор не обучен: вызовите fit")
        texts = (
            cards["title"].astype(str) + " " + cards["description"].astype(str)
        ).tolist()
        matrix = self.vectorizer.transform(texts)
        labels: Labels = {}
        for _, row in cards.iterrows():
            labels[str(row["id"])] = {s: [] for s in SLOTS}

        for slot, model in self.models.items():
            values = vocabs.get(slot, [])
            if not values:
                continue
            prob = model.predict_proba(matrix)
            for row_idx, card_id in enumerate(cards["id"].astype(str)):
                picked = []
                for val_idx, val in enumerate(values):
                    score = prob[row_idx][val_idx]
                    if isinstance(score, np.ndarray):
                        score = score[1] if score.shape else score.item()
                    if score >= self.threshold:
                        picked.append(val)
                labels[card_id][slot] = normalize_prediction(
                    {slot: picked}, vocabs
                )[slot]
        return ExtractorResult(labels, time.perf_counter() - t0)


class HybridExtractor(BaseExtractor):
    """Комбинирует извлекатели по слотам, выбранным на dev."""

    name = "hybrid"

    def __init__(
        self,
        per_slot: dict[str, BaseExtractor],
        fitted: dict[str, BaseExtractor] | None = None,
    ) -> None:
        self.per_slot = per_slot
        self.fitted = fitted or {}

    def fit(
        self,
        fit_cards: pd.DataFrame,
        fit_labels: Labels,
        vocabs: Vocabs,
    ) -> None:
        for extractor in self.per_slot.values():
            extractor.fit(fit_cards, fit_labels, vocabs)

    def predict(self, cards: pd.DataFrame, vocabs: Vocabs) -> ExtractorResult:
        t0 = time.perf_counter()
        cache: dict[str, ExtractorResult] = {}
        labels: Labels = {str(row["id"]): {s: [] for s in SLOTS}
                          for _, row in cards.iterrows()}
        for slot, extractor in self.per_slot.items():
            if extractor.name not in cache:
                cache[extractor.name] = extractor.predict(cards, vocabs)
            slot_labels = cache[extractor.name].labels
            for card_id in labels:
                labels[card_id][slot] = slot_labels[card_id].get(slot, [])
        return ExtractorResult(labels, time.perf_counter() - t0)
