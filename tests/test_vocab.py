"""Тесты нормализации к закрытому словарю."""

from avo_llm1.vocab import (
    NormalizationLog,
    normalize_prediction,
    normalize_value,
)


def test_canonical_kept(vocabs):
    assert normalize_value("colors", "черный", vocabs) == "черный"


def test_synonym_mapping(vocabs):
    assert normalize_value("colors", "чёрный", vocabs) == "черный"


def test_unknown_dropped(vocabs):
    log = NormalizationLog()
    assert normalize_value("colors", "фиолетовый", vocabs, log=log) is None
    assert log.dropped


def test_wrong_slot_dropped(vocabs):
    log = NormalizationLog()
    raw = {"colors": ["платье"], "materials": []}
    for slot in raw:
        raw = {slot: raw[slot] for slot in raw}
    result = normalize_prediction(
        {"colors": ["платье"], "category": ["платье"]},
        vocabs,
        log=log,
    )
    assert "платье" not in result["colors"]
    assert "платье" in result["category"]
