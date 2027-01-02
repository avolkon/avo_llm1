"""Диагностика завышения прокси-эталона относительно газетира."""

from pathlib import Path

from avo_llm1.data import load_data, make_splits
from avo_llm1.evaluation import per_slot_f1
from avo_llm1.labeling import label_gazetteer
from avo_llm1.llm import GazetteerLLM
from avo_llm1.prompts import vocab_ranks_from_train
from avo_llm1.reference import build_llm_proxy_reference
from avo_llm1.extractors import TfidfLogRegExtractor

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic"


def test_proxy_inflates_gazetteer_vs_tfidf_on_synthetic():
    bundle = load_data(FIXTURE, allow_download=False, expect_full_size=False)
    _, dev, _ = make_splits(bundle.train, 8, 8)
    vocabs = bundle.vocabs
    gaz = label_gazetteer(dev, vocabs)
    cards_by_id = {str(r["id"]): r for r in bundle.train.to_dict("records")}
    llm = GazetteerLLM(vocabs, cards_by_id)
    ranks = vocab_ranks_from_train(bundle.train, vocabs)
    proxy = build_llm_proxy_reference(dev, llm, vocabs, ranks)

    _, gaz_on_proxy = per_slot_f1(proxy, gaz)
    clf = TfidfLogRegExtractor()
    clf.fit(bundle.train, gaz, vocabs)
    tfidf_pred = clf.predict(dev, vocabs).labels
    _, tfidf_on_proxy = per_slot_f1(proxy, tfidf_pred)

    assert gaz_on_proxy > tfidf_on_proxy + 0.05
    assert gaz_on_proxy > 0.4