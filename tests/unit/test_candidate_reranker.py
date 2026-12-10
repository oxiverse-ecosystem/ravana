"""Candidate reranker: the flag must be OFF by default and the scoring sane."""
import os

from ravana.chat.candidate_reranker import (
    counts_from_sentences, pick_best, rerank_enabled, score_candidate)


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("RAVANA_CANDIDATE_RERANK", raising=False)
    assert rerank_enabled() is False
    monkeypatch.setenv("RAVANA_CANDIDATE_RERANK", "1")
    assert rerank_enabled() is True


def test_counts_capture_transitions():
    c = counts_from_sentences(["rain falls from clouds",
                               "rain falls on roofs"])
    assert c["rain"]["falls"] == 2
    assert "<bos>" in c


def test_rerank_prefers_grammatical_candidate():
    counts = counts_from_sentences([
        "the ocean is a body of water",
        "the ocean is a large body of water",
        "a body of water covers the ocean",
    ])
    cands = ["ocean is a body water of",
             "ocean is a body of water"]
    best, scored = pick_best(cands, counts, vocab_size=50)
    assert best == "ocean is a body of water"
    assert len(scored) == 2


def test_ties_keep_caller_order():
    counts = counts_from_sentences(["alpha beta"])
    cands = ["x y z", "p q r"]          # all unseen -> equal scores
    best, _ = pick_best(cands, counts, vocab_size=100)
    assert best == cands[0]


def test_empty_inputs_are_safe():
    assert pick_best([], {}, 10) == ("", [])
    assert score_candidate("", {}, 10) == float("-inf")
    assert pick_best(["   "], {}, 10) == ("", [])


def test_length_penalty_cannot_favour_truncation():
    counts = counts_from_sentences(["a b c d e f"])
    short = score_candidate("a b", counts, 100, expected_len=6)
    full = score_candidate("a b c d e f", counts, 100, expected_len=6)
    assert full > short


def test_wired_verb_selection_uses_reranker(monkeypatch):
    """With the flag on and >1 learned phrases, _select_verb_phrase reranks in
    the subject/object context instead of taking the top-weighted phrase."""
    monkeypatch.setenv("RAVANA_CANDIDATE_RERANK", "1")
    from ravana.language.surface_realizer import SurfaceRealizer

    class StubCerebellum:
        def predict_phrase(self, relation, top_k=3):
            # deliberately ordered so the "wrong" phrase has the top weight
            return {"is opposite to": 0.9, "is a kind of": 0.5}

        bigram = {
            "ocean": {"is": 9, "is a kind of": 1},
            "is": {"a": 9},
            "kind": {"of": 9},
            "of": {"water": 9},
            "a": {"kind": 1},
            "water": {"<eos>": 9},
        }

    r = SurfaceRealizer()
    got = r._select_verb_phrase("is opposite to", "semantic", 0.5,
                                StubCerebellum(),
                                subject="ocean", object="water")
    assert got in ("is opposite to", "is a kind of")
    assert got == "is a kind of"     # reranked on context, not the 0.9 weight


def test_wired_verb_selection_flag_off_keeps_old_behaviour(monkeypatch):
    monkeypatch.delenv("RAVANA_CANDIDATE_RERANK", raising=False)
    from ravana.language.surface_realizer import SurfaceRealizer

    class StubCerebellum:
        def predict_phrase(self, relation, top_k=3):
            return {"is opposite to": 0.9, "is a kind of": 0.5}

        bigram = {"ocean": {"is": 9}}

    r = SurfaceRealizer()
    got = r._select_verb_phrase("is opposite to", "semantic", 0.5,
                                StubCerebellum(),
                                subject="ocean", object="water")
    assert got == "is opposite to"


def test_counts_from_bigram_store_adapts_weights():
    from ravana.chat.candidate_reranker import counts_from_bigram_store
    store = {"ocean": {"causes": 0.5}, "causes": {"evaporation": 0.25}}
    counts = counts_from_bigram_store(store, scale=10.0)
    assert counts["ocean"]["causes"] == 5.0
    assert counts["causes"]["evaporation"] == 2.5


def test_counts_from_bigram_store_empty_and_junk():
    from ravana.chat.candidate_reranker import counts_from_bigram_store
    assert counts_from_bigram_store(None) == {}
    assert counts_from_bigram_store({}) == {}
    assert counts_from_bigram_store({"a": {}}) == {}
    # zero/negative weights are dropped, not scored
    assert counts_from_bigram_store({"a": {"b": 0.0, "c": -1.0}}) == {}
