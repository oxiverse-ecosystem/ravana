"""Tests for the online concept learner (`ravana.learn.concept_learner`).

Promoted from the Task 5 step-1 probe (preregistered PASS in
docs/investigations/CONCEPT_INDUCTION_TRIAL.md). Properties that matter:

- concepts are learned from the stream alone — invented words absent
  from every seed list acquire associate profiles;
- accumulation is online: nothing is an associate below min_count,
  profiles appear as evidence accumulates;
- deterministic: same stream, same profiles;
- no engine boot, no persistence — pure in-memory counting.
"""
import pytest

from ravana.learn.concept_learner import ConceptLearner


def _fixture_stream():
    seqs = []
    for _ in range(6):
        seqs.append("the blorple quaxid panel".split())
    for _ in range(6):
        seqs.append("the zindle panel rack".split())
    for _ in range(6):
        seqs.append("a quaxid looms large today".split())
    return seqs


def _learner(stream=None, **kw):
    cl = ConceptLearner(**kw)
    cl.observe_stream(_fixture_stream() if stream is None else stream)
    return cl


def test_invented_words_gain_associate_profiles():
    cl = _learner()
    # blorple/zindle/quaxid appear in no seed list; learned from stream.
    top = [w for w, _ in cl.associates("blorple", k=3)]
    assert "quaxid" in top
    assert cl.npmi("blorple", "quaxid") is not None
    assert cl.types_seen >= 9  # the, blorple, quaxid, panel, zindle, ...


def test_online_accumulation_below_min_count_unassigned():
    cl = ConceptLearner()  # default min_count=5
    cl.observe_tokens("the blorple quaxid panel".split())
    assert cl.pair_count("blorple", "quaxid") == 1
    assert cl.associates("blorple") == []
    assert cl.npmi("blorple", "quaxid") is None

    for _ in range(5):
        cl.observe_tokens("the blorple quaxid panel".split())
    assert cl.npmi("blorple", "quaxid") is not None
    assert "quaxid" in [w for w, _ in cl.associates("blorple")]


def test_determinism_same_stream_same_profiles():
    a, b = _learner(), _learner()
    assert a.associates("quaxid") == b.associates("quaxid")
    assert a.associates("zindle") == b.associates("zindle")
    assert a.npmi("panel", "zindle") == b.npmi("panel", "zindle")


def test_window_bounds_context():
    cl = ConceptLearner(window=1, min_count=1)
    cl.observe_tokens(["aa", "bb", "cc"])
    assert cl.pair_count("aa", "bb") == 1
    assert cl.pair_count("aa", "cc") == 0


def test_observe_text_sequences():
    cl = ConceptLearner(min_count=1)
    cl.observe_text("Blorple quaxid panel. The zindle rack!")
    assert cl.sequences_seen == 2
    assert cl.tokens_seen == 6
    assert cl.pair_count("blorple", "quaxid") == 1


def test_unseen_word_has_no_profile():
    cl = _learner()
    assert cl.associates("neverobserved") == []
    assert cl.npmi("neverobserved", "quaxid") is None


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        ConceptLearner(window=0)
    with pytest.raises(ValueError):
        ConceptLearner(min_count=0)


def test_evidence_counts_pair_instances():
    cl = ConceptLearner(min_count=1)
    assert cl.evidence("blorple") == 0
    cl.observe_tokens("the blorple quaxid panel".split())
    # blorple pairs with the/quaxid/panel within window 5: 3 instances.
    assert cl.evidence("blorple") == 3
    assert cl.evidence("neverobserved") == 0
