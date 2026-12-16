"""Curiosity: an information gap becomes a question.

Theory: curiosity is driven by an information gap between what one knows and
what one wants to know (Loewenstein, 1994, Psychological Bulletin 116(1):75-98),
requires metacognition -- knowing that you do not know -- and the feeling of
knowing that accompanies it (Hart, 1965, JVLVB 4(4):297-300). Curiosity states
also improve later learning (Kang et al. 2009, Psych Science 20(8):963-973;
Gruber, Gelman & Ranganath 2014, Neuron 84(2):486-496), which is why asking is
not decoration.

The behaviour under test: a term the system cannot resolve, mentioned by the
user, produces ONE question -- not a question every turn.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.chat.curiosity import InformationGapTracker  # noqa: E402


def test_a_copular_complement_is_not_a_learning_target():
    """Measured defect: after "i think you are wrong about that" the curiosity
    answer offered "wrong" as a research topic. A word in the predicate slot
    names a property of the subject, not a thing to go and learn about."""
    assert "wrong" not in InformationGapTracker.candidate_terms(
        "i think you are wrong about that")
    assert "tired" not in InformationGapTracker.candidate_terms(
        "i am so tired of everything")


def test_a_wh_question_keeps_its_theme():
    """The exclusion must not over-reach: in "what is basalt used for" the
    wh-word is the subject and `basalt` is the theme -- a real learning target.
    (Measured: the first version of the predicate rule removed it.)"""
    assert "basalt" in InformationGapTracker.candidate_terms("what is basalt used for?")
    assert "river" in InformationGapTracker.candidate_terms("what is a river?")


def test_candidate_terms_are_nameable_content_words():
    terms = InformationGapTracker.candidate_terms(
        "i've been reading about cephalopod neuroanatomy, quite amazing")
    assert "cephalopod" in terms and "neuroanatomy" in terms
    for junk in ("reading", "amazing", "quite", "about", "been"):
        assert junk not in terms


def test_a_node_with_no_knowledge_is_still_a_gap():
    """Regression: the learning path creates a node for almost every noun, so
    'in _concept_keywords' must NOT count as knowing (measured: six turns and
    zero gaps registered)."""
    t = InformationGapTracker()
    known_by_node_only = {"krebs": [77]}
    gaps = t.observe("i collected krebs samples", 1,
                     definitions={}, concept_keywords=known_by_node_only,
                     has_edges=lambda w: False)
    assert "krebs" in [g.concept for g in gaps]
    assert "samples" in [g.concept for g in gaps]   # a plural of an unknown


def test_a_concept_with_edges_is_not_a_gap():
    t = InformationGapTracker()
    gaps = t.observe("tell me about photosynthesis", 1,
                     definitions={}, concept_keywords={"photosynthesis": [5]},
                     has_edges=lambda w: True)
    assert gaps == []


def test_a_defined_concept_is_not_a_gap():
    t = InformationGapTracker()
    gaps = t.observe("i found water today", 1,
                     definitions={"water": "a liquid"}, concept_keywords={})
    assert all(g.concept != "water" for g in gaps)


def test_one_question_per_cooldown():
    t = InformationGapTracker()
    t.observe("krebs samples here", 1, definitions={}, concept_keywords={})
    gap = t.should_ask(1)
    assert gap is not None and gap.concept in {"krebs", "samples"}
    t.mark_asked("krebs", 1)
    t.observe("tardigrades live here", 2, definitions={}, concept_keywords={})
    assert t.should_ask(2) is None                # cooldown
    # Gaps are turn-scoped: a stale topic is not asked later. A fresh gap
    # observed once the cooldown has elapsed is askable again.
    _turn = 1 + t.COOLDOWN_TURNS
    t.observe("cephalopods live here", _turn,
              definitions={}, concept_keywords={})
    assert t.should_ask(_turn) is not None


def test_a_gap_is_probed_once():
    t = InformationGapTracker()
    t.observe("krebs samples here", 1, definitions={}, concept_keywords={})
    t.mark_asked("krebs", 1)
    t.observe("more krebs talk", 9, definitions={}, concept_keywords={})
    assert "krebs" not in t.pending()


def test_resolving_a_gap_removes_it():
    t = InformationGapTracker()
    t.observe("krebs samples", 1, definitions={}, concept_keywords={})
    assert "krebs" in t.pending()
    t.resolve("krebs")
    assert "krebs" not in t.pending()


def test_tracker_survives_a_restart(tmp_path):
    path = str(tmp_path / "gaps.json")
    a = InformationGapTracker(path=path)
    a.observe("krebs samples", 1, definitions={}, concept_keywords={})
    a.mark_asked("krebs", 1)
    b = InformationGapTracker(path=path)
    assert "krebs" in b._asked


def test_engine_asks_about_a_novel_term_but_not_a_known_one():
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                              user_suffix="_cur_unit")
    r = eng.process_turn("my friend studies tardigrades in antarctica").lower()
    assert "tardigrades" in r and r.rstrip().endswith("?"), r

    mid = CognitiveChatEngine(dim=64, seed=7, baby_mode=True,
                              user_suffix="_cur_unit2")
    r2 = mid.process_turn("what is water?").lower()
    assert not r2.rstrip().endswith("what is it?"), r2
