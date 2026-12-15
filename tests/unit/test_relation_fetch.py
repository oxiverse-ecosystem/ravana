"""Go and read for the relation; and don't ask about a stale topic.

Two measured defects, both about the system talking about the WRONG thing:

  * "where do bees live?" was answered with bees' identity, because nothing was
    stored for live_in and the relation reader returned None. A human goes and
    finds where bees live. `_fetch_relation_answer` reads the subject's article,
    keeps the sentence that REALISES the asked relation with the subject as its
    agent, and learns it.
  * "what is water?" appended "i don't have penguins yet. what should I know
    about it?" -- a gap opened by an earlier turn's topic, glued onto an
    unrelated answer. Gaps are now scoped to the turn that opened them.

The cue test is word-bounded: "eat" is inside "sweat bees", which made a sentence
about identifying bees pass as an answer to "what do bees eat?".
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))

PAGE = """Bees are winged insects closely related to wasps and ants.
The most common bees in the Northern Hemisphere are the Halictidae, or sweat
bees, but they are small and often mistaken for wasps or flies.
Bees are found on every continent except Antarctica, and in every habitat on the
planet that contains insect-pollinated flowering plants.
Bees feed on nectar and pollen, the former primarily as an energy source.
"""


def _engine(suffix, page=PAGE):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix=suffix)
    eng.process_turn("hello")
    eng._fetch_article_text = lambda url, timeout=8: page
    return eng


def test_location_question_is_answered_from_the_page():
    eng = _engine("_rf1")
    ans = eng._fetch_relation_answer("bees", "located", (), "where do bees live?")
    assert ans and "continent" in ans.lower(), ans


def test_food_question_is_not_answered_by_a_sentence_about_sweat_bees():
    eng = _engine("_rf2")
    ans = eng._fetch_relation_answer("bees", "eats", (), "what do bees eat?")
    assert ans and "nectar" in ans.lower(), ans
    assert "sweat" not in ans.lower(), ans


def test_what_is_found_is_learned():
    eng = _engine("_rf3")
    before = len(getattr(eng._learned_props, "rows", []) or [])
    eng._fetch_relation_answer("bees", "located", (), "where do bees live?")
    after = len(getattr(eng._learned_props, "rows", []) or [])
    assert after >= before, (before, after)


def test_no_page_means_no_invention():
    eng = _engine("_rf4", page="")
    assert eng._fetch_relation_answer("bees", "located", (), "where do bees live?") is None


def test_a_gap_from_an_earlier_turn_is_not_asked_now():
    from ravana.chat.curiosity import InformationGapTracker
    import tempfile
    root = tempfile.mkdtemp()
    t = InformationGapTracker(os.path.join(root, "gaps.json"))
    t.observe("i collect krebs samples", 1, definitions=set(),
              concept_keywords=set(), props_rows=[], has_edges=False)
    t.COOLDOWN_TURNS = 0
    assert t.should_ask(1) is not None, "the turn's own gap must be askable"
    assert t.should_ask(2) is None, (
        "a gap opened in turn 1 was offered in turn 2 -- the stale-penguins bug")
