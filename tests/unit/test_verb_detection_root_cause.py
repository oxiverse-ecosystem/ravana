"""One verb test, and the two bugs that hid it.

The filter that decides "is this token a verb" gated curiosity topics, gap
detection, episode encoding and the declarative-sentence test. It was broken in
two independent ways and BOTH were silent (fail-open), which is why junk kept
appearing as research topics ("found", "next", "outside", "parts") and as replay
episodes ("moves", "bare").

Root cause 1 -- wrong accessor.
    `_is_verb` is defined on DorsalArgumentParser (comprehension.py:481) but every
    chat-layer caller probed `getattr(self.comprehender, "_is_verb", None)`, i.e.
    DualStreamComprehender, which never had the method. The getattr returned None,
    so the filter did nothing at all.

Root cause 2 -- the lemmatiser produced non-words.
    _normalize_verb stripped "es" from every -es word using a hand-maintained
    exclusion list, so "moves" -> "mov" and "carries" -> "carri". Those never match
    _BASE_VERBS ("move", "carry"), so EVERY third-person singular verb failed the
    lexicon test even when the right method was reached.

Both are pinned here, because either one alone makes the other invisible.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))


def _comp():
    from ravana.language.comprehension import DualStreamComprehender
    return DualStreamComprehender()


def test_the_comprehender_exposes_the_verb_test():
    """Cause 1: callers probe the comprehender, so the comprehender must answer."""
    assert hasattr(_comp(), "_is_verb")


def test_third_person_singular_keeps_its_stem():
    """Cause 2: the 'e' in "moves" belongs to the stem, not to a suffix."""
    from ravana.language.comprehension import _normalize_verb
    assert _normalize_verb("moves") == "move"
    assert _normalize_verb("carries") == "carry"
    assert _normalize_verb("lives") == "live"
    assert _normalize_verb("drives") == "drive"


def test_sibilant_stems_still_lose_the_whole_es():
    from ravana.language.comprehension import _normalize_verb
    assert _normalize_verb("watches") == "watch"
    assert _normalize_verb("fixes") == "fix"


def test_verb_followed_by_a_preposition_is_a_verb():
    """The clause-level ambiguity the token-local rule got wrong."""
    c = _comp()
    assert c._is_verb("moves", "through")
    assert c._is_verb("carries", "sediment")


def test_a_plural_subject_is_still_not_a_verb():
    c = _comp()
    assert not c._is_verb("creatures", "rely")


def test_episodes_are_participants_not_parts_of_speech():
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_pos")
    eng.process_turn("hello")
    eng.process_turn("sediment moves through estuaries during floods")
    pairs = {p.pair for p in eng.hippocampal_replay.buffer}
    assert ("sediment", "move") in pairs, pairs
    assert not any(a == "moves" or b == "moves" for a, b in pairs), pairs
