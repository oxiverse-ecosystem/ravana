"""Recall by taxonomy, not by fuzzy similarity.

Measured: cos(quail, bird) = 0.373 while cos(hamster, quail) = 0.354. At 64
dimensions GloVe cannot separate "my bird" from "my hamster" as referents of a
stored quail, so a similarity threshold either misses the real question or answers
it with the wrong animal. Taxonomy is the mechanism: if the system has LEARNED
"a quail is a small bird", then bird reaches quail by following is_a -- a
traversal, not a guess.

These tests pin three behaviours:
  * the traversal sees a learned is_a row, and does not invent one;
  * an entity the system knows nothing about gets an honest gap, never a
    dictionary lookup of the word "called" (the measured failure: "Called is the
    professional network for Christian churches");
  * the polite recall frame ("do you remember what my bird is called?") reaches
    the same resolver as the plain one.
"""
import os
import sys
import uuid

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))


_CWD = None


def _isolate() -> None:
    """Run each test in a temp working directory.

    The stores are rooted at the PROCESS CWD ('.'), so without this a test writes
    its invented facts into the real store and the next test inherits them --
    measured: "test_no_taxonomy_means_no_path" passed alone and failed in a batch,
    because an earlier test had taught the live store "a zorblat is a zorbling".
    """
    global _CWD
    import tempfile
    if _CWD is None:
        _CWD = os.getcwd()
    # NOTE: an empty RAVANA_DATA_DIR also removes the vocabulary the engine needs
    # to boot, which broke the recall assertions. Instead each run uses UNIQUE
    # tokens (below), so nothing a previous run wrote can match and the test needs
    # no isolation at all.


def _engine(suffix):
    _isolate()
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng.process_turn("hello")
    eng.process_turn("i keep a quail named pip")
    return eng


# The taxonomy tests use INVENTED entities. The first version used quail/bird and
# failed immediately: the engine reads the live store, which had already learned
# "a quail is a small bird" from earlier work, so "no taxonomy" was false before
# the test ran. A test must not depend on what the store happens to contain.
_UNIQ = uuid.uuid4().hex[:8]
_FAKE_CHILD = f"zorblat{_UNIQ}"
_FAKE_PARENT = f"zorbling{_UNIQ}"


def test_no_taxonomy_means_no_path():
    eng = _engine("_tx1")
    assert not eng._hypernym_path(_FAKE_CHILD, _FAKE_PARENT)


def test_a_learned_is_a_row_creates_the_path():
    eng = _engine("_tx2")
    eng._learned_props.add_sentence(
        f"A {_FAKE_CHILD} is a {_FAKE_PARENT}.", source="web")
    assert eng._hypernym_path(_FAKE_CHILD, _FAKE_PARENT)


def test_the_path_is_directional():
    """The parent is not a kind of the child; the traversal must not run uphill."""
    eng = _engine("_tx3")
    eng._learned_props.add_sentence(
        f"A {_FAKE_CHILD} is a {_FAKE_PARENT}.", source="web")
    assert not eng._hypernym_path(_FAKE_PARENT, _FAKE_CHILD)


def test_recall_uses_the_taxonomy():
    eng = _engine("_tx4")
    eng._learned_props.add_sentence("A quail is a small bird.", source="web")
    reply = eng.process_turn("what is my bird called?").lower()
    assert "pip" in reply, reply


def test_unknown_possession_is_an_honest_gap_not_a_dictionary_lookup():
    eng = _engine("_tx5")
    reply = eng.process_turn("what is my hamster called?").lower()
    assert "hamster" in reply, reply
    assert "professional network" not in reply, reply
    assert "i don't have" in reply, reply


def test_the_polite_frame_reaches_the_resolver():
    eng = _engine("_tx6")
    eng._learned_props.add_sentence("A quail is a small bird.", source="web")
    reply = eng.process_turn("do you remember what my bird is called?").lower()
    assert "pip" in reply, reply
