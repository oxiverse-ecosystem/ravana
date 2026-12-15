"""The curiosity loop must answer itself: naming a thing teaches what kind it is.

Measured gap: the user said "i keep a pangolin named momo", RAVANA asked "you
mentioned momo — what is it?", and nothing ever answered its own question. Later
"what is my mammal called?" could not resolve, because recall needs the taxonomy
edge (pangolin is_a mammal) and cosine cannot substitute: cos(quail,bird)=0.373 vs
cos(hamster,quail)=0.354.

Three bugs had to be fixed before the edge could exist at all:
  * the pangolin article's opening appositive ("Pangolins , also called scaly
    anteaters , are mammals") consumed the predicate, so extraction produced
    `pangolins | called | scaly anteaters are mammals...` and the page yielded ZERO
    rows;
  * rows were keyed on the sentence's capitalised subject ("Pangolins") but looked
    up lowercase, so the row existed and was invisible;
  * rows are keyed on the PLURAL a sentence uses ("Pangolins are mammals") while
    callers ask about the singular concept.

These tests run against the real network path, so they assert the OUTCOME (the
learned edge and the recall it enables), not an implementation detail.
"""
import os
import sys
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))


def _engine(suffix):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng.process_turn("hello")
    return eng


def test_appositives_and_parentheticals_are_stripped():
    eng = _engine("_hl1")
    s = eng._strip_appositives(
        "Pangolins , also called scaly anteaters , are mammals of the order "
        "Pholidota .")
    assert s.lower().startswith("pangolins are mammals"), s
    t = eng._strip_appositives(
        "The axolotl ( / aek s a l ɒ t əl / ; Ambystoma mexicanum ) is a "
        "salamander .")
    assert "/" not in t and "is a salamander" in t.lower(), t


def test_a_row_stored_under_a_capitalised_subject_is_visible():
    eng = _engine("_hl2")
    eng._learned_props.add_sentence("Pangolins are mammals of the order Pholidota.",
                                    source="web")
    assert eng._learned_props.targets_for("pangolin", "is_a")


def test_plural_and_singular_reach_the_same_rows():
    eng = _engine("_hl3")
    eng._learned_props.add_sentence("Narwhals are medium-sized toothed whales.",
                                    source="web")
    assert eng._learned_props.targets_for("narwhal", "is_a") == \
        eng._learned_props.targets_for("narwhals", "is_a")


@pytest.mark.skipif(
    os.environ.get("RAVANA_OFFLINE") == "1",
    reason="Requires live web learning to teach pangolin hypernym (RAVANA_OFFLINE=1)",
)
def test_naming_a_thing_teaches_its_kind_and_enables_recall():
    """The whole loop: mention -> learn is_a -> recall by category."""
    eng = _engine("_hl4")
    eng._learned_props.retract("pangolin", reason="test reset", contains=True)
    eng.process_turn("i keep a pangolin named momo")
    assert eng._learned_props.targets_for("pangolin", "is_a"), \
        "naming a pangolin taught nothing about what a pangolin is"
    reply = eng.process_turn("what is my mammal called?").lower()
    assert "momo" in reply, reply
