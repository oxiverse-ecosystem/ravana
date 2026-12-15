"""Web pages must reach the PROPOSITION store, not just the graph.

Measured before: a 4-minute burst added nodes/edges and definitions but **0
proposition rows**, so nothing it read could be composed into an answer. Adding
the write path alone was not enough -- the first version stored
"les | gneiss | appartiennent generalement..." (French page),
"for | other | uses see Savannah (disambiguation)" (navigation) and
"clastic | rocks | are composed of fragments..." (relation invented by the
splitter), so the gates are the feature.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))


class _RecordingStore:
    def __init__(self):
        self.sentences = []

    def add_sentence(self, text, source="chat", pos_map=None):
        self.sentences.append((text, source))
        return 1


def _engine(suffix="_webprop"):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng.process_turn("hello")
    eng._learned_props = _RecordingStore()
    return eng


def test_english_declarative_sentences_are_stored():
    eng = _engine("_webprop1")
    text = ("Estuary is a partially enclosed coastal body of brackish water. "
            "Estuary water is a mix of fresh river water and salty sea water.")
    n = eng._learn_propositions_from_text(text, "https://x/estuary",
                                          topic="estuary definition meaning explained")
    assert n >= 1
    assert eng._learned_props.sentences, "nothing reached the proposition store"


def test_foreign_language_is_refused():
    eng = _engine("_webprop2")
    text = ("Les gneiss appartiennent generalement aux facies amphibolitiques. "
            "Bob Marley commence sa carriere musicale en 1962 avec les Wailers.")
    eng._learn_propositions_from_text(text, "https://x/gneiss",
                                      topic="gneiss definition meaning explained")
    assert not eng._learned_props.sentences


def test_navigation_and_disambiguation_are_refused():
    eng = _engine("_webprop3")
    text = ("For other uses see Savannah (disambiguation). "
            "Savannah may refer to several places in the United States.")
    eng._learn_propositions_from_text(text, "https://x/savanna",
                                      topic="savanna definition meaning explained")
    assert not eng._learned_props.sentences


def test_clause_targets_and_fragments_are_refused():
    eng = _engine("_webprop4")
    text = ("Wetlands has many unique characteristics: they are generally wet. "
            "For other uses see Wetland.")
    eng._learn_propositions_from_text(text, "https://x/wetland",
                                      topic="wetland definition meaning explained")
    assert not eng._learned_props.sentences


def test_a_page_off_topic_is_not_harvested():
    """A page about something else must not become knowledge about the topic."""
    eng = _engine("_webprop5")
    text = "Bob Dylan is an American singer songwriter and guitarist."
    eng._learn_propositions_from_text(text, "https://x/marl",
                                      topic="marl definition meaning explained")
    assert not eng._learned_props.sentences
