"""A pronoun is not a subject.

Measured: "Since soil has a tremendous range of available niches and habitats, it
contains a prominent part of the Earth's genetic diversity" was stored as
`habitats | has_property | ...`. The clause after the comma opened with "it", so
the splitter took the noun that happened to precede the pronoun as the subject --
a fact about SOIL filed under a thing soil happens to have.

Resolution uses two structural cues and no knowledge:
  * RECENCY  -- the most recently mentioned subject is the antecedent;
  * NUMBER   -- they/these take a plural antecedent, it/this a singular one;
  * WITHIN a sentence, the antecedent is the subject of the clause before it.

Both failure modes are pinned: the fix must attach the fact to soil, and it must
not "resolve" a pronoun whose antecedent is not singular/plural compatible.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))


class _Recording:
    def __init__(self):
        self.n = []

    def add_sentence(self, text, source="chat", pos_map=None):
        self.n.append(text)
        return 1


def _engine(suffix):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix=suffix)
    eng.process_turn("hello")
    return eng


def test_sentence_initial_pronoun_takes_the_previous_subject():
    eng = _engine("_coref1")
    out = eng._resolve_pronouns([
        "Soil has a tremendous range of available niches and habitats",
        "It contains a prominent part of the Earths genetic diversity",
    ])
    assert out[1].lower().startswith("soil"), out[1]


def test_plural_pronoun_takes_a_plural_antecedent():
    eng = _engine("_coref2")
    out = eng._resolve_pronouns([
        "Soils vary in texture and structure across regions",
        "They support billions of organisms",
    ])
    assert out[1].lower().startswith("soils"), out[1]


def test_medial_pronoun_takes_the_clause_before_it():
    eng = _engine("_coref3")
    out = eng._resolve_pronouns([
        "Since soil has a tremendous range of niches and habitats, "
        "it contains a prominent part of the Earths genetic diversity"
    ])
    assert "soil contains" in out[0].lower(), out[0]


def test_the_fact_is_filed_under_the_antecedent_not_the_noun_before_it():
    """End to end: the stored subject must be the entity, not 'habitats'."""
    from ravana.language.learned_props import extract_sentence

    eng = _engine("_coref4")
    store = _Recording()
    eng._learned_props = store
    eng._learn_propositions_from_text(
        "Since soil has a tremendous range of available niches and habitats, "
        "it contains a prominent part of the Earths genetic diversity.",
        "u", topic="soil definition meaning explained")
    rows = [r for s in store.n for r in extract_sentence(s)]
    assert rows, "nothing stored"
    subjects = {r[0].lower() for r in rows}
    assert "soil" in subjects, rows
    assert "habitats" not in subjects, (
        f"the clause after 'it' was still filed under the noun before it: {rows}")
