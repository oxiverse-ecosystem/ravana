"""A page about a NAME is not knowledge about a WORD.

Measured: "what is marl?" answered "a Jamaican reggae singer, songwriter, and
guitarist" -- the fetched page was about Bob MARLEY, so the topic matched as a
PREFIX of a longer name. The same class covers Mercutio/mercury and
javascript/java.

The fix is an invariant on the SOURCE sentence, not on the stored fragment:

    The evidence must contain the concept as a standalone word (or its plural).

Testing the fragment instead would reject 602 TRUE definitions whose subject was
stripped ("cat -> the only domesticated species of the family Felidae"), which is
why the scope of the check matters more than the check itself.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))


def _engine(suffix="_nameword"):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng.process_turn("hello")
    return eng


def test_a_name_prefix_is_not_the_word():
    eng = _engine("_nw1")
    assert not eng._names_word("marl", "Bob Marley was a Jamaican reggae singer")
    assert not eng._names_word("java", "JavaScript is a programming language")


def test_a_standalone_occurrence_is_the_word():
    eng = _engine("_nw2")
    assert eng._names_word("marl", "Marl is an earthy material rich in carbonate")
    assert eng._names_word("cat", "The cat is the only domesticated species of Felidae")


def test_inflection_counts_and_derivation_does_not():
    eng = _engine("_nw3")
    assert eng._names_word("loess", "Loesses are clastic sediments")
    assert eng._names_word("estuary", "Estuaries form where rivers meet the sea")
    # A derived noun about the same thing is not the word itself: the sentence
    # must still name the concept, or the evidence is about something else.
    assert not eng._names_word("marl", "Marlstone is a term used in geology")


def test_a_collision_definition_is_refused_at_write_time():
    """The gate must fire before the store ever sees the row."""
    eng = _engine("_nw4")
    if not hasattr(eng, "_definitions"):
        eng._definitions = {}
    before = dict(eng._definitions)
    eng._write_definition("marlzz", "a Jamaican reggae singer",
                          source="web",
                          evidence="Bob Marleyzz was a Jamaican reggae singer")
    assert eng._definitions.get("marlzz") == before.get("marlzz")


def test_corrected_row_is_served_after_withdrawal(tmp_path):
    """Withdrawal must change the answer, not just the file."""
    from ravana.language.definition_store import DefinitionStore

    store = DefinitionStore(root=str(tmp_path))
    store.add("marl", "a Jamaican reggae singer", source="web")
    assert store.best("marl") == "a Jamaican reggae singer"
    store.retract("marl", "a Jamaican reggae singer")
    store.add("marl", "an earthy material rich in carbonate minerals", source="web")
    assert "carbonate" in (store.best("marl") or "")
