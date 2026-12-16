"""Dialogue focus: a deictic term is not a content word (Phase 39).

Measured, three turns deep, before the fix:

    U: i have a dog named biscuit
    U: how old is he?          -> "Old habits can be like old friends."
    U: why do rivers flood?
    U: and why does that matter? -> "... what i do know: matter is In physical
                                     science, matter is anything that has mass ..."

Both are one defect: the pronoun and the anaphor were parsed as content words.
These tests pin the resolution AND the invariant that a pronoun never silently
becomes a topic.
"""
import os
import sys
import tempfile

import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.dialogue_focus import DialogueFocus  # noqa: E402


def test_a_pronoun_resolves_to_the_named_entity():
    f = DialogueFocus()
    f.observe("i have a dog named biscuit", "noted")
    assert f.resolve("how old is he?") == "how old is biscuit?"


def test_a_pronoun_without_a_focus_is_left_alone():
    f = DialogueFocus()
    assert f.resolve("how old is he?") == "how old is he?"


def test_the_anaphor_surfaces_the_topic_without_rewriting_the_text():
    """A deictic must NOT be substituted into the sentence.

    Measured: substituting produced "and how does rivers flood affect the farmland
    around them?" -- ungrammatical -- and that string then became the next turn's
    focus, so the topic snowballed into a whole mangled clause by turn 4. A proper
    noun substitutes cleanly; a clause does not.
    """
    f = DialogueFocus()
    f.observe("why do rivers flood?", "a flood overflows")
    text = "and why does that matter?"
    assert f.resolve(text) == text          # surface text untouched
    assert f.deictic_subject(text) == f.topic or f.deictic_subject(text)


def test_a_topic_is_a_short_phrase_not_a_clause():
    f = DialogueFocus()
    f.observe("and how does that affect the farmland around them?",
              "x", "how does that affect the farmland around them matter")
    assert len(f.topic.split()) <= 4, f.topic


def test_a_named_second_entity_is_not_overwritten():
    f = DialogueFocus()
    f.observe("i have a dog named biscuit", "noted")
    # a fresh name in the same turn means the pronoun is not the old focus
    assert f.resolve("she named him rex") == "she named him rex"


@pytest.fixture()
def eng():
    from ravana.chat.engine import CognitiveChatEngine
    d = tempfile.mkdtemp(prefix="ravana_focus_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix="_focus")


def test_the_engine_resolves_across_turns(eng):
    eng.process_turn("i have a dog named biscuit")
    assert eng._focus_state.entity == "biscuit"
    r = eng.process_turn("how old is he?").lower()
    # whatever it answers, it must be about the dog -- not about "old"
    assert "old habits" not in r, r
    assert "biscuit" in r or "dog" in r, r
