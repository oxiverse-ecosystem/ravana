"""Relation questions must be answered from what chat TAUGHT.

Measured defect: "zorblats eat limestone" was stored correctly
(`targets_for('zorblats','eat') == ['limestone']`) and the same question was
then answered "i'm not sure about zorblats". The learned-props store was
write-only for relations: every question path consulted definitions and the
graph, none consulted the props.

The router is tested with a stub engine so nothing touches the real store.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

import pytest

from ravana.language.comprehension import DualStreamComprehender
from ravana.language.learned_props import LearnedProps


class _Stub:
    def __init__(self, props):
        self.comprehender = DualStreamComprehender()
        self._learned_props = props
        self._last_response_strategy = None


@pytest.fixture()
def router(tmp_path):
    from ravana.chat.engine import CognitiveChatEngine
    props = LearnedProps(root=str(tmp_path))
    props.add_sentence("zorblats eat limestone")
    props.add_sentence("zorblats live in caves")

    def _ask(question):
        stub = _Stub(props)
        return CognitiveChatEngine._answer_relation_question(stub, question), stub
    return _ask


def test_taught_relation_is_answerable(router):
    answer, stub = router("what do zorblats eat?")
    assert answer == "Zorblats eat limestone."
    assert stub._last_response_strategy == "learned_relation"


def test_prepositional_relation_is_answerable(router):
    answer, _ = router("where do zorblats live?")
    assert answer == "Zorblats live in caves."


@pytest.mark.parametrize("question", [
    "what is a dog?",            # definition question, handled elsewhere
    "how are you?",              # social act
    "what do zorblats eat",      # yes: answered (no question mark needed)
])
def test_non_relation_questions_fall_through(router, question):
    answer, _ = router(question)
    if question == "what do zorblats eat":
        assert answer is not None
    else:
        assert answer is None


def test_unknown_relation_abstains(router):
    answer, _ = router("what do zorblats sing?")
    assert answer is None
