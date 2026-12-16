"""One empathy clause per turn.

Measured: "i'm anxious about the exam" -> "i hear you. feeling anxious is a lot -
that sounds really hard. what's behind it?" Three empathy moves in one reply, and
the last two said the same thing: the `validate` move carried a generic receipt on
top of the user's own named feeling, after an `ack` had already acknowledged.

Naming the user's own word IS the acknowledgement (Heritage 1984), so the move now
emits one clause. The Phase 14 properties must survive: a first-person affect
attribution decides on its own sign, and a world statement is not a feeling.
"""
import os
import sys
import tempfile

import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402


@pytest.fixture(scope="module")
def eng():
    d = tempfile.mkdtemp(prefix="ravana_empathy_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix="_emp")


def test_validate_does_not_double_the_empathy(eng):
    r = eng.process_turn("i'm anxious about the exam").lower()
    assert "is a lot" in r, r
    # The generic receipt must not follow the named feeling.
    assert "sounds really hard" not in r, r


def test_named_feeling_is_used(eng):
    r = eng.process_turn("i feel sad today").lower()
    assert "sad" in r and "is a lot" in r, r
    assert "sounds really hard" not in r, r


def test_a_world_statement_is_not_a_feeling(eng):
    r = eng.process_turn("the weather changed suddenly").lower()
    assert "feeling" not in r.split("?")[0], r
