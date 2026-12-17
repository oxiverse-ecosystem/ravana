"""Curiosity must be answerable, and must not ask what it just learned.

Two measured defects:

  * "what should we learn next?" -> "i don't have a definition for next yet — what i
    found is just a list of things the word can mean". The question was parsed as a
    definition request for the word "next". It is a question about the DRIVE, and the
    drive has a queue, a gap set and a thin-knowledge pool to answer from.
  * after "i keep a quail named pip" the reply appended "you mentioned quail — what is
    it?" while that same turn had just learned quail's hypernym from the web. A gap
    that closed during the turn is not a gap.

Also: the selector refused to produce candidates unless the BACKGROUND thread was
running, so an idle system reported "nothing queued" while it had thin topics to
offer. `force=True` reads the same selector without the budget gate.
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


def test_what_should_we_learn_next_is_not_a_definition_lookup():
    eng = _engine("_ci1")
    reply = eng.process_turn("what should we learn next?").lower()
    assert "no definition for next" not in reply, reply
    assert "list of things the word can mean" not in reply, reply
    # either a proposal from the drive, or an honest "nothing queued"
    assert ("curious about" in reply or "pulling at me" in reply
            or "shall we dig" in reply or "nothing is queued" in reply), reply


@pytest.mark.skipif(
    os.environ.get("RAVANA_OFFLINE") == "1",
    reason="Requires live web learning to close the quail gap (RAVANA_OFFLINE=1)",
)
def test_it_does_not_ask_about_what_it_just_learned():
    eng = _engine("_ci2")
    reply = eng.process_turn("i keep a quail named pip").lower()
    assert "what is it?" not in reply, reply


def test_the_selector_can_be_read_without_the_background_thread():
    eng = _engine("_ci3")
    forced = eng._auto_select_curiosity_topics(3, force=True)
    assert isinstance(forced, list)
    # with the budget gate on and no background thread, the same call is empty
    assert eng._auto_select_curiosity_topics(3) == []
    # and no proposal may be an adverb or this system's own vocabulary
    # Only closed-class / system vocabulary is banned here. "structure" is a real
    # English concept and may legitimately be a research topic -- banning it would
    # be exactly the authored word-list the doctrine warns against.
    banned = {"early", "global", "response", "token", "graph"}
    assert not (set(str(x).lower() for x in forced) & banned), forced
