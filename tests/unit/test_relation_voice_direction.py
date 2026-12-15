"""Voice direction in relation extraction.

Passive and active cues carry the SAME surface pair (subject, target) but
OPPOSITE roles: "a hammer IS USED FOR driving nails" has the hammer as the
instrument, while "the body USES oxygen" has the body as the user. Mapping both
to ``used_for`` inverted the argument order and the composer then asserted
"It is used for <user>" — a false proposition created by the cue table, not by
any model.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.learned_props import extract_sentence


def test_active_use_is_not_typed_as_used_for():
    rows = extract_sentence("The body uses oxygen to release energy.")
    assert rows == [("body", "use", "oxygen to release energy")], rows


def test_passive_use_stays_used_for():
    rows = extract_sentence("A hammer is used for driving nails.")
    assert rows == [("hammer", "used_for", "driving nails")], rows


def test_active_and_passive_do_not_collide():
    active = extract_sentence("A plant uses sunlight.")
    passive = extract_sentence("A solar panel is used for power.")
    assert active[0][1] == "use"
    assert passive[0][1] == "used_for"
    assert active[0][1] != passive[0][1]
