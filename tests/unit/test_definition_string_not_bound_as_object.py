"""A stored definition is prose, not a concept label.

Measured regression this pins: "tell me about rivers" answered with the
self-relation tautology "Rivers give rise to a river." — _definition_response
passed the full definition ("A river is a natural stream of fresh water...")
to _try_surface_realize, which binds its target as a NOUN PHRASE. The realizer
then treated the definition's head noun ("river") as the object of "rivers"
and emitted a causal clause stamped with a web source.

Two boundaries are pinned through the same engine gate:
  1. chain_walker._looks_like_definition_string refuses prose as a realizer
     object (so no tautology / "Rivers is A river is..." garbage).
  2. _definition_response treats a definition that opens with the subject's
     head noun in a different number ("rivers" queried, "A river is" stored)
     as "already leading" and surfaces the grounded definition verbatim.
"""
import os
import sys
import tempfile
import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana-v2", "src"))

from ravana.chat.engine import CognitiveChatEngine
from ravana.chat.chain_walker import ChainWalkerMixin


DEFINITION = ("A river is a natural stream of fresh water that flows on land "
              "or inside caves towards another body of water at a lower "
              "elevation, such as an ocean, lake, or another river.")


def test_looks_like_definition_string():
    assert ChainWalkerMixin._looks_like_definition_string(DEFINITION) is True
    assert ChainWalkerMixin._looks_like_definition_string("A river is wide.") is True
    assert ChainWalkerMixin._looks_like_definition_string("water") is False
    assert ChainWalkerMixin._looks_like_definition_string("ocean current") is False
    assert ChainWalkerMixin._looks_like_definition_string("new job") is False


def test_definition_string_not_realized_as_object():
    d = tempfile.mkdtemp(prefix="ravana_defobj_")
    e = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, data_dir=d)
    # Seed the definition under the singular head, as the web snippet does.
    e._definitions["river"] = DEFINITION
    e._definitions["rivers"] = DEFINITION

    resp = e.process_turn("tell me about rivers")
    if isinstance(resp, tuple):
        resp = resp[0]
    low = resp.lower()

    # The bad tautology and its ungrammatical fallback must both be gone.
    assert "give rise to a river" not in low, f"self-relation leaked: {resp!r}"
    assert "rivers is a river" not in low, f"ungrammatical fallback leaked: {resp!r}"
    # The grounded definition must be surfaced.
    assert "natural stream of fresh water" in low, \
        f"definition not surfaced through the gate: {resp!r}"
