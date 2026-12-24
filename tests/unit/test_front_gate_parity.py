"""Deterministic parity check for the shared front-harness scoring region."""
from __future__ import annotations

import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(PROJ, "scripts"), PROJ):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import front_gates  # noqa: E402


def test_offline_and_web_scoring_regions_are_identical():
    r = front_gates.gate_parity(os.path.join(PROJ, "scripts", "measure_fronts.py"))
    assert r.metrics["identical_scoring_code"] is True
    assert r.status == "PASS"
