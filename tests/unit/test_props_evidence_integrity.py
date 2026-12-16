"""A row's evidence must justify its own target.

Measured 2026-12-16: 2,411 rows in the store carry evidence cut at exactly 100
characters, mid-word ("...includes the behavio"), so the text that justifies the
target is gone -- those rows can never be verified, re-derived or cited. The cap is
removed; this pins the invariant so it cannot come back.
"""
import os
import sys
import tempfile

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.language.learned_props import LearnedProps  # noqa: E402

# The target only appears AFTER the old 100-character cut, which is exactly the
# shape that produced unusable evidence.
_LONG = (
    "Psychology is a broad scientific discipline whose practitioners study the mind "
    "and behavior across many settings, and its subject matter includes the behavior "
    "of humans and nonhumans."
)


def test_evidence_covers_the_whole_sentence():
    root = tempfile.mkdtemp(prefix="ravana_props_ev_")
    lp = LearnedProps(root=root)
    lp.add_sentence(_LONG, source="web")
    rows = []
    # the store anchors at <root>/data/props_learned.jsonl
    path = os.path.join(root, "data", "props_learned.jsonl")
    if os.path.exists(path):
        import json
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    assert rows, "no proposition was stored from a learnable sentence"
    for r in rows:
        ev = (r.get("evidence") or "")
        assert len(ev) > 100, f"evidence truncated at {len(ev)} chars: {ev!r}"
        tgt = (r.get("target") or "").lower()
        if tgt:
            # every content word of the target must be recoverable from the evidence
            missing = [w for w in tgt.split() if len(w) > 3 and w not in ev.lower()]
            assert not missing, f"evidence does not contain {missing} of {tgt!r}"
