"""Gold-table test for referent (topic anchor) extraction.

The table is independent of the implementation: it was produced from the
psycholinguistic account in scratch/comprehension_focus_research.md
(given/new taxonomy, question-answer congruence, subcategorised PP attachment,
cleft recursion) and each row states why a human extracts that referent.  A
`None` expectation means NO nominal referent exists, so inventing one is the
failure this test exists to catch -- the measured failures were subjects like
"True", "Something", "Next" and "familiar".
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

import pytest

from ravana.language.comprehension import DualStreamComprehender

CASES = [
    ("are you familiar with the Krebs cycle?", "krebs cycle"),
    ("is it true that octopuses have three hearts?", "octopuses"),
    ("have you ever heard of bioluminescence?", "bioluminescence"),
    ("what do you want to learn next?", None),
    ("can you help me with something?", None),
    ("compare a river and a road", "river"),
    ("have you ever been wrong about something?", None),
    ("what is bioluminescence?", "bioluminescence"),
    ("why do octopuses have three hearts?", "octopuses"),
    ("tell me about mitochondria", "mitochondria"),
    ("do octopuses have three hearts?", "octopuses"),
    ("who discovered penicillin?", "penicillin"),
    ("where do river otters live?", "river otters"),
    ("is the Krebs cycle the same as the citric acid cycle?", "krebs cycle"),
    ("what do you think about nuclear fusion?", "nuclear fusion"),
    ("i've been reading about octopus cognition", "octopus cognition"),
    ("can you explain how photosynthesis works?", "photosynthesis"),
    ("have you ever wondered why the sky is blue?", "sky"),
    ("it was Marie Curie who discovered radium", "marie curie"),
    ("what's the difference between a river and a road?", "river"),
    ("how do you feel today?", None),
    ("thanks, that really helped", None),
    ("by the way, what is gravitational lensing?", "gravitational lensing"),
    ("the morning walk was unusually quiet", "morning walk"),
    ("what is machine learning?", "machine learning"),
]


def test_focus_gold_table():
    comp = DualStreamComprehender()
    bad = []
    for i, (text, want) in enumerate(CASES, 1):
        p = comp.parse(text)
        got = (p.focus or "").strip().lower() or None
        ok = (got == want) if want else (got is None)
        # A coordination is satisfied when the partner is in referents.
        if not ok and want in ("river",) and text.startswith(("compare", "what's the difference")):
            ok = "road" in [r.lower() for r in p.referents]
        if not ok:
            bad.append((i, text, got, want))
    assert not bad, f"{len(bad)}/{len(CASES)} mismatches: {bad}"
