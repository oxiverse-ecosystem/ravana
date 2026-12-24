"""Cause markers: does a clause actually state a REASON?

Stage 4a of docs/PLAN_LOCOMO_GAP.md. The engine's why-frame is

    "don't know why that happens to X — what i do know: <first sentence>"

where `<first sentence>` is whatever earlier route had produced. Measured on the
LoCoMo trace, that trailing claim was an unrelated fact in every why-failure
("Melanie is important.", "Melanie is pottery creativity and skill."), while the
real reason was already ingested in 4 of 5 cases (BRAIN_SOURCE_AND_REASON.md §0).
Appending an unrelated fact to "I don't know why" is the confabulation shape the
source-monitoring literature warns about: a plausible associative neighbour
presented as knowledge (Johnson, Hashtroudi & Lindsay 1993; Nisbett & Wilson 1977).

The gate is one bit: a clause may be offered after a why-hedge only if it carries
a reason marker. When it does, Stage 4's reason slot can use it; when it does not,
the claim is deleted and the reply is the honest hedge alone.

Bias of this module: markers are deliberately GENEROUS. A false positive keeps
today's text (no change), a false negative deletes a sentence. The grammar of
reason is open-ended (because / so that / in order to / wanted to / to <verb>),
so this is a closed-class marker set plus the infinitive-of-purpose shape, not a
topic word list.
"""
from __future__ import annotations

import re
from typing import Optional

# Closed-class reason connectives. Order matters only for the returned span.
_MARKERS = (
    r"because",
    r"since",
    r"as\s+(?:i|we|they|she|he)\s+(?:wanted|needed|hoped|felt|thought)",
    r"so\s+that",
    r"so\s+(?:i|we|they|she|he)\s+(?:could|can|would|will|might)",
    r"in\s+order\s+to",
    r"that'?s\s+why",
    r"the\s+reason\s+(?:is|was|being)",
    r"reason\s+(?:is|was)",
    r"wanted\s+to",
    r"want(?:s|ed)?\s+to",
    r"hop(?:e|ed|ing)\s+to",
    r"decided\s+to",
    r"chose\s+to",
    r"inspired\s+(?:me|her|him|them|us)\s+to",
    r"motivat(?:ed|es|ing)",
    r"(?:helped?|helps?)\s+(?:me|her|him|them|us)",
    r"to\s+(?:help|keep|make|get|feel|avoid|show|express|support|relax|de-?stress|"
    r"catch|remember|honou?r|celebrate|connect|learn|grow|give|build|create|stay|"
    r"clear|calm|see|meet|share|teach|protect|save|earn|prepare|pursue|adopt|"
    r"raise|spend|take|find|look|work|study|start|begin|continue)\b",
)

_CAUSE_RE = re.compile(r"\b(?:" + "|".join(_MARKERS) + r")", re.I)


def has_cause_marker(text: str) -> bool:
    """True when `text` states or names a reason/goal. Empty input -> False."""
    if not text:
        return False
    return bool(_CAUSE_RE.search(str(text)))


def reason_clause(text: str) -> Optional[str]:
    """The clause carrying the reason marker, or None.

    Splits on sentence boundaries and on clausal commas/semicolons; returns the
    first span that carries a marker, prefixed with nothing. Kept small on
    purpose: Stage 4 (reason slots) consumes markers at encode time, so this
    function is only for the answer path's fallback.
    """
    if not text:
        return None
    for chunk in re.split(r"(?<=[.!?;])\s+|,\s+(?=(?:because|since|so|and|but)\b)", str(text)):
        c = chunk.strip(" ,;.")
        if c and _CAUSE_RE.search(c):
            return c
    return None
