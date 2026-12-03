"""Default-OFF, pure graded-credibility re-grading of a staged ClaimContext.

This module adds NO gate, threshold, item, prompt, parser or scoring change.
It changes one value only: ``SourceStatus.reliability``, replacing the shipped
flat 0.9 with a graded estimate computed from stored provenance evidence.

Why (see ``docs/investigations/WFA_GRADED_CREDIBILITY_PREREG.md``):
the fixed-reliability WFA articulation line saturates because every staged
edge carries confidence 0.9 and the SHA-seeded noise draw is constant per
claim.  Graded source credibility is the brain-faithful repair:

* Johnson, Hashtroudi & Lindsay (1993), *Psychol. Bull.* 114(1):3-28,
  doi:10.1037/0033-2909.114.1.3 -- source judgments are a distinct,
  graded evaluative process; item strength cannot substitute for source.
* Jacoby (1991), *J. Mem. Lang.* 30(5):513-541,
  doi:10.1016/0749-596X(91)90025-F -- inclusion/exclusion decompose
  recollection and familiarity; graded reliability moves exclusion errors.
* Sperber et al. (2010), *Mind & Language* 25(4):359-393,
  doi:10.1111/j.1468-0017.2010.01394.x -- epistemic vigilance calibrates
  trust on communicator competence across attestations, not on fluency.
* Dautriche, Goupil, Smith & Rabagliati (2021), *Open Mind* 5:1-19,
  doi:10.1162/opmi_a_00038, PMID 34485794 -- accumulated speaker accuracy
  is tracked and previously learned material is reevaluated.

Extrapolation: the Laplace estimate is a computational operationalisation of
"tracked accuracy", not a claim that the brain computes this formula.  The
authority value is a corpus metadata proxy for competence.

The module is inert unless ``RAVANA_WFA_GRADED_CREDIBILITY=1``.  It imports no
engine, reads no global mutable state, and does not mutate its arguments
(``ClaimContext``/``SourceStatus`` are frozen dataclasses).
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Iterable, Mapping, Optional, Tuple

from . import wfa_unsat_articulation as ua
from .source_evaluation import ClaimContext

__all__ = [
    "FLAG", "AUTHORITY_HIGH", "enabled", "graded_reliability",
    "authorities_from_provenance", "regrade_context", "decide",
    "integration_hook",
]

FLAG = "RAVANA_WFA_GRADED_CREDIBILITY"
AUTHORITY_HIGH = 0.80


def enabled() -> bool:
    """True only with the explicit opt-in flag (default OFF)."""
    return os.environ.get(FLAG, "0") == "1"


def authorities_from_provenance(rows: Iterable[Any]) -> list:
    """Read stored authority attestations, never item metadata.

    Accepts either raw provenance mappings carrying ``source_metadata`` or
    pre-projected rows carrying ``evidence_authority`` directly.  A row with
    no stored authority contributes nothing; no authority source means no
    evidence, which fail-closes to the Laplace prior in ``graded_reliability``.
    """
    out = []
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        meta = row.get("source_metadata")
        candidates = []
        if isinstance(meta, Mapping):
            candidates.append(meta.get("evidence_authority"))
        for key in ("evidence_authority", "authority"):
            if key in row:
                candidates.append(row.get(key))
        for value in candidates:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                a = float(value)
                if 0.0 <= a <= 1.0:
                    out.append(a)
    return out


def graded_reliability(authorities: Iterable[float]) -> Tuple[float, dict]:
    """Laplace-smoothed source reliability from multiple attestations.

    ``r = (n_authoritative + 1) / (n_sources + 2)`` with the fixed, declared
    high-authority cutoff 0.80.  No endpoint, threshold or item label is
    consulted.  An empty evidence set uses one neutral 0.5 pseudo-observation
    (r = 1/3), rather than a fabricated 0.9.
    """
    vals = [float(a) for a in (authorities or ())
            if isinstance(a, (int, float)) and not isinstance(a, bool)
            and 0.0 <= float(a) <= 1.0]
    n_raw = len(vals)
    if not vals:
        # Mirror the scratch probe's fail-closed fallback: one neutral 0.5
        # observation, never a fabricated 0.9.
        vals = [0.5]
    n = len(vals)
    n_high = sum(1 for a in vals if a >= AUTHORITY_HIGH)
    r = round((n_high + 1) / (n + 2), 6)
    audit = {
        "n_sources": n_raw, "n_high_authority": n_high,
        "authority_high_cutoff": AUTHORITY_HIGH,
        "formula": "(n_high+1)/(n_sources+2)",
        "empty_evidence_fallback": n_raw == 0,
        "n_effective": n,
    }
    return r, audit


def regrade_context(context: ClaimContext, reliability: float):
    """Return a NEW ClaimContext with only ``source.reliability`` replaced.

    Every trust decision field (trust class, credibility token, origin,
    invalidation, prior decision, cue) is preserved byte-for-byte.  The input
    is never mutated.
    """
    if not isinstance(context, ClaimContext) or context.source is None:
        return context
    r = float(reliability) if isinstance(reliability, (int, float)) else 0.0
    r = min(1.0, max(0.0, r))
    return replace(context, source=replace(context.source, reliability=r))


def decide(claim: str, context: ClaimContext, mode: str, *,
           rows: Optional[Iterable[Any]] = None) -> Tuple[Optional[str], dict]:
    """Delegate to the UNMODIFIED production decision surface.

    With the flag off (the default) this is inert and returns ``(None,
    applied=False)``.  With the flag on, ``rows`` (stored provenance) is
    graded and the resulting reliability is re-staged before calling
    ``wfa_unsat_articulation.decide``.  If ``rows`` is None the caller is
    asserting that staging already re-graded the context; nothing is changed.
    """
    audit: dict = {"applied": False, "module": "graded_credibility"}
    if not enabled():
        return None, audit
    if rows is not None:
        authorities = authorities_from_provenance(rows)
        r, evidence_audit = graded_reliability(authorities)
        context = regrade_context(context, r)
        audit["evidence"] = evidence_audit
        audit["stored_reliability"] = r
    token, inner = ua.decide(claim, context, mode)
    audit.update({"applied": bool(inner.get("applied")), "token": token,
                  "inner": inner})
    return token, audit


def integration_hook(claim: str, context: ClaimContext, mode: str, *,
                     rows: Optional[Iterable[Any]] = None,
                     enabled_flag: bool = False) -> Optional[str]:
    """Default-off opt-in surface, mirroring ``source_evaluation``.

    Nothing imports or calls this automatically; a reviewed wiring site must
    pass ``enabled_flag=True`` explicitly.
    """
    if not enabled_flag:
        return None
    return decide(claim, context, mode, rows=rows)[0]
