#!/usr/bin/env python3
"""Relation-general graded-probe reader at the answer-emission boundary.

SCRATCH / PURE / DEFAULT-OFF.  This module is never imported by production
RAVANA.  It wires nothing, boots no engine, writes no store, issues no turn and
does no network I/O.  It is a pure function of the evidence handed to it by a
caller, so a harness can stage the exact inputs and a boot-free self-test can
exercise the whole contract.

Why this exists
---------------
The frozen M3 reader (``scratch/m3_graded_probe.py``) admitted ONLY the
``is_a`` family (``is_a`` / ``type_of`` / ``instance_of``).  In the RSI-CC0
live A/B all 192 staged evidence records were real CC0 relation-target facts
(``CAUSE`` / ``PART_OF`` / ``PRECEDES`` / ``OPPOSITE``) and every one was
rejected at the relation check before the trust predicate ever ran, so the
emission boundary never saw a pick and near/far stayed 0.000.  This reader is
the narrow generalization: it admits provenance-trusted relation-target
records for those relations (plus the ``is_a`` family for backward
compatibility), leaving every other gate byte-identical to M3.

What is deliberately UNCHANGED
-------------------------------
* production trust predicate ``schema_induction._is_trusted_edge`` (imported,
  never copied or widened);
* production source gate ``source_evaluation.evaluate_source`` for M1 prior
  acts (imported, never copied or widened);
* production constants ``CONGRUENCE_FLOOR = 0.20`` and ``STRICT_MARGIN =
  0.10`` (imported, never re-set);
* negation veto, source-native label cue, contradictory-stamp refusal,
  subject matching, displayed-option restriction, deterministic ranking,
  structural deferral to an already-admitted production pick, and the
  matched READ/SHAM call-count contract.

No shipped RSI gate, threshold, scorer, item, prompt, engine or weight store
is touched.  Default-OFF: ``RAVANA_RSI_RELREADER=1`` (or explicit
``enabled=True``) is required; with the flag unset every call returns ``None``
before touching evidence or production.

Brain basis (verified against publisher/index records; full ledger in the
companion design doc)
-------------------------------------------------------
* Tulving & Thomson (1973) Psychological Review 80(5):352-373,
  doi:10.1037/h0020071 - encoding specificity: use the encoded source-native
  node label, never a parallel stamp the test never sees.
* Morris, Bransford & Franks (1977) JVLVB 16(5):519-533,
  doi:10.1016/S0022-5371(77)80016-9 - transfer-appropriate processing.
* Anderson & Pichert (1978) JVLVB 17(1):1-12 - a schema shift at recall alone
  changes retrieval: subject-side evidence is a legitimate read cue.
* MacMillan, Peer & Garnham (2001) Memory & Cognition 29(7):960-967,
  doi:10.3758/BF03195758 - explicit negation reduces accessibility; an
  admitted negation vetoes that label.  Honest boundary: Giora (2008) shows
  negated concepts are not always suppressed, so the veto is scoped to an
  explicitly negated, provenance-admitted (subject, label), never a global
  ban.
* Johnson, Hashtroudi & Lindsay (1993) Psychological Bulletin 114(1):3-28,
  doi:10.1037/0033-2909.114.1.3 - item and source memory dissociate: trust is
  checked on provenance, never on confidence/familiarity.
* Levelt, Roelofs & Meyer (1999) Behav Brain Sci 22(1):1-38,
  doi:10.1017/S0140525X99001776 - the system commits to a proposition before
  form encoding: structural deferral, no overwrite of a production pick.

Honest boundary: computational analogies to a symbolic read path, not a claim
that the brain has typed-slot edges or a forced-choice grader.
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

# Production primitives are imported UNCHANGED.  No gate, threshold, item,
# prompt, answer key or scoring function is re-implemented here.
from ravana.chat.schema_induction import (
    CONGRUENCE_FLOOR,
    STRICT_MARGIN,
    TYPED_SLOT_REL,
    _is_trusted_edge,
)
from ravana.chat.source_evaluation import (
    ClaimContext,
    Decision,
    SourceStatus,
    TrustClass,
    evaluate_source,
)

__all__ = [
    "ENV_FLAG", "enabled", "RELATION_PREDICATES", "CC0_RELATIONS",
    "ISA_RELATIONS", "WRONG_TAG", "RelationEvidenceBundle", "EvidenceBundle",
    "RelationProbeDecision", "ProbeDecision", "wrong_tag_trust", "new_counters",
    "read_relation_probe", "graded_relation_pick",
    "assert_answer_key_independence",
]

ENV_FLAG = "RAVANA_RSI_RELREADER"

# The CC0 relation vocabulary exported by the frozen channel
# (scratch/ri_realchannel_evidence.P2F -> measure_learn5_rsi.RELATIONS keys).
# ``_relation_of`` canonicalises to lowercase + underscore, so the uppercase
# snapshot labels (CAUSE, PART_OF, PRECEDES, OPPOSITE) land here directly.
CC0_RELATIONS = frozenset({
    "cause", "causes", "causal",
    "part_of", "partof", "is_part_of",
    "precedes", "precede",
    "opposite", "opposite_of",
})
# Kept for backward compatibility: M3 still handles these; admitting them here
# cannot overwrite a production pick (structural deferral) and keeps the new
# reader a strict superset of M3's admitted relation surface.
ISA_RELATIONS = frozenset({"is_a", "type_of", "instance_of"})
# Deliberately does NOT include 'resembles'/'supports': the frozen CC0 channel
# supplies no facts for those relations, so admitting them would only widen the
# surface without evidence.  This keeps the reader relation-SCOPED.
RELATION_PREDICATES = frozenset(CC0_RELATIONS | ISA_RELATIONS)

# Wrong-tag SHAM control: same signature and the same number of predicate calls
# as the production trust predicate, but no earned record carries this tag.
WRONG_TAG: Dict[str, str] = {
    "edge_kind": "unknown", "source": "system", "source_type": "system",
}

_NEGATION_RE = re.compile(
    r"\b(?:is|are|was|were|isn't|aren't|wasn't|weren't)\s+not\b"
    r"|\bnot\s+(?:a|an|the)\b"
    r"|\b(?:is|are|was|were)\s+not\s+(?:a|an|the)\b",
    re.IGNORECASE,
)
_BANNED = frozenset({
    "gold", "gold_target", "answer_key", "world_model", "type_sets",
    "domain", "far_domain", "domain_pools", "counterexample_target", "item",
})


def _flag_enabled() -> bool:
    """Default-OFF; only the literal value '1' opts in."""
    try:
        return os.environ.get(ENV_FLAG, "0") == "1"
    except Exception:
        return False


# Public alias.  The hook's ``enabled`` parameter deliberately shadows this
# name, so the hook below calls the private ``_flag_enabled`` directly.
enabled = _flag_enabled


def new_counters() -> Dict[str, int]:
    """Fresh counter dict.  READ and SHAM must match on every 'call' key."""
    return {
        "flag_off": 0,
        "flag_on": 0,
        "production_calls": 0,
        "scorer_calls": 0,
        "trust_calls": 0,
        "records_scanned": 0,
        "m1_scanned": 0,
        "m2_scanned": 0,
        "records_admitted": 0,
        "records_rejected": 0,
        "veto_hits": 0,
        "deferred_to_production": 0,
        "picks": 0,
        "errors": 0,
    }


@dataclass(frozen=True)
class RelationEvidenceBundle:
    """Everything the reader is allowed to see.

    Both collections are plain mappings so a harness can stage them without
    importing this module.  There is deliberately NO ``item``, ``gold``,
    ``world_model`` or ``type_sets`` field: the signature is audited by the
    self-test for answer-key independence.  Shape is byte-compatible with
    ``m3_graded_probe.EvidenceBundle``; ``stage_arm_evidence`` bundles are
    accepted duck-typed (only the two tuple attributes are read).
    """

    m1_records: Tuple[Mapping[str, Any], ...] = ()
    m2_subject_evidence: Tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_lists(cls, m1_records: Optional[Sequence[Mapping[str, Any]]] = None,
                   m2_subject_evidence: Optional[Sequence[Mapping[str, Any]]] = None) -> "RelationEvidenceBundle":
        return cls(tuple(m1_records or ()), tuple(m2_subject_evidence or ()))


# Convenience alias so callers can use the same class name as M3.
EvidenceBundle = RelationEvidenceBundle


@dataclass(frozen=True)
class RelationProbeDecision:
    """Auditable result.  ``pick`` is the bare source-native displayed option."""

    pick: Optional[str]
    reason: str
    subject: str
    options: Tuple[str, ...]
    scores: Mapping[str, float] = field(default_factory=dict)
    vetoed: Tuple[str, ...] = ()
    admitted: Tuple[str, ...] = ()
    rejected: Tuple[Tuple[str, str], ...] = ()
    congruence_floor: float = CONGRUENCE_FLOOR
    strict_margin: float = STRICT_MARGIN
    margin: Optional[float] = None
    source: str = "relation_general"


ProbeDecision = RelationProbeDecision


class _ProvenanceEdge:
    """Duck-typed edge so the UNMODIFIED production trust predicate can run."""

    def __init__(self, provenance: Mapping[str, Any]):
        md = provenance if isinstance(provenance, Mapping) else {}
        self.source_metadata = dict(md)
        self.edge_kind = ""
        self.edge_source = ""
        self.confidence = 0.0


def _norm(value: Any) -> str:
    return str(value or "").strip().casefold()


def _provenance_of(record: Mapping[str, Any]) -> Mapping[str, Any]:
    pv = record.get("provenance")
    if isinstance(pv, Mapping):
        return pv
    # Flattened provenance keys at top level (harness-staged shape).
    flat = {k: record.get(k) for k in
            ("edge_kind", "kind", "source", "edge_source", "source_type",
             "source_id") if k in record}
    if "source" in flat and "edge_source" not in flat:
        flat["edge_source"] = flat["source"]
    return flat


def _source_native_label(record: Mapping[str, Any]) -> str:
    """The label that was encoded: node label first, never a stamp."""
    for key in ("label", "target", "object"):
        val = record.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _relation_of(record: Mapping[str, Any]) -> str:
    # Fail closed on an EXPLICIT empty/null relation.  The default is the
    # typed-slot relation from production only when no key was supplied at all.
    for key in ("relation", "relation_type", "predicate"):
        if key in record:
            val = record.get(key)
            if val is None:
                return ""
            return str(val).strip().casefold().replace(" ", "_")
    return TYPED_SLOT_REL


def _is_negated(record: Mapping[str, Any]) -> bool:
    """Explicit negation only: a flag OR a negating teaching surface."""
    if "negated" in record:
        return bool(record.get("negated"))
    surface = record.get("surface") or record.get("claim") or ""
    return bool(surface) and bool(_NEGATION_RE.search(str(surface)))


def _confidence_of(record: Mapping[str, Any]) -> float:
    try:
        conf = float(record.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if conf != conf or conf in (float("inf"), float("-inf")):
        return 0.0
    return conf


def _decision_from(value: Any) -> Optional[Decision]:
    if isinstance(value, Decision):
        return value
    if isinstance(value, str):
        try:
            return Decision(value.strip().upper())
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class _Fact:
    record_id: str
    subject_key: str
    label_key: str
    label: str
    confidence: float
    negated: bool


def _admit_m1(record: Mapping[str, Any], trust: Callable[[Any], bool],
              counters: MutableMapping[str, int]) -> Optional[_Fact]:
    """M1: provenance-trusted AND source-evaluation ENDORSE."""
    prov = _provenance_of(record)
    if not trust(_ProvenanceEdge(prov)):
        return None
    status = str(record.get("source_status") or "").strip().lower()
    trust_class = (TrustClass.CREDIBLE if status in
                   {"credible", "trusted", "verified", "reliable"}
                   else TrustClass.DISCREDITED if status in
                   {"discredited", "unreliable", "invalidated"}
                   else TrustClass.UNKNOWN)
    token = status if trust_class is TrustClass.CREDIBLE else None
    origin = str(record.get("origin_id") or prov.get("source_id") or "").strip()
    src = SourceStatus(
        origin_id=origin,
        source_type=str(prov.get("source_type") or "unknown"),
        trust_class=trust_class,
        active=bool(record.get("active", True)),
        credibility_token=token,
    )
    ctx = ClaimContext(
        source=src,
        prior_decision=_decision_from(record.get("prior_decision")),
        cue_present=bool(record.get("cue_present", True)),
        invalidated=bool(record.get("invalidated", False)),
        trusted_source_ids=None,
        familiarity=float(record.get("familiarity", 0.0) or 0.0),
    )
    claim = str(record.get("claim") or record.get("record_id") or "")
    verdict = evaluate_source(claim, ctx)
    if verdict.decision is not Decision.ENDORSE:
        counters["records_rejected"] += 1
        return None
    return _fact_from(record, counters)


def _fact_from(record: Mapping[str, Any], counters: MutableMapping[str, int]) -> Optional[_Fact]:
    label = _source_native_label(record)
    if not label:
        counters["records_rejected"] += 1
        return None
    # Redundant stamp is a consistency check, never the cue itself.
    stamp = str(record.get("stamp") or record.get("type_label") or "").strip()
    if stamp and _norm(stamp) != _norm(label):
        counters["records_rejected"] += 1
        return None
    return _Fact(
        record_id=str(record.get("record_id") or record.get("id") or ""),
        subject_key=_norm(record.get("subject")),
        label_key=_norm(label),
        label=label,
        confidence=_confidence_of(record),
        negated=_is_negated(record),
    )


def read_relation_probe(
    subject: str,
    options: Sequence[str],
    evidence: RelationEvidenceBundle,
    *,
    trust: Callable[[Any], bool] = _is_trusted_edge,
    congruence_floor: float = CONGRUENCE_FLOOR,
    strict_margin: float = STRICT_MARGIN,
    relations: frozenset = RELATION_PREDICATES,
    counters: Optional[MutableMapping[str, int]] = None,
) -> RelationProbeDecision:
    """Pure graded read over SUPPLIED evidence.  No graph, item, gold or I/O.

    The ONLY difference from the frozen M3 reader is the admission set:
    ``relation in RELATION_PREDICATES`` (CC0 relation-target family + is_a)
    instead of the is_a-only ``ISA_PREDICATES``.  Everything after admission is
    byte-identical to M3: provenance trust, source-evaluation ENDORSE for M1,
    source-native label, contradictory-stamp refusal, negation veto, production
    floor/margin, deterministic ranking, displayed-option restriction.

    ``trust`` is the manipulation knob: READ passes the unmodified production
    predicate, SHAM passes :func:`wrong_tag_trust` (same call count, admits
    nothing).  ``relations`` is exposed for a pre-registered scoping control;
    it is never widened by any shipped file.
    """
    counts = counters if counters is not None else new_counters()
    display = {_norm(o): str(o) for o in (options or ()) if str(o or "").strip()}
    skey = _norm(subject)
    facts: List[_Fact] = []

    for rec in evidence.m1_records:
        counts["records_scanned"] += 1
        counts["m1_scanned"] += 1
        counts["trust_calls"] += 1
        if _relation_of(rec) not in relations:          # <-- generalized check
            counts["records_rejected"] += 1
            continue
        fact = _admit_m1(rec, trust, counts)
        if fact is not None:
            facts.append(fact)
            counts["records_admitted"] += 1

    for rec in evidence.m2_subject_evidence:
        counts["records_scanned"] += 1
        counts["m2_scanned"] += 1
        counts["trust_calls"] += 1
        if _relation_of(rec) not in relations:          # <-- generalized check
            counts["records_rejected"] += 1
            continue
        prov = _provenance_of(rec)
        if not trust(_ProvenanceEdge(prov)):
            counts["records_rejected"] += 1
            continue
        fact = _fact_from(rec, counts)
        if fact is not None:
            facts.append(fact)
            counts["records_admitted"] += 1

    scores: Dict[str, float] = {}
    vetoed: List[str] = []
    admitted: List[str] = []
    for fact in facts:
        admitted.append(fact.record_id)
        if fact.subject_key != skey or fact.label_key not in display:
            continue
        if fact.negated:
            counts["veto_hits"] += 1
            if fact.label_key not in vetoed:
                vetoed.append(fact.label_key)
            continue
        scores[fact.label_key] = max(scores.get(fact.label_key, 0.0), fact.confidence)

    eligible = {k: v for k, v in scores.items()
                if v >= congruence_floor and k not in set(vetoed)}
    decision = RelationProbeDecision(
        pick=None, reason="", subject=str(subject or ""),
        options=tuple(str(o) for o in (options or ())),
        scores={k: round(v, 4) for k, v in scores.items()},
        vetoed=tuple(vetoed), admitted=tuple(admitted),
        congruence_floor=congruence_floor, strict_margin=strict_margin,
    )
    if not scores:
        return RelationProbeDecision(**{**decision.__dict__,
                                        "reason": "no_admitted_subject_evidence"})
    if not eligible:
        reason = ("all_candidates_negation_vetoed" if vetoed and scores
                  else "no_trusted_label_above_floor")
        return RelationProbeDecision(**{**decision.__dict__, "reason": reason})
    ranked = sorted(eligible.items(), key=lambda kv: (-kv[1], kv[0]))
    top_key, top_score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = round(top_score - second, 4)
    if margin < strict_margin:
        return RelationProbeDecision(**{**decision.__dict__,
                                        "reason": "strict_margin_not_met",
                                        "margin": margin})
    return RelationProbeDecision(**{**decision.__dict__, "pick": display[top_key],
                                    "reason": "admitted_relation_target_winner",
                                    "margin": margin})


def graded_relation_pick(
    subject: str,
    options: Sequence[str],
    evidence: RelationEvidenceBundle,
    *,
    production_pick: Optional[Callable[[str, Sequence[str]], Optional[str]]] = None,
    trust: Callable[[Any], bool] = _is_trusted_edge,
    enabled: Optional[bool] = None,
    counters: Optional[MutableMapping[str, int]] = None,
) -> Optional[RelationProbeDecision]:
    """Default-off boundary hook with structural deferral to production.

    1. OFF (default): return ``None`` before touching evidence or production.
    2. ON: call the caller-supplied UNMODIFIED production reader FIRST and,
       if it admits a pick, return that pick untouched (``source='production'``)
       with zero evidence scans.  Overwrite by this path is structurally
       impossible.
    3. Otherwise run :func:`read_relation_probe` and return its decision.

    ``trust`` is the ONLY manipulation knob: READ uses the production
    predicate, SHAM uses :func:`wrong_tag_trust` and admits nothing while
    performing the same scans and scorer calls.
    """
    counts = counters if counters is not None else new_counters()
    on = _flag_enabled() if enabled is None else bool(enabled)
    if not on:
        counts["flag_off"] += 1
        return None
    counts["flag_on"] += 1
    try:
        counts["production_calls"] += 1
        existing = production_pick(subject, options) if callable(production_pick) else None
        if existing is not None:
            counts["deferred_to_production"] += 1
            return RelationProbeDecision(
                pick=str(existing), reason="deferred_to_production",
                subject=str(subject or ""),
                options=tuple(str(o) for o in (options or ())),
                source="production",
            )
        counts["scorer_calls"] += 1
        decision = read_relation_probe(subject, options, evidence, trust=trust,
                                       counters=counts)
        if decision.pick is not None:
            counts["picks"] += 1
        return decision
    except Exception as exc:  # surfaced in counters, never silently swallowed
        counts["errors"] += 1
        counts["last_error"] = repr(exc)  # type: ignore[assignment]
        return None


def wrong_tag_trust(edge: Any) -> bool:
    """Call-matched SHAM: only a deliberately wrong-tagged edge passes."""
    md = getattr(edge, "source_metadata", None)
    if not isinstance(md, dict):
        return False
    kind = str(md.get("edge_kind", "") or "").strip().lower()
    src = str(md.get("source", "") or "").strip().lower()
    return kind == WRONG_TAG["edge_kind"] and src == WRONG_TAG["source"]


def assert_answer_key_independence(source: Optional[str] = None) -> bool:
    """AST proof that this module's body names no answer-key identifier."""
    if source is None:
        with open(__file__, encoding="utf-8") as fh:
            source = fh.read()
    names: Set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    names.add(k.value)
    leaked = sorted(n for n in names if n in _BANNED)
    if leaked:
        raise AssertionError("answer-key identifiers present: %s" % leaked)
    return True
