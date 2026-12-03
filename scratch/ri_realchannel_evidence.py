#!/usr/bin/env python3
"""RI-CC0 evidence selector — PURE, DEFAULT-OFF, NOT WIRED TO PRODUCTION.

Opt-in flag: ``RAVANA_RI_REALCHANNEL=1``. Unset => every call returns None
before touching any input, so importing/calling this module changes nothing.

This module is the deployable-shape extraction of the scratch experiment
(``scratch/ri_realchannel_probe.py``, result doc
``docs/investigations/RI_REALCHANNEL_RESULT.md``). It supplies a NEW DECLARED
INPUT CHANNEL: a frozen CC0 Wikidata snapshot of real relation-target facts.
It imports production primitives UNCHANGED from ``ravana.chat.schema_induction``:

  * Declaration / TrustedTrace / induce_schema_hypotheses (schema formation)
  * _is_trusted_edge  (provenance trust predicate — never widened)
  * CONGRUENCE_FLOOR / STRICT_MARGIN (admission / strict winner)

No gate, threshold, item, prompt, scorer, engine or production file is changed.
No engine boot, no weight-store write, no network at import. Gold keys, world
model, type sets and domains are never read (AST self-proof below).

SCOPE / HONEST LIMIT (from the measured H1/H2 diagnostics):
  * DOES: given >=2 trusted demonstrations of a relation R and a real CC0
    channel, select the displayed target attested under R for a held-out
    subject — even against inverted source credibility (H1 = 86/86).
  * DOES NOT: disambiguate among several real facts of the SAME relation for
    the same subject (H2 = 0/31). That needs a subject-specific distinguishing
    signal. RSI withholds exactly that signal, so this module cannot and must
    not be used to make RSI pass. It is a relation-GUIDED evidence selector,
    not a general relation-induction capability.

Brain basis (peer-reviewed, verified): Gick & Holyoak (1983) schema induction
from >=2 analogs; Holyoak & Thagard (1997) multiconstraint schema+transfer;
Gentner & Namy (2006) relational comparison; Gentner (1983) structure mapping;
Tse et al. (2007) schema assimilation; Johnson, Hashtroudi & Lindsay (1993)
source monitoring; Tulving & Thomson (1973) encoding specificity.
"""
from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ravana.chat.schema_induction import (
    CONGRUENCE_FLOOR,
    STRICT_MARGIN,
    Declaration,
    TrustedTrace,
    _is_trusted_edge,
    induce_schema_hypotheses,
)

__all__ = [
    "FLAG", "enabled", "Fact", "load_snapshot", "select_relation_target",
    "assert_answer_key_independence",
]

FLAG = "RAVANA_RI_REALCHANNEL"

P2F = {
    "P828": "CAUSE", "P1542": "CAUSE",
    "P361": "PART_OF", "P527": "PART_OF",
    "P155": "PRECEDES", "P156": "PRECEDES",
    "P461": "OPPOSITE",
}
RANK_CRED = {"preferred": 1.0, "normal": 0.6, "deprecated": 0.2}
_DEFAULT_CRED = 0.6
_NEG_RE = re.compile(r"\b(?:is|are|was|were)\s+not\b|\bnever\b|\bnot\s+(?:a|an|the)\b", re.I)
_BANNED = frozenset({
    "gold", "gold_target", "answer_key", "world_model", "type_sets",
    "domain", "far_domain", "domain_pools", "counterexample_target",
})


def enabled() -> bool:
    """Default-OFF; only the literal value '1' opts in."""
    try:
        return os.environ.get(FLAG, "0") == "1"
    except Exception:
        return False


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    target: str
    rank: str
    credibility: float
    statement_url: str
    license: str
    license_url: str
    provenance: Mapping[str, Any] = field(default_factory=dict)
    negated: bool = False


class _MetaEdge:
    """Duck-typed edge so the UNMODIFIED production trust predicate runs."""
    def __init__(self, metadata: Mapping[str, Any], confidence: float):
        self.source_metadata = dict(metadata)
        self.edge_kind = ""
        self.edge_source = ""
        self.confidence = float(confidence)


def _qid(uri: str) -> str:
    return str(uri or "").rstrip("/").rsplit("/", 1)[-1]


def load_snapshot(path: str) -> List[Fact]:
    """Read a frozen CC0 snapshot into Facts. No network, no item bank."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    lic = str(doc.get("license", "") or "")
    lic_url = str(doc.get("license_url", "") or "")
    source = str(doc.get("source", "") or "")
    out: List[Fact] = []
    for b in doc.get("bindings", []):
        rel = P2F.get(_qid(b.get("ps", {}).get("value", "")))
        if rel is None:
            continue
        subj = str(b.get("word", {}).get("value", "") or "").strip()
        obj = str((b.get("objLabel") or b.get("obj") or {}).get("value", "") or "").strip()
        if not subj or not obj or subj.casefold() == obj.casefold():
            continue
        rank = str(b.get("rank", {}).get("value", "") or "").rsplit("/", 1)[-1].lower()
        stmt = str(b.get("stmt", {}).get("value", "") or "")
        meta = {"edge_kind": "curated", "source": source or "wikidata",
                "source_type": "external", "source_id": stmt or _qid(b.get("item", {}).get("value", "")),
                "license": lic, "license_url": lic_url, "statement_url": stmt, "rank": rank}
        out.append(Fact(subj, rel, obj, rank, RANK_CRED.get(rank, _DEFAULT_CRED),
                        stmt, lic, lic_url, meta, bool(_NEG_RE.search(obj) or _NEG_RE.search(subj))))
    return out


def select_relation_target(
    subject: str,
    demonstrations: Sequence[TrustedTrace],
    options: Sequence[str],
    records: Sequence[Fact],
    *,
    enabled_flag: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Select a displayed target attested by the induced relation, or None.

    Pure, stateless, fail-closed. Default-OFF (``enabled_flag`` overrides for
    in-process A/B only). Trust is decided by the UNMODIFIED production
    predicate; a schema alone never admits a target. Negated statements veto.
    Returns a decision record (never an asserted fact) with the pick, admitted
    statement URLs and margin, so the caller can log an audit trail.
    """
    on = enabled() if enabled_flag is None else bool(enabled_flag)
    if not on:
        return None
    decision: Dict[str, Any] = {
        "subject": str(subject or ""), "options": list(options or ()),
        "admitted": [], "vetoed": [], "scores": {}, "pick": None, "reason": "",
    }
    try:
        hyps = induce_schema_hypotheses(list(demonstrations or ()), min_support=2)
        if not hyps:
            decision["reason"] = "no_induced_relation"
            return decision
        rel = sorted(hyps, key=lambda h: (-h.support, h.relation))[0].relation
        decision["induced_relation"] = rel
        display = {str(o).strip().casefold(): str(o).strip()
                   for o in (options or ()) if str(o).strip()}
        vetoed: Set[str] = set()
        scores: Dict[str, float] = {}
        for f in records or ():
            if f.subject != subject or f.relation != rel:
                continue
            if not _is_trusted_edge(_MetaEdge(f.provenance, f.credibility)):
                continue
            if f.license != "CC0-1.0" or not f.statement_url:
                continue
            key = f.target.casefold()
            if f.negated:
                vetoed.add(key)
                decision["vetoed"].append(f.target)
                continue
            if key not in display:
                continue
            decision["admitted"].append(f.statement_url)
            scores[key] = max(scores.get(key, 0.0), float(f.credibility))
        decision["scores"] = {k: round(v, 4) for k, v in scores.items()}
        eligible = {k: v for k, v in scores.items()
                    if k not in vetoed and v >= CONGRUENCE_FLOOR}
        if not eligible:
            decision["reason"] = "all_candidates_vetoed" if vetoed else "no_admitted_relation_target"
            return decision
        ranked = sorted(eligible.items(), key=lambda kv: (-kv[1], kv[0]))
        top, top_s = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = round(top_s - second, 4)
        decision["margin"] = margin
        if margin < STRICT_MARGIN:
            decision["reason"] = "strict_margin_not_met"
            return decision
        decision["pick"] = display[top]
        decision["reason"] = "admitted_relation_target_winner"
        return decision
    except Exception as exc:  # surfaced, never silently swallowed
        decision["reason"] = "error"
        decision["error"] = repr(exc)
        return decision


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
