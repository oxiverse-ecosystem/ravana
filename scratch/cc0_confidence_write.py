#!/usr/bin/env python3
"""SCRATCH / DEFAULT-OFF -- graded CC0 confidence write path for engine edges.

F8 gap (see docs/investigations/RSI_RELATION_GENERAL_READER_LIVE_AB.md):
``m123_preflight.stage_arm_evidence()`` stamps every staged M2 record's
``confidence`` with ``view_confidence(graph_views, subject, label)`` -- the
highest confidence on an ENGINE-STORED typed edge.  The frozen CC0 channel's
rank-derived ``credibility`` rides on the snapshot ``Fact`` and is never
written to those edges, so 192/192 admitted live records carried confidence
0.0 and the unchanged shipped floor (0.20) rejected every one.

This module writes the LICENSED CC0 rank-derived credibility (with source and
provenance attached) onto the engine's OWN stored ``ConceptEdge`` for the
(subject, target) pair, so a read-only ``view_confidence()`` over the graph
returns a real graded value.  It is scratch, imports no shipped module by
reference for mutation, and is DEFAULT-OFF via ``RAVANA_CC0_CONF_WRITE=1`` (or
an explicit ``enabled=True``).

Guarantees (all boot-free self-tested):
  * graded write: stored edge confidence == the licensed channel credibility;
  * provenance attached: edge_kind/source/source_type/license/statement/rank;
  * negation veto: a negated (subject, relation) is written with confidence
    0.0 and stamped ``cc0_negated=True`` -- a graded reader sees no score;
  * cold-reload survival: confidence + source_metadata are ordinary pickled
    ConceptEdge fields and survive a save -> reload round trip;
  * no gold/item flag input: only the licensed snapshot fact and the live graph
    are read (AST anti-leakage proof);
  * no shipped gate / threshold / scorer / item / prompt / engine / weight
    store is modified.

Brain basis: Johnson, Hashtroudi & Lindsay (1993) Psychol Bull 114:3-28 --
source memory is attached at encoding, not reconstructed at recall; Tulving &
Thomson (1973) Psychol Rev 80:352-373 -- the encoded source-native node label
is the retrieval cue; MacMillan, Peer & Garnham (2001) Memory Cogn 29:960-967 --
an explicitly negated source fact loses accessibility (scoped veto).
"""
from __future__ import annotations

import ast
import hashlib
import os
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"),
           os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ri_realchannel_probe as channel  # noqa: E402  (frozen licensed CC0 snapshot)
from ravana.chat.schema_induction import _is_trusted_edge  # noqa: E402 (UNCHANGED)

ENV_FLAG = "RAVANA_CC0_CONF_WRITE"
BANNED = frozenset({
    "gold", "gold_target", "answer_key", "world_model", "type_sets",
    "domain", "far_domain", "display_gold", "unseen_test_words",
    "counterexample_target", "evidence_role", "negative", "foil",
})

# Canonical relation -> an engine relation_type label. 'semantic' is the
# engine's neutral, always-present relation type; using it avoids perturbing
# any downstream causal/chain walker while the trust decision is carried by
# provenance, never by relation_type.
_REL_EDGE_TYPE = {"CAUSE": "causal", "PART_OF": "semantic",
                  "PRECEDES": "temporal", "OPPOSITE": "semantic"}


def _flag_enabled() -> bool:
    try:
        return os.environ.get(ENV_FLAG, "0") == "1"
    except Exception:
        return False


def _norm(value: Any) -> str:
    return str(value or "").strip().casefold()


def _clamp(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v != v or v in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, min(1.0, v))


def _node_id_for(graph, label: str):
    """Exact (casefolded) label match among LIVE nodes; None if absent."""
    want = _norm(label)
    for nid, node in (getattr(graph, "nodes", {}) or {}).items():
        if _norm(getattr(node, "label", "")) == want:
            return nid
    return None


def _ensure_node(graph, label: str, counters: Optional[Dict[str, int]] = None):
    """Resolve a live node id, minting a short sanitize-safe node if needed.

    The node keeps the FULL source-native label as its authoritative label;
    only the id is derived from a hash so a cold-reload sanitizer (which prunes
    >=5-word question-like LABELS) can never drop the graded edge by id.
    """
    nid = _node_id_for(graph, label)
    if nid is not None:
        return nid
    add_node = getattr(graph, "add_node", None)
    if not callable(add_node):
        return None
    node = add_node(label=str(label))
    nid = getattr(node, "id", None) if node is not None else None
    if counters is not None:
        counters["nodes_minted"] = counters.get("nodes_minted", 0) + 1
    return nid


def _fact_fields(fact) -> Dict[str, Any]:
    def g(k, d):
        return getattr(fact, k, d)
    return {
        "subject": str(g("subject", "") or ""),
        "relation": str(g("relation", "") or "").strip().upper(),
        "target": str(g("target", "") or ""),
        "credibility": _clamp(g("credibility", 0.0)),
        "rank": str(g("rank", "") or ""),
        "statement_url": str(g("statement_url", "") or ""),
        "license": str(g("license", "") or ""),
        "license_url": str(g("license_url", "") or ""),
        "negated": bool(g("negated", False)),
    }


def _is_negated(fields, negated_pairs, negated_relations) -> bool:
    if fields["negated"]:
        return True
    pair = (_norm(fields["subject"]), _norm(fields["target"]))
    if any(pair == (_norm(a), _norm(b)) for a, b in (negated_pairs or ())):
        return True
    return fields["relation"] in {str(r).strip().upper() for r in (negated_relations or ())}


def write_cc0_confidence(engine, *, facts: Optional[Sequence] = None,
                         subjects: Optional[Iterable[str]] = None,
                         negated_pairs: Iterable[Tuple[str, str]] = (),
                         negated_relations: Iterable[str] = (),
                         counters: Optional[Dict[str, int]] = None,
                         enabled: Optional[bool] = None,
                         save: bool = False) -> Dict[str, int]:
    """Stamp licensed CC0 credibility onto engine-stored edges (default-off).

    Only the licensed CC0 snapshot fact and the live graph are read.  ``subjects``
    is an optional query-subject filter supplied by the caller (never an item
    flag or gold key).  Negation is supplied by engine-taught session polarity
    (``negated_pairs`` / ``negated_relations``), never by an answer field.
    """
    c = counters if counters is not None else {}
    on = _flag_enabled() if enabled is None else bool(enabled)
    if not on:
        c["flag_off"] = c.get("flag_off", 0) + 1
        return c
    c["flag_on"] = c.get("flag_on", 0) + 1
    graph = getattr(engine, "graph", None)
    if graph is None:
        c["no_graph"] = c.get("no_graph", 0) + 1
        return c
    want = {_norm(s) for s in subjects} if subjects is not None else None
    stream = channel.FACTS if facts is None else facts
    written_tag = hashlib.sha1(
        (ENV_FLAG + "|cc0_rank_credibility").encode("utf-8")).hexdigest()[:16]
    for fact in stream:
        c["facts_scanned"] = c.get("facts_scanned", 0) + 1
        f = _fact_fields(fact)
        if not f["subject"] or not f["target"]:
            c["skipped_incomplete"] = c.get("skipped_incomplete", 0) + 1
            continue
        if f["license"] != "CC0-1.0" or not f["statement_url"]:
            c["skipped_unlicensed"] = c.get("skipped_unlicensed", 0) + 1
            continue
        if want is not None and _norm(f["subject"]) not in want:
            c["skipped_out_of_scope"] = c.get("skipped_out_of_scope", 0) + 1
            continue
        neg = _is_negated(f, negated_pairs, negated_relations)
        conf = 0.0 if neg else f["credibility"]
        sid = _ensure_node(graph, f["subject"], c)
        tid = _ensure_node(graph, f["target"], c)
        if sid is None or tid is None or sid == tid:
            c["skipped_no_edge"] = c.get("skipped_no_edge", 0) + 1
            continue
        get_edge = getattr(graph, "get_edge", None)
        edge = get_edge(sid, tid) if callable(get_edge) else None
        if edge is None:
            add_edge = getattr(graph, "add_edge", None)
            if not callable(add_edge):
                c["skipped_no_edge"] = c.get("skipped_no_edge", 0) + 1
                continue
            edge = add_edge(
                sid, tid, weight=conf or 0.1,
                relation_type=_REL_EDGE_TYPE.get(f["relation"], "semantic"),
                confidence=conf)
            c["edges_created"] = c.get("edges_created", 0) + 1
        # Stamp graded confidence + licensed provenance on the engine edge.
        # _ensure_source_metadata is used because unpickling skips __init__.
        md = (edge._ensure_source_metadata()
              if hasattr(edge, "_ensure_source_metadata")
              else getattr(edge, "source_metadata", None))
        if not isinstance(md, dict):
            c["stamp_failed"] = c.get("stamp_failed", 0) + 1
            continue
        md.update({
            "edge_kind": "curated",
            "source": "wikidata",
            "source_type": "external",
            "source_id": f["statement_url"],
            "source_url": f["statement_url"],
            "statement_url": f["statement_url"],
            "license": f["license"],
            "license_url": f["license_url"],
            "rank": f["rank"],
            "credibility": f["credibility"],
            "confidence_source": "cc0_rank",
            "type_label": f["target"],
            "slot_label": f["target"],
            "cc0_write": "1",
            "cc0_write_tag": written_tag,
            "cc0_negated": bool(neg),
        })
        edge.confidence = conf
        c["edges_written"] = c.get("edges_written", 0) + 1
        if neg:
            c["negation_vetoes"] = c.get("negation_vetoes", 0) + 1
    if save and hasattr(engine, "save"):
        engine.save()
        c["saves"] = c.get("saves", 0) + 1
    return c


def graded_confidence(engine, subject: str, label: str) -> float:
    """Read-only graded confidence for (subject, label) from stored edges.

    Mirrors ``view_confidence`` (node label + ``type_label``) but ignores edges
    explicitly stamped ``cc0_negated`` so a negated fact can never contribute a
    score.  Returns 0.0 when nothing licensed is stored.
    """
    graph = getattr(engine, "graph", None)
    if graph is None:
        return 0.0
    nodes = getattr(graph, "nodes", {}) or {}
    want_sub = _norm(subject)
    want_lbl = _norm(label)
    best = 0.0
    for (sid, tid), edge in (getattr(graph, "edges", {}) or {}).items():
        if edge is None:
            continue
        snode, tnode = nodes.get(sid), nodes.get(tid)
        md = getattr(edge, "source_metadata", None)
        md = md if isinstance(md, dict) else {}
        if md.get("cc0_write") != "1":
            continue
        if _norm(getattr(snode, "label", "")) != want_sub:
            continue
        if _norm(md.get("type_label") or getattr(tnode, "label", "")) != want_lbl:
            continue
        if md.get("cc0_negated"):
            continue
        conf = _clamp(getattr(edge, "confidence", 0.0))
        best = max(best, conf)
    return best


def ast_independence() -> bool:
    """Proof this write path names no answer-side identifier."""
    with open(__file__, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    names.add(k.value)
    leaked = sorted(n for n in names if n in BANNED)
    if leaked:
        raise AssertionError("answer-key identifiers in write path: %s" % leaked)
    return True


# ── boot-free self-test (no engine boot, no store write) ────────────────────
def self_test() -> Dict[str, Any]:
    import pickle
    from ravana_ml.graph import ConceptGraph

    checks: Dict[str, bool] = {}

    # Use a REAL ConceptGraph (tiny) so the reload proof is about production
    # ConceptEdge fields, not a duck-typed fake.
    g = ConceptGraph(dim=8, max_nodes=64, max_edges=256,
                     anchor_relation_vectors=False)
    fake = type("E", (), {"graph": g})
    f = channel.FACTS[0]  # a real licensed CC0 fact
    fields = _fact_fields(f)
    c = {}
    out = write_cc0_confidence(fake, facts=[f], counters=c, enabled=False)
    checks["default_off_no_write"] = out.get("flag_off", 0) == 1 and out.get("edges_written", 0) == 0
    out = write_cc0_confidence(fake, facts=[f], counters=c, enabled=True)
    checks["graded_write"] = out.get("edges_written", 0) == 1
    checks["graded_value"] = abs(graded_confidence(fake, fields["subject"], fields["target"])
                                 - fields["credibility"]) < 1e-9
    checks["provenance_attached"] = _is_trusted_edge(
        list(g.edges.values())[-1]) and bool(
        list(g.edges.values())[-1].source_metadata.get("statement_url"))

    # Cold-reload survival: ordinary pickling of the engine store.
    g2 = pickle.loads(pickle.dumps(g))
    checks["cold_reload_survives"] = abs(
        graded_confidence(type("E2", (), {"graph": g2})(),
                          fields["subject"], fields["target"])
        - fields["credibility"]) < 1e-9

    # Negation veto: a negated fact stores 0.0 + cc0_negated and yields no score.
    g3 = ConceptGraph(dim=8, max_nodes=64, max_edges=256,
                      anchor_relation_vectors=False)
    fake3 = type("E3", (), {"graph": g3})
    c3 = {}
    write_cc0_confidence(fake3, facts=[f], negated_relations=[fields["relation"]],
                         counters=c3, enabled=True)
    checks["negation_zero_conf"] = c3.get("negation_vetoes", 0) == 1
    checks["negation_no_score"] = graded_confidence(
        fake3, fields["subject"], fields["target"]) == 0.0

    # Answer-key independence.
    checks["ast_independence"] = ast_independence()

    result = {"self_test": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks,
              "failed": sorted(k for k, v in checks.items() if not v),
              "fact_used": {"subject": fields["subject"], "target": fields["target"],
                            "credibility": fields["credibility"]},
              "shipped_files_modified": False}
    return result


if __name__ == "__main__":
    import json
    r = self_test()
    print(json.dumps(r, indent=2, sort_keys=True))
    raise SystemExit(0 if r["self_test"] == "PASS" else 1)
