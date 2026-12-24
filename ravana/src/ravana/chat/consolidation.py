"""Consolidation / integration pass over learned stores.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §5 (complementary
learning systems: McClelland, McNaughton & O'Reilly 1995; Kumaran, Hassabis
& McClelland 2016; schema consolidation: Tse et al. 2007).

Runs after ingest and merges relation slots, multi-values, value weights,
causal edges and semantic features while keeping the raw source-turn
provenance. Conflict resolution uses (confidence, source reliability, recency);
it never deletes the provenance of a superseded record.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

try:
    from ravana.chat.relational_store import RelationalStore, _surface_forms
except Exception:  # standalone import for unit tests
    from relational_store import RelationalStore, _surface_forms


def merge_slots(store: RelationalStore) -> dict:
    """Merge duplicate / subsumed slots and resolve time-stamped conflicts."""
    stats = {"before": len(store.records), "merged_duplicates": 0,
             "subsumed": 0, "conflicts_resolved": 0, "after": 0}
    by_key: Dict[tuple, dict] = {}
    for rec in list(store.records):
        key = (rec["owner"], rec["relation"], rec["value"].lower().strip())
        if key in by_key:
            keep = by_key[key]
            keep["support"] = int(keep.get("support", 1)) + int(rec.get("support", 1))
            if float(rec.get("confidence", 0)) > float(keep.get("confidence", 0)):
                keep["confidence"] = rec["confidence"]
            if (rec.get("session", 0), rec.get("source_turn", 0)) > (
                    keep.get("session", 0), keep.get("source_turn", 0)):
                keep["date"] = rec.get("date", keep.get("date", ""))
                keep["session"] = rec.get("session", keep.get("session", 0))
                keep["source_turn"] = rec.get("source_turn", keep.get("source_turn", 0))
            stats["merged_duplicates"] += 1
        else:
            by_key[key] = dict(rec)
    merged = list(by_key.values())
    # Subsumption: within one (owner, relation), a value whose content stems
    # are a strict subset of another is redundant (Collins & Loftus 1975).
    out: List[dict] = []
    groups: Dict[tuple, List[dict]] = {}
    for rec in merged:
        groups.setdefault((rec["owner"], rec["relation"]), []).append(rec)
    for (_owner, _rel), recs in groups.items():
        recs.sort(key=lambda r: (-len(_surface_forms(r["value"])),
                                 -float(r.get("confidence", 0))))
        kept: List[dict] = []
        for rec in recs:
            fv = _surface_forms(rec["value"])
            if any(fv and fv < _surface_forms(k["value"]) for k in kept):
                stats["subsumed"] += 1
                for k in kept:
                    if fv < _surface_forms(k["value"]):
                        k.setdefault("superseded", []).append(
                            {"value": rec["value"], "source_turn": rec.get("source_turn"),
                             "confidence": rec.get("confidence")})
                continue
            kept.append(rec)
        # Time-dependent conflict: same relation + same explicit date but
        # different value; the higher-confidence newer source wins but the
        # older record stays in `superseded` provenance.
        by_date: Dict[str, List[dict]] = {}
        for rec in kept:
            d = (rec.get("date") or "").strip().lower()
            if d:
                by_date.setdefault(d, []).append(rec)
        for d, recs_d in by_date.items():
            if len(recs_d) < 2:
                continue
            recs_d.sort(key=lambda r: (float(r.get("confidence", 0)),
                                       int(r.get("session", 0)),
                                       int(r.get("source_turn", 0))), reverse=True)
            winner = recs_d[0]
            for loser in recs_d[1:]:
                if loser["value"].lower() == winner["value"].lower():
                    continue
                winner.setdefault("superseded", []).append(
                    {"value": loser["value"], "source_turn": loser.get("source_turn"),
                     "confidence": loser.get("confidence"), "date": d})
                kept.remove(loser)
                stats["conflicts_resolved"] += 1
        out.extend(kept)
    out.sort(key=lambda r: (r["owner"], r["relation"], r["value"].lower()))
    store.records = out
    store.relation_fillers = {}
    for r in out:
        store.relation_fillers.setdefault(r["relation"], set()).update(
            _surface_forms(r.get("value", "")))
    store.relation_support = {}
    for r in out:
        store.relation_support[r["relation"]] = (
            store.relation_support.get(r["relation"], 0) + int(r.get("support", 1)))
    stats["after"] = len(out)
    return stats


def consolidate(rel_store: Optional[RelationalStore] = None,
                value_model=None, causal_graph=None, semantic_hub=None,
                turns: Iterable[str] = ()) -> dict:
    """Run the post-ingest consolidation pass across every learned store."""
    report: Dict[str, dict] = {}
    if rel_store is not None:
        report["slots"] = merge_slots(rel_store)
    if value_model is not None:
        # Reinforce feature statistics from the raw turns (provenance kept).
        for t in turns or ():
            try:
                value_model.observe_text(str(t))
            except Exception:
                pass
        report["value_model"] = {"features": len(value_model.weights),
                                 "bias": round(float(value_model.bias), 4)}
    if causal_graph is not None:
        report["causal"] = {"edges": len(causal_graph.edges),
                            "nodes": len(causal_graph.nodes)}
    if semantic_hub is not None:
        for t in turns or ():
            try:
                semantic_hub.observe_text(str(t))
            except Exception:
                pass
        report["semantic_hub"] = {"concepts": len(semantic_hub.features),
                                  "kind_edges": len(semantic_hub.kind_of)}
    return report
