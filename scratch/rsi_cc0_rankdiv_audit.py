#!/usr/bin/env python3
"""BOOT-FREE audit: locate rank diversity in the CC0 bank and inspect negation staging.

No engine boot, no store write. Reads only the licensed snapshot, the bank
builder and previously saved arm reports.
"""
from __future__ import annotations
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
for p in (HERE, os.path.join(WT, "scripts"), os.path.join(WT, "ravana", "src"),
          os.path.join(WT, "ravana_ml", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import measure_rsi_cc0 as bank  # noqa: E402
import ri_realchannel_probe as probe  # noqa: E402
import m123_cc0_runner as runner  # noqa: E402
import measure_tra_k as mtk  # noqa: E402

FROM = os.environ.get("RANKDIV_FROM", "C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_evalrepair/scratch/rsi_cc0_unsat_out")


def bank_audit():
    items = bank.build_items()
    by_pool = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_pool[it["pool"]].append((i, it))
    def tier(rank):
        r = str(rank or "").lower()
        return r.rsplit("#", 1)[-1]  # 'ontology#deprecatedrank' -> 'deprecatedrank'
    ranks = {}
    for f in probe.FACTS:
        ranks[(f.subject, f.relation, f.target)] = tier(f.rank)
    # determine the rank of each item's NEAR gold fact and far gold fact
    detail = []
    for i, it in enumerate(items):
        rel = it["relation"]
        s = it["near"]["subject"]
        gold = it["near"]["gold_target"]
        fs_alt = probe.BY_SUB_REL.get((s, rel), [])
        gold_rank = next((tier(f.rank) for f in fs_alt if f.target == gold), "?")
        fs = probe.BY_SUB_REL.get((it["far"]["subject"], rel), [])
        far_rank = next((tier(f.rank) for f in fs
                         if f.target == it["far"]["gold_target"]), "?")
        detail.append({"idx": i, "id": it["item_id"], "pool": it["pool"],
                       "rel": rel, "subject": s, "gold": gold,
                       "gold_rank": gold_rank, "far_rank": far_rank,
                       "n_stmts": len(it["statement_urls"])})
    # For cap N, select_items takes first N per pool in BANK ORDER.
    caps = {}
    for cap in (1, 2, 6, 10, 14, 16, 20, 25, 30, 40):
        sel = []
        for pool in ("primary", "sealed"):
            sel += [d for d in detail if d["pool"] == pool][:cap]
        caps[cap] = {
            "selected": len(sel),
            "deprecated_gold": [d["id"] for d in sel if d["gold_rank"] == "deprecatedrank"],
            "preferred_gold": [d["id"] for d in sel if d["gold_rank"] == "preferredrank"],
            "normal_gold": sum(1 for d in sel if d["gold_rank"] == "normalrank"),
            "pools_with_deprecated": sorted({d["pool"] for d in sel
                                             if d["gold_rank"] == "deprecatedrank"}),
        }
    # first index where each pool sees its first deprecated / preferred gold
    first = {}
    for pool in ("primary", "sealed"):
        pd = [d for d in detail if d["pool"] == pool]
        first[pool] = {
            "pool_rank": len(pd),
            "first_deprecated_at": next((i + 1 for i, d in enumerate(pd)
                                         if d["gold_rank"] == "deprecatedrank"), None),
            "first_preferred_at": next((i + 1 for i, d in enumerate(pd)
                                        if d["gold_rank"] == "preferredrank"), None),
        }
    return {"bank_count": len(items),
            "pool_counts": {p: len(v) for p, v in by_pool.items()},
            "rank_counts_all_gold": dict(collections.Counter(
                d["gold_rank"] for d in detail)),
            "rank_counts_all_far": dict(collections.Counter(
                d["far_rank"] for d in detail)),
            "first_rank_per_pool": first,
            "caps": caps,
            "deprecated_items": [d for d in detail
                                 if d["gold_rank"] == "deprecatedrank"],
            "preferred_items": [d for d in detail
                                if d["gold_rank"] == "preferredrank"],
            "non_normal_evidence_items": [
                {"idx": d["idx"], "id": d["id"], "pool": d["pool"],
                 "subject": d["subject"], "gold": d["gold"],
                 "gold_rank": d["gold_rank"], "far_rank": d["far_rank"]}
                for d in detail
                if any(f.rank != "ontology#normalrank"
                       for f in probe.BY_SUB.get(d["subject"], ()))]}


def negation_audit():
    """Check the live negation path end-to-end on the CC0 demo triples.

    The CC0 harness teaches RSI demo TRIPLES, not free-text 'X is not a Y'
    surfaces.  The live negation veto therefore comes from
    rsi_cc0_relreader_driver._LAST_DEMOS -> rgs.polarity_from_demos ->
    (a) cw.write_cc0_confidence(negated_relations=...) and
    (b) rgs.apply_session_negation -> reader negation veto.
    Probe BOTH paths for every relation in the bank, per pool.
    """
    import relation_general_session as rgs
    import relation_general_reader as rgr
    import measure_learn5_rsi as ship
    items = bank.build_items()
    comp = ship.RSIComponent("structural")
    out = []
    seen_rel = {}
    for it in items:
        rel = it["relation"]
        if rel in seen_rel:
            continue
        seen_rel[rel] = it["pool"]
        demos = comp._demos(it, 8, "negative", False)
        pos, neg = rgs.polarity_from_demos(demos)
        phrase = ship.RELATIONS[rel]["fwd"][0]
        phrase_canon = rgs.relation_from_phrase(phrase)
        neg_phrase_canon = rgs.relation_from_phrase("not " + phrase)
        rec = {"subject": it["near"]["subject"], "relation": phrase_canon,
               "label": it["near"]["gold_target"], "confidence": 0.6,
               "provenance": {"edge_kind": "curated", "source": "wikidata",
                              "source_type": "external"}}
        vetoed = rgs.apply_session_negation([rec], demos)
        out.append({"rel": rel, "pool": it["pool"],
                    "fwd_phrase": phrase,
                    "phrase_maps_to_canon": phrase_canon,
                    "neg_phrase_maps_to_canon": neg_phrase_canon,
                    "demo_negated_rels": sorted(neg),
                    "demo_positive_rels": sorted(pos),
                    "session_refused": sorted(neg - pos),
                    "rec_marked_negated": bool(vetoed[0].get("negated"))})
    # Reader: does it honour the negated flag on the staged record?
    reader_probe = {}
    for ok_neg in (False, True):
        rec = {"subject": "gale", "relation": "CAUSE", "label": "rainbow",
               "confidence": 0.6, "negated": ok_neg,
               "provenance": {"edge_kind": "curated", "source": "wikidata",
                              "source_type": "external"}}
        bundle = rgr.RelationEvidenceBundle((), (rec,))
        counts = rgr.new_counters()
        dec = rgr.graded_relation_pick("gale", ["rainbow", "party"], bundle,
                                       enabled=True, counters=counts)
        reader_probe["negated_%s" % ok_neg] = {
            "pick": None if dec is None else dec.pick,
            "reasons": [getattr(r, "reason", None) for r in
                        (getattr(dec, "records", None) or [])] if dec else None,
        }
    return {"per_relation": out, "reader_probe": reader_probe,
            "note": "negated flag from demo polarity -> reader veto"}


def saved_report_audit():
    out = {}
    for tag in ("m123", "sham", "off1"):
        p = os.path.join(FROM, "rsi_%s.json" % tag)
        if not os.path.isfile(p):
            continue
        r = json.load(open(p, encoding="utf-8"))
        ep = r.get("endpoints", {})
        out[tag] = {
            "near_far": {pool: {k: ep[pool].get(k) for k in ("near", "far", "foil",
                                                            "negative", "negative_reject",
                                                            "counterexample_reject")}
                         for pool in ("primary", "sealed")},
            "by_k": {pool: {k: ep[pool].get("by_k", {}).get(k, {}).get("negative")
                            for k in ("0", "1", "2", "4", "8")}
                     for pool in ("primary", "sealed")},
            "counters": {k: r.get("counters", {}).get(k) for k in
                         ("picks", "emitted_picks", "veto_hits", "query_turns",
                          "process_turn", "staged_m1", "staged_m2", "hook_calls")},
            "item_count": r.get("config", {}).get("item_count"),
        }
    return out


if __name__ == "__main__":
    result = {"bank": bank_audit(), "negation": negation_audit(),
              "saved_reports": saved_report_audit()}
    p = os.path.join(HERE, "rsi_cc0_rankdiv_audit.json")
    json.dump(result, open(p, "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps({
        "bank_count": result["bank"]["bank_count"],
        "pool_counts": result["bank"]["pool_counts"],
        "rank_counts_gold": result["bank"]["rank_counts_all_gold"],
        "first_rank_per_pool": result["bank"]["first_rank_per_pool"],
        "caps": {str(k): v for k, v in result["bank"]["caps"].items()},
        "negation": result["negation"],
        "saved_m123": result["saved_reports"].get("m123"),
    }, indent=1, default=str))
