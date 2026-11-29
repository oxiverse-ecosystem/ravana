#!/usr/bin/env python3
"""RSI-CC0 redesign bank — PROPOSAL PROTOTYPE, NOT APPLIED TO SHIPPED RSI.

This file does NOT import, monkeypatch or modify scripts/measure_learn5_rsi.py
or any gate. It demonstrates that the proposed redesign (gold = a real CC0
fact; options drawn from the declared channel) is buildable and SCORABLE from
the frozen CC0 snapshot, whereas shipped RSI's arbitrary gold is not
(RSI contrast: 0 picks in 288 rows).

The near/far smoke here is G6 plumbing evidence only: options are held-out real
targets, so the correct one is the only admissible channel record. It is NOT a
capability claim and must never be used to relax a shipped gate.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WORKTREE, "ravana", "src"))
sys.path.insert(0, HERE)

import ri_realchannel_probe as base  # noqa: E402  (UNCHANGED prior probe)

OUT = os.path.join(HERE, "rsi_cc0_bank_proposal_results.json")
PROPOSAL = os.path.join(WORKTREE, "docs", "investigations",
                        "RSI_REDESIGN_GATE_PROPOSAL.md")


def _foils_from_channel(rel, exclude, n=3):
    """Options come from the CHANNEL: real targets of OTHER subjects under rel."""
    pool = sorted({f.target for (s, r), facts in base.BY_SUB_REL.items()
                   if r == rel for f in facts} - set(exclude))
    return pool[:n]


def build_redesigned_bank():
    """Rebuild an RSI-style bank on real facts. No world_model / authored domain key."""
    items = []
    for (s, rel), facts in sorted(base.BY_SUB_REL.items()):
        targets = sorted({f.target for f in facts})
        if len(targets) < 3:
            continue
        demo_srcs = sorted(base.SUBJECTS_OF.get(rel, set()) - {s})
        if len(demo_srcs) < 2:
            continue
        h = hashlib.sha256(("RSI-CC0|%s|%s" % (rel, s)).encode("utf-8")).hexdigest()
        pool = "primary" if int(h[0], 16) < 8 else "sealed"
        gold = targets[-1]                      # real (s, rel, gold) CC0 fact
        near_foils = _foils_from_channel(rel, {gold} | set(targets))
        if len(near_foils) < 3:
            continue
        near_opts = sorted([gold] + near_foils)
        demos = []
        for src in demo_srcs[:2]:
            d = base.Declaration(src, rel, sorted(
                f.target for f in base.BY_SUB_REL[(src, rel)])[0])
            demos.append(base.TrustedTrace(
                d, {"edge_kind": "curated", "source": "conversation"}, "cc0:%s" % (d.key,)))

        far_subject = demo_srcs[0]
        far_target = sorted(f.target for f in base.BY_SUB_REL[(far_subject, rel)])[0]
        far_demos = []
        for src in demo_srcs[1:3]:
            d = base.Declaration(src, rel, sorted(
                f.target for f in base.BY_SUB_REL[(src, rel)])[0])
            far_demos.append(base.TrustedTrace(
                d, {"edge_kind": "curated", "source": "conversation"}, "cc0:%s" % (d.key,)))
        far_foils = _foils_from_channel(rel, {far_target} | {
            f.target for f in base.BY_SUB_REL.get((far_subject, rel), [])})
        if len(far_foils) < 3 or len(far_demos) < 2:
            continue
        far_opts = sorted([far_target] + far_foils)

        no_record_subject = next((x for x in sorted(base.BY_SUB)
                                  if not base.BY_SUB_REL.get((x, rel))), None)
        if no_record_subject is None:
            continue

        # Negative: a real CC0 counterexample target, negated in the demonstration.
        neg_target = gold
        neg_records = []
        for f in base.BY_SUB_REL[(s, rel)]:
            if f.target == neg_target:
                neg_records.append(replace(f, negated=True))

        items.append({
            "id": "RSI-CC0|%s|%s" % (rel, s), "pool": pool, "relation": rel,
            "subject": s, "gold": gold,
            "near": {"subject": s, "options": near_opts, "expected": gold, "demos": demos},
            "far": {"subject": far_subject, "options": far_opts,
                    "expected": far_target, "demos": far_demos},
            "foil": {"subject": no_record_subject, "options": near_opts,
                     "expected": None, "demos": demos},
            "negative": {"subject": s, "options": near_opts, "expected": None,
                         "demos": demos, "negated_target": neg_target,
                         "extra_records": neg_records},
            "source_license": "CC0-1.0",
            "statement_urls": sorted(f.statement_url for f in base.BY_SUB_REL[(s, rel)]),
        })
    return items


def validate(items):
    errors = []
    pools = collections.Counter(it["pool"] for it in items)
    if not pools.get("primary") or not pools.get("sealed"):
        errors.append("hash split must populate BOTH pools: %s" % dict(pools))
    for it in items:
        s, rel, gold = it["subject"], it["relation"], it["gold"]
        real = {f.target for f in base.BY_SUB_REL.get((s, rel), [])}
        if gold not in real:
            errors.append("%s gold is not a real CC0 fact" % it["id"])
        if not it["statement_urls"]:
            errors.append("%s has no statement URI" % it["id"])
        for cond in ("near", "far", "foil", "negative"):
            q = it[cond]
            if any(o not in base.ALL_TARGETS for o in q["options"]):
                errors.append("%s %s option outside channel vocabulary" % (it["id"], cond))
            if cond in ("near", "far") and q["expected"] not in q["options"]:
                errors.append("%s %s gold not displayed" % (it["id"], cond))
            if any(d.declaration.subject == q["subject"] for d in q["demos"]):
                errors.append("%s %s demo reuses query subject" % (it["id"], cond))
        if it["near"]["expected"] in {
                f.target for (sub, r), facts in base.BY_SUB_REL.items()
                if sub != s and r == rel for f in facts}:
            pass  # foils are channel-derived by construction; not an error
    return errors, dict(pools)


def smoke(items):
    """Boot-free scorable check. G6 plumbing only, never a capability claim."""
    out = collections.defaultdict(lambda: collections.Counter())
    for it in items:
        for cond in ("near", "far", "foil", "negative"):
            q = it[cond]
            records = list(base.BY_SUB.get(q["subject"], [])) + q.get("extra_records", [])
            for arm in ("FULL", "SHAM"):
                d = base.select(q["subject"], q["demos"], q["options"], arm, records,
                                negated_target=q.get("negated_target"))
                out[cond][arm + "_picks"] += d.get("pick") is not None
                out[cond][arm + "_correct"] += d.get("pick") == q["expected"]
            out[cond]["n"] += 1
    return {k: dict(v) for k, v in out.items()}


def main():
    items = build_redesigned_bank()
    errors, pools = validate(items)
    print("redesigned bank items:", len(items), "| hash pools:", pools)
    print("validation errors:", len(errors))
    for e in errors[:10]:
        print("  ", e)
    if errors:
        return 2
    scores = smoke(items)
    print("smoke (G6 plumbing only):", json.dumps(scores, indent=1))
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"n_items": len(items), "pools": pools, "validation_errors": errors,
                   "smoke_g6_plumbing": scores,
                   "proposal_doc": PROPOSAL.replace("\\", "/")}, fh, indent=1)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
