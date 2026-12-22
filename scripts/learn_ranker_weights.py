#!/usr/bin/env python3
"""Fit the selection coefficients from the conversation's own signals — no labels authored.

Pipeline (docs/PLAN_LEARNED_SELECTION.md §3):
  1. Build label-free pairs from the dialogue itself:
       L3  question→answer adjacency inside the conversation (a speaker asks, the other answers)
       L1  uptake (a turn continued by the next speaker's turn that shares content)
     The benchmark's graded questions are NEVER used — they only appear at evaluation time.
  2. Coordinate descent over the coefficients in data/participant_recall_ranker.json, scoring each
     setting by how often the gold turn is the record the engine actually selects for the pair.
  3. Session-grouped split: whole sessions are held out, never turns from one session split across
     train/test. Report train and held-out accuracy separately; the held-out number is the only one
     that may be quoted.

Why coordinate descent and not a fitted linear model: the score is not linear in the record (the
similarity terms are multiplicative), and only ~255-440 pairs exist. A 12-parameter black-box search
over accuracy is the honest estimator at this size; it is stated as such rather than dressed up as a
trained model.

Usage
  python scripts/learn_ranker_weights.py --data-dir <snapshot dir> [--out data/participant_recall_ranker.json]
                                         [--rounds 2] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "ravana", "src"), os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA = os.path.join(_ROOT, "data", "benchmarks", "locomo", "locomo10.json")
OUT = os.path.join(_ROOT, "data", "participant_recall_ranker.json")

TERMS = ["bm_base", "expansion", "category_only", "class_weak", "triple_match", "identity_base",
         "identity_per_member", "pred_boost", "type_boost", "focus_head_boost", "echo_boost",
         "qud_ref_boost", "purpose_boost", "nbr_mass", "pair_hit", "ctx_hits", "hearsay_weight"]

_STOP = set("""a an the i me my we us our you your he she it they them their this that is are was
were be been am do does did have has had of to in on at for with about and or but so if then than
what which who whom when where why how not no yes just really very much many some any""".split())


def build_pairs(sample):
    """(query, gold_text, session) triples from inside the conversation. No external labels."""
    conv = sample["conversation"]
    turns = []
    n = 1
    while f"session_{n}" in conv:
        for t in conv[f"session_{n}"]:
            txt = (t.get("text") or "").strip()
            if txt:
                turns.append({"s": n, "spk": (t.get("speaker") or "").strip(),
                              "t": txt, "cap": (t.get("blip_caption") or "").strip()})
        n += 1
    pairs = []
    for i, cur in enumerate(turns):
        if not cur["t"].endswith("?"):
            continue
        # L3: the very next turn is the answer (adjacency pair)
        for j in range(i + 1, min(i + 3, len(turns))):
            nxt = turns[j]
            if nxt["spk"] != cur["spk"]:
                pairs.append((cur["t"], nxt["t"], cur["s"]))
                break
    for i, cur in enumerate(turns[:-1]):
        # L1: uptake — next speaker's turn reuses >= 2 content stems of this one
        nxt = turns[i + 1]
        if nxt["spk"] == cur["spk"]:
            continue
        a = {w for w in re.findall(r"[a-z']+", cur["t"].lower()) if w not in _STOP and len(w) > 3}
        b = {w for w in re.findall(r"[a-z']+", nxt["t"].lower()) if w not in _STOP and len(w) > 3}
        if len(a & b) >= 2:
            pairs.append((nxt["t"], cur["t"], cur["s"]))
    return pairs


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s or "").lower()))


def evaluate(idx, pairs, weights):
    """Fraction of pairs where the engine SELECTED the gold turn.

    The label is turn identity, not word overlap: the winner (or one of the set members) must BE
    the answer turn, matched on a normalised prefix. The first version of this scored "any content
    word of the gold appears in the winner", which sat at 0.47 and was insensitive to every
    coefficient — a saturated criterion, measured, and replaced rather than tuned around.
    """
    import ravana.chat.participant_recall as PR
    PR._WEIGHTS = dict(weights)
    PR._WEIGHTS_MTIME = -1.0          # force the patched dict, not the file
    ok = 0
    for q, gold, _s in pairs:
        try:
            idx.answer(q)
        except Exception:                                            # noqa: BLE001
            continue
        ev = idx.last_evidence or {}
        g = _norm(gold)[:70]
        if not g:
            continue
        cands = [str(ev.get("winner_text") or "")] + [str(m) for m in (ev.get("members") or [])]
        if any(g in _norm(c) for c in cands if c):
            ok += 1
    return ok / max(len(pairs), 1)


def _content_words(text, k=4):
    ws = [w for w in re.findall(r"[a-z']+", text.lower()) if w not in _STOP and len(w) > 3]
    return sorted(set(ws), key=len, reverse=True)[:k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--pairs-cap", type=int, default=30,
                    help="pairs evaluated per candidate setting. Every evaluation is a full "
                         "ParticipantRecall.answer() per pair (~1.5 s), so the search is bounded by "
                         "compute, not by statistics; the cap is stated in the output rather than "
                         "hidden.")
    ap.add_argument("--terms", default="pred_boost,type_boost,focus_head_boost,class_weak,"
                                       "triple_match,expansion",
                    help="comma list; the six with the largest measured effect in the audit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from scripts.locomo_replay import load_engine
    engine, snap = load_engine(args.data_dir)
    idx = engine._participant_recall_idx
    sample = json.load(open(DATA, encoding="utf-8"))[0]
    pairs = build_pairs(sample)
    sessions = sorted({s for _, _, s in pairs})
    rng = random.Random(42)
    held = set(rng.sample(sessions, max(1, len(sessions) // 4)))
    train = [p for p in pairs if p[2] not in held]
    test = [p for p in pairs if p[2] in held]
    if args.pairs_cap:
        train = train[: args.pairs_cap]
        test = test[: max(10, args.pairs_cap // 3)]
    terms = [t.strip() for t in args.terms.split(",") if t.strip()]
    print(f"[fit] pairs train={len(train)} heldout={len(test)} (sessions held out: {sorted(held)})")

    unknown = [t for t in terms if t not in TERMS]
    if unknown:
        raise SystemExit(f"unknown term(s) {unknown}; known: {TERMS}")
    weights = {k: 1.0 for k in TERMS}
    base_tr, base_te = evaluate(idx, train, weights), evaluate(idx, test, weights)
    print(f"[fit] warm start (all 1.0): train={base_tr:.3f} heldout={base_te:.3f}")

    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    best_te = base_te
    for r in range(args.rounds):
        moved = 0
        for term in terms:
            cur = weights[term]
            cands = [cur] + [g for g in grid if g != cur]
            for g in cands:
                trial = dict(weights)
                trial[term] = g
                # select on TRAIN, report on held-out (never select on held-out)
                tr = evaluate(idx, train, trial)
                if tr > base_tr + 1e-9:
                    weights, base_tr = trial, tr
                    base_te = evaluate(idx, test, trial)
                    moved += 1
                    print(f"[fit] r{r} {term}: {cur}->{g} train={tr:.3f} heldout={base_te:.3f}")
                    break
        if not moved:
            print(f"[fit] round {r}: no term improved train accuracy; stopping")
            break

    print(f"[fit] final: train={base_tr:.3f} heldout={base_te:.3f}")
    if base_te < base_tr - 0.10:
        print("[fit] WARNING: held-out is far below train — the fit is not generalizing; do not ship")
    if args.dry_run:
        print("[fit] dry run; not writing")
        return 0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"weights": weights,
                   "provenance": {"pairs_train": len(train), "pairs_heldout": len(test),
                                  "train_acc": round(base_tr, 4), "heldout_acc": round(base_te, 4),
                                  "held_out_sessions": sorted(held),
                                  "source": "conversation-internal L3/L1 pairs; benchmark QA unused"}},
                  fh, indent=1)
    print(f"[fit] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
