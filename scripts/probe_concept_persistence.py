"""Task 5 pollution/persistence measurement (preregistered).

Usage:
  python scripts/probe_concept_persistence.py --arm {on,off} --phase teach [--suffix S]
  python scripts/probe_concept_persistence.py --arm {on,off} --phase ask --suffix S

Teach phase: 24 teach turns (TEACH_ASK definitions+facts), records
labels/ever-terms/is_a edges/definitions, then eng.save() and store
sizes. Ask phase (separate process, same suffix): boot integrity
(labels + is_a edges vs teach), then 12 benefit questions with
_ground_query wrapping + claim extraction. Solo boots only.
"""
import argparse
import contextlib
import glob
import io
import json
import os
import re
import sys
import time

os.environ.setdefault("RAVANA_OFFLINE", "1")
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (PROJ, os.path.join(PROJ, "ravana", "src"),
          os.path.join(PROJ, "ravana_ml", "src"),
          os.path.join(PROJ, "ravana-v2", "src"),
          os.path.join(PROJ, "scripts"), os.path.join(PROJ, "scratch")):
    if p not in sys.path:
        sys.path.insert(0, p)

from probe_concept_teach_ask import TEACH_ASK, TARGETS  # noqa: E402
from probe_concept_benefit_ab import TURNS as _BTURNS  # noqa: E402

FIRST_QUESTIONS = {t: q1 for t, q1, _q2 in _BTURNS}


def boot_engine(arm, suffix):
    if arm == "on":
        os.environ["RAVANA_CONCEPT_LEARNER"] = "1"
    else:
        os.environ.pop("RAVANA_CONCEPT_LEARNER", None)
    from ravana.chat.engine import CognitiveChatEngine
    with contextlib.redirect_stdout(io.StringIO()):
        eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                  user_suffix=suffix)
    return eng


def isa_edge_count(eng):
    n = 0
    for e in getattr(eng.graph, "edges", {}).values():
        if getattr(e, "relation_type", "") == "is_a":
            n += 1
    return n


def store_sizes(suffix):
    found = {}
    for pat in (os.path.join(PROJ, "weights", "*%s*" % suffix),
                os.path.join(PROJ, "user_models", "*%s*" % suffix),
                os.path.join(PROJ, "ravana", "weights", "*%s*" % suffix)):
        for path in glob.glob(pat):
            if os.path.isfile(path):
                found[os.path.relpath(path, PROJ)] = os.path.getsize(path)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["on", "off"], required=True)
    ap.add_argument("--phase", choices=["teach", "ask"], required=True)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    suffix = args.suffix or "persist_%s_%s" % (
        args.arm,
        re.sub(r"[^A-Za-z0-9_]+", "_",
               time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    eng = boot_engine(args.arm, suffix)
    labels_at_boot = sorted(
        str(x) for x in (getattr(eng, "_concept_labels", set()) or set()))

    if args.phase == "teach":
        for _t, teach1, teach2, _ask in TEACH_ASK:
            with contextlib.redirect_stdout(io.StringIO()):
                eng.process_turn(teach1)
                eng.process_turn(teach2)
        labels = sorted(str(x) for x in
                        (getattr(eng, "_concept_labels", set()) or set()))
        defs = getattr(eng, "_definitions", {}) or {}
        ever = sorted(getattr(eng, "_learner_materialized_ever", None)
                      or set())
        with contextlib.redirect_stdout(io.StringIO()):
            eng.save()
        print("RESULT " + json.dumps({
            "arm": args.arm, "phase": "teach", "suffix": suffix,
            "boot_labels": len(labels_at_boot),
            "final_labels": len(labels),
            "final_label_list": labels,
            "ever_terms": ever,
            "isa_edges": isa_edge_count(eng),
            "definitions_targets": [t for t in TARGETS if t in defs],
            "store_files": store_sizes(suffix),
        }))
        return 0

    # ask phase
    from claim_extractor import extract_claims, build_surface_map
    ground_log = []
    orig_ground = eng._ground_query

    def wrapped_ground(*a, **k):
        r = orig_ground(*a, **k)
        ground_log.append(r)
        return r
    eng._ground_query = wrapped_ground

    smap = build_surface_map()
    per_target = {}
    for t in TARGETS:
        g0 = len(ground_log)
        with contextlib.redirect_stdout(io.StringIO()):
            reply = eng.process_turn(FIRST_QUESTIONS[t]) or ""
        resolved = [str(r[0]).lower() for r in ground_log[g0:]
                    if isinstance(r, (tuple, list)) and r]
        claims = extract_claims(reply, query_subject=t, surface_map=smap)
        committed = [c for c in claims
                     if t in str(c.get("subject", "")).lower().split()]
        per_target[t] = {
            "resolved_subjects": resolved,
            "resolved_target": t in resolved,
            "claims": claims,
            "committed_target_claims": len(committed),
            "reply": reply,
        }
    print("RESULT " + json.dumps({
        "arm": args.arm, "phase": "ask", "suffix": suffix,
        "boot_labels": len(labels_at_boot),
        "isa_edges_at_boot": isa_edge_count(eng),
        "definitions_targets_at_boot": [
            t for t in TARGETS
            if t in (getattr(eng, "_definitions", {}) or {})],
        "ask_resolved_target": sum(
            1 for v in per_target.values() if v["resolved_target"]),
        "ask_committed_raw": sum(
            v["committed_target_claims"] for v in per_target.values()),
        "per_target": per_target,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
