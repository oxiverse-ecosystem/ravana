"""Task 5 long-run pollution/persistence measurement (preregistered).

Usage:
  python scripts/probe_concept_longrun.py --arm {on,off} --phase teach [--suffix S]
  python scripts/probe_concept_longrun.py --arm {on,off} --phase check --suffix S

Teach: 300 deterministic corpus sentences (tracked docs/**/*.md,
5-15 tokens, stride-sampled) as process_turn statements, checkpoints
every 50 turns (labels/nodes/edges/ever), then eng.save() + sizes.
Check (new process, same suffix): boot labels (integrity), 12 benefit
questions (resolution + extractor claims), 15 regression direct
_ground_query calls. Solo boots only; no concurrent engine.
"""
import argparse
import contextlib
import glob
import io
import json
import math
import os
import re
import subprocess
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

from ravana.language.frequent_frames import split_sequences  # noqa: E402
from probe_concept_benefit_ab import TURNS as _BTURNS  # noqa: E402
from probe_grounding_battery2 import REGRESSION  # noqa: E402

FIRST_QUESTIONS = {t: q1 for t, q1, _q2 in _BTURNS}
TARGETS = list(FIRST_QUESTIONS.keys())
N_TURNS = 300


def sample_stream():
    out = subprocess.run(
        ["git", "-C", PROJ, "ls-files", "-z", "docs"],
        capture_output=True, text=True, check=True,
    ).stdout
    files = sorted(f for f in out.split("\0") if f.endswith(".md"))
    sents = []
    for rel in files:
        text = open(os.path.join(PROJ, rel), encoding="utf-8",
                    errors="replace").read()
        for seq in split_sequences(text):
            if 5 <= len(seq) <= 15:
                sents.append(seq)
    stride = max(1, math.ceil(len(sents) / N_TURNS))
    sampled = sents[::stride][:N_TURNS]
    return files, sampled, len(sents), stride


def boot_engine(arm, suffix):
    if arm == "on":
        os.environ.pop("RAVANA_CONCEPT_LEARNER", None)  # new default ON
    else:
        os.environ["RAVANA_CONCEPT_LEARNER"] = "0"
    from ravana.chat.engine import CognitiveChatEngine
    with contextlib.redirect_stdout(io.StringIO()):
        eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                  user_suffix=suffix)
    return eng


def store_sizes(suffix):
    found = {}
    for pat in (os.path.join(PROJ, "weights", "*%s*" % suffix),
                os.path.join(PROJ, "user_models", "*%s*" % suffix)):
        for path in glob.glob(pat):
            if os.path.isfile(path):
                found[os.path.relpath(path, PROJ)] = os.path.getsize(path)
    return found


def counts(eng):
    return {
        "labels": len(getattr(eng, "_concept_labels", set()) or set()),
        "nodes": len(getattr(eng.graph, "nodes", {}) or {}),
        "edges": len(getattr(eng.graph, "edges", {}) or {}),
        "ever": len(getattr(eng, "_learner_materialized_ever", None)
                    or set()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["on", "off"], required=True)
    ap.add_argument("--phase", choices=["teach", "check"], required=True)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    suffix = args.suffix or "longrun_%s_%s" % (
        args.arm,
        re.sub(r"[^A-Za-z0-9_]+", "_",
               time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    eng = boot_engine(args.arm, suffix)
    boot = counts(eng)

    if args.phase == "teach":
        files, stream, total_sents, stride = sample_stream()
        checkpoints = []
        for i, seq in enumerate(stream):
            with contextlib.redirect_stdout(io.StringIO()):
                eng.process_turn(" ".join(seq))
            if (i + 1) % 50 == 0:
                checkpoints.append({"turn": i + 1, **counts(eng)})
        ever = sorted(getattr(eng, "_learner_materialized_ever", None)
                      or set())
        labels = sorted(str(x) for x in
                        (getattr(eng, "_concept_labels", set()) or set()))
        with contextlib.redirect_stdout(io.StringIO()):
            eng.save()
        print("RESULT " + json.dumps({
            "arm": args.arm, "phase": "teach", "suffix": suffix,
            "boot": boot, "corpus_files": len(files),
            "eligible_sentences": total_sents, "stride": stride,
            "turns": len(stream), "checkpoints": checkpoints,
            "final_labels": len(labels), "final_label_list": labels,
            "ever_terms": ever, "store_files": store_sizes(suffix),
        }))
        return 0

    # check phase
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
            "committed_target_claims": len(committed),
            "claims": claims,
            "reply": reply,
        }
    regression = {}
    for q in REGRESSION:
        with contextlib.redirect_stdout(io.StringIO()):
            r = eng._ground_query(q)
        regression[q] = list(r)
    print("RESULT " + json.dumps({
        "arm": args.arm, "phase": "check", "suffix": suffix,
        "boot": boot,
        "ask_resolved_target": sum(
            1 for v in per_target.values() if v["resolved_target"]),
        "ask_committed_raw": sum(
            v["committed_target_claims"] for v in per_target.values()),
        "per_target": per_target,
        "regression": regression,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
