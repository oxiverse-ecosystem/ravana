"""Task 5 teach-then-ask: taught typed facts + fixed resolution -> claims?

Preregistered in CONCEPT_INDUCTION_TRIAL.md § Teach-then-ask. One solo
boot per arm (--arm on|off), fresh suffix, no save(), sequential.
Per target: definition statement + factual statement (existing intake
paths), then the benefit-probe how-question. Records ask-turn
_ground_query resolutions, extractor claims (hand-verification done in
analysis against these teach statements), degree, definition presence.
"""
import argparse
import contextlib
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
          os.path.join(PROJ, "scratch")):
    if p not in sys.path:
        sys.path.insert(0, p)

TEACH_ASK = [
    ("frost", "frost is a thin layer of ice crystals",
     "frost forms on cold surfaces during clear nights",
     "how does frost form on the window pane?"),
    ("tongue", "the tongue is a muscular organ inside the mouth",
     "the tongue tastes sweetness and salt through taste buds",
     "how does the tongue taste sweetness and salt?"),
    ("kidney", "the kidney is an organ that filters blood",
     "the kidney produces urine from filtered waste",
     "how does the kidney filter blood every minute?"),
    ("harbor", "a harbor is a sheltered area of water for ships",
     "the harbor stays calm because a breakwater blocks the waves",
     "how does the harbor stay calm during storms outside?"),
    ("lantern", "a lantern is a portable light in a protective case",
     "the lantern glows because a flame heats the wick inside",
     "how does the lantern light glow through paper?"),
    ("meadow", "a meadow is an open field of grass and wildflowers",
     "the meadow supports grazing cows through the summer months",
     "how does the meadow support grazing cows all summer?"),
    ("waves", "waves are moving ridges of water pushed by wind",
     "waves break against the rocky shore at dawn",
     "how do waves break against the rocky shore at dawn?"),
    ("ember", "an ember is a small glowing piece of coal or wood",
     "the ember glows inside the cooling campfire ash",
     "how does an ember glow inside the cooling campfire ash?"),
    ("willow", "the willow is a tree with long drooping branches",
     "the willow dips its branches over the slow river water",
     "how does the willow dip its branches over the slow river?"),
    ("marble", "marble is a hard smooth stone used for counters",
     "marble feels cold because stone conducts heat away from skin",
     "how does marble cool the kitchen counter in summer?"),
    ("cobalt", "cobalt is a hard bluish gray metal",
     "cobalt colors glass with a deep shade of blue",
     "how does cobalt color the deep blue glass bottle?"),
    ("saffron", "saffron is a golden spice from crocus flowers",
     "saffron turns rice golden yellow in hot water",
     "how does saffron turn the rice golden yellow?"),
]
TARGETS = [t for t, _, _, _ in TEACH_ASK]


def node_degree(eng, label):
    node = None
    for n in eng.graph.nodes.values():
        if str(getattr(n, "label", "")).lower() == label:
            node = n
            break
    if node is None:
        return None
    deg = 0
    for e in getattr(eng.graph, "edges", {}).values():
        if getattr(e, "source", None) == node.id \
                or getattr(e, "target", None) == node.id:
            deg += 1
    return deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["on", "off"], required=True)
    args = ap.parse_args()
    if args.arm == "on":
        os.environ["RAVANA_CONCEPT_LEARNER"] = "1"
    else:
        os.environ.pop("RAVANA_CONCEPT_LEARNER", None)
    seed = set(json.load(open(os.path.join(
        PROJ, "scripts", "seed_concepts_dump.json"),
        encoding="utf-8"))["labels"])
    present = [t for t in TARGETS if t in seed]
    if present:
        raise SystemExit("targets unexpectedly in seed dump: %s" % present)

    from ravana.chat.engine import CognitiveChatEngine
    from claim_extractor import extract_claims, build_surface_map

    tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    suffix = "teachask_%s_%s" % (
        args.arm, re.sub(r"[^A-Za-z0-9_]+", "_", tag))
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    ground_log = []
    orig_ground = eng._ground_query

    def wrapped_ground(*a, **k):
        r = orig_ground(*a, **k)
        ground_log.append(r)
        return r
    eng._ground_query = wrapped_ground

    smap = build_surface_map()
    results = {}
    for target, teach1, teach2, ask in TEACH_ASK:
        with contextlib.redirect_stdout(io.StringIO()):
            eng.process_turn(teach1)
            eng.process_turn(teach2)
        labels = getattr(eng, "_concept_labels", set()) or set()
        defs = getattr(eng, "_definitions", {}) or {}
        g0 = len(ground_log)
        with contextlib.redirect_stdout(io.StringIO()):
            reply = eng.process_turn(ask) or ""
        resolved = [str(r[0]).lower() for r in ground_log[g0:]
                    if isinstance(r, (tuple, list)) and r]
        claims = extract_claims(reply, query_subject=target,
                                surface_map=smap)
        committed = [c for c in claims
                     if target in str(c.get("subject", "")).lower().split()]
        results[target] = {
            "label_after_teach": target in labels,
            "definition_stored": target in defs,
            "degree_after_teach": node_degree(eng, target),
            "resolved_subjects": resolved,
            "resolved_target_exact": target in resolved,
            "claims": claims,
            "committed_target_claims": len(committed),
            "degree_after_ask": node_degree(eng, target),
            "reply": reply,
        }
    summary = {
        "arm": args.arm,
        "suffix": suffix,
        "ask_resolved_target": sum(
            1 for v in results.values() if v["resolved_target_exact"]),
        "ask_committed_raw": sum(
            v["committed_target_claims"] for v in results.values()),
        "definitions_stored": sum(
            1 for v in results.values() if v["definition_stored"]),
        "final_labels": len(getattr(eng, "_concept_labels", set()) or set()),
    }
    print("RESULT " + json.dumps({"summary": summary, "per_target": results}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
