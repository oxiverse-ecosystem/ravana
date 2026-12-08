"""Task 5 benefit test: same-turn resolution + reply commitment (A/B).

Preregistered in docs/investigations/CONCEPT_INDUCTION_TRIAL.md § Benefit
test (commit a8cf71c) before this script existed. One solo boot per arm
(--arm on|off), fresh suffix, RAVANA_OFFLINE=1, no save(). 12 targets
verified absent from the seed dump; per target one varied
first-mention question + one follow-up (negative control), identical
turns in both arms.

Primary: first-turn _ground_query resolved subject == target
(pass: on >= 8/12 and on >= off + 3). Secondary: claim_extractor
committed claims (subject == target) on first-turn replies, raw counts
here — hand-verification against replies is done in analysis and both
numbers recorded in the trial doc. Fabrication proxy: committed claim
while target node degree == 0 after the turn.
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

TURNS = [
    ("frost", "how does frost form on the window pane?",
     "why does frost cover the field in winter?"),
    ("tongue", "how does the tongue taste sweetness and salt?",
     "why does the tongue burn on hot soup so quickly?"),
    ("kidney", "how does the kidney filter blood every minute?",
     "why does a kidney stone cause severe pain?"),
    ("harbor", "how does the harbor stay calm during storms outside?",
     "why do gulls gather above the harbor at dusk?"),
    ("lantern", "how does the lantern light glow through paper?",
     "why does the lantern swing from the porch beam?"),
    ("meadow", "how does the meadow support grazing cows all summer?",
     "why do wildflowers cover the meadow in spring?"),
    ("waves", "how do waves break against the rocky shore at dawn?",
     "why do waves roll in faster before a storm?"),
    ("ember", "how does an ember glow inside the cooling campfire ash?",
     "why does the ember fade when the wind rises?"),
    ("willow", "how does the willow dip its branches over the slow river?",
     "why does the willow shed leaves into the stream?"),
    ("marble", "how does marble cool the kitchen counter in summer?",
     "why does marble feel cold even on warm days?"),
    ("cobalt", "how does cobalt color the deep blue glass bottle?",
     "why does cobalt ore turn such a deep shade of blue?"),
    ("saffron", "how does saffron turn the rice golden yellow?",
     "why does saffron cost more than gold by weight?"),
]
TARGETS = [t for t, _, _ in TURNS]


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
    suffix = "benefit_%s_%s" % (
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

    created_log = []
    orig_observe = eng._observe_concept_stream

    def wrapped_observe(user_input):
        r = orig_observe(user_input)
        created_log.append(r)
        return r
    eng._observe_concept_stream = wrapped_observe

    smap = build_surface_map()
    results = {}
    for target, q1, q2 in TURNS:
        entry = {}
        for phase, q in (("first", q1), ("followup", q2)):
            g0, c0 = len(ground_log), len(created_log)
            with contextlib.redirect_stdout(io.StringIO()):
                reply = eng.process_turn(q) or ""
            grounds = ground_log[g0:]
            resolved = []
            for r in grounds:
                if isinstance(r, (tuple, list)) and r:
                    resolved.append(str(r[0]).lower())
            claims = extract_claims(reply, query_subject=target,
                                    surface_map=smap)
            committed = [c for c in claims
                         if target in str(c.get("subject", "")).lower().split()]
            entry[phase] = {
                "resolved_subjects": resolved,
                "resolved_target": target in resolved,
                "learner_created": sum(created_log[c0:]),
                "label_present": target in (
                    getattr(eng, "_concept_labels", set()) or set()),
                "degree_after": node_degree(eng, target),
                "claims": claims,
                "committed_target_claims": len(committed),
                "reply": reply,
            }
        results[target] = entry

    def count(phase, key):
        return sum(1 for t in TARGETS if results[t][phase][key])

    summary = {
        "arm": args.arm,
        "suffix": suffix,
        "first_resolved_target": count("first", "resolved_target"),
        "followup_resolved_target": count("followup", "resolved_target"),
        "first_committed_claims": sum(
            results[t]["first"]["committed_target_claims"] for t in TARGETS),
        "first_learner_created_targets": sum(
            1 for t in TARGETS
            if results[t]["first"]["learner_created"] > 0),
        "final_labels": len(getattr(eng, "_concept_labels", set()) or set()),
    }
    print("RESULT " + json.dumps({"summary": summary, "per_target": results}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
