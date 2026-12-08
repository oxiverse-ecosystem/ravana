"""Task 5 consumer A/B v2: first-turn attribution (post root-cause fix).

Usage: python scripts/probe_concept_consumer_v2.py --arm {on,off}

One solo boot per invocation, fresh suffix, RAVANA_OFFLINE=1, no save().
Six turns total: one varied question per verified-non-seed target.
Wraps _observe_concept_stream to record per-turn learner creations.
Pass (on-arm): >=4/6 targets created by the learner hook on their
FIRST turn. Also reports end-of-turn label presence (grounding path)
and whether the first reply mentions the target, per arm.
"""
import argparse
import json
import os
import re
import sys
import time

os.environ.setdefault("RAVANA_OFFLINE", "1")
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (PROJ, os.path.join(PROJ, "ravana", "src"),
          os.path.join(PROJ, "ravana_ml", "src"),
          os.path.join(PROJ, "ravana-v2", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

FIRST_QUESTIONS = {
    "frost": "how does frost form on the window pane?",
    "tongue": "how does the tongue taste sweetness and salt?",
    "kidney": "how does the kidney filter blood every minute?",
    "harbor": "how does the harbor stay calm during storms outside?",
    "lantern": "how does the lantern light glow through paper?",
    "meadow": "how does the meadow support grazing cows all summer?",
}
TARGETS = list(FIRST_QUESTIONS.keys())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["on", "off"], required=True)
    args = ap.parse_args()
    if args.arm == "on":
        os.environ["RAVANA_CONCEPT_LEARNER"] = "1"
    else:
        os.environ.pop("RAVANA_CONCEPT_LEARNER", None)
    from ravana.chat.engine import CognitiveChatEngine

    tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    suffix = "consumerab2_%s_%s" % (
        args.arm, re.sub(r"[^A-Za-z0-9_]+", "_", tag))
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    created_log = []
    orig = eng._observe_concept_stream

    def wrapped(user_input):
        r = orig(user_input)
        created_log.append(r)
        return r
    eng._observe_concept_stream = wrapped

    per_target = {}
    for t in TARGETS:
        before = len(created_log)
        reply = eng.process_turn(FIRST_QUESTIONS[t]) or ""
        created = sum(created_log[before:])
        labels = getattr(eng, "_concept_labels", set()) or set()
        per_target[t] = {
            "learner_created_first_turn": created,
            "label_after_turn": t in labels,
            "reply_mentions_target": t in reply.lower(),
        }
    learner = getattr(eng, "_concept_learner", None)
    evidence = ({t: learner.evidence(t) for t in TARGETS}
                if learner else {})
    print("RESULT " + json.dumps({
        "arm": args.arm,
        "suffix": suffix,
        "hook_calls": len(created_log),
        "per_target": per_target,
        "learner_created_targets": sum(
            1 for v in per_target.values() if v["learner_created_first_turn"] > 0),
        "evidence_after": evidence,
        "final_labels": len(getattr(eng, "_concept_labels", set()) or set()),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
