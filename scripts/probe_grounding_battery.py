"""Grounding battery: _ground_query subjects for regression + benefit sets.

Preregistered in CONCEPT_INDUCTION_TRIAL.md § Fix preregistration.
Usage: python scripts/probe_grounding_battery.py --arm {on,off}
One solo boot, fresh suffix, direct _ground_query calls (no turns, no
save). Regression queries must return IDENTICAL subjects across arms
post-fix; benefit queries measure the known-word ordering fix.
Prints one RESULT json line.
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
          os.path.join(PROJ, "ravana-v2", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

REGRESSION = [
    "why is the ocean salty",
    "what is the speed of light",
    "tell me about water",
    "what is gravity",
    "explain time",
    "what is memory",
    "how do you learn",
    "describe the ocean",
    "what is the moon",
    "why is the sky blue",
    "how does a battery work",
    "what makes you happy",
    "describe the rain",
    "what is a computer",
    "how does the sun shine",
]

BENEFIT = [
    "how does frost form on the window pane?",
    "how does the tongue taste sweetness and salt?",
    "how does the kidney filter blood every minute?",
    "how does the harbor stay calm during storms outside?",
    "how does the lantern light glow through paper?",
    "how does the meadow support grazing cows all summer?",
    "how do waves break against the rocky shore at dawn?",
    "how does an ember glow inside the cooling campfire ash?",
    "how does the willow dip its branches over the slow river?",
    "how does marble cool the kitchen counter in summer?",
    "how does cobalt color the deep blue glass bottle?",
    "how does saffron turn the rice golden yellow?",
]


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
    suffix = "battery_%s_%s" % (
        args.arm, re.sub(r"[^A-Za-z0-9_]+", "_", tag))
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    out = {"arm": args.arm, "suffix": suffix, "regression": {},
           "benefit": {}}
    for q in REGRESSION:
        with contextlib.redirect_stdout(io.StringIO()):
            r = eng._ground_query(q)
        out["regression"][q] = list(r)
    for q in BENEFIT:
        with contextlib.redirect_stdout(io.StringIO()):
            r = eng._ground_query(q)
        out["benefit"][q] = list(r)
    print("RESULT " + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
