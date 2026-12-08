"""Grounding battery v2: regression-15 + hypothetical-8 + benefit-12.

Preregistered in CONCEPT_INDUCTION_TRIAL.md § Post-fix steps.
Usage: python scripts/probe_grounding_battery2.py --arm {on,off}
Direct _ground_query calls, one solo boot, fresh suffix, no save.
Baseline (pre-broaden, flag off) recorded first; flag-on post-fix must
match regression exactly and may differ on hypotheticals only where
new subject == words[0] (intended broadening).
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

HYPOTHETICAL = [
    "how does the ocean move heat around the planet?",
    "how does gravity pull the moon around the earth?",
    "why does gravity keep the moon in orbit?",
    "how does water flow down the mountain slope?",
    "how does the sun heat the earth in summer?",
    "why does the brain learn new words quickly?",
    "how does memory work during sleep at night?",
    "what forces keep planets in orbit around the sun?",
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
    suffix = "battery2_%s_%s" % (
        args.arm, re.sub(r"[^A-Za-z0-9_]+", "_", tag))
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    out = {"arm": args.arm, "suffix": suffix}
    for name, queries in (("regression", REGRESSION),
                          ("hypothetical", HYPOTHETICAL),
                          ("benefit", BENEFIT)):
        out[name] = {}
        for q in queries:
            with contextlib.redirect_stdout(io.StringIO()):
                r = eng._ground_query(q)
            out[name][q] = list(r)
    print("RESULT " + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
