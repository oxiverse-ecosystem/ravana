"""Task 5 consumer A/B probe: flag OFF vs ON (preregistered).

Usage: python scripts/probe_concept_consumer_ab.py --arm {on,off}

One solo engine boot per invocation: fresh unique suffix,
RAVANA_OFFLINE=1, no save(). Runs the frozen 36-turn learning phase
(6 statement turns per target, round-robin, targets verified absent
from the 322 seed dump; no definitional frames, so the pre-existing
novel-term path cannot confound attribution), then reports per-target
materialization in _concept_labels / graph nodes.

Run arms sequentially in separate processes; never alongside a
benchmark (single-engine rule). Prints one RESULT json line.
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

TARGET_SENTENCES = {
    "frost": [
        "the crew scraped frost from the rail before dawn",
        "a thin layer of frost covered the windshield during the night",
        "mountain air turned the field white with frost by morning",
        "she noticed frost patterns ferned across the cold window pane",
        "the pipes burst after frost split the valve housing",
        "children traced pictures in the frost on the garden gate",
    ],
    "tongue": [
        "the doctor asked him to extend his tongue for the examination",
        "the cat lapped milk with a rough tongue",
        "a bitter taste coated her tongue after the medicine",
        "he bit his tongue while concentrating on the puzzle",
        "the frog tongue flicked out and caught the fly",
        "she burned her tongue on the hot soup at lunch",
    ],
    "kidney": [
        "the surgeon removed a stone from the kidney before noon",
        "a healthy kidney filters blood through tiny tubes",
        "the donor offered one kidney to save his brother",
        "pain in the kidney often spreads toward the groin",
        "the scan showed the kidney shadow enlarged on the left side",
        "his kidney function improved after the transplant operation",
    ],
    "harbor": [
        "fishing boats returned to the harbor at dusk",
        "the ferry crossed the harbor toward the lighthouse point",
        "gulls circled above the harbor waiting for scraps",
        "the harbor master inspected every moored vessel at dawn",
        "storm waves battered the harbor wall all night",
        "containers stacked the harbor yard near the cranes",
    ],
    "lantern": [
        "she lit the lantern before walking down the dark path",
        "the lantern swung gently from the porch beam",
        "a paper lantern floated over the river at festival time",
        "he hung the lantern beside the tent door for reading",
        "the old lantern brass needed polishing after winter",
        "fireflies drifted around the lantern glow in the garden",
    ],
    "meadow": [
        "cows grazed across the meadow near the old oak",
        "wildflowers covered the meadow in purple patches",
        "the meadow path flooded after the spring rain",
        "a skylark rose singing above the meadow at sunrise",
        "farmers mowed the meadow hay in late june",
        "dew sparkled over the meadow grass at dawn",
    ],
}
TARGETS = list(TARGET_SENTENCES.keys())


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
    suffix = "consumerab_%s_%s" % (
        args.arm, re.sub(r"[^A-Za-z0-9_]+", "_", tag))
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    labels0 = set(getattr(eng, "_concept_labels", set()) or set())
    baseline = {t: (t in labels0) for t in TARGETS}
    print("arm=%s suffix=%s baseline_labels=%d targets_present=%s"
          % (args.arm, suffix, len(labels0), baseline), flush=True)

    turns = []
    for i in range(6):
        for t in TARGETS:
            turns.append(TARGET_SENTENCES[t][i])
    for idx, sent in enumerate(turns):
        eng.process_turn(sent)
        if idx % 12 == 11:
            print("  ...turn %d/%d" % (idx + 1, len(turns)), flush=True)

    labels = set(getattr(eng, "_concept_labels", set()) or set())
    result = {}
    for t in TARGETS:
        node = any(str(getattr(n, "label", "")).lower() == t
                   for n in eng.graph.nodes.values())
        result[t] = {"label": t in labels, "node": bool(node)}
    # Deliberately no eng.save().
    print("RESULT " + json.dumps({
        "arm": args.arm,
        "suffix": suffix,
        "baseline_labels": len(labels0),
        "final_labels": len(labels),
        "baseline_targets_present": baseline,
        "targets": result,
        "materialized": sum(1 for v in result.values() if v["label"]),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
