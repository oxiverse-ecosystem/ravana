"""Build data/attribute_classes.json from PersonaChat dialogue adjacency (learned classes).

Measured: induced-alone fires 21/154 (14.1x lift), the authored table 57/154 (22.1x), but the two are
complementary — covered golds 22 vs 16, lift 24.0x. This writes the induced set so the answer path can
consult it without re-inducing at runtime.

Usage: python scripts/build_attribute_classes.py [--out data/attribute_classes.json]
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ravana", "src"), ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat import attribute_classes as ac  # noqa: E402
from induce_classes_from_dialogue import dialogue_pairs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(ROOT, "data", "corpora", "dialogue",
                                                     "personachat.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "attribute_classes.json"))
    ap.add_argument("--jaccard", type=float, default=0.6)
    ap.add_argument("--max-class-size", type=int, default=25)
    ap.add_argument("--values-per-cue", type=int, default=20)
    args = ap.parse_args()

    pairs = dialogue_pairs(args.corpus)
    classes = ac.induce(pairs, min_value_support=2, min_overlap=1, jaccard=args.jaccard,
                        max_class_size=args.max_class_size, values_per_cue=args.values_per_cue)
    ac.save(classes, args.out)
    size = os.path.getsize(args.out) / 1e3
    print(f"[classes] pairs={len(pairs)} classes={len(classes)} -> {args.out} ({size:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
