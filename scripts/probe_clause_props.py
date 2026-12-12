"""Does clause-level generation actually stop emitting garbage?

Bars fixed before running:
  A1 the three measured bad pairs are NEVER emitted (afghanistan/sq mi,
     cisco/Inc., moon/mi) - structural, not scored
  A2 yield >= 1.0 propositions per definition (an extractor that emits nothing is safe
     but useless)
  A3 precision >= 0.80 on 20 randomly sampled propositions (scored by reading)
"""
import json
import random
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")
from ravana.language.clause_propositions import propositions  # noqa: E402

BAD_STRINGS = ["sq mi", "Inc.", " mi"]

SAMPLES = [
    "Afghanistan covers 652,000 sq mi and borders Iran to the west.",
    "Cisco Systems, Inc. designs networking hardware.",
    "The Moon orbits Earth at a distance of 384,400 km.",
    "Gold is a dense, soft, malleable metal.",
    "Water is found in lakes, rivers and oceans.",
    "Muscle is a soft tissue found in most animals.",
    "The sun provides light and heat to the planets.",
    "Plants photosynthesise into food using sunlight.",
    "A star is a luminous sphere of plasma held together by gravity.",
    "Volcanoes are ruptures in the crust of a planet.",
]


def main():
    emitted = []
    for s in SAMPLES:
        props = propositions(s)
        emitted.extend(props)
        print("%-62s -> %s" % (s[:60], props))

    import re
    bad = [p for p in emitted
           if re.search(r"(?:sq mi|inc|mi)", p[2].lower())]
    print()
    print(json.dumps({
        "A1_bad_pairs_emitted": bad,
        "A1_pass": not bad,
        "A2_propositions": len(emitted),
        "A2_yield_per_sentence": round(len(emitted) / len(SAMPLES), 2),
        "A2_pass": len(emitted) / len(SAMPLES) >= 1.0,
    }, indent=1))
    print("--- sample for scoring ---")
    random.seed(3)
    for p in random.sample(emitted, min(20, len(emitted))):
        print("   %-16s %-18s %s" % p)


if __name__ == "__main__":
    main()
