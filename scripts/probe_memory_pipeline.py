"""End-to-end: definitions -> clause propositions -> two-tier routing -> replay.

Bars fixed before running:
  M1 INVARIANT: semantic memory is empty before any consolidation cycle
  M2 the system actually learns: >=10% of routed propositions reach semantic memory
  M3 precision of promoted facts >= 0.80 on 15 sampled (scored by reading)
"""
import json
import random
import sys
from collections import Counter

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")
from ravana.language.clause_propositions import propositions  # noqa: E402
from ravana.language.memory_tiers import TwoTierMemory  # noqa: E402

N_DEFS = 220


def main():
    defs = []
    for line in open(PROJ + "/data/corpora/grounded_descriptions.txt",
                     encoding="utf-8", errors="ignore"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2 and p[0].strip() and p[1].strip():
            defs.append((p[0].strip().lower(), p[1].strip()))
        if len(defs) >= N_DEFS:
            break

    known = {s for s, _ in defs}
    mem = TwoTierMemory()
    routed = Counter()
    total_props = 0

    for subj, defn in defs:
        for s, r, o in propositions(defn):
            total_props += 1
            head = o.lower().split()[-1] if o and o != "-" else ""
            feats = {
                "parse_complete": 1.0,
                "grounded": 1.0 if (head in known or len(head) > 2) else 0.0,
                "source_trust": 0.8,
                "cross_source": 0.0,
                "competes": 0.0,
            }
            routed[mem.observe(s, r, o, feats, "corpus:" + subj)] += 1

    semantic_before = len(mem.semantic)
    stats = {}
    for _ in range(4):
        stats = mem.consolidate(1)

    promoted = list(mem.semantic.values())
    sample = random.Random(5).sample(promoted, min(15, len(promoted)))
    print(json.dumps({
        "definitions": len(defs),
        "propositions": total_props,
        "routing": dict(routed),
        "M1_semantic_before_consolidation": semantic_before,
        "M1_pass": semantic_before == 0,
        "M2_promoted": len(promoted),
        "M2_rate": round(len(promoted) / max(total_props, 1), 3),
        "M2_pass": len(promoted) / max(total_props, 1) >= 0.10,
        "episodic_remaining": len(mem.episodic),
        "consolidation": stats,
    }, indent=1))
    print("--- promoted sample (score by reading) ---")
    for f in sample:
        print("   %-16s %-18s %-40s conf=%.2f sup=%d" %
              (f.subject, f.relation, f.target[:38], f.confidence, f.supports))


if __name__ == "__main__":
    main()
