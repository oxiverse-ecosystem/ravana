"""P45: structured sources — does the infobox actually fill the gate?

Research (this session's batch) says the >=2-distinct-relations target is unreachable from
prose: NELL = 0.73 beliefs/entity after 1.2B pages; Knowledge Vault certifies 2% of free
text; DocRED implies 0.57 facts/entity/document. But an infobox holds 12.8 attributes per
entity at 0.72-0.91 precision, and only ~33% of articles have one.

Bars declared BEFORE running:
  I1 infobox extraction precision >= 0.90 on 12 sampled attributes (read by hand)
  I2 >=3 of 6 subjects reach >=2 retrieval-visible substantive facts (baseline 0)
  I3 retrieval fires on >=2 subjects with an ATTRIBUTE answer (baseline 0)
  I4 subjects without an infobox are reported, not silently skipped
"""
import contextlib
import io as _io
import json
import os
import random
import sys
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

SUBJECTS = ["gold", "volcano", "insulin", "antibiotic", "democracy", "copper"]


def main():
    from ravana.language.infobox import fetch_infobox
    from ravana.language.learning_pipeline import LearningPipeline
    from ravana.language.semantic_retrieval import answer, facts_for

    rows, all_attrs = [], []
    without = []
    for name in SUBJECTS:
        attrs = fetch_infobox(name)
        if not attrs:
            without.append(name)
            continue
        all_attrs.extend((name, r, v) for r, v in attrs)
        pipe = LearningPipeline()
        pipe.ingest_facts([{"subject": name, "relation": r, "target": v}
                           for r, v in attrs], provenance="infobox:" + name)
        pipe.consolidate(1)
        vis = facts_for(pipe.memory, name, min_confidence=0.55, limit=50)
        subst = [f for f in vis if f.get("structured")
                 or f["relation"] in {"is_a", "made_of", "use_for", "causes"}]
        got = answer(pipe.memory, name)
        rows.append({"subject": name, "attrs": len(attrs), "visible": len(vis),
                     "substantive": len(subst), "retrieval": bool(got),
                     "answer": (got or {}).get("answer", "")[:180]})

    random.Random(11).shuffle(all_attrs)
    sample = all_attrs[:12]

    print(json.dumps({
        "subjects_with_infobox": len(rows),
        "subjects_without_infobox": without,
        "I2_subjects_with_2plus": sum(1 for r in rows if r["substantive"] >= 2),
        "I2_pass": sum(1 for r in rows if r["substantive"] >= 2) >= 3,
        "I3_retrieval_fired": sum(1 for r in rows if r["retrieval"]),
        "I3_pass": sum(1 for r in rows if r["retrieval"]) >= 2,
        "I4_reports_missing": len(without) > 0 or len(rows) == len(SUBJECTS),
    }, indent=1))
    print("--- I1 sample: score precision by hand (bar 0.90) ---")
    for name, r, v in sample:
        print("   %-12s %-24s %s" % (name, r, v[:56]))
    print("--- answers ---")
    for r in rows:
        print("%-12s attrs=%-3d visible=%-3d subst=%-3d fired=%s"
              % (r["subject"], r["attrs"], r["visible"], r["substantive"], r["retrieval"]))
        if r["answer"]:
            print("    ->", r["answer"])


if __name__ == "__main__":
    main()
