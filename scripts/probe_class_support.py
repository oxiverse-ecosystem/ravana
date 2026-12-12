"""Schema-level support: does class-mate evidence produce usable knowledge?

Context: P40 proved source-level corroboration is structurally unavailable (relation
overlap between sources is 0-1 relations of 3-5; an ORACLE head matcher changed nothing).
So the redundancy prior moves one level up: support from CLASS-MATES.

Bars declared BEFORE running:
  D1 durable facts at least double the 6-fact baseline (>=12)
  D2 retrieval fires on >=3 of 6 subjects (baseline 0)
  D3 precision of promoted facts >= 0.80 on a 10-fact sample, read by hand
  D4 the flag OFF reproduces the baseline (6 facts, 0 retrieval) - i.e. the change is
     behind the flag and no default behaviour moved

Decision rule fixed in advance: if D1/D2 pass but D3 fails, class support is producing
plausible-looking fiction and must stay off; record it and stop.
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

SUBJECTS = ["gold", "volcano", "antibiotic", "democracy", "photosynthesis", "insulin"]
SEED_SUBJECTS = ["iron", "copper", "silver", "lead", "zinc"]      # class mates of gold


def run(flag_on: bool):
    from ravana.language.learning_pipeline import LearningPipeline
    from ravana.language.multi_source import gather
    from ravana.language.semantic_retrieval import answer as sem_answer
    import ravana.language.memory_tiers as MT

    os.environ["RAVANA_CLASS_SUPPORT"] = "1" if flag_on else "0"

    total_durable = 0
    fired = 0
    samples = []
    for name in SUBJECTS:
        srcs = gather(name)
        if not srcs:
            continue
        pipe = LearningPipeline()
        # seed a class so class_support has something to work with
        for s in SEED_SUBJECTS:
            pipe.ingest_text("%s is a metal. %s is an element." % (s, s),
                             provenance="seed")
        for sid, text in srcs:
            pipe.ingest_text(text, provenance=sid + "/" + name)
        pipe.consolidate(2)
        facts = [f for f in pipe.memory.semantic.values()
                 if f.subject.lower().startswith(name[:5])]
        total_durable += len(facts)
        samples.extend([(f.subject, f.relation, f.target) for f in facts])
        if sem_answer(pipe.memory, name):
            fired += 1
    return total_durable, fired, samples


def main():
    off_n, off_fired, _ = run(flag_on=False)
    on_n, on_fired, samples = run(flag_on=True)
    random.Random(7).shuffle(samples)
    pick = samples[:10]

    print(json.dumps({
        "baseline_facts": off_n, "baseline_retrieval": off_fired,
        "class_support_facts": on_n, "class_support_retrieval": on_fired,
        "D1_pass": on_n >= 12,
        "D2_pass": on_fired >= 3,
        "D4_pass": off_n == 6 and off_fired == 0,
    }, indent=1))
    print("--- promoted facts to score (D3: precision >= 0.80) ---")
    for s, r, t in pick:
        print("   %-16s %-16s %s" % (s, r, t[:60]))


if __name__ == "__main__":
    main()
