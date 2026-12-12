"""ORACLE CEILING TEST: is corroboration available on this data at all?

Class equivalence already failed its product bars (P39: C1 1/6). Before spending more on
the matcher, this replaces it with an ORACLE that calls ANY two heads equivalent, and asks
how many subjects could ever corroborate. That separates "my matcher is bad" from
"the data never corroborates", which are different problems with different fixes.

Bars declared BEFORE running:
  O1 with the oracle, >=5 of the subjects with sources corroborate
  O2 with the oracle, retrieval fires on >=3 subjects
  O3 the oracle raises corroboration by >=3 subjects vs the real matcher's 1/6

Decision rule, fixed in advance:
  * O1 and O2 pass  -> the matcher is the bottleneck; fix head derivation.
  * O1 or O2 fails  -> corroboration is structurally unavailable on one-source-per-subject
                       data; do NOT extend the matcher. Propose schema-level support
                       (corroborate across subjects sharing an is_a class) instead.
"""
import contextlib
import io as _io
import json
import os
import sys
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

SUBJECTS = ["gold", "volcano", "antibiotic", "democracy", "photosynthesis", "insulin"]


def run_arm(oracle: bool):
    """Ingest every available source per subject; return corroboration + retrieval stats."""
    from ravana.language import learning_pipeline as LP
    from ravana.language.learning_pipeline import LearningPipeline
    from ravana.language.multi_source import gather
    from ravana.language.semantic_retrieval import answer as sem_answer

    if oracle:
        # ANY two heads are "the same class". If this does not produce corroboration,
        # nothing downstream of head matching can.
        LP.heads_equivalent = lambda a, b, memory=None, k=1: (True, "oracle")

    corroborated = 0
    subjects_with_sources = 0
    retrieval_fired = 0
    durable = 0
    detail = []
    for name in SUBJECTS:
        srcs = gather(name)
        if not srcs:
            continue
        subjects_with_sources += 1
        pipe = LearningPipeline()
        for sid, text in srcs:
            pipe.ingest_text(text, provenance=sid + "/" + name)
        pipe.consolidate(1)
        facts = [f for f in pipe.memory.semantic.values()
                 if f.subject.lower().startswith(name[:5])]
        durable += len(facts)
        corr = any(f.features.get("cross_source", 0) > 0 for f in facts)
        corroborated += corr
        got = sem_answer(pipe.memory, name)
        fired = bool(got)
        retrieval_fired += fired
        detail.append({"subject": name, "sources": len(srcs), "durable": len(facts),
                       "corroborated": corr, "retrieval": fired,
                       "answer": (got or {}).get("answer", "")[:120]})
    return {"subjects_with_sources": subjects_with_sources,
            "corroborated": corroborated, "retrieval_fired": retrieval_fired,
            "durable": durable, "detail": detail}


def main():
    real = run_arm(oracle=False)
    oracle = run_arm(oracle=True)

    print(json.dumps({
        "REAL": {k: v for k, v in real.items() if k != "detail"},
        "ORACLE": {k: v for k, v in oracle.items() if k != "detail"},
        "O1_corroborated_oracle": oracle["corroborated"],
        "O1_pass": oracle["corroborated"] >= 5,
        "O2_retrieval_oracle": oracle["retrieval_fired"],
        "O2_pass": oracle["retrieval_fired"] >= 3,
        "O3_delta_vs_real": oracle["corroborated"] - real["corroborated"],
        "O3_pass": (oracle["corroborated"] - real["corroborated"]) >= 3,
    }, indent=1))

    print("--- oracle per subject ---")
    for d in oracle["detail"]:
        print("%-15s srcs=%d durable=%d corr=%-5s retrieval=%-5s"
              % (d["subject"], d["sources"], d["durable"], d["corroborated"],
                 d["retrieval"]))
        if d["answer"]:
            print("    ->", d["answer"])


if __name__ == "__main__":
    main()
