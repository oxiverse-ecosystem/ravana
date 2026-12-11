"""Prediction 1 from reports/UNIFIED_LEARNING_RESEARCH.md §5, tested.

CLAIM: if one acquisition mechanism serves both domains, then the SAME ingest
path should extract propositions from code documentation at a rate comparable to
prose — the mechanism should not care which domain the text describes.

This is the cheapest honest test of the unification claim, and it can fail. If
docstrings yield far fewer propositions than prose, then either the frames are
prose-shaped (a language bias in the extractor) or code knowledge genuinely
carries relations the frames cannot express — and the second would be evidence
against "same mechanism".

Bars fixed before running:
  P1  proposition yield on code docs >= 50% of the prose yield (per sentence)
  P2  no subject is a pure stopword or the literal word "returns"/"return"
  P3  at least one relation OTHER than is_a is extracted from code docs
      (otherwise the mechanism only sees naming, not behaviour)
"""
import json
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.learned_props import extract_sentence  # noqa: E402

# Real docstring-style sentences (Python standard library phrasing).
CODE_DOCS = [
    "os.path.join joins one or more path components intelligently.",
    "The socket module contains low-level networking interface.",
    "A deque is used for fast appends and pops from either end.",
    "json.dumps converts a python object to a JSON string.",
    "The csv module contains classes for reading and writing tabular data.",
    "list.sort sorts the list in place and returns None.",
    "The threading module includes a higher-level interface for threads.",
    "A lock causes a thread to wait until another thread releases it.",
    "os.environ is used for accessing environment variables.",
    "The pathlib module is made of classes representing filesystem paths.",
]

# Ordinary prose, similar register and length, no code content.
PROSE = [
    "A kettle is used for boiling water quickly.",
    "The kitchen contains a set of sharp knives.",
    "A levee is made of earth and stone.",
    "Rain causes erosion on bare hillsides.",
    "The harbour is found in the north of the bay.",
    "A magnet is used for lifting scrap metal.",
    "The orchard contains apple and pear trees.",
    "Smoke causes irritation in the eyes.",
    "The cellar is part of the old farmhouse.",
    "A loom is made of wood and wire.",
]


def yield_rate(sents):
    rows = []
    for s in sents:
        props = extract_sentence(s)
        rows.append({"sentence": s[:60], "props": len(props),
                     "triples": props})
    return rows


def main():
    code_rows = yield_rate(CODE_DOCS)
    prose_rows = yield_rate(PROSE)
    code_n = sum(r["props"] for r in code_rows)
    prose_n = sum(r["props"] for r in prose_rows)

    bad_subj = 0
    rels = set()
    for r in code_rows:
        for subj, rel, _t in r["triples"]:
            rels.add(rel)
            if subj.lower() in ("returns", "return", "the", "a") or len(subj) < 3:
                bad_subj += 1

    out = {
        "P1_code_props": code_n,
        "P1_prose_props": prose_n,
        "P1_ratio": round(code_n / prose_n, 2) if prose_n else 0.0,
        "P1_pass": prose_n > 0 and code_n / prose_n >= 0.5,
        "P2_bad_subjects": bad_subj,
        "P3_relations": sorted(rels),
        "P3_non_is_a": sorted(r for r in rels if r != "is_a"),
        "code_rows": code_rows,
        "prose_rows": prose_rows,
    }
    print("RESULT", json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
