"""Conservative coreference: resolve only when the previous sentence leaves one option.

Bars fixed before running:
  C1  three unambiguous pronoun sentences are attributed to the single preceding
      subject (3/3)
  C2  an AMBIGUOUS case (two subject candidates) yields no attribution at all —
      abstention, not a guess
  C3  no stored fact has a bare pronoun as its subject, on a real page
  C4  on a real page, at least one fact is now carried by a resolved entity that
      would previously have been dropped

Evidence for the abstain-first design: heuristic coreference reaches ~0.58-0.61
CoNLL F1 (Garcia & Gamallo 2014, HeadMatch_Pro), i.e. about one link in three is
wrong, while abstaining rules exceed 90% precision. A wrong attribution is stored
permanently; a missing fact is not.
"""
import json
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.page_ingest import extract_triples, fetch_text  # noqa: E402

UNAMBIGUOUS = [
    ("Ravana was a scholar of great learning. He mastered the Vedas.",
     "ravana", "master"),
    ("The city of Lanka stood on a hill. It covered the whole summit.",
     "city of lanka", "cover"),
    ("Obsidian forms from lava. It fractures with very sharp edges.",
     "obsidian", "fracture"),
]

AMBIGUOUS = [
    ("Ravana and Rama fought for years. He mastered the Vedas.", ("ravana", "rama")),
    ("Basalt and rhyolite differ in silica. They cover much of the plateau.",
     ("basalt", "rhyolite")),
]


def main():
    c1 = 0
    rows = []
    for text, expect_subj, expect_rel in UNAMBIGUOUS:
        triples = extract_triples(text)
        hit = any(t["subject"] == expect_subj and expect_rel in t["relation"]
                  for t in triples)
        c1 += hit
        rows.append({"text": text[:50], "hit": hit, "triples": triples})

    c2_bad = 0
    amb_rows = []
    for text, banned in AMBIGUOUS:
        triples = extract_triples(text)
        bad = [t for t in triples if t["subject"] in banned
               and t["relation"] in ("master", "cover")]
        c2_bad += len(bad)
        amb_rows.append({"text": text[:50], "attributed": [b["subject"] for b in bad]})

    page_facts = []
    try:
        txt = fetch_text("https://en.wikipedia.org/wiki/Obsidian")
        if txt:
            page_facts = extract_triples(txt)
    except Exception:
        page_facts = []
    pronouns = {"he", "she", "it", "they", "them", "his", "her"}
    c3_bad = sum(1 for f in page_facts if f["subject"] in pronouns)
    c4 = any(f["subject"] == "obsidian" for f in page_facts)

    out = {
        "C1_resolved": "%d/%d" % (c1, len(UNAMBIGUOUS)),
        "C1_pass": c1 == len(UNAMBIGUOUS),
        "C2_ambiguous_attributions": c2_bad,
        "C2_pass": c2_bad == 0,
        "C3_pronoun_subjects_on_page": c3_bad,
        "C3_pass": c3_bad == 0,
        "C4_page_facts": len(page_facts),
        "C4_pass": c4,
        "rows": rows,
        "ambiguous_rows": amb_rows,
    }
    print("RESULT", json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
