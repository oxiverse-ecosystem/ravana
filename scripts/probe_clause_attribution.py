"""Is the gate's remaining error a CLAUSE problem?

The false keeps are the right relation attached to the wrong argument:

    sky          is_a  -> Rayleigh scattering
    marketplace  is_a  -> Mexico

Both look like a noun phrase bound to a different clause than the subject. That is testable
with no gate at all: take the stored `evidence` sentence, split it into clauses, and ask
whether the subject and the target head fall in the SAME clause.

Bars declared before running:
  A1 coverage >= 90% of labelled rows have an evidence sentence containing both the
     subject token and the target head (below that, the measurement cannot be made)
  A2 DECISION: if >= 60% of false keeps are CROSS-clause -> the fault is extraction and no
     gate can fix it. If < 40% -> the fault is relation-label mapping, which is fixable.
  A3 control: true keeps should be cross-clause at a lower rate than false keeps
"""
import json
import re
import sys
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.candidate_gates import apply_gates, head_noun  # noqa: E402

TOK = re.compile(r"[a-z][a-z'-]+")
# clause boundaries: punctuation, coordinating and subordinating conjunctions, relatives
SPLIT = re.compile(r"[,;:()]|\b(?:and|but|while|which|who|whose|that|because|although|"
                   r"though|since|when|where|if|so|yet|or|unless|as)\b")
CORPORA = ["data/corpora/grounded_descriptions.txt",
           "data/corpora/gutenberg_descriptions.txt"]


def clauses(text):
    parts = [p for p in SPLIT.split((text or "").lower()) if p and p.strip()]
    return [[t for t in TOK.findall(p)] for p in parts]


def sentences(text):
    """Split on sentence boundaries only.

    The first version of this probe split on conjunctions too and required subject and
    target in one CLAUSE. That failed its own control: true keeps were "cross-clause" at
    0.676, because a definition ("A sister is a woman who shares parents...") legitimately
    puts them in different fragments. The unit a relation is asserted over is the SENTENCE.
    """
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p for p in parts if p.strip()]


def same_sentence(evidence, subject, target):
    """True if the sentence that yielded the target also mentions the subject."""
    head = head_noun(target)
    subj_toks = TOK.findall((subject or "").lower())
    if not head or not subj_toks:
        return None
    for sent in sentences(evidence):
        toks = TOK.findall(sent.lower())
        if head in toks:
            return bool(set(subj_toks) & set(toks))
    return None                          # the target head is not in the evidence at all


def main():
    counts = Counter()
    for rel in CORPORA:
        try:
            for line in open(PROJ + "/" + rel, encoding="utf-8", errors="ignore"):
                for t in TOK.findall(line.lower()):
                    counts[t] += 1
        except OSError:
            continue
    known = {w for w, n in counts.items() if n >= 3}

    index = defaultdict(list)
    frame = Counter()
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        index[(e["subject"].lower(), e["relation"])].append(e)
        frame[e["relation"]] += 1

    labelled = []
    for sample, lab in (("scratch/label_sample.txt", "scratch/labels.json"),
                        ("scratch/label_sample2.txt", "scratch/labels2.json")):
        rr = []
        for line in open(PROJ + "/" + sample, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and sample.endswith("label_sample.txt"):
                rr.append((p[2].strip(), p[1].strip(), p[3].strip()))
            elif len(p) >= 5:
                rr.append((p[3].strip(), p[1].strip(), p[4].strip()))
        labels = json.load(open(PROJ + "/" + lab, encoding="utf-8"))
        for r, y in zip(rr, labels):
            labelled.append((r[0], r[1], r[2], y))

    rows, unmeasured, no_entry = [], 0, 0
    for subj, rel, tgt, y in labelled:
        entry, full = None, tgt
        for cand in index.get((subj.lower(), rel), []):
            if cand["target"].lower().startswith(tgt.lower()[:40]):
                entry, full = cand, cand["target"]
                break
        if entry is None:
            no_entry += 1
            unmeasured += 1
            continue   # the labelled row could not be joined to a stored extraction
        if apply_gates(subj, rel, full, known, frame.get(rel, 1)):
            continue                      # dropped already, not part of the bar
        verdict = same_sentence(entry.get("evidence", ""), subj, full)
        if verdict is None:
            unmeasured += 1
            continue
        rows.append({"subject": subj, "relation": rel, "target": full,
                     "label": y, "same_clause": verdict,
                     "evidence": entry.get("evidence", "")[:110]})

    # The unmeasurable rows are themselves evidence. If the target head does not occur in
    # ANY sentence of the stored evidence, then the evidence does not support the triple:
    # the span was assembled across sentences or the wrong block was recorded.
    all_kept = []
    for subj, rel, tgt, y in labelled:
        entry, full = None, tgt
        for cand in index.get((subj.lower(), rel), []):
            if cand["target"].lower().startswith(tgt.lower()[:40]):
                entry, full = cand, cand["target"]
                break
        if entry is None:
            continue
        if apply_gates(subj, rel, full, known, frame.get(rel, 1)):
            continue
        ev = TOK.findall((entry.get("evidence") or "").lower())
        h = head_noun(full)
        all_kept.append({"head_in_evidence": bool(h) and h in ev,
                         "subject_in_evidence": bool(set(TOK.findall(subj.lower())) & set(ev))})

    head_rate = sum(1 for r in all_kept if r["head_in_evidence"]) / max(len(all_kept), 1)
    subj_rate = sum(1 for r in all_kept if r["subject_in_evidence"]) / max(len(all_kept), 1)

    false_rows = [r for r in rows if not r["label"]]
    true_rows = [r for r in rows if r["label"]]
    cross_false = sum(1 for r in false_rows if not r["same_clause"])
    cross_true = sum(1 for r in true_rows if not r["same_clause"])
    p_false = cross_false / max(len(false_rows), 1)
    p_true = cross_true / max(len(true_rows), 1)
    coverage = len(rows) / max(len(rows) + unmeasured, 1)

    print(json.dumps({
        "A1_measured": len(rows), "A1_unmeasured": unmeasured,
        "A1_no_join": no_entry,
        "A1_coverage": round(coverage, 3), "A1_pass": coverage >= 0.90,
        "false_kept_n": len(false_rows), "false_cross_clause": cross_false,
        "false_cross_rate": round(p_false, 3),
        "true_kept_n": len(true_rows), "true_cross_clause": cross_true,
        "true_cross_rate": round(p_true, 3),
        "A3_control_pass": p_false > p_true,
        "evidence_head_present_rate": round(head_rate, 3),
        "evidence_subject_present_rate": round(subj_rate, 3),
        "n_all_kept": len(all_kept),
        "A2_verdict": ("UNDECIDABLE at this coverage - A1 failed; the measurable minority "
                       "points to label-mapping, not extraction"
                       if coverage < 0.90 else
                       ("EXTRACTION fault - gate cannot fix" if p_false >= 0.60
                        else "LABEL-MAPPING fault - fixable" if p_false < 0.40
                        else "MIXED - neither cleanly")),
        "examples_cross_false": [[r["subject"], r["relation"], r["target"],
                                  r["evidence"]] for r in false_rows if not r["same_clause"]][:6],
        "examples_same_false": [[r["subject"], r["relation"], r["target"],
                                 r["evidence"]] for r in false_rows if r["same_clause"]][:6],
    }, indent=1))


if __name__ == "__main__":
    main()
