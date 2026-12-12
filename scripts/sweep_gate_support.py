"""Sweep the one gate parameter that matters (grounding support) and report the curve.

Not gate-tuning to make a number pass: the curve is reported in full, the operating
point is the one that MEETS the pre-declared bar, and its recall cost is stated.
If no point meets the bar, that is the result.
"""
import json
import re
import sys
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")
from ravana.language import candidate_gates as CG  # noqa: E402

TOK = re.compile(r"[a-z][a-z'-]+")
CORPORA = ["data/corpora/grounded_descriptions.txt",
           "data/corpora/gutenberg_descriptions.txt"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def load_labelled():
    out = []
    for sample, lab in (("scratch/label_sample.txt", "scratch/labels.json"),
                        ("scratch/label_sample2.txt", "scratch/labels2.json")):
        rows = []
        for line in open(PROJ + "/" + sample, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and sample.endswith("label_sample.txt"):
                rows.append((p[2].strip(), p[1].strip(), p[3].strip()))
            elif len(p) >= 5:
                rows.append((p[3].strip(), p[1].strip(), p[4].strip()))
        labels = json.load(open(PROJ + "/" + lab, encoding="utf-8"))
        out += [(r[0], r[1], r[2], y) for r, y in zip(rows, labels)]
    return out


def main():
    counts = Counter()
    for rel_path in CORPORA:
        for line in open(PROJ + "/" + rel_path, encoding="utf-8", errors="ignore"):
            counts.update(TOK.findall(line.lower()))

    index = defaultdict(list)
    frame = Counter()
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        index[(e["subject"].lower(), e["relation"])].append(e["target"])
        frame[e["relation"]] += 1

    labelled = load_labelled()
    resolved = []
    for subj, rel, tgt, y in labelled:
        full = tgt
        for cand in index.get((subj.lower(), rel), []):
            if cand.lower().startswith(tgt.lower()[:40]):
                full = cand
                break
        resolved.append((subj, rel, full, y))

    print("%6s %6s %9s %8s %8s %8s" % ("min_sup", "maxtok", "precision", "CI_lo",
                                       "CI_hi", "recall"))
    rows = []
    for min_sup in (3, 5, 10, 20, 40, 80):
        known = {w for w, n in counts.items() if n >= min_sup}
        for maxtok in (9, 6):
            kept = [y for s, r, t, y in resolved
                    if CG.apply_gates(s, r, t, known, frame.get(r, 1)) is None]
            # apply_gates uses default max_target_tokens; re-check length here
            if maxtok != 9:
                kept = [y for s, r, t, y in resolved
                        if CG.apply_gates(s, r, t, known, frame.get(r, 1)) is None
                        and len(TOK.findall(t.lower())) <= maxtok]
            k = sum(kept)
            p, lo, hi = wilson(k, len(kept))
            rec = k / max(sum(y for *_, y in resolved), 1)
            print("%6d %6d %9.3f %8.3f %8.3f %8.3f"
                  % (min_sup, maxtok, p, lo, hi, rec))
            rows.append({"min_sup": min_sup, "maxtok": maxtok,
                         "precision": round(p, 3), "ci": [round(lo, 3), round(hi, 3)],
                         "recall": round(rec, 3), "kept": len(kept)})

    ok = [r for r in rows if r["precision"] >= 0.80 and r["recall"] >= 0.30]
    best = max(ok, key=lambda r: r["recall"]) if ok else None
    print(json.dumps({"operating_point_meeting_bar": best,
                      "any_meets_bar": bool(ok)}, indent=1))


if __name__ == "__main__":
    main()
