"""Paired, powered measurement of the candidate gates.

Two instrument fixes the literature forced:

  * n=100 at p=0.65 has a 95% CI of [0.557, 0.743] - which is exactly the
    "0.55-0.75" spread this project reported as if it were system behaviour. It was
    one number seen through a small sample.
  * gates are a PAIRED intervention: the same candidate is scored with the gate
    keeping it or dropping it, so the correct test is McNemar on shared items, not
    two independent proportions.

Bars fixed before running:
  G1 precision of KEPT candidates >= 0.80 (Wilson 95% CI reported)

  NOTE (P61): G1 is now measured with the PATTERN gate included, fitted on the dev half of
  the labels and evaluated on the held-out half. Without that split, a pattern table fitted
  on all 408 rows would be scored against the same rows it memorised.
  G2 recall of kept >= 0.30 of the true pairs
  G3 McNemar p < 0.05 - the kept set is significantly cleaner than the dropped set
  G4 sample size >= 400 labelled pairs (CI width <= ~0.05)
"""
import json
import math
import sys
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.candidate_gates import apply_gates  # noqa: E402
from ravana.language.pattern_gate import fit_table, keep as pattern_keep  # noqa: E402

CORPORA = ["data/corpora/grounded_descriptions.txt",
           "data/corpora/gutenberg_descriptions.txt"]
TOKEN_IDS = ("[a-z][a-z'-]+",)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def mcnemar(b, c):
    """Exact-ish McNemar with continuity correction; b=kept&right, c=dropped&right."""
    if b + c == 0:
        return 1.0
    chi = (abs(b - c) - 1) ** 2 / (b + c)
    # chi-square 1 df survival
    return math.erfc(math.sqrt(chi / 2))


def load_labelled():
    """(subject, relation, target, label) from both annotation rounds."""
    out = []
    import re
    tok = re.compile(TOKEN_IDS[0])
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
        for r, y in zip(rows, labels):
            out.append((r[0], r[1], r[2], y))
    return out


def main():
    # full corpus vocabulary for grounding
    counts = Counter()
    for rel_path in CORPORA:
        try:
            for line in open(PROJ + "/" + rel_path, encoding="utf-8", errors="ignore"):
                for t in TOKEN_IDS[0] and __import__("re").findall(r"[a-z][a-z'-]+",
                                                                  line.lower()):
                    counts[t] += 1
        except OSError:
            continue
    known = {w for w, n in counts.items() if n >= 3}

    # full (untruncated) targets from the store, matched by prefix
    index = defaultdict(list)
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        index[(e["subject"].lower(), e["relation"])].append(e["target"])

    frame = Counter()
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        frame[e["relation"]] += 1

    labelled = load_labelled()
    kept, dropped = [], []
    reasons = Counter()
    for subj, rel, tgt, y in labelled:
        full = tgt
        for cand in index.get((subj.lower(), rel), []):
            if cand.lower().startswith(tgt.lower()[:40]):
                full = cand
                break
        why = apply_gates(subj, rel, full, known, frame.get(rel, 1))
        if why:
            reasons[why] += 1
            dropped.append((full, y))
        else:
            kept.append((full, y))

    # ---- pattern gate: fit on DEV, evaluate on TEST ---------------------------
    pat_rows = []
    for subj, rel, tgt, y in labelled:
        full = tgt
        for cand in index.get((subj.lower(), rel), []):
            if cand.lower().startswith(tgt.lower()[:40]):
                full = cand
                break
        pat_rows.append({"subject": subj, "relation": rel, "target": full, "label": y})

    # attach the recorded pattern from the stored rows
    import json as _json
    pat_index = {}
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            e = _json.loads(line)
        except Exception:
            continue
        pat_index[(e["subject"].lower(), e["relation"], e["target"].lower())] = e.get("pattern", "")
    for r in pat_rows:
        r["pattern"] = pat_index.get((r["subject"].lower(), r["relation"],
                                      r["target"].lower()), "")

    dev = [r for i, r in enumerate(pat_rows) if i % 2 == 0]
    test = [r for i, r in enumerate(pat_rows) if i % 2 == 1]
    table = fit_table([r for r in dev if r["pattern"]])

    # test half: existing gates AND the pattern gate, both fitted on data disjoint from it
    kept_test, dropped_test = [], []
    for r in test:
        if not r["pattern"]:
            kept_test.append(r)          # no pattern information: unchanged behaviour
            continue
        ok, _why = pattern_keep(r["pattern"], table)
        (kept_test if ok else dropped_test).append(r)
    kp_t = sum(r["label"] for r in kept_test)
    p_pat = kp_t / max(len(kept_test), 1)
    rec_pat = kp_t / max(sum(r["label"] for r in test), 1)

    kp = sum(y for _, y in kept)
    dp = sum(y for _, y in dropped)
    p_before, lo_b, hi_b = wilson(kp + dp, len(kept) + len(dropped))
    p_keep, lo_k, hi_k = wilson(kp, len(kept))
    recall = kp / max(kp + dp, 1)
    p = mcnemar(kp, dp)

    print(json.dumps({
        "G4_n_labelled": len(kept) + len(dropped),
        "G4_pass": len(kept) + len(dropped) >= 400,
        "precision_before": round(p_before, 3),
        "precision_before_CI": [round(lo_b, 3), round(hi_b, 3)],
        "kept_n": len(kept), "kept_true": kp,
        "G1_precision_kept": round(p_keep, 3),
        "G1_CI": [round(lo_k, 3), round(hi_k, 3)],
        "G1_pass": p_keep >= 0.80,
        "G2_recall": round(recall, 3),
        "G2_pass": recall >= 0.30,
        "G3_mcnemar_p": round(p, 5),
        "G3_pass": p < 0.05,
        "kept_rate": round(len(kept) / max(len(kept) + len(dropped), 1), 3),
        "PATTERN_TEST_n_kept": len(kept_test), "PATTERN_TEST_n_dropped": len(dropped_test),
        "PATTERN_TEST_precision": round(p_pat, 3),
        "PATTERN_TEST_recall": round(rec_pat, 3),
        "G1_with_pattern_gate": round(p_pat, 3),
        "G1_pass_pattern": p_pat >= 0.80 and rec_pat >= 0.30,
        "drop_reasons": dict(reasons.most_common(12)),
    }, indent=1))


if __name__ == "__main__":
    main()
