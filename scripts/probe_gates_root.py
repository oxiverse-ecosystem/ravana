"""Where does the gates FAIL actually come from?

Root cause first, mechanism second. Three candidates, and the probe must separate them:

  A. the MEASUREMENT: probe_gates_paired reconstructs each labelled target by prefix-
     matching into props_dep.jsonl ("cand.lower().startswith(tgt.lower()[:40])"). If that
     picks a different entry, the gate sees a target the labeller never judged.
  B. the LABELS: 408 hand labels; if the false keeps are ambiguous rather than wrong,
     the 0.80 bar is measuring something the data does not pin down.
  C. the MECHANISM: the gates raise precision 0.674 -> 0.715 and stop there.

Declared bars:
  R1 diagnostic: report expansion rate and precision for expanded vs unexpanded rows.
     A gap > 0.10 means the probe is measuring its own reconstruction.
  R2 a new signal must show >= 2x false-positive lift on the DEV half to be adopted.
  R3 on the held-out TEST half: precision of kept >= 0.80 with recall >= 0.30.
  R4 no existing threshold is changed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.candidate_gates import apply_gates, head_noun  # noqa: E402

TOK = re.compile(r"[a-z][a-z'-]+")
SUBJECT_STOP = {"it", "they", "he", "she", "this", "that", "these", "those", "there"}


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
        for r, y in zip(rows, labels):
            out.append((r[0], r[1], r[2], y))
    return out


def main():
    counts = Counter()
    for rel in ("data/corpora/grounded_descriptions.txt",
                "data/corpora/gutenberg_descriptions.txt"):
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
        index[(e["subject"].lower(), e["relation"])].append(e["target"])
        frame[e["relation"]] += 1

    rows = []
    for subj, rel, tgt, y in load_labelled():
        full, expanded = tgt, False
        for cand in index.get((subj.lower(), rel), []):
            if cand.lower().startswith(tgt.lower()[:40]):
                full, expanded = cand, cand != tgt
                break
        why = apply_gates(subj, rel, full, known, frame.get(rel, 1))
        toks = TOK.findall(full.lower())
        rows.append({
            "subject": subj, "relation": rel, "target": full, "label": y,
            "expanded": expanded, "gated": bool(why), "reason": why or "",
            "tokens": toks,
            "ungrounded": sum(1 for t in toks if t not in known),
            "head": head_noun(full),
            "subj_echo": any(t in TOK.findall(subj.lower()) for t in toks),
            "has_digit": any(ch.isdigit() for ch in full),
            "n_tokens": len(toks),
            "single": len(toks) == 1,
        })

    # ---- R1: is the probe measuring its own reconstruction? --------------------
    exp = [r for r in rows if r["expanded"]]
    unexp = [r for r in rows if not r["expanded"]]
    def prec(rs):
        return round(sum(r["label"] for r in rs) / len(rs), 3) if rs else None
    r1 = {"n_expanded": len(exp), "precision_expanded": prec(exp),
          "n_unexpanded": len(unexp), "precision_unexpanded": prec(unexp)}

    kept = [r for r in rows if not r["gated"]]

    # dev / test split, deterministic and independent of the label
    dev = [r for i, r in enumerate(kept) if i % 2 == 0]
    test = [r for i, r in enumerate(kept) if i % 2 == 1]

    # ---- R2: which feature lifts false positives on DEV? ----------------------
    def lift(rs, pred):
        sub = [r for r in rs if pred(r)]
        if not sub:
            return None
        fp = sum(1 for r in sub if not r["label"]) / len(sub)
        base_fp = sum(1 for r in rs if not r["label"]) / len(rs)
        return {"n": len(sub), "fp_rate": round(fp, 3),
                "lift": round(fp / max(base_fp, 1e-9), 2)}

    base_fp = sum(1 for r in dev if not r["label"]) / max(len(dev), 1)
    candidates = {
        "ungrounded_any": lambda r: r["ungrounded"] >= 1,
        "ungrounded_all": lambda r: r["ungrounded"] == len(r["tokens"]) and r["tokens"],
        "subj_echo": lambda r: r["subj_echo"],
        "has_digit": lambda r: r["has_digit"],
        "single_token": lambda r: r["single"],
        "long_target": lambda r: r["n_tokens"] >= 7,
        "head_not_known": lambda r: r["head"] not in known,
    }
    dev_report = {k: lift(dev, f) for k, f in candidates.items()}
    adopt = [k for k, v in dev_report.items() if v and v["lift"] >= 2.0 and v["n"] >= 10]

    def extra(r):
        if "ungrounded_any" in adopt and r["ungrounded"] >= 1:
            return "new:ungrounded"
        if "head_not_known" in adopt and r["head"] not in known:
            return "new:head_not_known"
        if "subj_echo" in adopt and r["subj_echo"]:
            return "new:subj_echo"
        if "has_digit" in adopt and r["has_digit"]:
            return "new:has_digit"
        if "single_token" in adopt and r["single"]:
            return "new:single_token"
        if "long_target" in adopt and r["n_tokens"] >= 7:
            return "new:long_target"
        return ""

    te_kept = [r for r in test if not extra(r)]
    te_dropped = [r for r in test if extra(r)]
    p_test = sum(r["label"] for r in te_kept) / max(len(te_kept), 1)
    recall = sum(r["label"] for r in te_kept) / max(sum(r["label"] for r in test), 1)
    z = 1.96
    n = len(te_kept)
    lo = (p_test + z * z / (2 * n) - z * math.sqrt(p_test * (1 - p_test) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    hi = (p_test + z * z / (2 * n) + z * math.sqrt(p_test * (1 - p_test) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    p_dev = sum(r["label"] for r in [r for r in dev if not extra(r)]) / max(len([r for r in dev if not extra(r)]), 1)

    print(json.dumps({
        "R1_measurement": r1,
        "R1_verdict": "probe reconstruction IS material" if abs((r1["precision_expanded"] or 0) - (r1["precision_unexpanded"] or 0)) > 0.10 else "reconstruction not the driver",
        "kept_n": len(kept), "kept_precision_now": round(sum(r["label"] for r in kept) / max(len(kept), 1), 3),
        "base_fp_dev": round(base_fp, 3),
        "dev_features": dev_report,
        "adopted": adopt,
        "dev_precision_after": round(p_dev, 3),
        "TEST_n_kept": len(te_kept), "TEST_n_dropped": len(te_dropped),
        "TEST_precision": round(p_test, 3), "TEST_CI": [round(lo, 3), round(hi, 3)],
        "TEST_recall": round(recall, 3),
        "R3_pass": p_test >= 0.80 and recall >= 0.30,
        "dropped_by_new": dict(Counter(extra(r) for r in test if extra(r))),
        "error_profile_false_kept": dict(Counter(r["reason"] or "kept" for r in kept if not r["label"])),
        "relations_false_kept": dict(Counter(r["relation"] for r in kept if not r["label"]).most_common(8)),
    }, indent=1))


if __name__ == "__main__":
    main()
