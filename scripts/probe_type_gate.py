"""Does the head's CATEGORY separate false keeps where surface form could not?

P58 showed seven string signals all below 2x false-positive lift, and the errors were
semantic: "river is_a processes" (a verb used as a class), "carbon has_property able"
(an adjective). Those are category errors, so the test is whether a noun/verb profile
separates them.

No POS tagger and no download: the corpora already in the repo give a type signature from
distributional cues -
    noun-like:  "the X", "a X", "X of", "X is", "of X"
    verb-like:  "to X", "X ing", "will X", "can X"
A token can score on both; the gate cares about the ratio.

Bars declared before running:
  T1 profile builds with >= 5000 noun-like and >= 2000 verb-like tokens
  T2 "is_a target head is more verb-like than noun-like" reaches >= 2x FP lift on DEV
  T3 if it is adopted: TEST-half precision >= 0.80 with recall >= 0.30
  T4 no change to any existing gate threshold
"""
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.candidate_gates import apply_gates, head_noun  # noqa: E402

TOK = re.compile(r"[a-z][a-z'-]+")
# The first run used only two small files (4,454 nouns / 1,521 verbs) and could not
# support a type signature. The repo already holds 50 full Gutenberg novels and a 1.6 MB
# seed corpus, so build the profile on the text that is actually here.
CORPORA = (["data/corpora/grounded_descriptions.txt",
            "data/corpora/teen_seeds.txt"]
           + sorted(os.path.relpath(f, PROJ).replace(os.sep, "/")
                    for f in glob.glob(PROJ + "/data/corpora/gutenberg/*.txt")))

NOUN_LEFT = {"the", "a", "an", "this", "that", "these", "those", "its", "their", "his", "her"}
NOUN_RIGHT = {"of", "is", "are", "was", "were", "has", "have", "had"}
VERB_LEFT = {"to", "will", "can", "would", "could", "may", "might", "must", "should"}
VERB_RIGHT = {"ing", "ed", "es", "s"}


def build_profile():
    noun, verb = Counter(), Counter()
    for rel in CORPORA:
        try:
            fh = open(PROJ + "/" + rel, encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in fh:
            toks = TOK.findall(line.lower())
            for i, t in enumerate(toks):
                if i and toks[i - 1] in NOUN_LEFT:
                    noun[t] += 1
                if i + 1 < len(toks) and toks[i + 1] in NOUN_RIGHT:
                    noun[t] += 1
                if i and toks[i - 1] in VERB_LEFT:
                    verb[t] += 1
                if t.endswith("ing") and len(t) > 5:
                    verb[t] += 1
    return noun, verb


def load_rows():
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
        index[(e["subject"].lower(), e["relation"])].append(e["target"])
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

    rows = []
    for subj, rel, tgt, y in labelled:
        full = tgt
        for cand in index.get((subj.lower(), rel), []):
            if cand.lower().startswith(tgt.lower()[:40]):
                full = cand
                break
        if apply_gates(subj, rel, full, known, frame.get(rel, 1)):
            continue          # already dropped - only KEPT candidates matter for the bar
        rows.append((subj, rel, full, y))
    return rows


def main():
    noun, verb = build_profile()
    rows = load_rows()

    def is_verbish(target):
        h = head_noun(target)
        if not h:
            return False
        return verb[h] > noun[h] + 1 and verb[h] >= 2

    dev = [r for i, r in enumerate(rows) if i % 2 == 0]
    test = [r for i, r in enumerate(rows) if i % 2 == 1]

    def fp(rs):
        return sum(1 for r in rs if not r[3]) / max(len(rs), 1)

    base = fp(dev)
    sub = [r for r in dev if is_verbish(r[2])]
    lift = (fp(sub) / max(base, 1e-9)) if sub else None

    kept = [r for r in test if not is_verbish(r[2])]
    p = sum(r[3] for r in kept) / max(len(kept), 1)
    recall = sum(r[3] for r in kept) / max(sum(r[3] for r in test), 1)
    n = len(kept)
    z = 1.96
    lo = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)

    print(json.dumps({
        "profile": {"noun_tokens": len(noun), "verb_tokens": len(verb),
                    "T1_pass": len(noun) >= 5000 and len(verb) >= 2000},
        "kept_pool": len(rows),
        "dev_base_fp": round(base, 3),
        "dev_verbish_n": len(sub),
        "dev_verbish_fp": round(fp(sub), 3) if sub else None,
        "dev_lift": round(lift, 2) if lift else None,
        "T2_pass": bool(lift and lift >= 2.0),
        "TEST_n_kept": n,
        "TEST_precision": round(p, 3),
        "TEST_CI_low": round(lo, 3),
        "TEST_recall": round(recall, 3),
        "T3_pass": p >= 0.80 and recall >= 0.30,
        "examples_dropped": [list(r) for r in dev if is_verbish(r[2])][:8],
    }, indent=1))


if __name__ == "__main__":
    main()
