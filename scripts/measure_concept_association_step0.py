"""Task 5 step-0: does a stronger association measure beat plain PMI?

Preregistered in docs/investigations/CONCEPT_INDUCTION_TRIAL.md (commit
dc9a76f) before this script was run. Identical held-out split to the
scoping measurement (POS_INDUCTION_TRIAL.md § Task 5 scoping): tracked
files, module sequencing, test = every 10th sequence, window ±5,
instance-weighted recall@10.

Primary endpoint: NPMI-min5, all-corpus (md+py), full train pool.
Pass iff recall@10 >= 0.066 (3x scoping PMI@full 0.0220).
Secondaries: PPMI-min5 (all), NPMI/PPMI prose-only, PMI anchors,
NPMI-all learning curve. No other variants are computed.
"""
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "ravana", "src"))

from ravana.language.frequent_frames import split_sequences  # noqa: E402

WINDOW = 5
TOPK = 10
MIN_COUNT = 5
PASS_BAR = 0.066
FRACTIONS = [0.01, 0.05, 0.20, 0.50, 1.00]


def tracked_files(suffixes, roots):
    out = subprocess.run(
        ["git", "-C", REPO, "ls-files", "-z"] + roots,
        capture_output=True, text=True, check=True,
    ).stdout
    return sorted(f for f in out.split("\0") if f.endswith(suffixes))


def load_variant(name):
    if name == "all":
        files = tracked_files((".md", ".py"), ["docs", "ravana/src"])
    else:  # prose
        files = tracked_files((".md",), ["docs"])
    seqs = []
    for rel in files:
        text = open(os.path.join(REPO, rel), encoding="utf-8",
                    errors="replace").read()
        seqs.extend(split_sequences(text))
    test = [s for i, s in enumerate(seqs) if i % 10 == 9]
    pool = [s for i, s in enumerate(seqs) if i % 10 != 9]
    return files, pool, test


def window_pairs(seq):
    for i, w in enumerate(seq):
        lo, hi = max(0, i - WINDOW), min(len(seq), i + WINDOW + 1)
        for j in range(lo, hi):
            if j != i:
                yield w, seq[j]


class Counts:
    """Pair counts over a training sequence list (definitions as scoping)."""

    def __init__(self, seqs):
        self.pairs = defaultdict(Counter)
        self.word_counts = Counter()
        self.context_counts = Counter()
        self.total = 0
        for s in seqs:
            for a, b in window_pairs(s):
                self.pairs[a][b] += 1
                self.word_counts[a] += 1
                self.context_counts[b] += 1
                self.total += 1

    def topk(self, measure):
        out = {}
        total = self.total
        for w, ctxs in self.pairs.items():
            pw = self.word_counts[w] / total
            scored = []
            for c, n in ctxs.items():
                if measure != "pmi" and n < MIN_COUNT:
                    continue
                pxy = n / total
                pmi = math.log2(pxy / (pw * (self.context_counts[c] / total)))
                if measure == "pmi":
                    score = pmi
                elif measure == "ppmi":
                    score = pmi if pmi > 0 else 0.0
                    if score <= 0:
                        continue
                else:  # npmi
                    denom = -math.log2(pxy)
                    score = pmi / denom if denom > 0 else 0.0
                scored.append((-score, c))
            scored.sort()
            out[w] = {c for _, c in scored[:TOPK]}
        return out


def evaluate(topk, test_pairs):
    total = sum(test_pairs.values())
    hits = sum(n for (a, b), n in test_pairs.items() if b in topk.get(a, ()))
    covered = sum(n for (a, b), n in test_pairs.items() if topk.get(a))
    recall = hits / total if total else 0.0
    coverage = covered / total if total else 0.0
    return recall, coverage


def main():
    results = {}
    for variant in ("all", "prose"):
        files, pool, test = load_variant(variant)
        test_pairs = Counter()
        for s in test:
            test_pairs.update(window_pairs(s))
        print("variant=%s: %d files, %d train seqs, %d test seqs, "
              "%d test pair instances"
              % (variant, len(files), len(pool), len(test),
                 sum(test_pairs.values())))
        counts = Counts(pool)
        for measure in ("pmi", "ppmi", "npmi"):
            topk = counts.topk(measure)
            recall, cov = evaluate(topk, test_pairs)
            results[(variant, measure, 1.0)] = recall
            print("  %-5s full: recall@10=%.4f pair-coverage=%.4f"
                  % (measure, recall, cov))
        if variant == "all":
            print("learning curve (npmi, all):")
            for frac in FRACTIONS[:-1]:
                sub = pool[:max(1, int(len(pool) * frac))]
                c2 = Counts(sub)
                recall, cov = evaluate(c2.topk("npmi"), test_pairs)
                results[(variant, "npmi", frac)] = recall
                print("  frac=%.2f train_tokens=%d recall@10=%.4f "
                      "pair-coverage=%.4f"
                      % (frac, sum(len(s) for s in sub), recall, cov))
            for frac in FRACTIONS[:-1]:
                print("  curve frac=%.2f recall@10=%.4f"
                      % (frac, results[(variant, "npmi", frac)]))

    primary = results[("all", "npmi", 1.0)]
    passed = primary >= PASS_BAR
    print("\nPRIMARY (npmi-min5, all, full): recall@10=%.4f vs bar %.3f -> %s"
          % (primary, PASS_BAR, "PASS" if passed else "FAIL"))
    print("anchors: pmi(all)=%.4f pmi(prose)=%.4f ppmi(all)=%.4f "
          "npmi(prose)=%.4f ppmi(prose)=%.4f"
          % (results[("all", "pmi", 1.0)], results[("prose", "pmi", 1.0)],
             results[("all", "ppmi", 1.0)], results[("prose", "npmi", 1.0)],
             results[("prose", "ppmi", 1.0)]))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
