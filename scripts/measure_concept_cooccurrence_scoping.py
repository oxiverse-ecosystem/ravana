"""Task 5 scoping: held-out co-occurrence predictability vs stream volume.

Measurement only (no learner code, no engine boot). Questions:
1. How well can plain within-window PMI associates from a training slice
   predict held-out co-occurrence (Recall@10), as training volume grows?
2. How does vocabulary/token coverage grow with volume — i.e. how much
   stream does it take before "concepts" could even be candidates?

Reference point: a clean store carries 322 concept labels
(docs/investigations/MEASUREMENT_HYGIENE_LEARNING_STATE.md). The seed
label set itself is built inside engine seeding paths and is not a pure
data list, so it is used here as a size reference, not extracted.

Deterministic: same tracked corpus/sequencing as the Task 4a falsifier;
test sequences are every 10th sequence (index % 10 == 9), never trained
on; training fractions are prefixes of the remaining sequence stream.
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
FRACTIONS = [0.01, 0.05, 0.20, 0.50, 1.00]


def tracked_corpus_files():
    out = subprocess.run(
        ["git", "-C", REPO, "ls-files", "-z", "docs", "ravana/src"],
        capture_output=True, text=True, check=True,
    ).stdout
    return sorted(
        f for f in out.split("\0") if f.endswith(".md") or f.endswith(".py")
    )


def window_pairs(seq):
    for i, w in enumerate(seq):
        lo, hi = max(0, i - WINDOW), min(len(seq), i + WINDOW + 1)
        for j in range(lo, hi):
            if j != i:
                yield w, seq[j]


def main():
    files = tracked_corpus_files()
    seqs = []
    for rel in files:
        text = open(os.path.join(REPO, rel), encoding="utf-8",
                    errors="replace").read()
        seqs.extend(split_sequences(text))
    test_seqs = [s for i, s in enumerate(seqs) if i % 10 == 9]
    pool = [s for i, s in enumerate(seqs) if i % 10 != 9]
    test_pairs = Counter()
    for s in test_seqs:
        test_pairs.update(window_pairs(s))
    test_token_total = sum(len(s) for s in test_seqs)
    print("corpus: %d files, %d sequences (%d test), %d tokens"
          % (len(files), len(seqs), len(test_seqs),
             sum(len(s) for s in seqs)))
    print("test pairs (window=+/-%d): %d instances, %d types"
          % (WINDOW, sum(test_pairs.values()), len(test_pairs)))

    print("\n%-9s %10s %8s %10s %10s %10s" % (
        "fraction", "train_tok", "types", "tok_cov", "pair_cov", "recall@10"))
    for frac in FRACTIONS:
        train = pool[:max(1, int(len(pool) * frac))]
        pair_counts = defaultdict(Counter)
        word_counts = Counter()
        context_counts = Counter()
        total_pairs = 0
        for s in train:
            for a, b in window_pairs(s):
                pair_counts[a][b] += 1
                word_counts[a] += 1
                context_counts[b] += 1
                total_pairs += 1
        # PMI associates per word (deterministic tie-break by word).
        topk = {}
        for w, ctxs in pair_counts.items():
            scored = []
            pw = word_counts[w] / total_pairs
            for c, n in ctxs.items():
                pmi = math.log2((n / total_pairs) / (pw * (context_counts[c] / total_pairs)))
                scored.append((-pmi, c))
            scored.sort()
            topk[w] = {c for _, c in scored[:TOPK]}
        train_types = set(word_counts)
        covered_tokens = sum(1 for s in test_seqs
                             for t in s if t in train_types)
        tok_cov = covered_tokens / test_token_total if test_token_total else 0.0
        pair_total = sum(test_pairs.values())
        pair_covered = sum(n for (a, b), n in test_pairs.items()
                           if a in train_types)
        pair_cov = pair_covered / pair_total if pair_total else 0.0
        hits = sum(n for (a, b), n in test_pairs.items()
                   if b in topk.get(a, ()))
        recall = hits / pair_total if pair_total else 0.0
        print("%-9.2f %10d %8d %10.4f %10.4f %10.4f" % (
            frac, sum(len(s) for s in train), len(train_types),
            tok_cov, pair_cov, recall))
    print("\nreference: clean-store seed inventory = 322 labels "
          "(MEASUREMENT_HYGIENE_LEARNING_STATE.md)")


if __name__ == "__main__":
    main()
