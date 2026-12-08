"""Task 5 step-1 probe: induced concepts vs the 322-label seed (Stage B).

Preregistered in docs/investigations/CONCEPT_INDUCTION_TRIAL.md § Step-1
as amended pre-run (degenerate ratio replaced before any numbers):
primary (both required, full train volume):
  P1 induced recall@10 on held-out pairs involving >=1 non-seed word >= 0.05
  P2 induced overall recall@10 >= 2x seed-restricted overall recall@10

Seed set: scripts/seed_concepts_dump.json (Stage A solo dump, verified
count=322; this script refuses to run on any other count).
Learner probe: online accumulation equivalents — within-window (±5)
pair counts over stream prefixes; concept profiles are NPMI associate
profiles (min count 5), open vocabulary. Same corpus/split as step-0
(all tracked md+py, test = every 10th sequence). No engine is booted.
"""
import json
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
FRACTIONS = [0.01, 0.05, 0.20, 0.50, 1.00]
P1_BAR = 0.05
P2_FACTOR = 2.0


def load_seed():
    path = os.path.join(REPO, "scripts", "seed_concepts_dump.json")
    data = json.load(open(path, encoding="utf-8"))
    if data["count"] != 322 or len(data["labels"]) != 322:
        raise SystemExit(
            "STOP: seed dump count=%s (expected verified 322); "
            "Stage B must not run on an unverified baseline"
            % data.get("count"))
    return set(data["labels"])


def load_corpus():
    out = subprocess.run(
        ["git", "-C", REPO, "ls-files", "-z", "docs", "ravana/src"],
        capture_output=True, text=True, check=True,
    ).stdout
    files = sorted(f for f in out.split("\0")
                   if f.endswith(".md") or f.endswith(".py"))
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

    def npmi_topk(self, allowed_targets=None, allowed_contexts=None):
        """NPMI-min5 top-10 associates; optional seed restrictions."""
        out = {}
        total = self.total
        for w, ctxs in self.pairs.items():
            if allowed_targets is not None and w not in allowed_targets:
                continue
            pw = self.word_counts[w] / total
            scored = []
            for c, n in ctxs.items():
                if n < MIN_COUNT:
                    continue
                if allowed_contexts is not None and c not in allowed_contexts:
                    continue
                pxy = n / total
                pmi = math.log2(pxy / (pw * (self.context_counts[c] / total)))
                denom = -math.log2(pxy)
                score = pmi / denom if denom > 0 else 0.0
                scored.append((-score, c))
            scored.sort()
            out[w] = {c for _, c in scored[:TOPK]}
        return out


def recall_on(pairs_subset, topk):
    total = sum(pairs_subset.values())
    if not total:
        return 0.0
    hits = sum(n for (a, b), n in pairs_subset.items()
               if b in topk.get(a, ()))
    return hits / total


def main():
    seed = load_seed()
    files, pool, test = load_corpus()
    test_pairs = Counter()
    for s in test:
        test_pairs.update(window_pairs(s))
    nonseed_pairs = Counter({
        k: v for k, v in test_pairs.items()
        if k[0] not in seed or k[1] not in seed
    })
    print("corpus: %d files; test pair instances=%d, non-seed-involving=%d "
          "(%.1f%%); seed types=%d"
          % (len(files), sum(test_pairs.values()),
             sum(nonseed_pairs.values()),
             100.0 * sum(nonseed_pairs.values()) / max(1, sum(test_pairs.values())),
             len(seed)))
    print("%-7s %9s %9s %10s %10s %9s" % (
        "frac", "induced", "seed-restr", "P1-nonseed", "types", "P2ratio"))
    primary = None
    for frac in FRACTIONS:
        sub = pool[:max(1, int(len(pool) * frac))]
        counts = Counts(sub)
        induced = counts.npmi_topk()
        seeded = counts.npmi_topk(allowed_targets=seed,
                                  allowed_contexts=seed)
        r_ind = recall_on(test_pairs, induced)
        r_seed = recall_on(test_pairs, seeded)
        p1 = recall_on(nonseed_pairs, induced)
        p1_seed = recall_on(nonseed_pairs, seeded)
        types = len(counts.word_counts)
        ratio = r_ind / r_seed if r_seed > 0 else float("inf")
        print("%-7.2f %9.4f %9.4f %10.4f %10d %9.2f"
              % (frac, r_ind, r_seed, p1, types, ratio))
        if frac == 1.00:
            primary = (p1, r_ind, r_seed, p1_seed)
    p1, r_ind, r_seed, p1_seed = primary
    print("\nsanity: seed-restricted recall on non-seed subset = %.4f "
          "(expected 0.0 by construction)" % p1_seed)
    p1_ok = p1 >= P1_BAR
    p2_ok = r_ind >= P2_FACTOR * r_seed
    print("P1 induced non-seed recall=%.4f vs bar %.2f -> %s"
          % (p1, P1_BAR, "PASS" if p1_ok else "FAIL"))
    print("P2 induced overall=%.4f vs %.1fx seed-restricted %.4f -> %s"
          % (r_ind, P2_FACTOR, r_seed, "PASS" if p2_ok else "FAIL"))
    passed = p1_ok and p2_ok
    print("VERDICT: %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
