"""Preregistered: does the PRODUCTION data path rank sentences above chance?

Protocol (same corpus, same protocol family as the verb-phrase probe):
  * 240 train / 60 test sentences from data/corpora/grounded_descriptions.txt
  * counts learned by CerebellarNgram.learn_chain over the TRAIN sentences only
    (this is exactly what engine boot does via _seed_cerebellar_from_text)
  * K=4 candidates per test item: gold + 3 same-vocabulary perturbations
  * scoring: counts_from_bigram_store -> pick_best

Bars, fixed before running:
  B1  top-1 > chance 0.25 with a 95% bootstrap CI excluding 0.25
  B2  top-1 >= 0.50 (usable as a production selector)

No engine is booted: CerebellarNgram is a plain class, so this cannot perturb
any other measurement (single-engine rule).
"""
import json
import random
import sys

import numpy as np

P = "C:/Users/Likhith/Documents/projects/ravana"
for p in (P, P + "/ravana/src", P + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.candidate_reranker import (  # noqa: E402
    counts_from_bigram_store, pick_best)
from ravana.language.cerebellar_ngram import CerebellarNgram  # noqa: E402

sentences = []
with open(P + "/data/corpora/grounded_descriptions.txt", encoding="utf-8") as fh:
    for line in fh:
        if "\t" not in line:
            continue
        c, d = line.rstrip("\n").split("\t", 1)
        ws = [w.lower().strip(".,!?").strip("'") for w in d.split() if len(w) >= 2]
        if len(ws) >= 4:
            sentences.append(" ".join(ws))
        if len(sentences) >= 300:
            break

rng = random.Random(0)
order = list(range(len(sentences)))
rng.shuffle(order)
train = [sentences[i] for i in order[:240]]
test = [sentences[i] for i in order[240:]]

# ---- production data path: learn transitions from TRAIN text only
cn = CerebellarNgram()
for s in train:
    cn.learn_chain([w for w in s.split()], successful=True)
counts = counts_from_bigram_store(getattr(cn, "bigram", {}))
print(f"train sentences {len(train)}  test {len(test)}  "
      f"bigram keys {len(cn.bigram)}  counts keys {len(counts)}")

vocab = sorted({w for s in sentences for w in s.split()})
prng = random.Random(7)


def perturb(s, k):
    ws = s.split()
    for _ in range(k):
        i = prng.randrange(len(ws))
        ws[i] = prng.choice(vocab)
    return " ".join(ws)


per_item, ranks = [], []
for s in test:
    cands = [s] + [perturb(s, 1) for _ in range(3)]
    prng.shuffle(cands)
    gold = cands.index(s)
    best = pick_best(cands, counts, vocab_size=max(1000, len(vocab) * 10))[0]
    bi = cands.index(best)
    per_item.append(1 if bi == gold else 0)
    ranks.append(bi)

n = len(test)
arr = np.array(per_item)
acc = float(arr.mean())
brng = np.random.default_rng(0)
boots = [float(arr[brng.integers(0, n, n)].mean()) for _ in range(2000)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print(json.dumps({
    "n": n, "top1": round(acc, 3),
    "ci95": [round(float(lo), 3), round(float(hi), 3)],
    "excludes_chance": bool(lo > 0.25),
    "B1": bool(lo > 0.25), "B2": bool(acc >= 0.50),
    "mean_gold_rank": round(sum(ranks) / n, 3),
}))
