"""Measure the shipped reranker module on the same corpus/protocol as the probe.

Same 240/60 split, same K=4 candidate construction (gold + 3 same-vocabulary
perturbations), same chance level (0.25). This validates the MODULE that ships,
not just the inline experiment.
"""
import random
import sys

P = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, P)
sys.path.insert(0, P + "/ravana/src")

from ravana.chat.candidate_reranker import counts_from_sentences, pick_best  # noqa: E402

FUNC = set("""a an the is are was were be been being have has had do does did will
would could should may might shall can not no nor so if then than too very just
about also into over after before between through during because while which who
whom what when where why how all each every both few more most some any this that
these those it its they them their we our you your he she him her his i me my
myself am of to for with from at by as on in and but or""".split())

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

counts = counts_from_sentences(train)
pool = sorted({w for s in train for w in s.split() if w not in FUNC})
vocab = len(pool) + 2


def perturb(text):
    ws = text.split()
    idx = [i for i, w in enumerate(ws) if w not in FUNC]
    out = []
    if len(idx) >= 2:
        a, b = rng.sample(idx, 2)
        p = list(ws)
        p[a], p[b] = p[b], p[a]
        out.append(" ".join(p))
    if idx:
        i = rng.choice(idx)
        p = list(ws)
        p[i] = rng.choice(pool)
        out.append(" ".join(p))
    if idx:
        i = idx[-1]
        p = list(ws)
        w = p.pop(i)
        p.insert(0, w)
        out.append(" ".join(p))
    return out


hits = n = 0
for gold in test:
    cands = [gold] + perturb(gold)
    if len(cands) != 4:
        continue
    best, _ = pick_best(cands, counts, vocab_size=vocab)
    hits += int(best == gold)
    n += 1

print(f"n={n}  module top-1={hits/max(n,1):.3f}  chance=0.250 "
      f"| neural decoder measured earlier = 0.263")
print("PASS" if hits / max(n, 1) >= 0.50 else "FAIL")
