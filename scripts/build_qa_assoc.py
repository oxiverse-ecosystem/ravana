"""Learn a question->answer term association table from QA corpora, then test whether it lifts
gold-turn retrieval on LoCoMo cat-4.

Measured baseline (docs/ANALYSIS_CAT4.md): BM25 finds the gold turn @1 0.11, @5 0.19, @20 0.28, while the
best single sentence scores token F1 0.52 — so the retriever, not the answer formatter, is the bottleneck.

Method (no LLM, no hand-written synonyms):
  * for every (question, answer) pair in SQuAD and PersonaChat, count how often answer term `a` occurs in
    answers to questions containing term `q`;
  * keep associations by pointwise mutual information, so a frequent answer word that follows every
    question ("the", "one") carries no weight;
  * at query time expand the question with its top-`k` associated answer terms and add their BM25
    evidence with weight `lam`.

Everything is fit on external corpora; LoCoMo is only ever evaluated, never trained on.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

_ROOT = "C:/Users/Likhith/Documents/projects/ravana"
for p in (_ROOT, os.path.join(_ROOT, "ravana", "src")):
    sys.path.insert(0, p)

from ravana.chat.participant_recall import BM25, stem, toks  # noqa: E402

QA_DIR = os.path.join(_ROOT, "data", "corpora", "qa")
PC_DIR = os.path.join(_ROOT, "data", "corpora", "dialogue", "personachat.jsonl")
STOP = set("""the a an and or but if of to in on at for with from by as is are was were be been being it its
this that these those he she they them his her their i you we my your our what when where who why how
did do does has have had can could would will shall may might must not no yes""".split())


def content(text):
    return [stem(w) for w in re.findall(r"[a-z']+", (text or "").lower())
            if len(w) > 2 and w not in STOP]


def iter_squad(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return
    for art in d.get("data", []):
        for para in art.get("paragraphs", []):
            for qa in para.get("qas", []):
                q = qa.get("question") or ""
                answers = qa.get("answers") or []
                if answers:
                    yield q, answers[0].get("text") or ""
                elif qa.get("plausible_answers"):
                    yield q, qa["plausible_answers"][0].get("text") or ""


def iter_personachat(path):
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
        except Exception:
            continue
        hist = d.get("history") or d.get("text") or ""
        if not isinstance(hist, str):
            continue
        # "a: ... b: ..." turn pairs; treat each reply as the answer to the turn before it
        turns = [t.strip() for t in hist.split("\n") if ":" in t]
        for i in range(len(turns) - 1):
            yield turns[i].split(":", 1)[1], turns[i + 1].split(":", 1)[1]


def build(max_pairs=400000):
    co = defaultdict(Counter)      # q term -> counter of answer terms
    q_df = Counter()               # q term document frequency
    a_df = Counter()               # answer term frequency
    n_pairs = 0
    for path in (os.path.join(QA_DIR, "squad_train.json"),
                 os.path.join(QA_DIR, "squad_train_v2.json")):
        for q, a in iter_squad(path):
            qs, as_ = content(q), content(a)
            if not qs or not as_:
                continue
            for t in qs:
                co[t].update(as_)
                q_df[t] += 1
            for t in as_:
                a_df[t] += 1
            n_pairs += 1
            if n_pairs >= max_pairs:
                break
    pc = 0
    for q, a in iter_personachat(PC_DIR):
        qs, as_ = content(q), content(a)
        if not qs or not as_:
            continue
        for t in qs:
            co[t].update(as_)
            q_df[t] += 1
        for t in as_:
            a_df[t] += 1
        pc += 1
    total_q = max(sum(q_df.values()), 1)
    total_a = max(sum(a_df.values()), 1)
    # P(answer-term | question-term), NOT PMI. Measured: raw PMI ranked rare proper nouns first
    # ("counsel" -> sallet, richert, oppenheim) because a single co-occurrence of a rare answer term
    # yields a huge ratio — the classic sparse-PMI failure. Conditional probability with a support
    # floor ranks the terms that actually FOLLOW the question term across the corpus.
    pmi = {}
    for t, ctr in co.items():
        tot = sum(ctr.values())
        if tot < 5:
            continue
        best = []
        for a, c in ctr.items():
            if c < 5 or a_df[a] < 50:
                continue
            best.append((a, c / tot))
        best.sort(key=lambda x: -x[1])
        pmi[t] = best[:13]
    print(f"pairs: squad={n_pairs} personachat={pc} | q-terms with associations={len(pmi)}")
    return pmi


def load_eval():
    rows = [json.loads(l) for l in open(os.path.join(_ROOT, "scratch", "f0_replay2.jsonl"), encoding="utf-8")]
    conv = json.load(open(os.path.join(_ROOT, "data", "benchmarks", "locomo", "locomo10.json"),
                          encoding="utf-8"))[0]["conversation"]
    turns = []
    for i in range(1, 25):
        for t in (conv.get(f"session_{i}") or []):
            tx = t.get("text", "") or ""
            if tx:
                turns.append(tx)
    return rows, turns


def f1(pred, gold):
    p = content(pred)
    g = content(gold)
    if not p or not g:
        return 0.0
    ov = sum((Counter(p) & Counter(g)).values())
    if not ov:
        return 0.0
    prec, rec = ov / len(p), ov / len(g)
    return 2 * prec * rec / (prec + rec)


def evaluate(pmi, lam=0.6, kmax=8, cats=(4,), opt=None):
    rows, turns = load_eval()
    corpus = [[stem(w) for w in toks(t)] for t in turns]
    bm = BM25(corpus)
    miss = [r for r in rows if r.get("category") in cats and r["exact"] != 1.0]
    ranks_plain, ranks_exp = [], []
    for r in miss:
        gold = r["gold"]
        gold_i = max(range(len(turns)), key=lambda i: f1(turns[i], gold))
        q = [stem(w) for w in toks(r["question"])]
        plain = sorted(range(len(turns)), key=lambda i: -bm.score(q, i))
        # expansion: top associated terms, each as its own weighted term
        exp_terms = []
        for t in q:
            for a, w in (pmi.get(t) or []):
                if w > 0:
                    exp_terms.append((a, w))
        exp_terms.sort(key=lambda x: -x[1])
        exp_terms = exp_terms[:kmax]
        if opt is None:
            opt = lam
        # normalise the learned weights so `lam` is the actual strength of the expansion term
        # relative to one BM25 unit — the first version divided by 10 and the expansion was
        # numerically inert (identical ranks at every lam, which is how the bug was noticed)
        wmax = max((w for _, w in exp_terms), default=1.0) or 1.0
        scores = []
        for i in range(len(turns)):
            s = bm.score(q, i)
            for a, w in exp_terms:
                if a in corpus[i]:
                    s += opt * (w / wmax)
            scores.append(s)
        exp = sorted(range(len(turns)), key=lambda i: -scores[i])
        ranks_plain.append(plain.index(gold_i) + 1)
        ranks_exp.append(exp.index(gold_i) + 1)

    def hit(ranks, k):
        return sum(1 for x in ranks if x <= k) / len(ranks)

    print(f"cat={cats} n={len(miss)} lam={opt} k={kmax}")
    print(f"  BM25        @1 {hit(ranks_plain,1):.2f}  @5 {hit(ranks_plain,5):.2f}  "
          f"@10 {hit(ranks_plain,10):.2f}  @20 {hit(ranks_plain,20):.2f}")
    print(f"  BM25+expand @1 {hit(ranks_exp,1):.2f}  @5 {hit(ranks_exp,5):.2f}  "
          f"@10 {hit(ranks_exp,10):.2f}  @20 {hit(ranks_exp,20):.2f}")


if __name__ == "__main__":
    pmi = build()
    for lam in (0.3, 0.6, 1.2):
        evaluate(pmi, opt=lam)
