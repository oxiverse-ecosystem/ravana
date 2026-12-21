"""Lexical retrieval baseline on LoCoMo, scored with RAVANA's own grader.

Why this exists: RAVANA's LoCoMo number looks tiny next to the published table
(gpt-4-turbo 51.6 F1). Two explanations are usually offered — "different metric"
and "different scale" — and neither is a measurement. A BM25 retriever over the
same turns, on the same questions, scored by the SAME `grade()`, separates them:

  * if BM25 scores far above RAVANA, the gap is the memory/retrieval mechanism,
    not the grader;
  * if BM25 scores about the same, the grader is the binding constraint and the
    published numbers are simply not comparable to this harness.

No engine, no LLM, no training: pure corpus statistics, ~seconds per run.

  uv run python scripts/baseline_lexical.py --convs 1 --topk 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)
if os.path.join(_PROJ, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(_PROJ, "scripts"))

from eval_longmem import grade  # noqa: E402

_TOK = re.compile(r"[a-z0-9']+")


def tokens(text: str) -> List[str]:
    return [w for w in _TOK.findall((text or "").lower()) if len(w) > 1]


class BM25:
    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.tok = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.df: Counter = Counter()
        for t in self.tok:
            self.df.update(set(t))
        self.n = max(1, len(docs))
        self.avgdl = sum(len(t) for t in self.tok) / self.n
        self.tf = [Counter(t) for t in self.tok]

    def idf(self, w: str) -> float:
        d = self.df.get(w, 0)
        return math.log(1.0 + (self.n - d + 0.5) / (d + 0.5))

    def score(self, q: List[str], i: int) -> float:
        tf, dl = self.tf[i], len(self.tok[i])
        s = 0.0
        for w in q:
            f = tf.get(w, 0)
            if not f:
                continue
            s += self.idf(w) * (f * (self.k1 + 1)) / (
                f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def top(self, q: List[str], k: int = 1) -> List[Tuple[float, int]]:
        scored = [(self.score(q, i), i) for i in range(self.n)]
        scored.sort(reverse=True)
        return scored[:k]


def build(conv: dict) -> Tuple[List[str], List[int], Dict[str, int]]:
    """All turns in order, session index per turn, and dia_id -> flat index.

    LoCoMo's `evidence` field names turns as "D<session>:<turn>", which is what
    makes an ORACLE run possible: hand the grader exactly the gold evidence and
    see whether the grader (not retrieval) is the limit.
    """
    turns, sess_idx, ids = [], [], {}
    n = 1
    while f"session_{n}" in conv:
        for j, turn in enumerate(conv[f"session_{n}"], 1):
            txt = turn.get("text", "")
            if not txt:
                continue
            ids[f"D{n}:{j}"] = len(turns)
            turns.append(f"{turn.get('speaker', '')}: {txt}")
            sess_idx.append(n)
        n += 1
    return turns, sess_idx, ids


def best_sentence(turn: str, q: List[str]) -> str:
    """Naive answer extraction: the sentence of the turn with most query terms."""
    parts = re.split(r"(?<=[.!?])\s+", turn)
    best, best_n = turn, -1
    for p in parts:
        n = len(set(tokens(p)) & set(q))
        if n > best_n:
            best, best_n = p, n
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--convs", type=int, default=1)
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--data", default=os.path.join(
        _PROJ, "data", "benchmarks_external", "locomo10.json"))
    ap.add_argument("--oracle", action="store_true",
                    help="feed the grader the gold evidence turn (ceiling test)")
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    per_cat: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"n": 0, "turn": 0.0, "sent": 0.0, "sent_f1": 0.0})
    for sample in data[:args.convs]:
        conv = sample["conversation"]
        turns, _, ids = build(conv)
        if not turns:
            continue
        bm = BM25(turns)
        for qa in sample["qa"]:
            q, gold = qa.get("question"), qa.get("answer")
            if q is None or gold is None:
                continue
            cat = str(qa.get("category"))
            qt = tokens(q)
            if args.oracle:
                _idx = [ids[e] for e in (qa.get("evidence") or []) if e in ids]
                if not _idx:
                    continue
                whole = " ".join(turns[i] for i in _idx)
            else:
                hits = bm.top(qt, args.topk)
                whole = turns[hits[0][1]] if hits else ""
            sent = best_sentence(whole, qt) if whole else ""
            e_turn, _ = grade(whole, gold)
            e_sent, f_sent = grade(sent, gold)
            rec = per_cat[cat]
            rec["n"] += 1
            rec["turn"] += e_turn
            rec["sent"] += e_sent
            rec["sent_f1"] += f_sent
    tot = {"n": 0, "turn": 0.0, "sent": 0.0, "sent_f1": 0.0}
    print(f"{'cat':>4} {'n':>4} {'whole-turn':>11} {'sentence':>9} {'F1':>7}")
    for cat in sorted(per_cat):
        r = per_cat[cat]
        n = max(1, int(r["n"]))
        for k in tot:
            tot[k] += r[k]
        print(f"{cat:>4} {int(r['n']):>4} {r['turn']/n:>11.3f} "
              f"{r['sent']/n:>9.3f} {r['sent_f1']/n:>7.3f}")
    n = max(1, int(tot["n"]))
    print(f"{'ALL':>4} {int(tot['n']):>4} {tot['turn']/n:>11.3f} "
          f"{tot['sent']/n:>9.3f} {tot['sent_f1']/n:>7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
