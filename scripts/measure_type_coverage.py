"""Acceptance harness for the type lexicon (docs/PLAN_EXTRACTOR_INGESTION.md S1/S3).

Reports the three numbers that decide whether an acquired lexicon is worth anything,
on held-out dialogues only:

  1. COVERAGE      -- fraction of held-out questions whose attribute gets typed;
  2. AGREEMENT     -- of those, the fraction where the GOLD-bearing clause carries the
                      demanded type (WordNet parity baseline: 87.3%);
  3. SELECTION     -- does fail-open type admissibility move BM25 top-1 (baseline
                      72/560 at the 12-token cap)?

A lexicon that raises (2) but not (3) is not a win -- that was already measured for
WordNet, and the plan says so explicitly. This harness exists so no future change can
claim coverage as progress.

Usage:
    uv run python scripts/measure_type_coverage.py [--lexicon weights/type_lexicon.json]
                                                   [--convs 5,6,7,8,9] [--max-tok 12]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "ravana", "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOP = set("""a an the of and or to in on at for with from by that which who whom is are
was were be been being it its this these those as such may can one ones what who how
which where when why did does do has have had will would should could there here i me my
we our you your he she they them""".split())
VERBS = {"be", "is", "are", "was", "were", "am", "have", "has", "had", "love", "like",
         "enjoy", "paint", "camp", "hike", "run", "read", "work", "study", "adopt",
         "move", "live", "plan", "want", "collect", "go", "make", "take", "feel",
         "think", "know", "visit", "travel", "join", "attend", "play", "eat", "see"}


def words(text):
    out = []
    for w in re.findall(r"[a-z']+", (text or "").lower()):
        w = w.strip("'")
        if w.endswith("'s"):
            w = w[:-2]
        if w and w not in STOP and len(w) > 2:
            out.append(w)
    return out


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 3:
            return w[: -len(suf)]
    return w


class BM25:
    def __init__(self, docs, k1=1.4, b=0.6):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = max(len(docs), 1)
        self.avgdl = (sum(len(d) for d in docs) / self.N) or 1.0
        df = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        import math
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, q, i):
        doc = self.docs[i]
        dl = max(len(doc), 1)
        tf = {}
        for t in doc:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in q:
            if t in tf:
                s += self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (
                    tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", default=os.path.join(ROOT, "weights", "type_lexicon.json"))
    ap.add_argument("--locomo", default=os.path.join(
        ROOT, "data", "benchmarks_external", "locomo10.json"))
    ap.add_argument("--convs", default="5,6,7,8,9")
    ap.add_argument("--max-tok", type=int, default=12)
    args = ap.parse_args()

    from ravana.chat.type_lexicon import TypeLexicon
    lex = TypeLexicon.load(args.lexicon)
    if not lex.members:
        print(f"NO LEXICON at {args.lexicon} -- run scripts/ingest_conceptnet.py first")
        return 2
    print(f"lexicon: {args.lexicon}  entries={len(lex.members):,}")

    data = json.load(open(args.locomo, encoding="utf-8"))
    convs = [int(x) for x in args.convs.split(",")]
    n_q = typed_q = agree = bm_hits = ad_hits = 0
    for si in convs:
        s = data[si]
        conv, utts, n, spk = s["conversation"], [], 1, set()
        while f"session_{n}" in conv:
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    o = t.get("speaker", "").lower()
                    utts.append((o, t["text"], n))
                    spk.add(o)
            n += 1
        recs = []
        for o, txt, sess in utts:
            for piece in [txt] + [p.strip() for p in re.split(
                    r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", txt) if p and p.strip()]:
                t = words(piece)
                if not (3 <= len(t) <= args.max_tok):
                    continue
                types = [lex.type_of(w) for w in t]
                recs.append({"owner": o, "text": piece, "tk": t,
                             "st": [stem(w) for w in t], "types": types})
        for q in s["qa"]:
            if q.get("category") not in (1, 4) or q.get("answer") is None:
                continue
            low = q["question"].lower()
            owner = next((x for x in sorted(spk) if re.search(rf"\b{x}\b", low)), "")
            if not owner:
                continue
            pool = [r for r in recs if r["owner"] == owner]
            if not pool:
                continue
            gold = str(q["answer"]).lower().strip()
            qs = [stem(w) for w in words(q["question"]) if w != owner]
            qclasses = lex.question_classes(q["question"])
            bm = BM25([r["st"] for r in pool])
            base = [bm.score(qs, i) for i in range(len(pool))]
            n_q += 1
            ib = int(max(range(len(pool)), key=lambda i: base[i]))
            if gold and gold in pool[ib]["text"].lower():
                bm_hits += 1
            if qclasses:
                typed_q += 1
                keep = [i for i, r in enumerate(pool)
                        if lex.admissible([t for t in r["types"] if t], qclasses)]
                ia = int(max(keep, key=lambda i: base[i])) if keep else ib
                if gold and gold in pool[ia]["text"].lower():
                    ad_hits += 1
            gold_recs = [r for r in pool if gold and gold in r["text"].lower()]
            if gold_recs and qclasses:
                if any(any(t in qclasses for t in r["types"] if t) for r in gold_recs):
                    agree += 1
    print(f"questions          : {n_q}")
    print(f"attribute typed    : {typed_q} ({typed_q/max(n_q,1):.1%})")
    print(f"gold carries type  : {agree}/{typed_q} "
          f"({agree/max(typed_q,1):.1%})   [WordNet parity 87.3%]")
    print(f"BM25 top-1 hit     : {bm_hits}/{n_q} ({bm_hits/max(n_q,1):.1%})")
    print(f"+ type admissible  : {ad_hits}/{n_q} ({ad_hits/max(n_q,1):.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
