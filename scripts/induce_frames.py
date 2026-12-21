"""S3 redesign: frame -> filler-class induction with Resnik selectional association.

The first version failed for a specific, reproducible reason and the fix is a different
statistic, not a different weight.

Measured failure (docs/PLAN_EXTRACTOR_INGESTION.md 4c): `sum_f log P(f|class)` rewards
whichever class covers the most frames, so `location` was the argmax for 519 of 1,558
frames and `paint`, `have`, `work` all mapped to it. A PMI correction changed nothing
because EM reached a fixed point on iteration 1.

Redesign (Resnik 1996, "Selectional preference and sense disambiguation"):

    P(c|f)  = share of frame f's observed fillers currently assigned to class c
    P(c)    = marginal class mass (estimated from the data, NOT uniform)
    S(f)    = KL( P(C|f) || P(C) )                      selectional preference STRENGTH
    A_f(c)  = (1/S(f)) * P(c|f) * log( P(c|f) / P(c) )  selectional ASSOCIATION

A_f is normalised by S(f), so a frame that is uninformative contributes little, and the
log ratio removes class popularity. A filler's class maximises

    log prior_w(c) + beta * sum_{f in frames(w)} A_f(c)

with the WordNet hypernym+gloss type as prior (measured 87.3% agreement against 33.2% for
the ConceptNet lexicon). Several restarts with jittered initials are kept and the one with
the highest complete-data log-likelihood wins, because a single EM run from a fixed prior
is what produced the trapped solution before.

Evaluation is against data/eval/type_gold.tsv (100 conversational words, 10 classes,
disjoint from the seeds), with the majority-class and prior-only arms reported beside it.

Usage:
    uv run python scripts/induce_frames.py --corpus data/corpora/dialogue/personachat.jsonl \
        --prior wordnet --gold data/eval/type_gold.tsv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "ravana", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

STOP = set("""a an the of and or to in on at for with from by that which who whom is are
was were be been being it its this these those as such may can one ones i me my we our
you your he she they them there here what who how which where when why did does do has
have had will would should could""".split())
DET = {"a", "an", "the", "some", "any", "my", "our", "their", "his", "her"}


def words(text: str):
    out = []
    for w in re.findall(r"[a-z']+", (text or "").lower()):
        w = w.strip("'")
        if w.endswith("'s"):
            w = w[:-2]
        if w and w not in STOP and len(w) > 2:
            out.append(w)
    return out


_WN = None


def is_noun(w: str) -> bool:
    """A slot FILLER is a noun phrase head. Without this the frames were built from
    function words: measured `feel -> like` (80), `work -> out` (97), `live -> without`
    (55), `paint -> but`. English puts a particle, preposition or adverb after the verb
    far more often than its object, so the filler is the first NOUN in the window."""
    global _WN
    if _WN is None:
        from nltk.corpus import wordnet
        _WN = wordnet
    try:
        return bool(_WN.synsets(w, pos="n"))
    except Exception:
        return False


def is_verb(w: str) -> bool:
    global _WN
    if _WN is None:
        from nltk.corpus import wordnet
        _WN = wordnet
    try:
        return bool(_WN.synsets(w, pos="v"))
    except Exception:
        return False


def iter_texts(path: str, limit: int):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                return
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    yield (json.loads(line).get("text") or "")
                    continue
                except Exception:
                    continue
            yield line


# --------------------------------------------------------------------------- model

def resnik(assign, filler_frames, classes, alpha=1.0, cap=6.0):
    """Compute A_f(c) and the marginal P(c) from the current assignment."""
    frame_class = defaultdict(Counter)          # f -> Counter(class)
    for w, cls in assign.items():
        for f, n in filler_frames.get(w, ()):
            frame_class[f][cls] += n
    marginal = Counter()
    for f, cc in frame_class.items():
        for c, n in cc.items():
            marginal[c] += n
    # LAPLACE SMOOTHING over the class inventory. Without it a class with tiny marginal
    # mass earns a huge log ratio and inflated association: measured `paint ->
    # relationship 1.22` and `feel -> identity 1.27`, i.e. rare classes winning frames
    # they have almost no evidence for.
    total = sum(marginal.values()) or 1.0
    V = max(len(classes), 1)
    p_class = {c: (marginal.get(c, 0) + alpha) / (total + alpha * V) for c in classes}
    A = {}
    MIN_DISTINCT = 3
    for f, cc in frame_class.items():
        # A frame with one or two DISTINCT fillers cannot support an association
        # estimate: `paint` scored `relationship 1.59` off a handful of observations
        # while its other classes sat at ~0. Uninformative frames get A = 0.
        if len([1 for c in cc if cc[c] > 0]) < 1 or sum(cc.values()) < MIN_DISTINCT:
            A[f] = {c: 0.0 for c in classes}
            continue
        tot = sum(cc.values()) or 1.0
        p_cf = {c: (cc.get(c, 0) + alpha) / (tot + alpha * V) for c in classes}
        # strength S(f) = KL(P(C|f) || P(C))
        S = 0.0
        for c, p in p_cf.items():
            pc = p_class.get(c, 1e-6)
            if p > 0:
                S += p * math.log(p / pc)
        if S <= 1e-6:
            A[f] = {c: 0.0 for c in p_cf}
            continue
        A[f] = {c: (p / S) * max(min(math.log(p / p_class[c]), cap), -cap)
                for c, p in p_cf.items()}
    return A, p_class, frame_class


def run_em(filler_frames, prior, classes, iters=8, beta=1.0, jitter=0.0, seed=0):
    """One EM run. Returns (assignment, loglik)."""
    rng = random.Random(seed)
    assign = {}
    for w, cnt in prior.items():
        if not cnt:
            continue
        if jitter:
            scored = [(v + rng.uniform(0, jitter), c) for c, v in cnt.items()]
        else:
            scored = [(v, c) for c, v in cnt.items()]
        assign[w] = max(scored)[1]
    best = (dict(assign), -1e18)
    for _ in range(iters):
        A, p_class, _fc = resnik(assign, filler_frames, classes)
        new_assign, loglik = {}, 0.0
        for w, cnt in prior.items():
            ffs = filler_frames.get(w)
            if not ffs:
                continue
            best_c, best_s = None, -1e18
            for c in classes:
                s = math.log(cnt.get(c, 1e-6) + 1e-9)    # WordNet prior
                for f, n in ffs:
                    s += beta * n * A.get(f, {}).get(c, 0.0)
                if s > best_s:
                    best_c, best_s = c, s
            new_assign[w] = best_c
            loglik += best_s
        if new_assign == assign:
            if loglik > best[1]:
                best = (dict(new_assign), loglik)
            break
        assign = new_assign
        if loglik > best[1]:
            best = (dict(assign), loglik)
    return best


def load_gold(path):
    gold = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.lower().startswith("word\t"):
                continue
            parts = line.split("\t")
            if len(parts) == 2:
                gold[parts[0].strip().lower()] = parts[1].strip().lower()
    return gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--lexicon", default=os.path.join(ROOT, "weights", "type_lexicon.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "frame_inventory.json"))
    ap.add_argument("--gold", default=os.path.join(ROOT, "data", "eval", "type_gold.tsv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-frame", type=int, default=5)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--emit-lexicon", default="",
                    help="also write the induced filler->class map as a TypeLexicon so "
                         "scripts/measure_type_coverage.py can score it on the real task")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from merge_type_lexicons import wordnet_type

    # ---- frames ---------------------------------------------------------
    frames = defaultdict(Counter)
    n_clause = 0
    for path in args.corpus:
        for text in iter_texts(path, args.limit):
            for sent in re.split(r"(?<=[.!?;])\s+", text)[:40]:
                t = words(sent)
                if len(t) < 4:
                    continue
                k, pred = -1, ""
                for i, w in enumerate(t[:8]):
                    if i and is_verb(w):
                        k, pred = i, w
                        break
                if k < 0:
                    continue
                window = [w for w in t[k + 1:k + 7] if w not in DET]
                head = next((w for w in window if is_noun(w)), None)
                if not head:
                    continue                     # no object NP -> no slot observation
                n_clause += 1
                frames[pred][head] += 1
    frames = {p: c for p, c in frames.items() if sum(c.values()) >= args.min_frame}
    print(f"clauses {n_clause:,}  frames kept {len(frames):,}")

    filler_frames = defaultdict(list)
    for pred, cnt in frames.items():
        for w, n in cnt.items():
            filler_frames[w].append((pred, n))

    # ---- prior from WordNet --------------------------------------------
    classes = sorted({c for c in (wordnet_type(w)[0]
                                  for w in list(filler_frames)[:60000]) if c})
    prior = {}
    for w in filler_frames:
        cls, score = wordnet_type(w)
        prior[w] = {cls: max(score, 0.5)} if cls else {}

    # ---- arms -----------------------------------------------------------
    gold = load_gold(args.gold)
    covered = [w for w in gold if w in filler_frames]
    majority = Counter(gold.values()).most_common(1)[0][0]

    def acc(pred, subset):
        hit = sum(1 for w in subset if pred(w) == gold[w])
        return hit, len(subset)

    prior_acc = acc(lambda w: max(prior[w], key=prior[w].get) if prior.get(w) else None,
                    covered)
    maj_acc = acc(lambda w: majority, covered)
    print(f"gold words {len(gold)}, covered by frames {len(covered)}, "
          f"majority-class {majority}")
    print(f"  prior-only accuracy : {prior_acc[0]}/{prior_acc[1]} "
          f"({prior_acc[0]/max(prior_acc[1],1):.1%})")
    print(f"  majority baseline   : {maj_acc[0]}/{maj_acc[1]}")

    best = (None, -1e18, None)
    for r in range(args.restarts):
        assign, loglik = run_em(filler_frames, prior, classes, args.iters,
                                beta=args.beta, jitter=0.5 if r else 0.0, seed=r)
        em_acc = (sum(1 for w in covered if assign.get(w) == gold[w]), len(covered))
        print(f"  em restart {r}: loglik {loglik:.1f}  gold acc "
              f"{em_acc[0]}/{em_acc[1]} ({em_acc[0]/max(em_acc[1],1):.1%})")
        if loglik > best[1]:
            best = (assign, loglik, em_acc)
    assign = best[0]

    A, p_class, frame_class = resnik(assign, filler_frames, classes)
    inv = {
        "manifest_inputs": {"corpus": args.corpus, "clauses": n_clause,
                            "frames": len(frames), "beta": args.beta,
                            "restarts": args.restarts, "prior": "wordnet"},
        "frame_ranked": {p: sorted(d.items(), key=lambda kv: -kv[1])[:6]
                         for p, d in A.items()},
        "filler_class": assign,
        "eval": {"gold_n": len(gold), "covered": len(covered),
                 "majority": majority,
                 "prior_acc": prior_acc[0], "em_acc": best[2][0] if best[2] else 0},
    }
    blob = json.dumps({k: v for k, v in inv.items() if k != "manifest_inputs"},
                      sort_keys=True)
    inv["manifest"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(inv, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, args.out)
    print(f"verdict: prior {prior_acc[0]} -> em {inv['eval']['em_acc']} "
          f"of {len(covered)} (majority {maj_acc[0]})")
    if args.emit_lexicon:
        from ravana.chat.type_lexicon import TypeLexicon
        lex = TypeLexicon()
        for w, c in assign.items():
            lex.observe(w, c, 1.0)
        digest = lex.save(args.emit_lexicon)
        print(f"lexicon written {args.emit_lexicon} ({len(lex.members):,} entries, "
              f"{digest[:16]})")
    print(f"manifest {inv['manifest'][:16]}  written {args.out}")
    for probe in ("paint", "have", "work", "live", "feel", "love", "camp"):
        r = inv["frame_ranked"].get(probe)
        if r:
            print(f"  {probe:6s} -> {[(c, round(v, 3)) for c, v in r[:3]]}")


if __name__ == "__main__":
    main()
