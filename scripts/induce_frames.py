"""S3: learn (predicate, role) -> filler-class constraints from a text corpus.

docs/PLAN_EXTRACTOR_INGESTION.md S3. This is the piece the extractor is missing: not
"what does this word mean" (S1 gives that) but "what kind of filler does this predicate
expect", which is what stops `I'm swamped with the kids & work` from becoming
`Melanie is kids work`.

Method (the corpus-size evidence supports frame mining at ~1e6 tokens; we have >20M):

1. Stream every clause of the corpus. Detect the predicate with WordNet verb synsets
   (a hand verb list missed `pursued`/`camped` -- measured), take the clause's object
   span as the filler.
2. Initialise each filler's class distribution from the S1 lexicon (ConceptNet+WordNet)
   plus the nearest seeded prototype when the lexicon abstains.
3. EM over FRAME distributions: a class is characterised by the set of predicates that
   take its members; re-estimate `P(frame | class)` from current members and reassign
   fillers by `argmax_c sum_f log P(f | c)` with the lexicon distribution as a prior.
   Classes never seen with a frame get no credit for it.
4. Emit `weights/frame_inventory.json`:
       {"predicate": {"class": probability, ...}, ...,
        "filler_class": {"word": "class", ...},
        "manifest": sha256}

The inventory is read at query time as a CONSTRAINT (docs/PLAN_TYPE_ACQUISITION.md rules:
graded, fail-open, never a hard delete of candidates).

Acceptance (S3): frame inventory covers >= 60% of the predicates that occur in held-out
dialogue questions, and `scripts/measure_type_coverage.py` still reports its three numbers
so a coverage gain cannot be mistaken for a capability gain.

Usage:
    uv run python scripts/induce_frames.py --corpus data/corpora/wiki_extracts.jsonl \
        --lexicon weights/type_lexicon.json --out weights/frame_inventory.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "ravana", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

STOP = set("""a an the of and or to in on at for with from by that which who whom is are
was were be been being it its this these those as such may can one ones""".split())
DET = {"a", "an", "the", "some", "any", "my", "our", "their", "his", "her"}


def words(text):
    out = []
    for w in re.findall(r"[a-z']+", (text or "").lower()):
        w = w.strip("'")
        if w.endswith("'s"):
            w = w[:-2]
        if w and w not in STOP and len(w) > 2:
            out.append(w)
    return out


_WN = None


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
    """Accepts JSONL records with a `text` field, or plain lines."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--lexicon", default=os.path.join(ROOT, "weights", "type_lexicon.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "frame_inventory.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-frame", type=int, default=8)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--prior", choices=["lexicon", "wordnet"], default="lexicon",
                    help="class prior for fillers: the lexicon file, or WordNet "
                         "hypernym+gloss (measured 87.3%% agreement vs the lexicon's "
                         "33.2%%)")
    args = ap.parse_args()

    from ravana.chat.type_lexicon import TypeLexicon
    lex = TypeLexicon.load(args.lexicon)
    print(f"lexicon entries: {len(lex.members):,}  prior={args.prior}")

    _wn_prior = None
    if args.prior == "wordnet":
        # The EM cannot recover from a wrong prior: seeding it from the ConceptNet
        # lexicon (33.2% agreement) produced `paint -> employment` on encyclopedic text
        # AND `paint -> location` on conversational text. WordNet's hypernym+gloss typer
        # is 2.6x more accurate, so it is used as the prior here.
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from merge_type_lexicons import wordnet_type

        class _WNPrior:
            def distribution(self, word):
                cls, score = wordnet_type(word)
                return {cls: max(score, 0.5)} if cls else {}

            members = {}

        _wn_prior = _WNPrior()

    frames = defaultdict(Counter)          # predicate -> Counter(filler)
    filler_prior = defaultdict(Counter)    # filler -> Counter(class)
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
                filler = [w for w in t[k + 1:k + 7] if w not in DET]
                if not filler:
                    continue
                n_clause += 1
                head = filler[0]
                frames[pred][head] += 1
                source_prior = _wn_prior if _wn_prior is not None else lex
                for cls, p in source_prior.distribution(head).items():
                    filler_prior[head][cls] += p
    print(f"clauses with a predicate+filler: {n_clause:,}  predicates: {len(frames):,}")

    # keep frames seen often enough to characterise a class
    frames = {p: c for p, c in frames.items() if sum(c.values()) >= args.min_frame}
    print(f"frames kept (>= {args.min_frame} clauses): {len(frames):,}")

    classes = sorted({c for cnt in filler_prior.values() for c in cnt})
    print(f"prior classes: {classes}")
    # P(frame | class), smoothed
    total_by_class = Counter()
    for w, cnt in filler_prior.items():
        top = cnt.most_common(1)[0][0] if cnt else None
        if top:
            total_by_class[top] += 1
    p_frame_given_class = defaultdict(dict)
    for pred, cnt in frames.items():
        for w, n in cnt.items():
            cnt_w = filler_prior.get(w)
            if not cnt_w:
                continue
            for cls in cnt_w:
                p_frame_given_class[pred][cls] = p_frame_given_class[pred].get(cls, 0.0) + n
    for pred, d in p_frame_given_class.items():
        tot = sum(d.values()) or 1.0
        for cls in list(d):
            d[cls] = d[cls] / tot

    # CLASS-PRIOR CORRECTION. `sum_f log P(f|class)` rewards whichever class covers the
    # most frames -- measured: `location` was the argmax for 519 of 1558 frames on
    # PersonaChat and for `paint`, `have`, `work` alike. Scoring the RATIO P(f|c)/P(f)
    # (pointwise mutual information) removes that popularity advantage, so a class must
    # be more likely than the base rate for THIS frame to earn the filler.
    frame_totals = Counter()
    for pred, d in p_frame_given_class.items():
        frame_totals[pred] = sum(d.values())
    grand = sum(frame_totals.values()) or 1.0
    p_frame = {pred: v / grand for pred, v in frame_totals.items()}

    # INVERTED INDEX. The first version scanned every frame for every filler
    # (`for pred, p in frames.items(): if w in p`), i.e. fillers x frames per
    # iteration -- fine for the 4k-article smoke test, hopeless for the full corpus.
    filler_frames = defaultdict(list)
    for pred, cnt in frames.items():
        for w, n in cnt.items():
            filler_frames[w].append((pred, n))

    # EM: reassign each filler by frame likelihood x prior
    assign = {}
    for it in range(args.iters):
        new_assign = {}
        for w, cnt in filler_prior.items():
            ffs = filler_frames.get(w)
            if not ffs:
                continue
            best, best_s = None, -1e9
            for cls in cnt:
                s = math.log(cnt[cls] + 1e-9)
                for pred, _n in ffs:
                    p_fc = p_frame_given_class[pred].get(cls, 1e-4) + 1e-9
                    p_f = p_frame.get(pred, 1e-4) + 1e-9
                    s += 1.5 * math.log(p_fc / p_f)      # PMI, not raw likelihood
                if s > best_s:
                    best, best_s = cls, s
            if best:
                new_assign[w] = best
        assign = new_assign
        # refresh P(frame|class) from assignments
        rebuilt = defaultdict(Counter)
        for pred, cnt in frames.items():
            for w, n in cnt.items():
                cls = assign.get(w)
                if cls:
                    rebuilt[pred][cls] += n
        for pred, d in rebuilt.items():
            tot = sum(d.values()) or 1.0
            p_frame_given_class[pred] = {c: v / tot for c, v in d.items()}
        print(f"  em iter {it+1}: assigned {len(assign):,} fillers")

    # ORDER MATTERS AND MUST SURVIVE SERIALISATION. The first version sorted each
    # frame's classes by probability and then dumped with sort_keys=True, which
    # re-sorted them ALPHABETICALLY; the probe printout took the first three entries and
    # reported `paint -> employment 0.56` when the argmax was `identity 0.13`. Store the
    # ranked list explicitly so no serialiser can reorder the evidence.
    inv = {
        "manifest_inputs": {"corpus": args.corpus, "lexicon": args.lexicon,
                            "prior": args.prior, "clauses": n_clause,
                            "frames": len(frames)},
        "frame_ranked": {p: [[c, round(v, 6)] for c, v in
                             sorted(d.items(), key=lambda kv: -kv[1])[:6]]
                         for p, d in p_frame_given_class.items()},
        "filler_class": assign,
    }
    blob = json.dumps(inv, sort_keys=True)
    inv["manifest"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(inv, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, args.out)
    print(f"frames written: {len(inv['frame_ranked']):,}  "
          f"fillers typed: {len(assign):,}")
    print(f"manifest sha256: {inv['manifest']}")
    print(f"written: {args.out}")
    for probe in ("have", "be", "paint", "work", "live", "feel"):
        ranked = inv["frame_ranked"].get(probe)
        if ranked:
            print(f"  {probe:8s} -> {[(c, v) for c, v in ranked[:3]]}")


if __name__ == "__main__":
    main()
