"""Cross-situational concept learning — learn word->referent without a lexicon.

D22 rationale: humans are not hardcoded with content, but they ARE hardcoded with a
small number of systems and learning mechanisms (Spelke & Kinzler 2007). The
mechanism that closes the referential-ambiguity problem is cross-situational
statistics (Yu & Smith 2007, Psych Sci 18:414): a learner that cannot resolve a
word's referent on any single exposure can still recover it from how often the
word and each candidate referent co-occur ACROSS exposures.

This module is a probe, not package code. It has two jobs:

  1. REPLICATE Yu & Smith Experiment 1 as a validation of the implementation. If
     the learner cannot recover ~16/18 pairs in the 2x2 condition from 6 exposures
     each, the implementation is wrong and nothing downstream is worth reporting.

  2. RUN on a real text corpus to show concept associations can be induced from
     data with no authored list.

The statistic is P(referent | word) = co-occurrence count / word count, argmax per
word. That is the simplest estimator consistent with their design, where the
correct referent's conditional probability is 1.0 and spurious ones are ~0.2.
"""
import json
import os
import random
import re
import sys
from collections import defaultdict

# ── Part 1: replicate Yu & Smith Exp 1 ──────────────────────────────────────

WORDS = [f"w{i:02d}" for i in range(18)]
REFS = [f"r{i:02d}" for i in range(18)]


class CrossSituationalLearner:
    def __init__(self):
        self.co = defaultdict(int)      # (word, referent) -> count
        self.word_n = defaultdict(int)  # word -> total exposures
        self.ref_n = defaultdict(int)

    def observe(self, words, referents):
        """One ambiguous situation: all words heard, all referents visible."""
        for w in set(words):
            self.word_n[w] += 1
            for r in set(referents):
                self.co[(w, r)] += 1
        for r in set(referents):
            self.ref_n[r] += 1

    def p_ref_given_word(self, w, r):
        n = self.word_n.get(w, 0)
        return (self.co[(w, r)] / n) if n else 0.0

    def mapping(self):
        out = {}
        for w in self.word_n:
            cands = {r: self.p_ref_given_word(w, r) for r in self.ref_n}
            if cands:
                out[w] = max(cands, key=cands.get)
        return out


def simulate(n_pairs_per_trial, n_pairs=18, exposures=6, seed=0, max_foils=None):
    """Build trials exactly like Yu & Smith Exp 1.

    Each trial contains n words and their n correct referents, so the correct
    word-referent pair always co-occurs (p=1.0), while distractor pairings occur
    only incidentally (spurious p ~ n_incorrect / total trials).
    """
    rng = random.Random(seed)
    pairs = list(zip(WORDS[:n_pairs], REFS[:n_pairs]))
    # each pair must appear `exposures` times; build that many trials, each
    # carrying n_pairs_per_trial pairs
    per_trial = n_pairs_per_trial
    n_trials = (len(pairs) * exposures + per_trial - 1) // per_trial
    pool = pairs * exposures
    rng.shuffle(pool)
    trials = [pool[i:i + per_trial] for i in range(0, len(pool), per_trial)]
    trials = [t for t in trials if len(t) == per_trial][:n_trials]
    return pairs, trials


def replicate(condition, n_pairs_per_trial, seed=0, noise=0.0, samples=None):
    """noise>0 gives a capacity-limited learner instead of an ideal observer.

    The ideal observer recovers 18/18 in every condition because the correct
    referent has p=1.0 and it counts without error — that shows the statistics are
    SUFFICIENT, not that behaviour matches. Humans get ~16/13/10, so the gradient
    must come from a noise/memory term. With noise, each exposure is retained with
    probability (1-noise) and a word's mapping is drawn from its own weighted
    evidence (samples draws), which is where ambiguity costs accuracy.
    """
    pairs, trials = simulate(n_pairs_per_trial, seed=seed)
    rng = random.Random(seed + 999)
    L = CrossSituationalLearner()
    for t in trials:
        words = [w for w, _ in t]
        refs = [r for _, r in t]
        if noise > 0:
            words = [w for w in words if rng.random() > noise]
            refs = [r for r in refs if rng.random() > noise]
            if not words or not refs:
                continue
        L.observe(words, refs)
    m = L.mapping()
    if noise > 0 and samples:
        m2 = {}
        for w in L.word_n:
            cands = [r for r in L.ref_n if L.co[(w, r)] > 0]
            if not cands:
                continue
            weights = [L.p_ref_given_word(w, r) ** 4 for r in cands]
            m2[w] = rng.choices(cands, weights=weights, k=1)[0]
        m = m2
    correct = sum(1 for w, r in pairs if m.get(w) == r)
    return {"condition": condition, "n_pairs": len(pairs),
            "trials": len(trials), "exposures_per_word": 6,
            "noise": noise,
            "learned": correct, "of": len(pairs),
            "rate": round(correct / len(pairs), 3)}


# ── Part 2: induce associations from a real corpus ──────────────────────────

WORD_RE = re.compile(r"[a-z][a-z'\-]{2,}")
STOP = set("""the a an and or but if then than that this these those of to in on at
for with by from as is are was were be been being it its their there here which who
whom whose what when where why how not no yes can could would should may might will
shall do does did done have has had we you they he she his her them our your i me my
more most some any all each other such only own same too very just about into over
under again also because while during before after above below between both few many
much new one two three first last other than then thus therefore however""".split())


def situations_from_text(text, window=8):
    """Turn prose into ambiguous 'situations' — here a sliding context window.

    This is the honest analogue available to a text-only system: co-occurrence
    within a window stands in for co-occurrence within a scene. It is a WEAKER
    signal than a child's word-plus-referent scene, and the report says so.
    """
    toks = [w for w in WORD_RE.findall(text.lower()) if w not in STOP]
    out = []
    for i in range(len(toks)):
        ctx = [w for w in (toks[max(0, i - window):i] + toks[i + 1:i + 1 + window])
               if w != toks[i]]
        if ctx:
            out.append((toks[i], ctx))
    return out


def corpus_associations(path, window=8, top=25):
    text = open(path, encoding="utf-8", errors="replace").read()
    sits = situations_from_text(text, window)
    L = CrossSituationalLearner()
    for target, ctx in sits:
        L.observe([target], ctx)   # word vs its context-as-referents
    out = []
    for w in L.word_n:
        if L.word_n[w] < 5:
            continue
        cands = sorted(((r, L.p_ref_given_word(w, r)) for r in L.ref_n
                        if L.co[(w, r)] >= 2),
                       key=lambda x: -x[1])[:3]
        if cands:
            out.append({"word": w, "n": L.word_n[w],
                        "top": [{"ctx": c, "p": round(p, 3)} for c, p in cands]})
    out.sort(key=lambda x: -x["n"])
    return {"n_words": len(L.word_n), "n_contexts": len(L.ref_n),
            "examples": out[:top]}


def main():
    print("=== Part 1a: ideal observer — are the statistics sufficient? ===")
    print("their result: >16/18 in 2x2, >13/18 in 3x3, ~10/18 in 4x4, 6")
    print("exposures each, <6 min. Correct referent p=1.0, spurious ~0.2-0.25.\n")
    rows = []
    for name, n in (("2x2", 2), ("3x3", 3), ("4x4", 4)):
        r = replicate(name, n)
        rows.append(dict(r, variant="ideal"))
        print("  %-4s learned %2d/%d (%.0f%%) over %d trials"
              % (r["condition"], r["learned"], r["of"], 100 * r["rate"], r["trials"]))

    print("\n=== Part 1b: capacity-limited learner — does the difficulty gradient appear? ===")
    print("ideal recovers everything, so the human gradient must be noise/memory.\n")
    for noise in (0.2, 0.35):
        line = []
        for name, n in (("2x2", 2), ("3x3", 3), ("4x4", 4)):
            r = replicate(name, n, noise=noise, samples=18)
            rows.append(dict(r, variant="noisy"))
            line.append("%s %2d/%d" % (name, r["learned"], r["of"]))
        print("  noise=%.2f : %s" % (noise, "   ".join(line)))

    print("\n=== Part 2: induce associations from a real corpus ===")
    corpora = [p for p in (os.path.join(os.path.dirname(__file__), "..", "docs"),
                           ) if os.path.isdir(p)]
    target = os.path.join(os.path.dirname(__file__), "..", "docs",
                          "LANGUAGE_PRODUCTION_PIVOT.md")
    res = None
    if os.path.exists(target):
        res = corpus_associations(target)
        print("corpus: docs/LANGUAGE_PRODUCTION_PIVOT.md")
        print("learned vocabulary: %d words, %d context slots"
              % (res["n_words"], res["n_contexts"]))
        print("\n  no authored lexicon was used; these are induced associations:")
        for e in res["examples"][:10]:
            tops = ", ".join("%s(%.2f)" % (t["ctx"], t["p"]) for t in e["top"])
            print("    %-18s -> %s" % (e["word"], tops))

    out = {"yusmith_replication": rows, "corpus": res}
    with open(os.path.join(os.path.dirname(__file__), "cs_learning.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote cs_learning.json")


if __name__ == "__main__":
    main()
