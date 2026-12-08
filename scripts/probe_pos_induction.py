"""POS induction from distributional evidence — replace the hand lexicon (D22 9b).

RAVANA's `_concept_pos` is hand-labelled and wrong: `form`, `detect`, `determine`,
`bend`, `split`, `carry` are all tagged **noun**. Bannard, Lieven & Tomasello
(2009, PNAS 106:17284) found that adding expert-annotated parts of speech to an
induction procedure "had little effect on coverage, with the exception of the
category of noun" — i.e. the annotation is not doing the work people assume.

This induces category evidence from local context frequency alone:

  verb evidence   : word appears immediately after `to` or a modal
                    (will/can/could/should/would/must/may/might) — "to form",
                    "will detect"
  noun evidence   : word appears after a determiner (the/a/an/this/that/my/your/
                    its) or before `of` — "the ocean", "the heat of"

A word is called a verb when verb evidence outweighs noun evidence. That is a
crude discriminator — it cannot separate adj/adv, and it will mislabel words that
are both — but it is enough to test the specific claim: that the hand lexicon's
six errors are recoverable from distribution alone.

Validation is on known-wrong words vs control nouns and control verbs. If the
induction reproduces today's errors, the corpus is at fault, not the method (that
is the recorded falsifier in D22).
"""
import glob
import os
import re
import sys
from collections import Counter, defaultdict

TOK = re.compile(r"[a-z][a-z'\-]{1,}")
DET = {"the", "a", "an", "this", "that", "these", "those", "my", "your", "its",
       "his", "her", "their", "our", "some", "any", "every", "each", "no"}
MODAL = {"will", "can", "could", "should", "would", "must", "may", "might",
         "cannot", "won't", "can't", "wouldn't", "shouldn't"}

# what the hand lexicon says today (verified 2026-12-07 on a live engine)
HAND_LABELS = {
    "form": "noun", "detect": "noun", "determine": "noun", "bend": "noun",
    "split": "noun", "carry": "noun", "reflect": "verb", "survive": "adj",
    "ocean": "noun", "waves": "noun", "taste": "noun", "location": "noun",
    "heat": "noun",
}
# independent expectation, from how these words are used in English
EXPECTED = {
    "form": "verb", "detect": "verb", "determine": "verb", "bend": "verb",
    "split": "verb", "carry": "verb", "reflect": "verb",
    "ocean": "noun", "waves": "noun", "taste": "noun", "location": "noun",
    "heat": "noun", "kidney": "noun", "wind": "noun",
    "run": "verb", "build": "verb", "learn": "verb", "change": "verb",
}


def load_corpus(roots):
    texts = []
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "*.md"), recursive=True):
            try:
                texts.append(open(path, encoding="utf-8", errors="replace").read())
            except Exception:
                continue
    return "\n".join(texts)


def induce(text):
    toks = TOK.findall(text.lower())
    left = defaultdict(Counter)   # word -> Counter(left context token)
    frames = defaultdict(Counter)  # word -> Counter((left, right))
    for i in range(1, len(toks) - 1):
        w, l, r = toks[i], toks[i - 1], toks[i + 1]
        left[w][l] += 1
        frames[w][(l, r)] += 1
    return toks, left, frames


def classify(left, w, min_n=20):
    c = left.get(w)
    if not c:
        return None, 0, 0, 0
    n = sum(c.values())
    if n < min_n:
        return None, n, 0, 0
    verb_ev = c.get("to", 0) + sum(c.get(m, 0) for m in MODAL)
    noun_ev = sum(c.get(d, 0) for d in DET)
    label = "verb" if verb_ev > noun_ev else "noun"
    return label, n, verb_ev, noun_ev


def main():
    roots = [os.path.join(os.path.dirname(__file__), "..", "docs"),
             os.path.join(os.path.dirname(__file__), "..", "ravana", "src")]
    text = load_corpus(roots)
    toks, left, frames = induce(text)
    print("corpus: %d tokens, %d distinct words\n" % (len(toks), len(left)))

    print("%-10s %-10s %-10s %-10s %6s %6s %6s"
          % ("word", "hand says", "induced", "expected", "n", "verbEv", "nounEv"))
    fixed = broke = agree = 0
    for w in EXPECTED:
        lab, n, ve, ne = classify(left, w)
        hand = HAND_LABELS.get(w, "-")
        exp = EXPECTED[w]
        mark = ""
        if lab:
            if hand != "-" and hand != lab and lab == exp:
                mark = "  <- FIXES hand label"
                fixed += 1
            elif hand != "-" and hand == exp:
                agree += 1
            if lab != exp:
                mark = "  <- wrong"
                broke += 1
        print("%-10s %-10s %-10s %-10s %6d %6d %6d%s"
              % (w, hand, lab or "?", exp, n, ve, ne, mark))

    print("\nfixes hand-label errors: %d | agrees with correct hand labels: %d"
          " | induced-wrong: %d" % (fixed, agree, broke))

    print("\n=== ambiguity: do these words even have ONE part of speech? ===")
    print("A static lexicon stores one label per word. If a word occurs"
          " substantially in\nboth verb and noun frames, no single label can be"
          " right — the representation is wrong,\nnot just the values.\n")
    print("%-10s %6s %8s %8s %10s" % ("word", "n", "verbFrac", "nounFrac", "verdict"))
    for w in ("form", "run", "change", "split", "build", "learn", "detect",
              "carry", "ocean", "heat"):
        lab, n, ve, ne = classify(left, w, min_n=5)
        if not ve and not ne:
            print("%-10s %6d %8s %8s %10s" % (w, n, "-", "-", "no evidence"))
            continue
        tot = ve + ne
        vf, nf = ve / tot, ne / tot
        verdict = ("AMBIGUOUS" if 0.25 <= vf <= 0.75 else
                   ("mostly verb" if vf > 0.75 else "mostly noun"))
        print("%-10s %6d %8.2f %8.2f %10s" % (w, n, vf, nf, verdict))

    print("\n=== frequent frames (Mintz 2003) — what context each word lives in ===")
    for w in ("form", "detect", "ocean", "tongue", "determine"):
        top = frames[w].most_common(3) if w in frames else []
        desc = ", ".join("_ %s _" % "/".join(fr) + "(%d)" % n for fr, n in top)
        print("  %-10s %s" % (w, desc or "(too rare)"))


if __name__ == "__main__":
    main()
