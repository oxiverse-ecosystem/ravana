"""Frequent-frame clustering (Mintz 2003) — a real category inducer, not a heuristic.

The two-signal test in probe_pos_induction.py failed on passives and gerunds
because it looked at only two left-context words. Mintz's method is better and
cheaper to get right: a *frame* is the ordered pair of words surrounding a slot
(`_ the _`, `_ to _`, `_ of the _`); the words that fill one frame form a
grammatical category. No labels, no discriminator — the categories fall out of the
distribution.

Validation here is human-readable rather than scored: print the highest-frequency
frames and their member words, and check by eye whether each set is coherent
Category coherence is exactly what a clustering number would be measuring, and one
page of examples is stronger evidence at this scale.
"""
import glob
import os
import re
import sys
from collections import Counter, defaultdict

TOK = re.compile(r"[a-z][a-z'\-]{1,}")


def load_corpus(roots):
    texts = []
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "*.md"), recursive=True):
            try:
                texts.append(open(path, encoding="utf-8", errors="replace").read())
            except Exception:
                continue
    return "\n".join(texts)


def main():
    roots = [os.path.join(os.path.dirname(__file__), "..", "docs"),
             os.path.join(os.path.dirname(__file__), "..", "ravana", "src")]
    toks = TOK.findall(load_corpus(roots).lower())
    print("corpus: %d tokens" % len(toks))

    frames = defaultdict(Counter)
    frame_n = Counter()
    for i in range(1, len(toks) - 1):
        fr = (toks[i - 1], toks[i + 1])
        frames[fr][toks[i]] += 1
        frame_n[fr] += 1

    # a frame is "frequent" when it occurs often enough that its members are not
    # noise; Mintz used a threshold on frame frequency
    MIN = 15
    common = [(fr, n) for fr, n in frame_n.most_common(200) if n >= MIN]
    print("frames occurring >= %d times: %d\n" % (MIN, len(common)))

    # show the frames whose members are most category-coherent by eye: skip
    # frames dominated by one word, and require a reasonable member count
    for fr, n in common[:14]:
        members = frames[fr].most_common(10)
        if len(members) < 4:
            continue
        top = members[0][1] / n
        if top > 0.5:          # a frame that is mostly one word is a collocation
            continue
        word_l, word_r = fr
        print("%s _ %s   (n=%d, %d members)  top: %s"
              % (word_l, word_r, n, len(frames[fr]),
                 ", ".join("%s(%d)" % (w, c) for w, c in members)))

    print("\nHow to read this: each line is a context; the words listed fill the")
    print("slot in that context. Coherent categories should be visibly noun-like,")
    print("verb-like, or adjective-like. If they are, categories are inducible")
    print("with no hand annotation — which is what Mintz (2003) reported.")


if __name__ == "__main__":
    main()
