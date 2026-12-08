"""How much does the hand POS lexicon actually get wrong?

The six-word sample (form/detect/determine/bend/split/carry) showed the hand
lexicon stores one label per word while words are distributionally ambiguous.
This quantifies the damage across the WHOLE lexicon: for every entry in the
engine's `_concept_pos`, compare the stored label against the frame evidence in
a real corpus, and report the occurrence-weighted mislabel rate.

Why occurrence-weighted: a word's label being wrong on 30% of its occurrences
matters in proportion to how often the word appears. Counting words treats
`form` (306 occurrences) the same as `bend` (2).

Probe only — the engine is read, never written.
"""
import glob
import os
import re
import sys
from collections import Counter, defaultdict

os.environ["RAVANA_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

PROJ = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, os.path.join(PROJ, "ravana", "src"),
          os.path.join(PROJ, "ravana_ml", "src"), os.path.join(PROJ, "ravana-v2", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

TOK = re.compile(r"[a-z][a-z'\-]{1,}")
DET = {"the", "a", "an", "this", "that", "these", "those", "my", "your", "its",
       "his", "her", "their", "our", "some", "any", "every", "each", "no"}
MODAL = {"will", "can", "could", "should", "would", "must", "may", "might",
         "cannot", "won't", "can't", "wouldn't", "shouldn't"}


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
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="pos_harm_probe")
    pos = dict(getattr(eng, "_concept_pos", {}) or {})
    print("hand lexicon entries: %d" % len(pos))

    text = load_corpus([os.path.join(PROJ, "docs"),
                        os.path.join(PROJ, "ravana", "src")])
    toks = TOK.findall(text.lower())
    left = defaultdict(Counter)
    for i in range(1, len(toks) - 1):
        left[toks[i]][toks[i - 1]] += 1
    print("corpus: %d tokens\n" % len(toks))

    checked = contradicted = 0
    occ_total = occ_bad = 0
    offenders = []
    for w, lab in pos.items():
        c = left.get(w)
        if not c:
            continue
        n = sum(c.values())
        if n < 10:
            continue
        verb_ev = c.get("to", 0) + sum(c.get(m, 0) for m in MODAL)
        noun_ev = sum(c.get(d, 0) for d in DET)
        tot = verb_ev + noun_ev
        if tot < 5:
            continue
        checked += 1
        occ_total += n
        vf = verb_ev / tot
        bad_frac = 0.0
        if lab == "noun" and vf > 0.5:
            bad_frac = vf
        elif lab == "verb" and vf < 0.5:
            bad_frac = 1.0 - vf
        if bad_frac > 0.5 or (bad_frac > 0.25 and n >= 30):
            contradicted += 1
            occ_bad += int(n * bad_frac)
            offenders.append((w, lab, n, round(vf, 2), round(bad_frac, 2)))

    offenders.sort(key=lambda r: -(r[2] * r[4]))
    print("%-14s %-6s %6s %9s %9s" % ("word", "label", "n", "verbFrac", "badFrac"))
    for w, lab, n, vf, bf in offenders[:20]:
        print("%-14s %-6s %6d %9.2f %9.2f" % (w, lab, n, vf, bf))

    print("\nchecked %d lexicon entries with >=10 corpus occurrences" % checked)
    print("contradicted by frame evidence: %d (%.0f%% of checked)"
          % (contradicted, 100 * contradicted / checked if checked else 0))
    print("occurrence-weighted mislabel rate: %.1f%% of %d occurrences"
          % (100 * occ_bad / occ_total if occ_total else 0, occ_total))
    print("\nNote: frame evidence only separates verb from noun. Entries labelled")
    print("adj/adv are not scored here, so this UNDERSTATES the lexicon's error.")


if __name__ == "__main__":
    main()
