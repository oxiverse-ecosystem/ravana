"""A noun class learned from the conversation itself — the capability the rest was blocked on.

Measured need (`docs/PLAN_LEARNED_SELECTION.md` §4a): without any syntactic category, extracted
"values" were junk fragments (`It fun`, `hung`, `out together`) and gold-value recovery stalled at
**11/78** — with four different span rules and an embedding-expanded verb class. Nothing downstream could
work, because a stored sentence could not be turned into (relation, value).

The class is acquired, not authored:

  * a token is a NOUN CANDIDATE because the corpus puts it in a determiner frame — `the X`, `a X`,
    `my X`, `their X`. Determiners are closed-class, so the frames come free; no noun list is written.
  * `min_uses=1` is deliberate: a word seen once after a determiner in this conversation has shown the
    distributional evidence this corpus can offer. Measured on the 78 misses: frame-only, `min_uses=1`
    recovers **39 gold values**; `min_uses=2` recovers 30; adding an embedding expansion (GloVe, 400k
    vectors, cut at the 60th percentile of seed-seed cosine) gave 38 — i.e. the extra machinery bought
    nothing, so it is not in the answer path.

Applicability is limited and stated: this learns the nouns a *conversation* uses. It will not know that
"clarinet" is an instrument, only that it is a thing the speaker named — which is exactly enough to make
a set answer's members be values instead of clauses.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Set, Tuple

# Closed-class determiners/possessives only.
_DET = re.compile(
    r"\b(?:the|a|an|this|that|these|those|my|our|his|her|their|some|any)\s+"
    r"([a-z][a-z'-]{2,})", re.I)

# Closed-class prepositions & experiential/creation complement frames (Gleitman 1990).
_PREP_ARG = re.compile(
    r"\b(?:of|in|at|into|for|with|like|love|enjoy|play|paint|painted|bought|made|read)\s+"
    r"(?:(?:a|an|the|my|their|some)\s+)?([a-z][a-z'-]{2,})", re.I)

# Function words that can appear inside a value phrase but never end one.
_JOINERS = {"of", "and", "in", "on", "at", "for", "with", "to"}


def learn_noun_class(texts: Iterable[str], min_uses: int = 1) -> Set[str]:
    """Tokens the corpus places after a determiner or argument frame. No noun list, no POS tagger."""
    counts: Dict[str, int] = {}
    for t in texts or ():
        s = str(t or "")
        for m in _DET.finditer(s):
            w = m.group(1).lower()
            counts[w] = counts.get(w, 0) + 1
        for m in _PREP_ARG.finditer(s):
            w = m.group(1).lower()
            if w not in _JOINERS:
                counts[w] = counts.get(w, 0) + 1
    return {w for w, c in counts.items() if c >= min_uses}


def value_phrases(text: str, nouns: Set[str], max_words: int = 3) -> List[str]:
    """Maximal runs of noun-class tokens in a turn, taken as candidate values.

    Returns phrases whose LAST token is a known noun, so a stray joiner ("of", "and") cannot end a
    value. Deterministic and cheap; the ranking of these phrases is the caller's business.
    """
    if not nouns:
        return []
    toks = re.findall(r"[a-z][a-z'-]*", str(text or "").lower())
    out: List[str] = []
    run: List[str] = []
    for w in toks:
        if w in nouns or (run and w in _JOINERS):
            run.append(w)
        else:
            if run:
                out.append(" ".join(run[:max_words]))
            run = []
    if run:
        out.append(" ".join(run[:max_words]))
    return [p for p in out if p and p.split()[-1] in nouns]
