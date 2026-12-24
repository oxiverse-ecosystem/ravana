"""Selectional preferences learned from a text corpus — the "lifetime of language statistics".

Why this file exists. Seven statistical levers measured on LoCoMo's misses all failed
(`docs/PLAN_LEARNED_SELECTION.md` §11): sentence similarity, term coefficients, induced relation
classes, verb inventory, learned noun class, embedding neighbourhoods, recurrence salience. The one
thing the engine has never had is what a human brings from outside the conversation: knowledge of
*which kinds of noun fill which frame*. "What activities does Melanie partake in?" needs to know that
`hiking` is an activity and `Caroline` is not — no amount of within-conversation statistics says so.

What this learns, and how it stays learned rather than authored:

  * frames and values are both tokens the corpus places after a determiner (closed-class evidence only)
  * a value's association with a frame is pointwise mutual information over sentence co-occurrence
  * one surface pattern raises precision: `such as` / `including` / `especially` / `like` between a
    frame and a value marks an enumeration, which is the shape a set answer takes
  * an authored list of frame words or value words appears nowhere — the mapping is a count table, and
    a frame the corpus never discusses simply has no entry (a miss, honestly reported, not a fallback)

Scope limit stated plainly: this is a *distributional* schema, so it knows `clarinet` belongs with
`instruments` because articles talk about them together, not because it knows what a clarinet is.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, Iterable, List, Tuple

_DET = re.compile(
    r"\b(?:the|a|an|this|that|these|those|my|our|his|her|their|some|any)\s+([a-z][a-z'-]{2,})", re.I)
_TOKEN = re.compile(r"[a-z][a-z'-]{2,}")
_ENUM = re.compile(r"\b(?:such as|including|especially|like|e\.g\.|eg)\b", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Closed-class only: these are function words and light verbs, not a topical list.
_STOP = frozenset("""the a an this that these those my our his her their some any and or but if then than
what which who whom when where why how do does did have has had is are was were am be been being will would
could should can may might must i we you he she it they them its there here with about of to in on at for
from by as not no yes very really so too just also still even only all both each every more most less least
many much other another such own same any each either neither nor per into over under between during before
after above below off out up down again further once now then once also however therefore because while
said says say make made get got go went come came take took give gave know knew think thought want wanted
one two three four five six seven eight nine ten first second third next last new old good bad big small
""".split())


def _sentences(text: str) -> List[str]:
    return [s for s in _SENT_SPLIT.split(text or "") if 20 <= len(s) <= 400]


def _fold(w: str) -> str:
    """Fold a regular plural. Inflection, not knowledge: `activities` -> `activity`."""
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and w[-3] in "sxzh":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _frames_in(sent: str) -> List[Tuple[int, str]]:
    """Frame candidates: any content token. A frame noun need not sit after a determiner — plural
    abstracts (`activities`, `events`) rarely do, and requiring it silently emptied the table
    (measured: `activities` had a frame count of 91 against 400k sentences)."""
    out: List[Tuple[int, str]] = []
    low = sent.lower()
    for m in _TOKEN.finditer(low):
        w = m.group(0)
        if w in _STOP:
            continue
        out.append((m.start(), _fold(w)))
    return out


# words that appear inside a list but are not members of it
_ENUM_FILLER = frozenset("""may might can could will would shall should also often usually sometimes
called known referred described considered include includes including included other others another
similar various different several following examples example part parts kind kinds type types sort""".split())

_ENUM_HEAD = re.compile(
    r"\b(?:such as|including|especially|like|e\.g\.|eg)\s+(?:the\s+|a\s+|an\s+|some\s+)?([a-z][a-z'-]{2,})",
    re.I)


def _nouns(sent: str) -> List[Tuple[int, str]]:
    """Value candidates, folded for number.

    Two sources, both closed-class evidence: a token after a determiner, and a token right after an
    enumeration marker (`such as hiking`, `including violin`). The second matters more than it looks —
    activity and instrument lists live in enumerations, and a determiner-only census never sees
    `hiking`, which is why `activities -> hiking` scored 0.0 before this was added.
    """
    out: List[Tuple[int, str]] = []
    for m in _DET.finditer(sent):
        w = m.group(1).lower()
        if w not in _STOP:
            out.append((m.start(), _fold(w)))
    low = sent.lower()
    for m in _ENUM.finditer(low):
        span = low[m.end(): m.end() + 90]
        span = re.split(r"[.;:!?()\[\]]", span)[0]
        for tm in _TOKEN.finditer(span):
            w = tm.group(0)
            if w in _STOP or w in _ENUM_FILLER:
                continue
            out.append((m.end() + tm.start(), _fold(w)))
    return out


class CorpusSchema:
    """P(value | frame) as PMI over sentence co-occurrence, with an enumeration boost."""

    def __init__(self) -> None:
        self.pairs: Dict[str, Dict[str, float]] = {}
        self.frame_count: Dict[str, int] = {}
        self.value_count: Dict[str, int] = {}
        self.total_values: int = 0
        self.sentences_seen: int = 0

    # ---- learning ------------------------------------------------------------------------------
    def observe(self, text: str) -> None:
        for sent in _sentences(text):
            values = _nouns(sent)
            if len(values) < 2:
                continue
            frames = _frames_in(sent)
            self.sentences_seen += 1
            enum_sites = [m.start() for m in _ENUM.finditer(sent)]
            # a value counts once per sentence, so PMI compares sentence-level co-occurrence
            for _p, v in values:
                self.value_count[v] = self.value_count.get(v, 0) + 1
            for fi, (fpos, f) in enumerate(frames):
                self.frame_count[f] = self.frame_count.get(f, 0) + 1
                for vi, (vpos, v) in enumerate(values):
                    if vpos == fpos:
                        continue
                    w = 1.0
                    if enum_sites:
                        # an enumeration marker between the frame and the value marks the value as a
                        # member of the frame's set
                        lo, hi = min(fpos, vpos), max(fpos, vpos)
                        if any(lo < e < hi for e in enum_sites) and fi < vi:
                            w = 3.0
                    d = self.pairs.setdefault(f, {})
                    d[v] = d.get(v, 0.0) + w

    def build(self, texts: Iterable[str], max_sentences: int = 400_000) -> "CorpusSchema":
        for t in texts:
            if self.sentences_seen >= max_sentences:
                break
            self.observe(t)
        self.total_values = self.sentences_seen
        return self

    # ---- inference -----------------------------------------------------------------------------
    def pmi(self, frame: str, value: str) -> float:
        d = self.pairs.get(frame)
        if not d or value not in d:
            return 0.0
        joint = d[value]
        n = max(self.sentences_seen, 1)
        p_joint = joint / n
        p_f = self.frame_count.get(frame, 0) / n
        p_v = self.value_count.get(value, 0) / n
        if p_joint <= 0 or p_f <= 0 or p_v <= 0:
            return 0.0
        return math.log(p_joint / (p_f * p_v))

    def score(self, frame: str, value: str) -> float:
        """Association of one value phrase with a frame, from its head noun.

        A multiword value scores as its best single token so `playing the violin` and `violin` are
        comparable, and an unseen frame scores 0.0 rather than a default — the caller must handle that
        a schema can simply lack the frame.
        """
        if not frame:
            return 0.0
        frame = _fold(frame)
        toks = [_fold(w) for w in _TOKEN.findall(str(value).lower()) if w not in _STOP]
        if not toks:
            return 0.0
        return max(self.pmi(frame, t) for t in toks)

    def rank(self, frame: str, candidates: Iterable[str], k: int = 8) -> List[str]:
        scored = [(self.score(frame, c), c) for c in candidates]
        scored.sort(key=lambda x: -x[0])
        return [c for s, c in scored[:k]]

    # ---- persistence ---------------------------------------------------------------------------
    def save(self, path: str, frames: int = 20_000, values_per_frame: int = 400) -> None:
        keep: Dict[str, Dict[str, float]] = {}
        top_frames = sorted(self.pairs.items(), key=lambda kv: -self.frame_count.get(kv[0], 0))[:frames]
        for f, d in top_frames:
            items = sorted(d.items(), key=lambda kv: -kv[1])[:values_per_frame]
            keep[f] = {v: round(c, 3) for v, c in items}
        payload = {
            "sentences_seen": self.sentences_seen,
            "total_values": self.total_values,
            "frame_count": {f: self.frame_count.get(f, 0) for f in keep},
            "value_count": {v: self.value_count.get(v, 0)
                            for f in keep for v in keep[f]},
            "pairs": keep,
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "CorpusSchema":
        s = cls()
        if not os.path.exists(path):
            return s
        with open(path, encoding="utf-8") as fh:
            p = json.load(fh)
        s.sentences_seen = int(p.get("sentences_seen") or 0)
        s.total_values = int(p.get("total_values") or 1)
        s.frame_count = {k: int(v) for k, v in (p.get("frame_count") or {}).items()}
        s.value_count = {k: int(v) for k, v in (p.get("value_count") or {}).items()}
        s.pairs = {f: {v: float(c) for v, c in d.items()}
                   for f, d in (p.get("pairs") or {}).items()}
        return s


_CACHE: Dict[str, CorpusSchema] = {}


def load_default(path: str | None = None) -> CorpusSchema:
    """Load (once) the schema shipped in `data/`. Missing file yields an empty schema, never a guess."""
    p = path or os.environ.get("RAVANA_CORPUS_SCHEMA") or \
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))), "data", "corpus_schema.json")
    p = os.path.normpath(p)
    if p not in _CACHE:
        _CACHE[p] = CorpusSchema.load(p)
    return _CACHE[p]
