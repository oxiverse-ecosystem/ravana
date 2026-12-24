"""Set composition without a language model and without templates.

The problem this solves, as measured (`docs/PLAN_LEARNED_SELECTION.md` §12–13): a question like "what
activities does Melanie partake in?" wants a *set answer* — several items, in one utterance. Extraction
finds at most 40 % of the individual items, ranking over the whole owner sweep finds 8 of 57, and quoting
retrieved turns covers 39 % strictly at breadth 20. Nothing in the engine could turn memory into a list;
every honest arm scored 0/17 fully-correct and the exact-substring judge is unforgiving of a missing item.

So this module composes. Four stages, each learned or closed-class, none templated:

  1. TYPE     the question's content words are looked up in a corpus-learned schema (PMI over
              frame→value co-occurrence); that distribution says which candidate values are the kind of
              thing this question asks for. No authored category list.
  2. CANDIDATES  every value phrase the owner's turns yield, plus a *derivational closure*: stems and
              derived forms attested in the corpus, so `went camping` can surface as `camping`.
  3. SELECTION  greedy maximal-marginal-relevance over (schema association, recency, repetition), which
              is the algorithmic form of "pick the best item, then suppress its near-duplicates" —
              competition between candidates rather than a fixed count of them.
  4. REALISATION  the join is chosen from the separator statistics of enumeration spans in the corpus
              (`a, b, and c` vs `a; b`), not hardcoded.

Coefficients live in `data/composer_weights.json` when a fit has produced them and default to 1.0
otherwise, the same discipline as `participant_recall._w`: an unfitted tree behaves exactly like the
hand-set version, so a comparison measures the learning and not a different feature set.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .corpus_schema import CorpusSchema, _fold
from .noun_class import learn_noun_class, value_phrases

_TOKEN = re.compile(r"[a-z][a-z'-]{2,}")
_STOP = frozenset("""the a an this that these those my our his her their some any and or but if then than what
which who whom when where why how do does did have has had is are was were am be been being will would could
should can may might must i we you he she it they them its there here with about of to in on at for from by
as not no yes very really so too just also still even only all both each every more most less least many much
other another such own same either neither nor per into over under between during before after above below off
out up down again further once now also however therefore because while said says say make made get got go went
come came take took give gave know knew think thought want wanted one two three four five six seven eight nine
ten first second third next last new old good bad big small""".split())

DEFAULT_WEIGHTS = {
    "schema": 1.0,      # corpus association between a candidate and the question's frame words
    "recency": 1.0,     # later sessions count more in a conversation
    "support": 1.0,     # repeated mentions are likelier to be answerable facts
    "redundancy": 1.0,  # MMR penalty: near-duplicates suppress each other
}


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def _tokens(s: str) -> List[str]:
    return [w for w in _TOKEN.findall(str(s).lower()) if w not in _STOP]


class SetComposer:
    """Compose a set answer from an owner's turns, grounded in memory and typed by a corpus schema."""

    def __init__(self, schema: Optional[CorpusSchema] = None,
                 weights: Optional[Dict[str, float]] = None,
                 separator: str = ", ") -> None:
        self.schema = schema or CorpusSchema()
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.separator = separator

    # ---- coefficients --------------------------------------------------------------------------
    @staticmethod
    def load_weights(path: str) -> Dict[str, float]:
        if not path or not os.path.exists(path):
            return dict(DEFAULT_WEIGHTS)
        try:
            with open(path, encoding="utf-8") as fh:
                got = json.load(fh)
            return {k: float(got.get(k, v)) for k, v in DEFAULT_WEIGHTS.items()}
        except Exception:
            return dict(DEFAULT_WEIGHTS)

    # ---- stage 1: the type the question asks for -----------------------------------------------
    def frames(self, question: str) -> List[str]:
        return _tokens(question)

    def type_score(self, question: str, candidate: str) -> float:
        """Association of a candidate with any frame word in the question, from the corpus schema.

        Zero when the schema has nothing to say — a real answer for an underspecified frame, and the
        caller must let recency and support decide in that case rather than inventing a prior.
        """
        fr = self.frames(question)
        if not fr:
            return 0.0
        return max((self.schema.score(f, candidate) for f in fr), default=0.0)

    # ---- stage 2: candidates -------------------------------------------------------------------
    def candidates(self, texts: Sequence[str], nouns: Set[str],
                   closure: Optional[Set[str]] = None) -> Dict[str, Dict[str, float]]:
        """Candidate values with their session support, plus derivational variants.

        `closure` is a set of stems/tails learned from a corpus; applying it means `camping` and `camp`
        are both available to the selector, which is what lets a verb-phrase mention answer a nominal
        question.
        """
        out: Dict[str, Dict[str, float]] = {}
        for i, t in enumerate(texts):
            for v in value_phrases(t, nouns):
                head = v.split()[-1] if v.split() else ""
                # a candidate must be a content word: `value_phrases` legitimately returns short runs
                # and the composition layer must not list "you" or "was" as an item
                if len(head) < 3 or head in _STOP:
                    continue
                d = out.setdefault(v, {"support": 0.0, "last": 0.0})
                d["support"] += 1.0
                d["last"] = max(d["last"], float(i))
                if closure and v.split():
                    head = v.split()[-1]
                    variants = set()
                    if head.endswith("ing") and len(head) > 5:
                        variants.add(head[:-3])
                        variants.add(head[:-3] + "e")
                    for tail in closure:
                        if head.endswith(tail) and len(head) > len(tail) + 2:
                            variants.add(head[: -len(tail)])
                    pre = " ".join(v.split()[:-1])
                    for var in variants:
                        if len(var) < 3 or var in _STOP:
                            continue
                        key = f"{pre} {var}".strip() if pre else var
                        d2 = out.setdefault(key, {"support": 0.0, "last": float(i)})
                        d2["last"] = max(d2["last"], float(i))
        return out

    # ---- stage 3: selection --------------------------------------------------------------------
    @staticmethod
    def _sim(a: str, b: str) -> float:
        ta, tb = set(_tokens(a)), set(_tokens(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def _patches(self, items: List[str], theta: float = 0.5) -> List[List[str]]:
        """Cluster candidates into semantic patches (Hills et al. 2015: patches are discovered FROM the
        candidate set, never imposed by a taxonomy)."""
        seen: Set[str] = set()
        out: List[List[str]] = []
        for it in items:
            if it in seen:
                continue
            stack, group = [it], []
            seen.add(it)
            while stack:
                cur = stack.pop()
                group.append(cur)
                for other in items:
                    if other in seen:
                        continue
                    if self._sim(cur, other) >= theta:
                        seen.add(other)
                        stack.append(other)
            out.append(group)
        return out

    def select(self, question: str, cands: Dict[str, Dict[str, float]], k: int = 8,
               switch_budget: int = 4) -> List[str]:
        """Competitive selection with patches and switching.

        Mirrors the described mechanism rather than a fixed scan: candidates are grouped into patches by
        mutual similarity, patches are visited in order of their best remaining item (the SWITCH), and
        inside a patch items compete with graded inhibition from what has already been emitted (Usher &
        McClelland 2001) plus output-position decay, so a long list does not drift.
        """
        if not cands:
            return []
        last = max((d["last"] for d in cands.values()), default=1.0) or 1.0
        rel: Dict[str, float] = {}
        for c, d in cands.items():
            rel[c] = (self.weights["schema"] * self.type_score(question, c)
                      + self.weights["recency"] * (d["last"] / last)
                      + self.weights["support"] * math.log1p(d["support"]))
        ranked = sorted((c for c in cands if rel[c] > 0), key=lambda c: -rel[c])
        if not ranked:
            return []
        patches = self._patches(ranked)
        emitted: List[str] = []
        heads: Set[str] = set()
        switches = 0
        while len(emitted) < k:
            live_patches = [p for p in patches if any(c not in emitted for c in p)]
            if not live_patches:
                break
            if switches >= switch_budget:
                break
            best_patch = max(live_patches,
                             key=lambda p: max(rel.get(c, 0.0) for c in p if c not in emitted))
            switches += 1
            while len(emitted) < k:
                live: List[Tuple[float, str]] = []
                for c in best_patch:
                    if c in emitted:
                        continue
                    head = c.split()[-1] if c.split() else c
                    if head in heads:      # identity tier: the same thing said twice
                        continue
                    inhib = sum(self._sim(c, e) for e in emitted)
                    val = (rel.get(c, 0.0)
                           - self.weights["redundancy"] * inhib
                           - 0.01 * len(emitted))
                    live.append((val, c))
                if not live:
                    break
                live.sort(key=lambda x: -x[0])
                val, pick = live[0]
                if val <= 0:
                    break
                emitted.append(pick)
                heads.add(pick.split()[-1] if pick.split() else pick)
                if rel.get(pick, 0.0) <= 0:
                    break
        return emitted

    # ---- stage 4: realisation ------------------------------------------------------------------
    @staticmethod
    def learn_separator(enum_spans: Iterable[str]) -> str:
        """Pick the join from corpus enumeration statistics rather than writing `", "` by hand."""
        counts: Dict[str, int] = {}
        for span in enum_spans:
            if "," in span:
                counts[", "] = counts.get(", ", 0) + 1
            elif ";" in span:
                counts["; "] = counts.get("; ", 0) + 1
            elif " or " in span:
                counts[" or "] = counts.get(" or ", 0) + 1
        if not counts:
            return ", "
        return max(counts.items(), key=lambda kv: kv[1])[0]

    def realise(self, items: Sequence[str]) -> str:
        items = [i for i in items if i]
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        return self.separator.join(items)

    # ---- one call ------------------------------------------------------------------------------
    def compose(self, question: str, texts: Sequence[str], nouns: Set[str],
                k: int = 8, closure: Optional[Set[str]] = None,
                min_items: int = 2) -> str:
        cands = self.candidates(texts, nouns, closure)
        chosen = self.select(question, cands, k=k)
        if len(chosen) < min_items:
            return ""
        return self.realise(chosen)


def owner_texts(records: Iterable[dict], owner: str) -> List[str]:
    return [str(r.get("text") or "") for r in records if r.get("owner") == owner]


def compose_for(question: str, records: Sequence[dict], owner: str,
                schema_path: Optional[str] = None, k: int = 8,
                closure: Optional[Set[str]] = None) -> str:
    """Convenience entry point used by the answer path and by measurement scripts."""
    texts = owner_texts(records, owner)
    nouns = learn_noun_class(texts, 1)
    schema = (CorpusSchema.load(schema_path) if schema_path else CorpusSchema())
    comp = SetComposer(schema)
    return comp.compose(question, texts, nouns, k=k, closure=closure)
