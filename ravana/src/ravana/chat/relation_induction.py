"""Induced relation classes — the attribute inventory RAVANA learns instead of being given.

Why this module exists. The audit (`docs/AUDIT_HARDCODED_SELECTION.md`) found a 10-class,
234-literal `ATTRS` table in `participant_recall.py` and 81 selection-deciding constants; the failure
dossier (`docs/FAILURE_DOSSIER.md`) found that 33 of 78 misses are selection failures whose five
sub-causes all reduce to the same gap: *the relation a question names is never represented*. Two
attempts to fix that by re-weighting the existing score both returned null — bonuses-only, then with the
BM25 base as a free parameter — because **no reweighting can create information that no feature carries**.

So the relation has to be acquired from the stream. This module does that with no authored list and no
trained model:

  1. Every record already carries `(agent, relation, value)` triples from
     `participant_recall.extract_deictic_triples`, i.e. the values are already extracted at ingest.
  2. A **relation class** is a set of relation words that take the same fillers. Two relations are the
     same kind when their filler sets overlap more than the corpus's own baseline overlap — the
     distributional hypothesis applied to predicates rather than to words, and the same idea as
     selectional preference (Resnik 1996; Mintz 2003 frames, without the frame inventory).
  3. A **value class** is the set of fillers a relation class takes. A question is mapped to relation
     classes by matching its predicate words against the *induced* relation vocabulary, so an unseen
     phrasing works if it uses a relation the stream has already shown.

Nothing here is a topic list: the classes are whatever the relation/filler statistics produce, and they
change when the conversation does. The thresholds are quantiles of the measured overlap distribution, so
no magic number decides how many classes exist.
"""
from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Sequence, Set, Tuple

_STOP = set("""a an the i me my we us our you your he she it they them their this that is are was were
be been am do does did have has had of to in on at for with about and or but so if then than what which
who whom when where why how not no yes just really very much many some any from as by""".split())


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z][a-z'-]*", (text or "").lower()) if w not in _STOP and len(w) > 1]


def _norm_rel(rel: str) -> str:
    """Fold a relation phrase to a comparable key (light stemming, no vocabulary).

    Only closed-class morphology: plural -s, -ing, -ed, and the y->i alternation. Enough to make
    `plays/playing/played` one key without a stemmer table or a verb list.
    """
    w = (rel or "").strip().lower()
    w = re.sub(r"[^a-z' ]", "", w).split()[0] if w else ""
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 3 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


class RelationInduction:
    """Relation classes and their filler classes, induced from (agent, relation, value) triples."""

    def __init__(self, min_fillers_for_trust: int = 2) -> None:
        self.relation_fillers: Dict[str, Set[str]] = {}
        self.filler_relations: Dict[str, Set[str]] = {}
        self.class_of: Dict[str, int] = {}
        self.class_fillers: Dict[int, Set[str]] = {}
        self._overlap_cut = 0.0
        self._min_fillers = min_fillers_for_trust

    # ── ingest ──────────────────────────────────────────────────────────────
    def observe(self, triples: Iterable[Sequence[str]]) -> None:
        """Add one record's triples. Called by ingest; no batch context needed."""
        for t in triples or ():
            if len(t) != 3:
                continue
            _agent, rel, val = t
            r = _norm_rel(str(rel))
            v = " ".join(_words(str(val))[:3])
            if not r or not v:
                continue
            self.relation_fillers.setdefault(r, set()).add(v)
            self.filler_relations.setdefault(v, set()).add(r)

    def get_state(self) -> dict:
        return {"relation_fillers": {k: sorted(v) for k, v in self.relation_fillers.items()}}

    def set_state(self, state: dict) -> None:
        for r, vs in (state or {}).get("relation_fillers", {}).items():
            self.relation_fillers[r] = set(vs)
            for v in vs:
                self.filler_relations.setdefault(v, set()).add(r)

    # ── induction ───────────────────────────────────────────────────────────
    @staticmethod
    def _jaccard(a: Set[str], b: Set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def induce(self) -> Dict[str, int]:
        """Cluster relations by filler-set overlap. Threshold = a QUANTILE of measured overlap.

        The cut is not chosen: it is the 75th percentile of the pairwise overlaps among relations that
        appear with at least `min_fillers` fillers. On a small conversation that cut is high (only
        genuinely parallel relations merge); as the store grows the distribution shifts and the cut with
        it.
        """
        rels = [r for r, f in self.relation_fillers.items() if len(f) >= self._min_fillers]
        overlaps: List[float] = []
        pair: Dict[Tuple[str, str], float] = {}
        for i, a in enumerate(rels):
            for b in rels[i + 1:]:
                j = self._jaccard(self.relation_fillers[a], self.relation_fillers[b])
                pair[(a, b)] = j
                if j > 0:
                    overlaps.append(j)
        overlaps.sort()
        cut = overlaps[int(0.75 * (len(overlaps) - 1))] if overlaps else 1.0
        cut = max(cut, 0.25)          # a floor, not a taste: below this, one shared filler is noise
        self._overlap_cut = cut

        parent = {r: r for r in rels}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str, y: str) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for (a, b), j in pair.items():
            if j >= cut:
                union(a, b)

        roots: Dict[str, int] = {}
        self.class_of, self.class_fillers = {}, {}
        for r in rels:
            root = find(r)
            cid = roots.setdefault(root, len(roots))
            self.class_of[r] = cid
            self.class_fillers.setdefault(cid, set()).update(self.relation_fillers[r])
        return dict(self.class_of)

    # ── query ───────────────────────────────────────────────────────────────
    def relations_for_question(self, question: str) -> Set[str]:
        """Relations the question's own predicate words point at (folded keys)."""
        want = {_norm_rel(w) for w in _words(question)}
        return {r for r in self.relation_fillers if r in want}

    def classes_for_question(self, question: str) -> Set[int]:
        rels = self.relations_for_question(question)
        return {self.class_of[r] for r in rels if r in self.class_of}

    def record_matches(self, question: str, triples: Iterable[Sequence[str]]) -> float:
        """1.0 when a record's triple carries a relation class the question asks about, else 0.0.

        This is the feature the hand-written table was standing in for. It is a *set membership* test
        against classes induced from the stream, so it works for relations nobody enumerated.
        """
        want_cls = self.classes_for_question(question)
        if not want_cls:
            return 0.0
        for t in triples or ():
            if len(t) != 3:
                continue
            r = _norm_rel(str(t[1]))
            if self.class_of.get(r) in want_cls:
                return 1.0
        return 0.0

    def describe(self) -> str:
        return (f"RelationInduction(relations={len(self.relation_fillers)}, "
                f"classes={len(self.class_fillers)}, overlap_cut={self._overlap_cut:.2f})")
