"""Graded attribute-type lexicon + slot inventory (learned, never argmax).

Implements docs/PLAN_TYPE_ACQUISITION.md §2. Design constraints that come from the
measured behaviour of this system, not from taste:

* **Graded, never argmax.** A word carries a distribution over classes. Below the
  threshold it is UNTYPED and contributes nothing. The measured hard-filter arm
  (46/560 vs 72/560 for BM25) is the reason: a type that is wrong 43% of the time on
  the gold must not be allowed to delete candidates.
* **Fail-open.** If the question's attribute does not type, admissibility returns True
  for everything. Abstention must never filter.
* **Promotion is separate from observation.** Clauses accumulate evidence in a slot
  inventory; only a consolidation pass writes into the lexicon, and only after k
  independent consistent observations (k=10 recognition, k=30 distribution). This is
  the complementary-learning-systems split: fast episodic records, slow statistical
  consolidation.
* **No hand-authored answers.** Seeds may exist (the algorithm the corpus-size evidence
  supports at this scale), but a class's membership is learned from observations and
  carries a support count.

Everything here is pure data + arithmetic: no engine import, no I/O beyond an explicit
save/load, so it is unit-testable and cannot perturb a live turn.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

WORD = re.compile(r"[a-z']+")
STOP = set("""a an the of and or to in on at for with from by that which who whom is are
was were be been being it its this these those as such may can one ones
what who how which where when why did does do has have had will would should could
there here i me my we our you your he she they them""".split())

K_RECOGNITION = 10
K_DISTRIBUTION = 30
THETA = 0.45          # a class must clear this to be usable for filtering
MARGIN = 0.15         # ...and must beat the runner-up by this much, or it ABSTAINS


def norm_words(text: str) -> List[str]:
    out = []
    for w in WORD.findall((text or "").lower()):
        w = w.strip("'")
        if w.endswith("'s"):
            w = w[:-2]
        if w and w not in STOP and len(w) > 2:
            out.append(w)
    return out


class TypeLexicon:
    """word -> {class: support}. Read as a graded distribution, never argmax."""

    def __init__(self) -> None:
        self.members: Dict[str, Dict[str, float]] = {}

    # -- write -------------------------------------------------------------
    def observe(self, word: str, klass: str, weight: float = 1.0) -> None:
        if not word or not klass:
            return
        d = self.members.setdefault(word, {})
        d[klass] = d.get(klass, 0.0) + float(weight)

    def promote(self, word: str, klass: str, support: int) -> None:
        """Consolidation: a support count becomes a graded membership weight."""
        if support <= 0:
            return
        w = support / (support + 5.0)
        self.members.setdefault(word, {})[klass] = max(
            self.members.get(word, {}).get(klass, 0.0), w)

    # -- read --------------------------------------------------------------
    def distribution(self, word: str) -> Dict[str, float]:
        raw = self.members.get(word) or {}
        tot = sum(raw.values())
        if tot <= 0:
            return {}
        return {k: v / tot for k, v in raw.items()}

    def type_of(self, word: str, theta: float = THETA,
                margin: float = MARGIN) -> Optional[str]:
        """Graded read-out with a MARGIN test -- never argmax.

        A 50/50 split (`woman` -> identity 0.5 / family 0.5) must ABSTAIN. The first
        version of this function returned the alphabetically-first winner because
        `max()` breaks ties arbitrarily and 0.5 cleared theta; the test caught it.
        Ambiguous membership is precisely the case that must contribute nothing.
        """
        dist = self.distribution(word)
        if not dist:
            return None
        ranked = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        best, w = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if w < theta or (w - second) < margin:
            return None
        return best

    def question_classes(self, text: str, theta: float = THETA) -> Dict[str, float]:
        """Classes the question's attribute words support, with weights."""
        out: Dict[str, float] = {}
        for w in norm_words(text):
            for k, p in self.distribution(w).items():
                if p >= theta:
                    out[k] = max(out.get(k, 0.0), p)
        return out

    # -- admissibility -----------------------------------------------------
    def admissible(self, clause_types: Iterable[str],
                   q_classes: Dict[str, float], theta: float = THETA) -> bool:
        """FAIL-OPEN type match.

        Returns True when the question did not type (nothing to filter on), and True
        when the clause carries one of the demanded classes. Only a clause that is
        typed and matches none of the demanded classes is rejected — which is the
        one case the measured evidence supports acting on.
        """
        if not q_classes:
            return True
        ct = set(t for t in clause_types if t)
        if not ct:
            return True                    # untyped clause: abstain, never filter
        return bool(ct & set(q_classes))

    # -- persistence -------------------------------------------------------
    def to_json(self) -> dict:
        return {"version": 1, "members": self.members}

    @classmethod
    def from_json(cls, blob: dict) -> "TypeLexicon":
        lex = cls()
        lex.members = {k: {kk: float(vv) for kk, vv in v.items()}
                       for k, v in (blob.get("members") or {}).items()}
        return lex

    def save(self, path: str) -> str:
        payload = self.to_json()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)              # atomic: a killed save cannot truncate
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: str) -> "TypeLexicon":
        if not os.path.exists(path):
            return cls()
        try:
            with open(path, encoding="utf-8") as fh:
                return cls.from_json(json.load(fh))
        except Exception:
            return cls()                   # a runtime-generated file must degrade


class SlotInventory:
    """(predicate, filler) -> class evidence. The slow, statistical half.

    Promotion is per PAIR. The first version promoted every filler in a slot once the
    slot's class support passed k, which wrote 16,770 entries from 1,677 and typed
    `cat`, `sun` and `psychology` identically as `location` -- a filler must carry its
    own evidence, not inherit its neighbour's.
    """

    def __init__(self) -> None:
        self.slots: Dict[str, Dict[str, Dict[str, int]]] = {}   # key -> filler -> {class: n}

    @staticmethod
    def key(predicate: str, role: str = "patient") -> str:
        return f"{predicate}|{role}"

    def observe(self, predicate: str, filler: str, klass: str = "",
                role: str = "patient") -> None:
        if not filler or not klass:
            return
        k = self.key(predicate, role)
        f = self.slots.setdefault(k, {}).setdefault(filler, {})
        f[klass] = f.get(klass, 0) + 1

    def promotable(self, k_min: int = K_RECOGNITION) -> List[Tuple[str, str, int]]:
        """(filler, class, support) for PAIRS that have earned a lexicon entry."""
        out = []
        for _k, fillers in self.slots.items():
            for filler, classes in fillers.items():
                for klass, n in classes.items():
                    if n >= k_min:
                        out.append((filler, klass, n))
        return out

    def promote_into(self, lexicon: TypeLexicon, k_min: int = K_RECOGNITION) -> int:
        n = 0
        for word, klass, support in self.promotable(k_min):
            lexicon.promote(word, klass, support)
            n += 1
        return n

    def to_json(self) -> dict:
        return {"version": 2, "slots": self.slots}

    @classmethod
    def from_json(cls, blob: dict) -> "SlotInventory":
        inv = cls()
        inv.slots = {k: {f: {kk: int(vv) for kk, vv in c.items()}
                         for f, c in fillers.items()}
                     for k, fillers in (blob.get("slots") or {}).items()}
        return inv
