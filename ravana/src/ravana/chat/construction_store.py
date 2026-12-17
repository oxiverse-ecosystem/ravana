"""Usage-based Construction Store (Goldberg CxG + Basal Ganglia reinforcement).

Defect (Phase 51): `learned_constructions` in `comprehension.py` only handled
comprehension of greetings/farewells/gratitude, while production relied on
frozen Python strings that could never adapt from experience.

Brain mechanism:
* Construction Grammar (Goldberg 1995, 2006): form-meaning pairings stored as
  short structural chunks + argument slots, rather than full-sentence prose.
* Cortico-striatal reinforcement & ACC error monitoring (Dominey; Tomasello):
  constructions carry usage weights updated online by conversational feedback.
  Repeated corrections/failures demote a construction below selection threshold,
  while continuations reinforce it.
* Structural priming / recency budget (Mahowald et al. 2016; Phase 44): recently
  used constructions receive an exponentially decaying recency penalty (tau=3)
  so consecutive turns vary structure without changing referent terms.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

#: Minimum weight before a repeatedly corrected construction is sidelined.
MIN_WEIGHT = 0.25
#: Recency decay constant (turns), matching Phase 44's FrameLedger.
RECENCY_TAU = 3.0

_REL_VP: Dict[str, str] = {
    "is_a": "are kinds of",
    "causal": "lead to",
    "part_of": "are part of",
    "contrastive": "push against",
    "analogical": "work like",
    "temporal": "come before",
    "semantic": "connect to",
}


@dataclass
class Construction:
    cid: str
    act: str
    parts: List[str]          # short tokens (<=3 words) and $slot markers
    weight: float = 1.0
    successes: int = 0
    failures: int = 0
    last_turn: int = -10
    learned: bool = False


def _seed_constructions() -> List[Construction]:
    """Minimal grammatical/closed-class seed constructions (all tokens <= 3 words)."""
    return [
        Construction("unc_1", "uncertain", ["not sure about", "$target", "yet", "$tail"]),
        Construction("unc_2", "uncertain", ["unclear on", "$target", "so far", "$tail"]),
        Construction("unc_3", "uncertain", ["no solid read on", "$target", "yet", "$tail"]),
        Construction("rec_miss_1", "recall_miss", ["not that i", "recall —", "i don't", "have", "$target", "stored yet.", "$qtail"]),
        Construction("rec_miss_2", "recall_miss", ["not that i", "recall —", "don't have", "$target", "stored yet.", "$qtail"]),
        Construction("disamb_1", "disambiguate", ["$target", "has multiple senses —", "which one?"]),
        Construction("disamb_2", "disambiguate", ["several senses for", "$target", "— which one?"]),
        Construction("cur_1", "ask_curiosity", ["curious about", "$target", "— what is it?"]),
        Construction("cur_2", "ask_curiosity", ["unfamiliar with", "$target", "— tell me more?"]),
        Construction("cmp_1", "compare_shared", ["they both", "$rel_vp", "$target", "."]),
        Construction("cmp_2", "compare_shared", ["both", "$rel_vp", "$target", "."]),
        Construction("ack_corr_1", "ack_correction", ["noted —", "$target", "."]),
        Construction("ack_corr_2", "ack_correction", ["fair point —", "rethinking", "$target", "."]),
    ]


class ConstructionStore:
    """Persistent, usage-weighted production construction network."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        self.constructions: Dict[str, Construction] = {}
        self.last_used_cid: str = ""
        for c in _seed_constructions():
            self.constructions[c.cid] = c
        if path and os.path.exists(path):
            self._load()

    def _by_act(self, act: str) -> List[Construction]:
        a = (act or "").strip().lower()
        return [c for c in self.constructions.values() if c.act == a]

    def select(self, act: str, turn: int = 0) -> Optional[Construction]:
        cands = self._by_act(act)
        if not cands:
            return None
        eligible = [c for c in cands if c.weight >= MIN_WEIGHT]
        pool = eligible if eligible else cands

        def _score(c: Construction) -> float:
            recency = 0.0
            if c.last_turn >= 0 and turn >= c.last_turn:
                recency = 0.55 * math.exp(-(turn - c.last_turn) / RECENCY_TAU)
            return c.weight - recency

        return max(pool, key=lambda c: (_score(c), c.weight, c.cid))

    def realize(self, intent, speech_ledger=None, turn: int = 0) -> str:
        c = self.select(getattr(intent, "act", ""), turn=turn)
        if c is None:
            return ""
        tgt = (getattr(intent, "target", "") or "").strip() or "that"
        rel = getattr(intent, "relation", "") or "semantic"
        rel_vp = _REL_VP.get(rel, _REL_VP["semantic"])
        q = bool(getattr(intent, "question", False))
        tail = " — your take?" if q else "."
        qtail = "what was it?" if q else ""

        slots = {
            "$target": tgt,
            "$secondary": (getattr(intent, "secondary", "") or "").strip() or "that",
            "$rel_vp": rel_vp,
            "$tail": tail,
            "$qtail": qtail,
        }
        tokens: List[str] = []
        for p in c.parts:
            val = slots.get(p, p)
            if not val:
                continue
            tokens.append(val)
        text = " ".join(tokens)
        text = text.replace(" .", ".").replace(" ?", "?").replace("  ", " ").strip()
        c.last_turn = turn
        self.last_used_cid = c.cid
        return text

    def record_outcome(self, cid: str, success: bool) -> None:
        c = self.constructions.get(cid)
        if c is None:
            return
        if success:
            c.successes += 1
            c.weight = min(2.0, c.weight + 0.12)
        else:
            c.failures += 1
            c.weight = max(0.05, c.weight * 0.55)
        self._save()

    def feedback_last(self, success: bool) -> None:
        if self.last_used_cid:
            self.record_outcome(self.last_used_cid, success)
            self.last_used_cid = ""

    def acquire(self, act: str, parts: List[str], cid: str = "") -> Construction:
        """Learn a new construction from conversational experience."""
        a = (act or "").strip().lower()
        key = cid or f"learned_{a}_{len(self.constructions) + 1}"
        c = Construction(
            cid=key,
            act=a,
            parts=list(parts),
            weight=1.1,
            learned=True,
        )
        self.constructions[c.cid] = c
        self._save()
        return c

    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            data = {
                cid: {
                    "cid": c.cid,
                    "act": c.act,
                    "parts": c.parts,
                    "weight": c.weight,
                    "successes": c.successes,
                    "failures": c.failures,
                    "last_turn": c.last_turn,
                    "learned": c.learned,
                }
                for cid, c in self.constructions.items()
            }
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
        except Exception:
            pass

    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            for cid, d in (data or {}).items():
                if isinstance(d, dict):
                    self.constructions[cid] = Construction(
                        **{k: d[k] for k in d if k in Construction.__dataclass_fields__}
                    )
        except Exception:
            pass
