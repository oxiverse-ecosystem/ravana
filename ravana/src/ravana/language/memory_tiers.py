"""Two-tier memory: cheap episodic writes, gated semantic admission.

Why two tiers
-------------
Complementary Learning Systems (McClelland, McNaughton & O'Reilly 1995): the
hippocampus writes each episode once with sparse pattern-separated codes, while
neocortex integrates slowly over interleaved examples, because fast cortical learning of
arbitrary pairs causes catastrophic interference.

Translated to this system: an extracted proposition must NEVER enter long-term semantic
memory in the pass that parsed it. First exposure creates a non-authoritative episodic
record; promotion requires surviving at least one consolidation cycle, weighed by
schema fit and novelty.

Routing table (van Kesteren et al. 2012 - schema fit and novelty are dissociable):
    high fit + low novelty   -> redundant, drop          (Rescorla-Wagner blocking)
    high fit + high novelty  -> fast track: 1 cycle, then promote
    low  fit + high novelty  -> episodic, high replay priority
    low  fit + low novelty   -> drop

Confidence is an ATTRIBUTION, not a tag (Johnson, Hashtroudi & Lindsay 1993): the
feature vector is stored and the score is derived from it, so any admission can be
re-derived and audited later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Weights are deliberately tiny and interpretable; they are not fitted to the
# evaluation set. Anything that changes them must be a measured, reported delta.
W = {
    "parse_complete": 1.2,     # all slots from one clause
    "grounded": 1.1,           # object head is a known class
    "source_trust": 0.9,       # provenance prior
    "cross_source": 0.8,       # independent sources asserting it
    "competes": -0.7,          # subject already has a different target for this relation
}
BIAS = -1.6


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def score(features: Dict[str, float]) -> float:
    z = BIAS + sum(W.get(k, 0.0) * v for k, v in features.items())
    return _sigmoid(z)


@dataclass
class Episode:
    subject: str
    relation: str
    target: str
    features: Dict[str, float] = field(default_factory=dict)
    provenance: str = ""
    strength: float = 1.0
    replays: int = 0
    cycle_added: int = 0
    confirmed: int = 1

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.subject.lower(), self.relation.lower(), self.target.lower())


@dataclass
class Fact:
    subject: str
    relation: str
    target: str
    confidence: float
    features: Dict[str, float]
    provenance: List[str] = field(default_factory=list)
    cycle_admitted: int = 0
    supports: int = 1


class TwoTierMemory:
    """Episodic buffer + semantic store with replay-based consolidation."""

    def __init__(self, fit_hi: float = 0.5, novelty_hi: float = 0.5,
                 decay: float = 0.5, floor: float = 0.15) -> None:
        self.episodic: Dict[Tuple[str, str, str], Episode] = {}
        self.semantic: Dict[Tuple[str, str, str], Fact] = {}
        self.cycle = 0
        self.fit_hi = fit_hi
        self.novelty_hi = novelty_hi
        self.decay = decay
        self.floor = floor
        self.log: Dict[str, int] = {}

    # ---------- schema fit and novelty ----------
    def schema_fit(self, relation: str, include_episodic: bool = False) -> float:
        """How much this relation already has a populated schema.

        `include_episodic` exists because of a measured DEADLOCK (P42): promotion needs
        `fit >= 0.5`, fit counted promoted facts only, so a relation type that had never
        been promoted could never promote - the schema could not bootstrap, and full
        articles produced 30 durable facts that were all `is_a`. Counting the episodic
        buffer as PROVISIONAL schema breaks that circle without letting anything become
        durable without a consolidation cycle; the buffer is exactly what a cycle acts on.
        """
        n = sum(1 for f in self.semantic.values() if f.relation == relation)
        if include_episodic:
            n = sum(1 for f in list(self.semantic.values()) + list(self.episodic.values())
                    if f.relation == relation)
        return min(1.0, n / 8.0)

    def class_support(self, subject: str, relation: str) -> float:
        """Support from CLASS-MATES rather than from re-assertion of this subject.

        Measured (P40): corroboration across sources is structurally unavailable on
        one-summary-per-source data - relation overlap between sources is 0-1 relations
        out of 3-5, and an ORACLE head matcher changed nothing. So the redundancy prior
        has to operate one level up: if `gold is_a metal` is known and other metals carry
        this relation, a new fact about gold inherits part of that support. That is
        inductive generalisation, and it is exactly the schema mechanism from Tse et al.
        2007 - but it can also propagate one member's mistake to its class, so caller
        must report it separately.
        """
        subj = (subject or "").strip().lower()
        parents = set()
        for f in list(self.semantic.values()) + list(self.episodic.values()):
            if f.relation == "is_a" and f.subject.strip().lower() == subj:
                parents.add(f.target.strip().lower().split()[-1])
        if not parents:
            return 0.0
        n = 0
        for f in self.semantic.values():
            if f.relation != relation:
                continue
            other = f.subject.strip().lower()
            if other == subj:
                continue
            if other in parents:
                n += 1          # the class itself carries the relation
                continue
            for g in list(self.semantic.values()) + list(self.episodic.values()):
                if (g.relation == "is_a" and g.subject.strip().lower() == other
                        and g.target.strip().lower().split()[-1] in parents):
                    n += 1
                    break
        return min(1.0, n / 4.0)

    def novelty(self, subject: str, relation: str, target: str) -> float:
        """1 - best surface overlap with what is already believed for this slot."""
        cands = [f.target for f in self.semantic.values()
                 if f.subject == subject.lower() and f.relation == relation.lower()]
        if not cands:
            return 1.0
        tgt = set(target.lower().split())
        best = 0.0
        for c in cands:
            other = set(c.lower().split())
            inter = len(tgt & other)
            union = max(len(tgt | other), 1)
            best = max(best, inter / union)
        return 1.0 - best

    # ---------- the one entry point ----------
    def observe(self, subject: str, relation: str, target: str,
                features: Optional[Dict[str, float]] = None,
                provenance: str = "", support: float = 1.0) -> str:
        """Route one extracted proposition. Returns the decision, for the audit log."""
        features = dict(features or {})
        key = (subject.lower(), relation.lower(), target.lower())
        fit = self.schema_fit(relation)
        nov = self.novelty(subject, relation, target)

        if fit >= self.fit_hi and nov < self.novelty_hi:
            decision = "dropped_redundant"
        elif fit >= self.fit_hi and nov >= self.novelty_hi:
            decision = "episodic_fasttrack"
        elif nov >= self.novelty_hi:
            decision = "episodic_priority"
        else:
            decision = "dropped_unfamiliar"

        if decision.startswith("dropped"):
            self.log[decision] = self.log.get(decision, 0) + 1
            return decision

        ep = self.episodic.get(key)
        if ep is None:
            self.episodic[key] = Episode(subject, relation, target, features,
                                         provenance, cycle_added=self.cycle,
                                         confirmed=support)
        else:
            # `support` carries CORROBORATION from another source. Without it, a fact
            # stated twice in different words ("a chemical element" / "a metal") never
            # counted as agreement, because the exact keys differ - measured: 0 of 6
            # subjects ever corroborated.
            ep.strength += support
            ep.confirmed += support
            if provenance and provenance not in (ep.provenance or ""):
                ep.provenance = (ep.provenance + "|" + provenance)[:200]
        self.log[decision] = self.log.get(decision, 0) + 1
        return decision

    # ---------- consolidation ----------
    def consolidate(self, cycles: int = 1) -> Dict[str, int]:
        """Replay the episodic buffer; admit what survives into semantic memory.

        Interleaving: each admitted fact is checked against existing semantic facts of
        the same relation, which is the CLS requirement that new material not be
        learned in isolation.
        """
        promoted = 0
        decayed = 0
        for _ in range(cycles):
            self.cycle += 1
            for key in list(self.episodic.keys()):
                ep = self.episodic[key]
                # dwell: never admit in the same cycle it was written
                if ep.cycle_added >= self.cycle:
                    continue
                ep.replays += 1
                import os as _os
                # provisional fit: the buffer counts, so a novel relation can bootstrap
                fit = self.schema_fit(ep.relation, include_episodic=True)
                cls = 0.0
                if _os.environ.get("RAVANA_CLASS_SUPPORT", "0") == "1":
                    cls = self.class_support(ep.subject, ep.relation)
                conf = score(ep.features) * min(1.0, ep.strength)
                conf = conf + (0.15 if fit >= self.fit_hi else 0.0)
                if (ep.confirmed >= 2
                        or (fit >= self.fit_hi and conf >= 0.6)
                        or (cls >= 0.5 and conf >= 0.6)
                        or (ep.features.get("structured", 0.0) >= 1.0
                            and conf >= 0.6)):
                    # a key/value row from a curated block is not an extraction guess:
                    # it does not need to recur before it is trusted. Measured (P45):
                    # without this, 46 gold attributes decayed to nothing because each
                    # one appears exactly once.
                    self.semantic[key] = Fact(
                        ep.subject, ep.relation, ep.target, min(1.0, conf),
                        dict(ep.features),
                        [ep.provenance] if ep.provenance else [],
                        cycle_admitted=self.cycle, supports=ep.confirmed)
                    del self.episodic[key]
                    promoted += 1
                else:
                    ep.strength *= self.decay
                    if ep.replays >= 2 and ep.strength < self.floor:
                        del self.episodic[key]
                        decayed += 1
        return {"promoted": promoted, "decayed": decayed,
                "episodic": len(self.episodic), "semantic": len(self.semantic)}

    # ---------- reverse replay: credit assignment ----------
    def credit(self, subject: str, relation: str, target: str,
               eta: float = 0.2) -> float:
        """A conclusion was verified: boost the episode that supplied it.

        Foster & Wilson 2006 - awake replay runs backwards from the outcome, which is
        how a later verification reaches back to its premises.
        """
        key = (subject.lower(), relation.lower(), target.lower())
        ep = self.episodic.get(key)
        if ep is None:
            fact = self.semantic.get(key)
            if fact is not None:
                fact.confidence = min(1.0, fact.confidence + eta * 0.5)
                fact.supports += 1
                return fact.confidence
            return 0.0
        ep.strength += eta * 2.0
        ep.confirmed += 1
        return ep.strength

    def audit(self, subject: str, relation: str, target: str) -> Optional[dict]:
        """Everything needed to re-derive an admission decision."""
        key = (subject.lower(), relation.lower(), target.lower())
        f = self.semantic.get(key)
        if f is None:
            ep = self.episodic.get(key)
            if ep is None:
                return None
            return {"tier": "episodic", "features": ep.features,
                    "recomputed_confidence": round(score(ep.features), 3),
                    "replays": ep.replays, "confirmed": ep.confirmed}
        return {"tier": "semantic", "features": f.features,
                "recomputed_confidence": round(score(f.features), 3),
                "confidence": round(f.confidence, 3),
                "cycle_admitted": f.cycle_admitted, "supports": f.supports,
                "provenance": f.provenance}
