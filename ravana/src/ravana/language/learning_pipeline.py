"""The learning pipeline: text -> clause propositions -> gated -> two-tier memory.

This is the seam between extraction (`clause_propositions`) and durability
(`memory_tiers`). It is deliberately one small object so the engine can call it in one
line and tests can drive it without a network.

Order of operations, and why:
  1. clause propositions — broken arguments are never produced (0.91 measured vs 0.67)
  2. per-proposition features — parse completeness, grounding, source trust, competition
  3. TwoTierMemory.observe — NOTHING becomes semantic here; this only routes
  4. consolidate() — a separate, explicit step. Callers that want durability must ask
     for it, which keeps "learned it" and "believes it" different verbs.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Dict, List, Optional, Set

from ravana.language.clause_propositions import propositions, status
from ravana.language.class_equivalence import heads_equivalent
from ravana.language.memory_tiers import TwoTierMemory


def _head(target: str) -> str:
    toks = [t for t in (target or "").lower().split()
            if t not in {"the", "a", "an", "of", "and", "or", "to", "in", "with",
                         "its", "their"}]
    return toks[-1] if toks else ""


class LearningPipeline:
    def __init__(self, known_classes: Optional[Set[str]] = None,
                 fit_hi: float = 0.5, novelty_hi: float = 0.5) -> None:
        self.memory = TwoTierMemory(fit_hi=fit_hi, novelty_hi=novelty_hi)
        self.known_classes: Set[str] = set(known_classes or ())
        self.stats: Dict[str, int] = {}
        self.equivalence_log: List[Dict[str, str]] = []

    # ---------- feature construction ----------
    def features_for(self, subject: str, relation: str, target: str,
                     source_trust: float = 0.8,
                     provenance: str = "") -> Dict[str, float]:
        toks = (target or "").lower().split()
        head = toks[-1] if toks and toks != ["-"] else ""
        grounded = bool(head) and (head in self.known_classes or len(head) > 2)
        # cross_source: another source named the same target head for this
        # (subject, relation). This is the corroboration signal every classical system
        # used - and it was hardcoded to 0.0 here, so agreement could never register.
        head_now = _head(target)
        comparison_memory = self.memory
        if relation.lower() == "is_a" and target and target != "-":
            # Include the pending class-membership edge in a read-only graph view.
            # This lets two observed targets of the same subject meet at that subject
            # without writing the candidate to memory before routing it.
            episodes = dict(self.memory.episodic)
            episodes[object()] = SimpleNamespace(subject=subject, relation=relation,
                                                 target=target)
            comparison_memory = SimpleNamespace(semantic=self.memory.semantic,
                                                episodic=episodes)
        competes = 0.0
        cross = 0.0
        for f in self.memory.semantic.values():
            if f.subject.lower() != subject.lower() or f.relation.lower() != relation.lower():
                continue
            old_head = _head(f.target)
            if old_head == head_now:
                equivalent, reason = True, "exact_head"
            else:
                equivalent, reason = heads_equivalent(old_head, head_now,
                                                       comparison_memory)
            if equivalent:
                cross = 1.0
                self.equivalence_log.append({
                    "subject": subject, "relation": relation,
                    "existing_target": f.target, "current_target": target,
                    "existing_head": old_head, "current_head": head_now,
                    "existing_tier": "semantic", "existing_source": ";".join(f.provenance),
                    "current_source": provenance, "rule": reason,
                })
            elif f.target.lower() != (target or "").lower():
                competes = 1.0
        if not cross:
            for key, ep in self.memory.episodic.items():
                if ep.subject.lower() != subject.lower() or ep.relation.lower() != relation.lower():
                    continue
                old_head = _head(ep.target)
                if old_head == head_now:
                    equivalent, reason = True, "exact_head"
                else:
                    equivalent, reason = heads_equivalent(old_head, head_now,
                                                           comparison_memory)
                if equivalent:
                    cross = 1.0
                    self.equivalence_log.append({
                        "subject": subject, "relation": relation,
                        "existing_target": ep.target, "current_target": target,
                        "existing_head": old_head, "current_head": head_now,
                        "existing_tier": "episodic", "existing_source": ep.provenance,
                        "current_source": provenance, "rule": reason,
                    })
        return {
            "parse_complete": 1.0 if target else 0.0,
            "grounded": 1.0 if grounded else 0.0,
            "source_trust": source_trust,
            "cross_source": cross,
            "competes": competes,
        }

    # ---------- the one entry point ----------
    def ingest_text(self, text: str, provenance: str = "",
                    source_trust: float = 0.8,
                    assume_subject: Optional[str] = None) -> Dict[str, object]:
        """Extract and ROUTE propositions. Nothing becomes semantic here."""
        props = propositions(text, assume_subject=assume_subject)
        decisions: Dict[str, int] = {}
        routed = []
        skipped_intransitive = 0
        for s, r, o in props:
            if o == "-":
                # an intransitive clause ("zorbite produces") states an event, not a
                # fact about an object. It was reaching the semantic tier and then
                # being refused by the store, so promotions outran writes and the
                # numbers disagreed (measured: 5 promoted, 0 stored).
                skipped_intransitive += 1
                continue
            self.known_classes.add(s.lower())
            feats = self.features_for(s, r, o, source_trust, provenance)
            # a corroborated proposition arrives already worth two observations
            _support = 2.0 if feats.get("cross_source", 0.0) > 0 else 1.0
            d = self.memory.observe(s, r, o, feats, provenance, support=_support)
            decisions[d] = decisions.get(d, 0) + 1
            if not d.startswith("dropped"):
                routed.append((s, r, o))
        self.stats["ingested"] = self.stats.get("ingested", 0) + len(props)
        model = status()
        if not props and not model["available"]:
            # do NOT report this as "nothing to learn": the extractor never ran
            return {"propositions": 0, "routed": 0, "decisions": {},
                    "semantic_before_consolidation": len(self.memory.semantic),
                    "error": "model_unavailable", "model_error": model["error"]}
        return {"propositions": len(props), "routed": len(routed),
                "skipped_intransitive": skipped_intransitive,
                "decisions": decisions, "semantic_before_consolidation":
                len(self.memory.semantic)}

    def ingest_facts(self, facts, provenance: str = "",
                     source_trust: float = 0.95) -> Dict[str, object]:
        """Route already-structured facts (infobox rows) without re-parsing them.

        Structured sources are the densest thing available for an entity (research P45:
        12.8 attributes/entity at 0.72-0.91 precision, vs 0.57 facts/entity/document for
        prose), and they arrive as (relation, value) pairs - running the clause extractor
        over them would be pointless and lossy.
        """
        decisions: Dict[str, int] = {}
        routed = 0
        for f in facts:
            s, r, o = f["subject"], f["relation"], f["target"]
            if not r or not o or o == "-":
                continue
            self.known_classes.add(s.lower())
            # a structured row is not a guess: parse_complete and grounded are 1.0 by
            # construction, and a second structured source counts as corroboration
            feats = self.features_for(s, r, o, source_trust)
            feats["parse_complete"] = 1.0
            feats["structured"] = 1.0      # from a key/value block, not parsed prose
            if feats.get("grounded", 0.0) == 0.0:
                feats["grounded"] = 1.0
            _support = 2.0 if (feats.get("cross_source", 0.0) > 0
                               or feats.get("structured")) else 1.0
            d = self.memory.observe(s, r, o, feats, provenance or f.get("provenance", ""),
                                    support=_support)
            decisions[d] = decisions.get(d, 0) + 1
            if not d.startswith("dropped"):
                routed += 1
        return {"facts": len(facts), "routed": routed, "decisions": decisions,
                "semantic_before_consolidation": len(self.memory.semantic)}

    def consolidate(self, cycles: int = 1) -> Dict[str, int]:
        return self.memory.consolidate(cycles)

    # ---------- what leaves the pipeline ----------
    def promoted_rows(self) -> List[Dict[str, object]]:
        """Rows ready for a proposition store, carrying their audit trail."""
        rows = []
        for f in self.memory.semantic.values():
            rows.append({
                "subject": f.subject, "relation": f.relation, "target": f.target,
                "confidence": round(f.confidence, 3),
                "provenance": ";".join(p for p in f.provenance if p)[:300],
                "cycle_admitted": f.cycle_admitted, "supports": f.supports,
                "features": f.features,
            })
        return rows

    def known_facts(self) -> List[Dict[str, object]]:
        return self.promoted_rows()
