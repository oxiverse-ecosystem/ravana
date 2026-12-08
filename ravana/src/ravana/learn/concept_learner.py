"""Online concept learning from co-occurrence (Task 5, step-1 promotion).

WHY THIS EXISTS
---------------
The engine's concept inventory is a frozen seed enumeration (322 labels
on a clean store): the system can only talk about what it was told
exists, which is what blocks subject resolution for most query subjects
(docs/investigations/MEASUREMENT_HYGIENE_LEARNING_STATE.md). Task 5
replaces handed-in content with concepts constructed from experience.

MEASURED BASIS (probe before package)
-------------------------------------
- Scoping (`scripts/measure_concept_cooccurrence_scoping.py`): token
  coverage saturates fast on this corpus (0.87 by 56K tokens); plain PMI
  recall@10 on held-out pairs is flat ≈0.02 at any volume.
- Step-0 (`scripts/measure_concept_association_step0.py`, preregistered
  PASS): NPMI with a minimum pair count predicts held-out co-occurrence
  at recall@10 0.0920 vs PMI 0.0222 on the identical split — the flat
  curve was PMI's rare-context bias, not absent signal.
- Step-1 (`scripts/probe_concept_learner_step1.py`, preregistered PASS,
  metric amended pre-run): on held-out pairs involving ≥1 non-seed word,
  induced recall@10 = 0.0910 (bar 0.05); overall 0.0916 vs a
  seed-restricted predictor's 0.0034. 99.3% of held-out pair instances
  involve a type outside the 322-label seed.

WHAT THIS MODULE DOES
---------------------
Online accumulation over a token stream: within-window (±5) pair counts
updated per observed sequence, no seed labels and no hand lists as
inputs. A word's concept identity here is its NPMI associate profile —
queryable via `associates()` / `npmi()`. Vocabulary is open: any type
in the stream is a concept candidate, including words no seed contains.

WHAT THIS MODULE DOES NOT DO (yet)
----------------------------------
- No engine wiring: nothing reads this in production. The consumer swap
  is a separate, flagged step after this promotion.
- No persistence: counts live in memory. Surviving a restart is a
  consumer-step decision, not silently assumed here.
- No graph nodes: induced types are not engine concepts until a consumer
  creates them as such (Task 6's coverage metric depends on that step,
  which is separately gated).

Home is `learn/` (with intake/plasticity — learning mechanisms over the
input stream), not `language/`: this accumulates an inventory from
experience rather than supplying a linguistic representation consumers
already read.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from ravana.language.frequent_frames import split_sequences

__all__ = ["ConceptLearner"]


class ConceptLearner:
    """Accumulate within-window co-occurrence; query NPMI associates.

    Parameters
    ----------
    window:
        Tokens on each side of a target within a sequence that count as
        co-occurring contexts. Default 5 (step-0/step-1 protocol).
    min_count:
        Minimum pair count for a context to be an associate candidate.
        Default 5 (step-0/step-1 protocol; removes the rare-context
        pairs that dominate plain PMI).
    """

    def __init__(self, window: int = 5, min_count: int = 5) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        if min_count < 1:
            raise ValueError("min_count must be >= 1")
        self.window = window
        self.min_count = min_count
        self._pairs: Dict[str, Counter] = defaultdict(Counter)
        self._word_counts: Counter = Counter()
        self._context_counts: Counter = Counter()
        self._total_pairs = 0
        self._tokens_seen = 0
        self._sequences_seen = 0

    # -- online intake ----------------------------------------------------

    @staticmethod
    def _normalize(tokens: Iterable[str]) -> List[str]:
        return [t.strip().lower() for t in tokens if t and t.strip()]

    def observe_tokens(self, tokens: Iterable[str]) -> None:
        """Consume one token sequence (one utterance), updating counts."""
        seq = self._normalize(tokens)
        self._sequences_seen += 1
        self._tokens_seen += len(seq)
        w = self.window
        for i, word in enumerate(seq):
            lo, hi = max(0, i - w), min(len(seq), i + w + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                ctx = seq[j]
                self._pairs[word][ctx] += 1
                self._word_counts[word] += 1
                self._context_counts[ctx] += 1
                self._total_pairs += 1

    def observe_text(self, text: str) -> None:
        """Consume raw text, sequenced on sentence punctuation."""
        for seq in split_sequences(text):
            self.observe_tokens(seq)

    def observe_stream(self, sequences: Iterable[Iterable[str]]) -> None:
        """Consume an iterable of token sequences, in order."""
        for seq in sequences:
            self.observe_tokens(seq)

    # -- inventory ----------------------------------------------------------

    @property
    def tokens_seen(self) -> int:
        return self._tokens_seen

    @property
    def sequences_seen(self) -> int:
        return self._sequences_seen

    @property
    def types_seen(self) -> int:
        return len(self._word_counts)

    def pair_count(self, word: str, context: str) -> int:
        return self._pairs.get(word.strip().lower(), Counter()).get(
            context.strip().lower(), 0)

    def evidence(self, word: str) -> int:
        """Total within-window pair instances involving `word` as target.

        The accumulation signal a consumer can threshold on before
        treating a type as an established concept candidate.
        """
        return sum(self._pairs.get(word.strip().lower(), {}).values())

    # -- queries ------------------------------------------------------------

    def npmi(self, word: str, context: str) -> Optional[float]:
        """NPMI(word, context) from accumulated counts.

        None if the pair was never observed within window or its count
        is below `min_count` (the step-0/1 candidate filter).
        """
        w, c = word.strip().lower(), context.strip().lower()
        n = self.pair_count(w, c)
        if n < self.min_count or self._total_pairs == 0:
            return None
        total = self._total_pairs
        pxy = n / total
        pmi = math.log2(
            pxy / ((self._word_counts[w] / total)
                   * (self._context_counts[c] / total)))
        denom = -math.log2(pxy)
        return pmi / denom if denom > 0 else 0.0

    def associates(
        self, word: str, k: int = 10
    ) -> List[Tuple[str, float]]:
        """Top-k NPMI associates of a word, deterministic order.

        Ordered by (-npmi, word). Empty for unseen words and for words
        whose contexts all fall below `min_count`.
        """
        w = word.strip().lower()
        if w not in self._pairs:
            return []
        scored = []
        for ctx in self._pairs[w]:
            score = self.npmi(w, ctx)
            if score is not None:
                scored.append((-score, ctx))
        scored.sort()
        return [(ctx, -neg) for neg, ctx in scored[:k]]
