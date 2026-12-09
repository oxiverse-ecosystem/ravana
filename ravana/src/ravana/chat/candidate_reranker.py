"""Candidate reranker — transition-statistics scoring over surface realizations.

Brain basis, corrected by measurement (DECODER_NEURO_BASIS_AUDIT.md §9–10):
the neural decoder cannot rank (forced-choice top-1 0.263 vs chance 0.250),
while adjacent-word transition statistics rank at 0.907 on the same items. The
learned cerebellar/predictive mechanism is therefore the transition model, not
the reservoir — which is what Saffran (1996) supports and what the cerebellar
n-gram already implements.

This module gives one place to score a SET of candidate realizations and pick
one. It is deliberately dumb and local: mean log P(next | prev) with add-k
smoothing over the counts the caller supplies, plus a length-mismatch penalty so
a truncated candidate cannot win by being short.

Wiring: `SurfaceRealizer._select_verb_phrase` (behind RAVANA_CANDIDATE_RERANK=1,
default OFF — probe-before-package). Promotion bars are untouched; this does not
read or set `use_linggen`.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_PAD = 0.5


def rerank_enabled() -> bool:
    """Flag: OFF unless explicitly enabled (probe-before-package)."""
    return os.environ.get("RAVANA_CANDIDATE_RERANK", "0") == "1"


def _tokens(text: str) -> List[str]:
    return [w.lower().strip(".,!?;:") for w in str(text or "").split()
            if w.strip(".,!?;:")]


def score_candidate(candidate: str,
                    counts: Dict[str, Dict[str, int]],
                    vocab_size: int,
                    expected_len: Optional[int] = None) -> float:
    """Mean log-probability of `candidate` under the transition counts.

    `counts[prev_token][next_token]` -> observed count. Unseen transitions get
    add-_PAD smoothing so an unseen but grammatical candidate is not punished
    to -inf (a reranker must still be able to prefer it).
    """
    toks = _tokens(candidate)
    if not toks:
        return float("-inf")
    seq = ["<bos>"] + toks + ["<eos>"]
    total = 0.0
    for prev, nxt in zip(seq, seq[1:]):
        row = counts.get(prev) or {}
        denom = sum(row.values())
        num = row.get(nxt, 0) + _PAD
        total += math.log(num / (denom + _PAD * max(vocab_size, 1)))
    mean = total / (len(seq) - 1)
    if expected_len:
        # A candidate far shorter/longer than the rest of the set is usually a
        # truncation or a runaway clause, not a better realization.
        mean -= 0.05 * abs(len(toks) - expected_len) / max(expected_len, 1)
    return mean


def pick_best(candidates: Sequence[str],
              counts: Dict[str, Dict[str, int]],
              vocab_size: int) -> Tuple[str, List[Tuple[str, float]]]:
    """Return (best, [(candidate, score), ...]) — stable on ties.

    Ties keep the caller's order, so a caller that already ranked its
    candidates (e.g. by learned weight) is not second-guessed by chance.
    """
    cands = [c for c in candidates if str(c or "").strip()]
    if not cands:
        return "", []
    lens = [len(_tokens(c)) for c in cands]
    expected = int(round(sum(lens) / len(lens)))
    scored = [(c, score_candidate(c, counts, vocab_size, expected))
              for c in cands]
    best = max(scored, key=lambda pair: pair[1])[0]  # max() keeps first on tie
    return best, scored


def counts_from_sentences(sentences: Iterable[str]) -> Dict[str, Dict[str, int]]:
    """Transition counts over whole sentences (bos/eos included)."""
    counts: Dict[str, Dict[str, int]] = {}
    for sent in sentences:
        toks = _tokens(sent)
        if not toks:
            continue
        seq = ["<bos>"] + toks + ["<eos>"]
        for prev, nxt in zip(seq, seq[1:]):
            counts.setdefault(prev, {})
            counts[prev][nxt] = counts[prev].get(nxt, 0) + 1
    return counts
