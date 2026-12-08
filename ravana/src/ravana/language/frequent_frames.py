"""Frequent-frame category induction (Mintz 2003) — per occurrence, online.

WHY THIS EXISTS
---------------
RAVANA's `_concept_pos` stores one POS label per word. Measured on a
555K-token corpus (`docs/investigations/POS_INDUCTION_TRIAL.md`), the
ambiguous words it gets wrong are not mislabelled — they are genuinely
both categories: `form` is 30% verb-frame / 70% noun-frame, `run` 17/83,
`change` 24/76. No single label is correct for such a word, so a static
word→POS dictionary is the wrong data structure, and better hand labels
would fail the same way.

WHAT THIS MODULE DOES
---------------------
Mintz's frequent-frame method (2003, *Cognition* 90:91), promoted from
`scripts/probe_frequent_frames.py` into the package as Task 4a of the D22
migration. A *frame* is the ordered pair of words surrounding a slot
(`the _ is`, `to _ the`); the words that fill one frequent frame form a
grammatical category. Categories fall out of the distribution — no labels,
no discriminator, no annotation.

- **Online.** `observe_tokens` / `observe_text` consume a stream and
  accumulate frame counts as they go. Nothing is induced at import or
  build time, and nothing here stores a per-word category: a word seen in
  two frames belongs to two categories, in those occurrences.
- **Per occurrence.** `assign(tokens)` / `category_for_occurrence`
  answer "what is this word doing *here*", from the frame it occurs in —
  the question the engine actually needs answered.
- **A category is a frequent frame.** Frames are not merged into coarser
  clusters in this step; `the _ is` and `the _ of` are distinct
  categories that happen to share a noun-like character. Merging frames
  by shared membership is possible future work, not smuggled in here.

DESIGN NOTES / HONEST LIMITS
----------------------------
- A frame is *frequent* when it has occurred at least `min_frame_count`
  times with at least `min_frame_members` distinct fillers. The defaults
  (15 / 2) carry over from the probe (MIN=15 on the 555K-token corpus;
  a one-member frame is a collocation, not a category). Thresholds are
  counts, so they are scale-relative: callers on a small stream pass
  smaller values explicitly rather than this module guessing their scale.
- Occurrences at sequence edges (no left or no right neighbour) and
  occurrences in infrequent frames are **unassigned** (`None`), never
  guessed. Assignment coverage is the caller's to measure.
- Frames never cross a sequence boundary: `observe_text` sequences are
  split on sentence punctuation/newlines, and `observe_tokens` takes one
  utterance at a time. (The probe ran over one flat stream; bounded
  sequences are the online-correct version of the same counts.)
- The tokenizer keeps one-letter words (`a`, `i`). The probe regex
  required ≥2 letters, which made frames like `to _ a` unrepresentable.
- This module is not wired into the engine. `_concept_pos` still exists
  and is still what consumers read; replacing that read path is a
  separate, flagged step (Task 4b), gated on this inducer's falsifier
  measurement in `docs/investigations/POS_INDUCTION_TRIAL.md`.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

__all__ = [
    "Frame",
    "FrequentFrameInducer",
    "tokenize",
    "split_sequences",
]

# A category in this module *is* a frequent frame: the ordered pair of
# neighbours around the slot.
Frame = Tuple[str, str]

_TOKEN_RE = re.compile(r"[a-z]+(?:['-][a-z]+)*")
_SEQUENCE_SPLIT_RE = re.compile(r"[.!?;\n]+")


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens from raw text (one-letter words kept)."""
    return _TOKEN_RE.findall(text.lower())


def split_sequences(text: str) -> List[List[str]]:
    """Split raw text into token sequences on sentence punctuation."""
    out = []
    for chunk in _SEQUENCE_SPLIT_RE.split(text):
        toks = tokenize(chunk)
        if toks:
            out.append(toks)
    return out


class FrequentFrameInducer:
    """Accumulate frequent frames over a token stream; tag per occurrence.

    Parameters
    ----------
    min_frame_count:
        Minimum total occurrences for a frame to count as a category.
        Default 15, the probe's MIN on a 555K-token corpus.
    min_frame_members:
        Minimum distinct filler words for a frame to count as a category.
        Default 2: a frame filled by one word only is a collocation.
    """

    def __init__(self, min_frame_count: int = 15, min_frame_members: int = 2) -> None:
        if min_frame_count < 1:
            raise ValueError("min_frame_count must be >= 1")
        if min_frame_members < 1:
            raise ValueError("min_frame_members must be >= 1")
        self.min_frame_count = min_frame_count
        self.min_frame_members = min_frame_members
        self._members: Dict[Frame, Counter] = defaultdict(Counter)
        self._totals: Counter = Counter()
        self._tokens_seen = 0
        self._sequences_seen = 0

    # -- online intake ----------------------------------------------------

    @staticmethod
    def _normalize(tokens: Iterable[str]) -> List[str]:
        return [t.strip().lower() for t in tokens if t and t.strip()]

    def observe_tokens(self, tokens: Iterable[str]) -> None:
        """Consume one token sequence (one utterance), updating frame counts.

        Tokens are lowercased; the caller owns tokenization. Sequences
        shorter than three tokens contribute no frames.
        """
        seq = self._normalize(tokens)
        self._sequences_seen += 1
        self._tokens_seen += len(seq)
        for i in range(1, len(seq) - 1):
            frame = (seq[i - 1], seq[i + 1])
            self._members[frame][seq[i]] += 1
            self._totals[frame] += 1

    def observe_text(self, text: str) -> None:
        """Consume raw text, sequenced on sentence punctuation."""
        for seq in split_sequences(text):
            self.observe_tokens(seq)

    def observe_stream(self, sequences: Iterable[Iterable[str]]) -> None:
        """Consume an iterable of token sequences, in order."""
        for seq in sequences:
            self.observe_tokens(seq)

    # -- frame inventory --------------------------------------------------

    @property
    def tokens_seen(self) -> int:
        return self._tokens_seen

    @property
    def sequences_seen(self) -> int:
        return self._sequences_seen

    def frame_total(self, frame: Frame) -> int:
        """Total observed occurrences of a frame (0 if never seen)."""
        return self._totals.get(frame, 0)

    def frame_members(self, frame: Frame) -> Counter:
        """Copy of the filler counts for a frame (empty if never seen)."""
        return Counter(self._members.get(frame, {}))

    def is_frequent_frame(self, left: str, right: str) -> bool:
        frame = (left.strip().lower(), right.strip().lower())
        return (
            self._totals.get(frame, 0) >= self.min_frame_count
            and len(self._members.get(frame, {})) >= self.min_frame_members
        )

    def frequent_frames(self) -> Dict[Frame, Counter]:
        """Snapshot of frequent frames → filler counts.

        Ordered by descending total, then frame, so the result is
        deterministic for a given stream.
        """
        frequent = [
            frame for frame, total in self._totals.items()
            if total >= self.min_frame_count
            and len(self._members[frame]) >= self.min_frame_members
        ]
        frequent.sort(key=lambda fr: (-self._totals[fr], fr))
        return {frame: Counter(self._members[frame]) for frame in frequent}

    def frames_for_word(self, word: str) -> List[Tuple[Frame, int]]:
        """All frames a word has been observed in, most frequent first.

        Inspection helper: this is a word's *history*, not a label — the
        same word normally appears under several frames/categories.
        """
        w = word.strip().lower()
        hits = [
            (frame, members[w])
            for frame, members in self._members.items()
            if w in members
        ]
        hits.sort(key=lambda fr_n: (-fr_n[1], fr_n[0]))
        return hits

    # -- per-occurrence assignment ----------------------------------------

    def category_for_frame(self, left: str, right: str) -> Optional[Frame]:
        """The category (frequent frame) for a context, or None if the
        frame is not (yet) frequent."""
        frame = (left.strip().lower(), right.strip().lower())
        if (
            self._totals.get(frame, 0) >= self.min_frame_count
            and len(self._members.get(frame, {})) >= self.min_frame_members
        ):
            return frame
        return None

    def category_for_occurrence(
        self, tokens: List[str], index: int
    ) -> Optional[Frame]:
        """Category of `tokens[index]` from its immediate frame.

        None at sequence edges (no neighbour on one side) and when the
        surrounding frame is not frequent. The filler word itself does
        not influence the result — the frame decides.
        """
        seq = self._normalize(tokens)
        if index <= 0 or index >= len(seq) - 1:
            return None
        return self.category_for_frame(seq[index - 1], seq[index + 1])

    def assign(self, tokens: List[str]) -> List[Optional[Frame]]:
        """Per-token categories for a sequence; edges/infrequent → None."""
        seq = self._normalize(tokens)
        return [self.category_for_occurrence(seq, i) for i in range(len(seq))]
