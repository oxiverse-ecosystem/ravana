"""Deterministic RNG for SURFACE GENERATION.

Why this module exists (measured 2026-12-09, DECODER_NEURO_BASIS_AUDIT.md §10b):
`engine.py` seeds the module-global `random` stream at init (`random.seed(seed)`),
but background learning threads keep drawing from that same stream — retry
jitter in `web/learner.py`, 144 draws per turn — so the foreground's POSITION in
the stream depends on thread timing. Identical boots with identical seeds then
produce different replies, intermittently: 2 of 3 probe queries returned two
distinct replies across five fresh boots.

Fix: surface generation (verb selection, hedges, discourse markers, adverb and
morpheme sampling) draws from a PRIVATE stream that no background thread
touches. Same seed -> same picks, regardless of what the learner threads do.
"""
from __future__ import annotations

import random
import threading

_DEFAULT_SEED = 42
_lock = threading.Lock()
_rng = random.Random(_DEFAULT_SEED)


def surface_rng() -> random.Random:
    """The private RNG used for all surface-generation choices."""
    return _rng


def reseed_surface(seed: int) -> None:
    """Re-seed the surface stream (called from engine init, once per engine)."""
    global _rng
    with _lock:
        _rng = random.Random(int(seed))
