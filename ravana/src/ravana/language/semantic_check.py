"""Semantic support for a stored proposition — is the RELATION plausible?

Every lexical guard in the composer (specificity, vacuousness, singletons,
token frequency) passes propositions that are well-formed and false:

    river is also known as "processes"
    tree  is white
    risk  has "level uncertainty effects"

Distinguishing those needs a semantic judgement, not another surface statistic.
This module provides one: the cosine between the claim's endpoints (and the
claim's target against the subject's established context) in GloVe space.

It is deliberately small: the vocabulary is restricted to words that the store
actually mentions, so loading is a single pass over the GloVe file keeping
~tens of thousands of vectors instead of 400k.

STATUS: MEASURED AND REFUTED AS A GATE (2026-12-14). Calibrated on 10 good and
7 bad propositions (scratch/probe_semantic_gate.py), the score does not separate
the classes:

    GOOD  water -> inorganic compound   direct 0.451 | ctx 0.451
    GOOD  electricity -> electromagnetism direct 0.116 | ctx 1.000
    BAD   risk -> level uncertainty effects direct 0.725 | ctx 1.000
    BAD   gravity -> degree of gravity sorrow direct 1.000 | ctx 1.000

Ignoring tokens shared with the subject does not help (BAD still reaches 0.77).
So this is NOT wired into the composer: endpoints can be semantically close while
the RELATION is false, and truncated spans score high because the words are the
right words. Kept as a measuring instrument and as the record of a hypothesis
that did not survive contact with data.
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

def _find_repo_glove_dir() -> str:
    """Walk up until data/glove is found.

    Counting dirname() calls is brittle -- it resolved one level short and
    loaded zero vectors while reporting no error, which would have made every
    semantic judgement silently fall back to "unknown".
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(here, "data", "glove")
        if os.path.isdir(cand):
            return cand
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return ""


_DEFAULT_DIR = _find_repo_glove_dir()


def _tokens(text: str, stop: Iterable[str] = ()) -> list:
    st = set(stop)
    return [w for w in re.findall(r"[a-z][a-z'\-]+", (text or "").lower())
            if w not in st and len(w) > 2]


class SemanticSupport:
    """GloVe-backed plausibility for (subject, relation, target) triples."""

    _shared: Optional["SemanticSupport"] = None

    def __init__(self, vocab: Iterable[str], glove_dir: str = "",
                 dim: int = 50):
        self.dim = dim
        self._vecs: Dict[str, np.ndarray] = {}
        wanted = {w for w in vocab if w}
        path = self._find(glove_dir)
        if path is None:
            npz_path = self._find_npz(glove_dir)
            if npz_path is not None:
                self._load_npz(npz_path, wanted)
            return
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.rstrip().split(" ")
                if len(parts) != dim + 1:
                    continue
                w = parts[0]
                if wanted and w not in wanted:
                    continue
                v = np.asarray(parts[1:], dtype=np.float32)
                n = float(np.linalg.norm(v))
                if n > 0:
                    self._vecs[w] = v / n

    @staticmethod
    def _find(glove_dir: str) -> Optional[str]:
        for d in (glove_dir, _DEFAULT_DIR):
            if not d or not os.path.isdir(d):
                continue
            for name in ("glove.6B.50d.txt", "glove.6B.100d.txt"):
                p = os.path.join(d, name)
                if os.path.exists(p):
                    return p
        return None

    @staticmethod
    def _find_npz(glove_dir: str) -> Optional[str]:
        candidates = []
        if glove_dir:
            candidates.append(os.path.join(glove_dir, "ravana_glove_cache.npz"))
            candidates.append(os.path.join(os.path.dirname(glove_dir), "ravana_glove_cache.npz"))
        if _DEFAULT_DIR:
            candidates.append(os.path.join(os.path.dirname(_DEFAULT_DIR), "ravana_glove_cache.npz"))
        here = os.path.dirname(os.path.abspath(__file__))
        for _ in range(8):
            candidates.append(os.path.join(here, "data", "ravana_glove_cache.npz"))
            parent = os.path.dirname(here)
            if parent == here:
                break
            here = parent
        for p in candidates:
            if p and os.path.exists(p):
                return p
        return None

    def _load_npz(self, npz_path: str, wanted: set) -> None:
        try:
            d = np.load(npz_path, allow_pickle=True)
            words = d["words"].tolist()
            vecs = d["vecs"].astype(np.float32)
            self.dim = int(vecs.shape[1]) if vecs.ndim == 2 else self.dim
            for w, v in zip(words, vecs):
                wl = str(w).lower()
                if wanted and wl not in wanted:
                    continue
                n = float(np.linalg.norm(v))
                if n > 0:
                    self._vecs[wl] = v / n
        except Exception:
            pass

    @classmethod
    def shared(cls, vocab: Iterable[str]) -> "SemanticSupport":
        if cls._shared is None:
            cls._shared = cls(vocab)
        return cls._shared

    # ── vectors ──────────────────────────────────────────────────────────
    def vec(self, word: str):
        w = (word or "").lower().strip()
        for cand in (w, w.rstrip("s"), w[:-1] if w.endswith("s") else w):
            if cand in self._vecs:
                return self._vecs[cand]
        return None

    def sim(self, a: str, b: str) -> Optional[float]:
        """Best cosine between the content tokens of two phrases."""
        va, vb = self.vec(a), self.vec(b)
        if va is not None and vb is not None:
            return float(np.dot(va, vb))
        ta = [t for t in _tokens(a) if self.vec(t) is not None]
        tb = [t for t in _tokens(b) if self.vec(t) is not None]
        if not ta or not tb:
            return None
        best = -1.0
        for x in ta:
            vx = self.vec(x)
            for y in tb:
                best = max(best, float(np.dot(vx, self.vec(y))))
        return best

    def relation_support(self, subject: str, target: str,
                         context: Sequence[str] = ()) -> Optional[float]:
        """How well does `target` fit `subject` given what we already hold?

        Two signals, both semantic:
          direct  — similarity of the target to the subject itself;
          context — similarity of the target to the subject's other claims.
        A property of a thing need not resemble the thing ("tree is a plant"),
        so the context term is the one that catches contamination: a fintech
        "platform" is far from rain's established precipitation neighbourhood.
        """
        direct = self.sim(subject, target)
        ctx = [c for c in context if c]
        ctx_best = None
        for c in ctx[:8]:
            s = self.sim(c, target)
            if s is not None:
                ctx_best = s if ctx_best is None else max(ctx_best, s)
        if direct is None and ctx_best is None:
            return None
        if direct is None:
            return ctx_best
        if ctx_best is None:
            return direct
        return max(direct, ctx_best)
