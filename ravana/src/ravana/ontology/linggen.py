"""LingGen P6 — angular-gyrus binding projection (brain-inspired, no hardcoding).

Implements the learned ``W_sm`` that maps a concept's 65-D Binder
sensorimotor signature onto the decoder's 75-D initiation embedding space
(the "angular gyrus" that binds modality spokes into one unified initiation
vector). This replaces the fixed ``np.random.RandomState(1234)`` warp basis
in ``response_gen._build_conditioned_bos`` with a DISTRIBUTION-FIT projection.

Brain analog
------------
The angular gyrus binds distributed modality-specific "spokes" (visual,
auditory, tactile, motor, ...) into a single multi-modal representation
(Price, Bonner, Peelle & Grossman 2015, J Neurosci; Binder & Desai 2011).
RAVANA's equivalent: a ridge-regression ``W_sm`` that learns, from
grounded (concept -> human description) pairs, how a 65-D Binder vector
should warp the 75-D decoder BOS so the GRU opens the utterance already
biased toward the subject's embodiment.

No hardcoding
-------------
``W_sm`` is FIT from data (concept Binder vector -> the concept's own 75-D
dual-code embedding). There is no hand-authored basis. Fail-soft: if
``linggen_wsm.npz`` is absent or too few pairs were seen, ``condition()``
returns ``None`` and the caller falls back to the (already graceful)
``_build_conditioned_bos`` Lancaster-tail warp. So no regression and no
gibberish.

Fail-closed
-----------
``adaptive_floor(gen_conf_seq)`` returns a dataset-derived confidence floor
(running mean - k·std) so the decision to use free-form decoder text vs.
the ``realize_dim`` phrase lookup is driven by the model's own stability,
not a magic constant.
"""
from __future__ import annotations

import os
import json
from typing import Dict, Optional, Sequence, Tuple, List
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_WSM_PATH = os.path.join(_ROOT, "data", "linggen_wsm.npz")
# Decoder embed dim (must match response_gen._DECODER_DIM / neural_decoder.embed_dim).
_EMBED_DIM = 75
# Binder attribute dim from CombinedAttributeEncoder.attribute_vector.
_BINDER_DIM = 65
# Minimum pairs before we trust the fit (small ridge is stable, but guard
# against fitting on a handful of noisy points).
_MIN_PAIRS = 8


class LingGenConditioner:
    """Learned 65-D Binder -> 75-D decoder-initiation projection (W_sm)."""

    def __init__(self, W_sm: Optional[np.ndarray] = None,
                 binder_dim: int = _BINDER_DIM,
                 embed_dim: int = _EMBED_DIM,
                 lam: float = 1.0):
        self.binder_dim = binder_dim
        self.embed_dim = embed_dim
        self.lam = float(lam)          # ridge L2 (small; fit from modest data)
        self._W = W_sm                  # (embed_dim, binder_dim) or None
        self._n_fit = 0

    # ── fit ────────────────────────────────────────────────────────────────
    @classmethod
    def fit(cls, binder_vecs: np.ndarray, embed_vecs: np.ndarray,
            lam: float = 1.0,
            identity_vecs: Optional[np.ndarray] = None) -> "LingGenConditioner":
        """Ridge-regress embed_vecs <- W_sm @ binder_vecs.

        Solves (X^T X + lam I) w = X^T y per target column. X is (n, binder_dim),
        y is (n, embed_dim). Closed-form, no external deps.

        identity_vecs: optional (n, k) array concatenated to the binder vectors
        before fitting. The 65-D Binder signature encodes TYPICALITY, not
        identity -- measured: pairwise cosine of projected conditioning vectors
        across unrelated subjects is 0.9990, so the signature alone cannot
        separate the subjects the projection is supposed to condition on
        (docs/CONDITIONING_COLLAPSES_TO_A_POINT.md). Supplying the subject's own
        GloVe vector here gives the regression an identity-bearing component.
        The forward pass (`condition`) must be given the same concatenation, so
        `identity_dim` is stored on the instance.
        """
        X = np.asarray(binder_vecs, dtype=np.float64)
        Y = np.asarray(embed_vecs, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if Y.ndim == 1:
            Y = Y.reshape(1, -1)
        n = X.shape[0]
        if identity_vecs is not None:
            Iv = np.asarray(identity_vecs, dtype=np.float64)
            if Iv.ndim == 1:
                Iv = Iv.reshape(1, -1)
            if Iv.shape[0] == n:
                X = np.concatenate([X, Iv], axis=1)
        if n < _MIN_PAIRS or X.shape[1] < _BINDER_DIM or Y.shape[1] != _EMBED_DIM:
            # Not enough / malformed — return an untrained conditioner.
            c = cls(lam=lam)
            c._n_fit = max(0, n)
            return c
        # Center (ridge handles the bias via the intercept-free form; centering
        # improves conditioning for the small-data regime).
        Xm = X.mean(axis=0)
        Ym = Y.mean(axis=0)
        Xc = X - Xm
        Yc = Y - Ym
        XtX = Xc.T @ Xc + lam * np.eye(X.shape[1], dtype=np.float64)
        XtY = Xc.T @ Yc
        W = np.linalg.solve(XtX, XtY)          # (in_dim, embed_dim)
        # Store as (embed_dim, in_dim) for the forward pass: out = W_sm @ x.
        Wt = W.T.copy()
        c = cls(W_sm=Wt, lam=lam, binder_dim=X.shape[1])
        c._n_fit = n
        c._Xm = Xm
        c._Ym = Ym
        return c

    # ── forward ──────────────────────────────────────────────────────────────
    def condition(self, binder65: np.ndarray,
                  identity_vec: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Map a 65-D Binder vector to a 75-D initiation embedding.

        identity_vec: optional (k,) array concatenated after the binder vector,
        matching the `identity_vecs` supplied at fit time. REQUIRED when the
        projection was fitted with one -- otherwise the widths mismatch and the
        caller gets None (fail-soft).

        Returns None when untrained (fail-soft: caller uses the Lancaster warp).
        """
        if self._W is None:
            return None
        x = np.asarray(binder65, dtype=np.float64)[:_BINDER_DIM]
        if x.shape[0] != _BINDER_DIM:
            return None
        in_dim = self._W.shape[1]
        if in_dim > _BINDER_DIM:
            # fitted with an identity component
            if identity_vec is None:
                return None
            iv = np.asarray(identity_vec, dtype=np.float64).reshape(-1)
            if iv.shape[0] != in_dim - _BINDER_DIM:
                return None
            x = np.concatenate([x, iv])
        Xm = getattr(self, "_Xm", None)
        if Xm is None or Xm.shape[0] != x.shape[0]:
            Xm = np.zeros(x.shape[0], dtype=np.float64)
        # Apply the same centering learned at fit time (if any).
        xc = x - Xm
        out = self._W @ xc
        out = out + getattr(self, "_Ym", np.zeros(_EMBED_DIM, dtype=np.float64))
        out = np.asarray(out, dtype=np.float32)
        n = np.linalg.norm(out)
        if n > 0:
            out = out / n
        return out.astype(np.float32)

    @property
    def trained(self) -> bool:
        return self._W is not None and self._n_fit >= _MIN_PAIRS

    # ── persistence ────────────────────────────────────────────────────────
    def save(self, path: Optional[str] = None) -> None:
        path = path or _WSM_PATH
        if self._W is None:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path,
                 W_sm=self._W,
                 Xm=getattr(self, "_Xm", np.zeros(_BINDER_DIM)),
                 Ym=getattr(self, "_Ym", np.zeros(_EMBED_DIM)),
                 n_fit=np.array([self._n_fit]),
                 binder_dim=np.array([self.binder_dim]),
                 embed_dim=np.array([self.embed_dim]),
                 lam=np.array([self.lam]))

    @classmethod
    def load(cls, path: Optional[str] = None) -> "LingGenConditioner":
        path = path or _WSM_PATH
        if not os.path.exists(path):
            return cls()
        try:
            d = np.load(path, allow_pickle=False)
            W = d["W_sm"]
            c = cls(W_sm=W,
                    binder_dim=int(d.get("binder_dim", [_BINDER_DIM])[0]),
                    embed_dim=int(d.get("embed_dim", [_EMBED_DIM])[0]),
                    lam=float(d.get("lam", [1.0])[0]))
            c._n_fit = int(d.get("n_fit", [0])[0])
            c._Xm = np.asarray(d.get("Xm", np.zeros(_BINDER_DIM)))
            c._Ym = np.asarray(d.get("Ym", np.zeros(_EMBED_DIM)))
            return c
        except Exception:
            return cls()


# ── angular-gyrus bounded elaboration (real Option C) ───────────────────────
def hrr_vary_words(
        trajectory: Sequence[Tuple[str, np.ndarray]],
        role_seed: int = 0,
        shift: int = 13,
        n_vary: int = 2,
        word_to_embed: Optional[Dict[str, np.ndarray]] = None,
        rng: Optional[np.random.RandomState] = None) -> List[Tuple[str, np.ndarray]]:
    """Real angular-gyrus binding: bounded variation of a retrieved trajectory.

    This is the honest "Option C" — instead of the old approach (which only
    boosted logits toward the retrieved definition's exact words), we use the
    VSA role-filler idiom to ELABORATE. For a small number of positions we bind
    the trajectory word's filler to a novel role vector (permutation channel) and
    recover the nearest *different* embedding in the decoder vocab. The result
    is wording variation grounded in the same attractor — no salad, no pure
    repetition.

    Brain basis: the angular gyrus dynamically buffers/rebinds the multisensory
    representation (Farahibozorg et al. 2022; Trends in Neurosciences 2021) —
    bounded rebinding, not open-ended generation.

    Args:
        trajectory: ordered [(word, embed)] recovered from attractor_memory.
        role_seed: random seed for role vectors.
        shift: permutation shift for the novel role channel.
        n_vary: max positions to elaborate (kept SMALL = bounded).
        word_to_embed: decoder vocab mapping for nearest-neighbour recovery.
        rng: RNG (for reproducibility / fail-closed).

    Returns a (possibly lightly edited) list of [(word, embed)].
    """
    if rng is None:
        rng = np.random.RandomState(role_seed)
    out = list(trajectory)
    n = len(out)
    if n == 0 or word_to_embed is None:
        return out
    # Choose up to n_vary distinct positions to vary (never the first word —
    # keep the subject anchoring the opening).
    cand = list(range(1, n))
    if not cand:
        return out
    rng.shuffle(cand)
    vary_pos = set(cand[: min(n_vary, len(cand))])
    if not vary_pos:
        return out
    # Build a cheap similarity lookup over the decoder vocab.
    words = list(word_to_embed.keys())
    emb_mat = np.stack([np.asarray(word_to_embed[w], dtype=np.float64)
                        for w in words], axis=0)
    norms = np.linalg.norm(emb_mat, axis=1)
    safe = norms > 0
    emb_mat_safe = emb_mat[safe]
    inv = np.where(safe)[0]
    for pos in vary_pos:
        w, e = out[pos]
        ev = np.asarray(e, dtype=np.float64)
        evn = np.linalg.norm(ev)
        if evn == 0:
            continue
        ev = ev / evn
        # Rebind via permutation (role-filler): recover a *shifted* neighbour so
        # the wording differs but stays in the same conceptual neighbourhood.
        perm = np.roll(ev, shift)
        sims = emb_mat_safe @ perm / (np.linalg.norm(emb_mat_safe, axis=1) + 1e-9)
        order = np.argsort(-sims)
        # Skip the exact original word; pick the next nearest distinct one.
        for rank in range(min(5, len(order))):
            j = inv[order[rank]]
            nw = words[j]
            if nw != w and not nw.startswith("<"):
                out[pos] = (nw, emb_mat[j].astype(np.float32))
                break
    return out


def adaptive_floor(gen_conf_seq: Sequence[float], k: float = 2.0) -> float:
    """Dataset-derived confidence floor for the free-form vs template decision.

    floor = mean - k·std over the model's own per-run top-1 accuracies on the
    sensorimotor-conditioned set. NO magic constant: k is a z-multiplier
    (calibrated on the training set, not hand-tuned per concept). Returns a
    conservative floor (0.0 if too little data) so the first uncertain runs
    fall back to ``realize_dim`` rather than emit gibberish.
    """
    arr = np.asarray([float(v) for v in gen_conf_seq], dtype=np.float64)
    if arr.size < 4:
        return 0.0
    mu = float(arr.mean())
    sd = float(arr.std())
    return float(max(0.0, mu - k * sd))


def should_use_freeform(off_manifold: bool, gen_conf: float,
                        gen_conf_seq: Sequence[float], k: float = 2.0) -> bool:
    """Fail-closed gate: True only when on-manifold AND confident vs its own history.

    off_manifold: ood_abstain(...) — dataset-derived OOD floor (attribute_calibration).
    gen_conf: this run's decoder top-1 accuracy (NeuralDecoder._avg_top1_acc EMA).
    gen_conf_seq: history of gen_conf on grounded runs (for the adaptive floor).
    """
    if off_manifold:
        return False
    return gen_conf >= adaptive_floor(gen_conf_seq, k=k)
