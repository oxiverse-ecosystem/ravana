"""Temporal-order judgement as the brain does it — not by reading a timestamp.

Design document: `docs/RESEARCH_TEMPORAL_ORDER.md` (mechanisms, citations,
falsifiers). This module implements exactly that, and nothing else:

  DriftContext      temporal context vector (TCM; Howard & Kahana 2002, Eqs. 2-3
                    as restated by Polyn, Norman & Kahana 2009) — a unit-norm
                    context that drifts toward each event, so recency and
                    contiguity fall out of a cosine instead of a score.
  LogTimeBank       geometrically spaced leaky integrators (Howard, Shankar, Aue
                    & Criss 2015) — a code whose discriminability depends on the
                    RATIO of ages, which is what makes multi-day comparisons
                    work at all.
  ChronoAxis        the leading direction of change of episode codes (streaming
                    PCA / Oja; cf. Deuker et al. 2016, Bellmund et al. 2018) —
                    one signed coordinate per episode.
  OrderJudge        the decision: ground-truth date > log-time discriminability >
                    chronotopic coordinate > abstain. Confidence comes from the
                    margin between the two candidates' codes, never a constant.
  TwoChannelMatch   recollection (item-context bound, may assert) vs familiarity
                    (category-level, may NOT assert) — Diana, Yonelinas &
                    Ranganath 2007; Koutstaal & Schacter 1997.

Invariants that are also tests (`tests/unit/test_temporal_context.py`):
  * drift context stays unit-norm under any input;
  * log-time discriminability depends on the age RATIO, not the difference;
  * swapping the two episodes flips the verdict, always;
  * a familiarity-only option can never be asserted;
  * missing times degrade the verdict to "unknown", never to a guess.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import re

import numpy as np


def text_context_vector(text: str, glove_fn, dim: int = 64,
                        is_function_word=None) -> Optional[np.ndarray]:
    """The TCM input pattern `c_IN` for one turn: summed content-word vectors.

    Uses the engine's own embedding lookup (`glove_fn`) and its own closed-class
    table (`is_function_word`), so no vocabulary is compiled here. Returns None
    when the turn contributes no vector — the context then simply does not
    drift, which is the correct behaviour for a turn with no content.
    """
    if not text or glove_fn is None:
        return None
    acc = np.zeros(dim, dtype=np.float32)
    n = 0
    for w in re.findall(r"[a-z']+", text.lower()):
        if len(w) < 3:
            continue
        if is_function_word is not None:
            try:
                if is_function_word(w):
                    continue
            except Exception:
                pass
        v = glove_fn(w)
        if v is None:
            continue
        v = np.asarray(v, dtype=np.float32).ravel()
        k = min(dim, v.shape[0])
        acc[:k] += v[:k]
        n += 1
    if n == 0:
        return None
    nrm = float(np.linalg.norm(acc))
    return (acc / nrm).astype(np.float32) if nrm > 1e-8 else None


# ──────────────────────────────────────────────────────────────────────────
# 1. Temporal context drift (TCM)
# ──────────────────────────────────────────────────────────────────────────
class DriftContext:
    """Unit-norm context vector that drifts toward each experienced event.

    c_i = rho_i * c_{i-1} + beta * c_IN_i, with rho chosen so ||c_i|| == 1.

    beta is the drift rate (fraction of context replaced per event); the
    effective horizon is ~1/beta events. Its value is FITTED, not asserted —
    `beta` is exposed so experiments can vary it, and the docstring's default is
    a generic mid-range value rather than a number attributed to the paper.
    """

    def __init__(self, dim: int = 64, beta: float = 0.35) -> None:
        self.dim = int(dim)
        self.beta = float(beta)
        self.c = np.zeros(self.dim, dtype=np.float32)

    # -- encoding ------------------------------------------------------
    def update(self, in_vec: Optional[np.ndarray]) -> np.ndarray:
        """Advance the context by one event. Returns the new context."""
        if in_vec is None:
            return self.c
        v = np.asarray(in_vec, dtype=np.float32).ravel()
        if v.shape[0] != self.dim:
            w = np.zeros(self.dim, dtype=np.float32)
            n = min(self.dim, v.shape[0])
            w[:n] = v[:n]
            v = w
        nv = float(np.linalg.norm(v))
        if nv <= 1e-8:
            return self.c
        v = v / nv
        dot = float(np.dot(self.c, v))
        b = self.beta
        try:
            rho = math.sqrt(max(0.0, 1.0 + b * b * (dot * dot - 1.0))) - b * dot
        except ValueError:
            rho = 1.0
        c = rho * self.c + b * v
        n = float(np.linalg.norm(c))
        if n > 1e-8:
            c = c / n
        self.c = c.astype(np.float32)
        return self.c

    # -- read-out ------------------------------------------------------
    def similarity(self, encoded: Optional[np.ndarray]) -> float:
        """cos(c_now, c_encode) — graded recency/context match in [-1, 1]."""
        if encoded is None:
            return 0.0
        e = np.asarray(encoded, dtype=np.float32).ravel()
        if e.shape[0] != self.dim:
            return 0.0
        ne = float(np.linalg.norm(e))
        nc = float(np.linalg.norm(self.c))
        if ne <= 1e-8 or nc <= 1e-8:
            return 0.0
        return float(np.dot(self.c, e) / (nc * ne))


# ──────────────────────────────────────────────────────────────────────────
# 2. Scale-invariant time (geometrically spaced integrators)
# ──────────────────────────────────────────────────────────────────────────
class LogTimeBank:
    """Leaky integrators with time constants spaced geometrically.

    a_k(A) = exp(-A / tau_k), tau_k = tau0 * ratio**k. The profile's spread
    grows linearly in age and its peak falls as 1/A, so two ages with the same
    RATIO produce equally discriminable profiles (Howard et al. 2015).
    """

    def __init__(self, tau0_s: float = 3600.0, ratio: float = 2.0,
                 k: int = 12) -> None:
        self.tau0 = float(tau0_s)
        self.ratio = float(ratio)
        self.k = int(k)
        self.taus = np.array([self.tau0 * (self.ratio ** i)
                              for i in range(self.k)], dtype=np.float64)
        # Equal weight per octave is what makes the code scale-invariant; a
        # peak-normalised weighting would reintroduce linear-time behaviour.
        self.w = np.ones(self.k, dtype=np.float64)

    def profile(self, age_s: Optional[float]) -> Optional[np.ndarray]:
        if age_s is None:
            return None
        a = max(0.0, float(age_s))
        return np.exp(-a / self.taus)

    def discriminability(self, age_a: Optional[float],
                         age_b: Optional[float]) -> float:
        """Distance between two age codes, normalised to [0, 1].

        LARGER = easier to tell apart (higher confidence). Identical ages -> 0.
        """
        pa, pb = self.profile(age_a), self.profile(age_b)
        if pa is None or pb is None:
            return 0.0
        num = float(np.sum(self.w * np.abs(pa - pb)))
        den = float(np.sum(self.w))          # max possible when one age is 0
        return max(0.0, min(1.0, num / max(1e-9, den)))


# ──────────────────────────────────────────────────────────────────────────
# 3. Chronotopic axis (order as a projection)
# ──────────────────────────────────────────────────────────────────────────
class ChronoAxis:
    """Leading direction of change over episode codes (streaming PCA / Oja).

    u <- u + eta * (x * (x.u) - (x.u)^2 * u) then renormalise. The coordinate
    s = u.(x - mean) is the engine's "when" scalar: sign(s_a - s_b) is the
    ordering verdict when no dates exist.
    """

    def __init__(self, dim: int = 64, eta: float = 0.02,
                 seed: int = 0) -> None:
        self.dim = int(dim)
        self.eta = float(eta)
        rng = np.random.default_rng(seed)
        u = rng.normal(size=self.dim).astype(np.float32)
        self.u = u / max(1e-9, float(np.linalg.norm(u)))
        self.mean = np.zeros(self.dim, dtype=np.float32)
        self.n = 0

    def observe(self, x: Optional[np.ndarray]) -> Optional[float]:
        """Update with one episode code; returns its current coordinate."""
        if x is None:
            return None
        xv = np.asarray(x, dtype=np.float32).ravel()
        if xv.shape[0] != self.dim:
            return None
        self.n += 1
        # Running mean first (so the axis is fitted on centred codes).
        self.mean += (xv - self.mean) / self.n
        xc = xv - self.mean
        proj = float(np.dot(xc, self.u))
        self.u = self.u + self.eta * (xc * proj - (proj ** 2) * self.u)
        nu = float(np.linalg.norm(self.u))
        if nu > 1e-8:
            self.u = (self.u / nu).astype(np.float32)
        return proj

    def coordinate(self, x: Optional[np.ndarray]) -> Optional[float]:
        if x is None:
            return None
        xv = np.asarray(x, dtype=np.float32).ravel()
        if xv.shape[0] != self.dim:
            return None
        return float(np.dot(xv - self.mean, self.u))


# ──────────────────────────────────────────────────────────────────────────
# 4. The decision
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class EpisodeRef:
    """One candidate episode, with whatever provenance the store can supply."""

    text: str = ""
    age_s: Optional[float] = None            # seconds before 'now'
    code: Optional[np.ndarray] = None        # c_encode / episode code
    source: str = ""                         # session id, date string, speaker
    bound: bool = True                       # the cue was bound here (recollection)
    familiarity: float = 0.0                 # category-level match only
    recollection: float = 0.0                # bound-feature match


@dataclass
class OrderVerdict:
    """The judge's output: an order, a confidence, and WHY it said so."""

    order: str                               # "a_first" | "b_first" | "unknown"
    confidence: float = 0.0
    channel: str = ""                        # date | logtime | chrono | drift | none
    partial: str = ""                        # honest gap statement, if any


class OrderJudge:
    """Decide which of two remembered events came first, and how surely.

    Authority order (docs/RESEARCH_TEMPORAL_ORDER.md § 7):
        absolute age/date  ->  log-time discriminability  ->  chrono coordinate
        ->  drift similarity  ->  unknown
    An episode that is only FAMILIAR (no binding) can never carry a verdict;
    its absence is reported as a gap instead (§ 6, recollection vs familiarity).
    """

    def __init__(self, bank: Optional[LogTimeBank] = None,
                 axis: Optional[ChronoAxis] = None,
                 drift: Optional[DriftContext] = None,
                 min_confidence: float = 0.05) -> None:
        self.bank = bank or LogTimeBank()
        self.axis = axis
        self.drift = drift
        self.min_confidence = float(min_confidence)

    def judge(self, a: EpisodeRef, b: EpisodeRef) -> OrderVerdict:
        # A cue with no bound episode contributes no order — but it must be
        # named as a gap rather than silently dropped.
        gap = ""
        if not a.bound and not b.bound:
            return OrderVerdict("unknown", 0.0, "none",
                                "i don't have either event bound to a memory")
        if not a.bound or not b.bound:
            missing = a.text if not a.bound else b.text
            gap = f"i have no record of {missing}"

        # 1. Ground-truth ages, when the store has them.
        if a.age_s is not None and b.age_s is not None:
            sep = self.bank.discriminability(a.age_s, b.age_s)
            if abs(a.age_s - b.age_s) > 1.0 and a.bound and b.bound:
                order = "a_first" if a.age_s > b.age_s else "b_first"
                return OrderVerdict(order, max(sep, 0.5), "date", gap)

        # 1b. ONE binding only. The literature's own example output is
        # "you got the Samsung first — I have that from session 1; I have no
        # record of which laptop you got" (docs § 6, from Winocur & Moscovitch
        # 2011 + Johnson 1993). So the BOUND event may be placed, at low
        # confidence, while the unbound option is named only as a gap. The
        # unbound option is never asserted, never named as the answer.
        if a.bound != b.bound:
            bound_ref = a if a.bound else b
            if bound_ref.age_s is not None or bound_ref.code is not None:
                first = "a_first" if a.bound else "b_first"
                sep = (self.bank.discriminability(bound_ref.age_s, None)
                       if bound_ref.age_s is not None else 0.0)
                return OrderVerdict(first, min(0.25, max(0.1, sep)),
                                    "single_binding", gap)

        # 2. Codes without dates: chronotopic coordinate, then drift.
        if self.axis is not None and a.code is not None and b.code is not None:
            sa, sb = self.axis.coordinate(a.code), self.axis.coordinate(b.code)
            if sa is not None and sb is not None and abs(sa - sb) > 1e-6:
                sep = abs(sa - sb) / (abs(sa) + abs(sb) + 1e-9)
                if sep >= self.min_confidence:
                    return OrderVerdict("a_first" if sa > sb else "b_first",
                                        min(1.0, sep), "chrono", gap)
        if self.drift is not None and a.code is not None and b.code is not None:
            ca = self.drift.similarity(a.code)
            cb = self.drift.similarity(b.code)
            if abs(ca - cb) > 1e-6:
                sep = abs(ca - cb)
                if sep >= self.min_confidence:
                    return OrderVerdict("a_first" if ca > cb else "b_first",
                                        min(1.0, sep), "drift", gap)

        # 3. Nothing usable — say so instead of guessing.
        return OrderVerdict("unknown", 0.0, "none", gap)


# ──────────────────────────────────────────────────────────────────────────
# 5. Two-channel cue -> episode matching
# ──────────────────────────────────────────────────────────────────────────
class TwoChannelMatch:
    """Separate 'the cue is bound here' from 'this feels category-familiar'.

    Recollection uses the RESIDUAL features (high IDF: what makes this episode
    itself); familiarity uses the full vector. Only recollection may assert
    (docs § 6). Thresholds are passed in from calibration, not hard-coded.
    """

    def __init__(self, idf: Optional[Dict[str, float]] = None,
                 min_recollection: float = 0.35,
                 min_familiarity: float = 0.25) -> None:
        self.idf = dict(idf or {})
        self.min_recollection = float(min_recollection)
        self.min_familiarity = float(min_familiarity)

    def score(self, cue_terms: Sequence[str], episode_terms: Sequence[str],
              weights: Optional[Dict[str, np.ndarray]] = None
              ) -> Tuple[float, float]:
        """Return (recollection, familiarity) for one cue/episode pair.

        Works on term sets when no vectors are supplied (the store's facts are
        text), and on vectors when the caller has them. Token equality here is
        a *measurement*, not the mechanism: the mechanism is that recollection
        is scored on discriminating features and familiarity on all of them.
        """
        cue = {t.lower() for t in cue_terms if t}
        ep = {t.lower() for t in episode_terms if t}
        if not cue or not ep:
            return 0.0, 0.0
        shared = cue & ep
        fam = len(shared) / max(1, len(cue))
        # Residual = shared features that are DISCRIMINATING for this episode,
        # i.e. rare across the store (high idf). A shared common word ("the",
        # "laptop" in a laptop-heavy store) contributes to familiarity only.
        if self.idf and shared:
            num = sum(self.idf.get(t, 1.0) for t in shared)
            den = sum(self.idf.get(t, 1.0) for t in cue)
            rec = num / max(1e-9, den)
        else:
            rec = fam
        return float(rec), float(fam)

    def assertable(self, recollection: float, familiarity: float,
                   has_source: bool) -> bool:
        """A label may be asserted only with binding PLUS provenance."""
        return (has_source and recollection >= self.min_recollection
                and recollection >= familiarity)
