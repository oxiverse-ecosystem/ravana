"""Constructed preference / value integration over learned concept attributes.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §2 (subjective value
integration: Padoa-Schioppa & Assad 2006; Rangel, Camerer & Montague 2008;
constructed emotion/preference: Barrett 2017; Damasio 1994).

    V(x) = sigmoid(b + sum_i w_i * a_i(x))

`a_i(x)` come from resources the system already has: the induced attribute
classes (`data/attribute_classes.json`), concept definitions
(`data/definitions.jsonl`), the compact WordNet gloss table, and live
co-occurrence in the conversation. GloVe, when present, contributes ONE
feature (alignment to valued concepts) rather than being the sole gate.

Weights update by prediction error from interaction feedback:
    w_i <- w_i + eta * (r - V(x)) * a_i(x)
    b   <- b   + eta * (r - V(x))
with `r = +1` endorsement, `-1` rejection. No topic table is stored.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_TOKEN = re.compile(r"[a-z][a-z'\-]{2,}")
_CLOSED = frozenset("""a an the this that these those my your his her its our their some any no not
i me my we us our you your he him she her it they them is am are was were be been being have has had
do does did will would shall should can could may might must and or but if then than so because as of to
in on at for with from by about into over under after before during what which who whom whose when where
why how many much more most less least very really just also still even only all both each every
either neither another other such own same here there now up down out off again once like also""".split())
_NEG = frozenset("against not no never without stop oppose oppose".split())


def _stem(w: str) -> str:
    w = (w or "").strip().lower()
    w = re.sub(r"[^a-z'\-]", "", w)
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 3 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _tokens(text: str) -> List[str]:
    return [w for w in _TOKEN.findall((text or "").lower()) if w not in _CLOSED]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def _polarity_of_word(word: str) -> float:
    """Structural polarity from closed-class negation (no evaluative word list)."""
    toks = set(re.findall(r"[a-z]+", (word or "").lower()))
    return -1.0 if (toks & _NEG) else 1.0


class ConstructedValueModel:
    """Learned linear value function over concept attributes."""

    def __init__(self, lr: float = 0.08, l2: float = 1e-3,
                 margin: float = 0.12,
                 embedding_fn: Optional[Callable[[str], Optional[Sequence[float]]]] = None,
                 seed_values: Optional[Dict[str, Tuple[str, float, str]]] = None,
                 data_root: str = "") -> None:
        self.lr = lr
        self.l2 = l2
        self.margin = margin
        self.embedding_fn = embedding_fn
        self.weights: Dict[str, float] = {}
        self.bias: float = 0.0
        self._resource_features: Dict[str, Dict[str, float]] = {}
        self._cooccur: Dict[str, Dict[str, float]] = {}
        self._evidence: Dict[str, List[Tuple[str, float]]] = {}
        self._valued_vectors: List[Tuple[str, float, Sequence[float]]] = []
        self._trained = False
        if data_root:
            self.load_resources(data_root)
        if seed_values:
            self.fit_seed_values(seed_values)

    # ── resources ───────────────────────────────────────────────────────────
    def load_resources(self, root: str) -> None:
        """Load corpus-derived features from files that actually exist locally."""
        attr_path = os.path.join(root, "data", "attribute_classes.json")
        if os.path.exists(attr_path):
            try:
                data = json.load(open(attr_path, encoding="utf-8"))
                for concept, rec in data.items():
                    vals = rec.get("values") if isinstance(rec, dict) else rec
                    if not vals:
                        continue
                    f: Dict[str, float] = {}
                    for v in vals:
                        s = _stem(str(v))
                        if s:
                            f[s] = f.get(s, 0.0) + 1.0
                    self._resource_features[_stem(concept)] = f
            except Exception:
                pass
        defs_path = os.path.join(root, "data", "definitions.jsonl")
        if os.path.exists(defs_path):
            try:
                with open(defs_path, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        c = _stem(row.get("concept", ""))
                        txt = str(row.get("text", ""))
                        if not c or not txt:
                            continue
                        f = self._resource_features.setdefault(c, {})
                        for w in _tokens(txt):
                            f[_stem(w)] = f.get(_stem(w), 0.0) + 0.5
            except Exception:
                pass
        wn_path = os.path.join(root, "data", "wordnet_fallback.json.gz")
        if os.path.exists(wn_path):
            try:
                wn = json.load(gzip.open(wn_path, "rt", encoding="utf-8"))
                gloss = wn.get("gloss") or {}
                for lemma, words in gloss.items():
                    f = self._resource_features.setdefault(_stem(lemma), {})
                    for w in words:
                        s = _stem(w)
                        if s:
                            f[s] = f.get(s, 0.0) + 0.3
            except Exception:
                pass

    # ── live observation / evidence ─────────────────────────────────────────
    def observe_text(self, text: str, window: int = 4) -> None:
        """Track distributional co-occurrence from the live conversation."""
        words = _tokens(text)
        for i, w in enumerate(words):
            sw = _stem(w)
            ctx = self._cooccur.setdefault(sw, {})
            for j in range(max(0, i - window), min(len(words), i + window + 1)):
                if j == i:
                    continue
                c = _stem(words[j])
                if c and c != sw:
                    ctx[c] = ctx.get(c, 0.0) + 1.0

    def observe_evidence(self, topic: str, attribute: str, sign: float) -> None:
        """Attach explicit evidence about a topic/attribute direction from memory."""
        t = _stem(topic)
        a = _stem(attribute)
        if not t or not a:
            return
        self._evidence.setdefault(t, []).append((a, 1.0 if sign >= 0 else -1.0))

    # ── features ────────────────────────────────────────────────────────────
    def _topic_terms(self, topic: str) -> List[str]:
        return [_stem(w) for w in _tokens(topic) if _stem(w)]

    def feature_vector(self, topic: str) -> Dict[str, float]:
        """a_i(x): corpus features + co-occurrence + GloVe alignment (one feature)."""
        terms = self._topic_terms(topic)
        if not terms:
            return {}
        feats: Dict[str, float] = {}
        for term in terms:
            for src in (self._resource_features.get(term), self._cooccur.get(term)):
                if not src:
                    continue
                for k, v in src.items():
                    feats[k] = feats.get(k, 0.0) + math.log1p(v)
            # The topic itself is a sparse indicator feature so interaction
            # feedback on an experienced topic is immediately usable.
            feats[f"t:{term}"] = feats.get(f"t:{term}", 0.0) + 1.0
        for attr, sign in self._evidence.get(terms[0], []):
            feats[f"ev:{attr}"] = feats.get(f"ev:{attr}", 0.0) + sign
        # Combine multiword topics: mean over term vectors.
        if len(terms) > 1:
            for k in list(feats):
                feats[k] /= len(terms)
        g = self._glove_feature(terms)
        if g is not None:
            feats["glove_sim"] = g
        # L2 normalise so feature scale is stable across topics.
        norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
        return {k: v / norm for k, v in feats.items()}

    def _glove_feature(self, terms: Sequence[str]) -> Optional[float]:
        if self.embedding_fn is None or not self._valued_vectors:
            return None
        try:
            vecs = [self.embedding_fn(t) for t in terms]
            vecs = [v for v in vecs if v is not None]
            if not vecs:
                return None
            import numpy as np
            tv = np.mean([np.asarray(v, dtype=float) for v in vecs], axis=0)
            tn = float(np.linalg.norm(tv)) or 1.0
            acc = 0.0
            wsum = 0.0
            for _name, val, kv in self._valued_vectors:
                kv = np.asarray(kv, dtype=float)
                sim = float(np.dot(tv, kv) / (tn * (float(np.linalg.norm(kv)) or 1.0)))
                acc += sim * val
                wsum += abs(sim)
            if wsum <= 0:
                return None
            return max(-1.0, min(1.0, acc / wsum))
        except Exception:
            return None

    # ── value computation and learning ──────────────────────────────────────
    def value(self, topic: str) -> float:
        f = self.feature_vector(topic)
        if not f:
            return 0.5
        z = self.bias + sum(self.weights.get(k, 0.0) * v for k, v in f.items())
        return _sigmoid(z)

    def predict(self, topic: str) -> dict:
        f = self.feature_vector(topic)
        z = self.bias + sum(self.weights.get(k, 0.0) * v for k, v in f.items())
        v = _sigmoid(z) if f else 0.5
        margin = abs(v - 0.5)
        direction = 1 if v > 0.5 + 1e-9 else (-1 if v < 0.5 - 1e-9 else 0)
        top = sorted(((self.weights.get(k, 0.0) * val, k) for k, val in f.items()
                      if abs(self.weights.get(k, 0.0)) > 1e-6),
                     key=lambda x: -abs(x[0]))[:3]
        return {
            "value": v,
            "direction": direction,
            "margin": margin,
            "confident": margin >= self.margin,
            "top_features": [k for _w, k in top],
            "top_weights": [w for w, _k in top],
        }

    def observe_feedback(self, topic: str, reward: float) -> float:
        """One delta-rule update from interaction feedback (r in [-1, +1])."""
        f = self.feature_vector(topic)
        if not f:
            return 0.5
        v = _sigmoid(self.bias + sum(self.weights.get(k, 0.0) * val for k, val in f.items()))
        err = max(-1.0, min(1.0, reward)) - v
        for k, val in f.items():
            w = self.weights.get(k, 0.0)
            w += self.lr * err * val - self.l2 * w
            if abs(w) < 1e-5:
                w = 0.0
            self.weights[k] = w
        # The shared intercept moves slowly so one topic's feedback does not
        # push every unrelated concept across the decision boundary.
        self.bias += self.lr * err * 0.1
        # Add to the exemplar set for the optional GloVe alignment feature.
        if self.embedding_fn is not None:
            try:
                terms = self._topic_terms(topic)
                vecs = [self.embedding_fn(t) for t in terms]
                vecs = [x for x in vecs if x is not None]
                if vecs:
                    import numpy as np
                    self._valued_vectors.append(
                        (topic, float(reward), np.mean([np.asarray(x, dtype=float) for x in vecs], axis=0)))
            except Exception:
                pass
        return v

    def fit_seed_values(self, seed_values: Dict[str, Tuple[str, float, str]],
                        epochs: int = 4) -> None:
        """Fit feature weights from the agent's existing constitutive values."""
        obs = []
        for topic, tup in (seed_values or {}).items():
            if not isinstance(tup, (tuple, list)) or not tup:
                continue
            word = str(tup[0])
            conf = float(tup[1]) if len(tup) > 1 else 0.6
            r = _polarity_of_word(word) * max(0.2, conf)
            obs.append((topic, r))
            if self.embedding_fn is not None:
                try:
                    terms = self._topic_terms(topic)
                    vecs = [self.embedding_fn(t) for t in terms]
                    vecs = [x for x in vecs if x is not None]
                    if vecs:
                        import numpy as np
                        self._valued_vectors.append(
                            (topic, r, np.mean([np.asarray(x, dtype=float) for x in vecs], axis=0)))
                except Exception:
                    pass
        for _ in range(epochs):
            for topic, r in obs:
                self.observe_feedback(topic, r)
        if obs:
            # Confidence margin calibrated from the training distribution: a
            # topic is only called if its margin exceeds a quarter of the
            # median margin the known valued concepts themselves show.
            margins = sorted(abs(self.value(t) - 0.5) for t, _r in obs)
            med = margins[len(margins) // 2] if margins else self.margin
            self.margin = max(0.008, min(0.12, 0.25 * med))
        self._trained = bool(obs)

    def state(self) -> dict:
        return {"weights": self.weights, "bias": self.bias,
                "cooccur": self._cooccur, "evidence": self._evidence}

    def load_state(self, st: dict) -> None:
        self.weights = dict(st.get("weights") or {})
        self.bias = float(st.get("bias", 0.0))
        self._cooccur = {k: dict(v) for k, v in (st.get("cooccur") or {}).items()}
        self._evidence = {k: [tuple(x) for x in v] for k, v in (st.get("evidence") or {}).items()}

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.state(), fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str, **kwargs) -> "ConstructedValueModel":
        vm = cls(**kwargs)
        if os.path.exists(path):
            vm.load_state(json.load(open(path, encoding="utf-8")))
        return vm
