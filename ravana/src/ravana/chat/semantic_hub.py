"""Semantic feature hub: distributed features + similarity-gated inheritance.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §4 (semantic hub:
Patterson, Nestor & Rogers 2007; Lambon Ralph et al. 2010; feature-based
taxonomic generalisation: Collins & Quillian 1969; Rogers & McClelland 2004).

Features for a concept come from its definition text, the compact WordNet
gloss table, induced attribute classes and live conversation co-occurrence.
Kind (hypernym) edges are induced from definition copula frames
("X is a Y"); inheritance weight is the distributional similarity between the
two concepts' feature vectors:

    f*(c) = (1-lambda) f(c) + lambda * sum_p w_cp f(p),  w_cp ~ cos(c, p)

A description/property answer is emitted only when the highest inherited
feature salience clears a confidence margin; otherwise the hub abstains.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_TOKEN = re.compile(r"[a-z][a-z'\-]{2,}")
_CLOSED = frozenset("""a an the this that these those my your his her its our their some any no not
i me my we us our you your he him she her it they them is am are was were be been being have has had
do does did will would shall should can could may might must and or but if then than so because as of to
in on at for with from by about into over under after before during what which who whom whose when where
why how many much more most less least very really just also still even only all both each every
either neither another other such own same here there now up down out off again once one two three""".split())
_HEAD_AFTER_IS = re.compile(r"\b(?:is|are|was|were)\s+(?:a|an|the)?\s*([^.;!?,]+)", re.I)
_KIND_BREAK = frozenset("""used made played that which who whom whose with for to in on of by from
and or but while when where because since as""" .split())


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


def _stems(text: str) -> List[str]:
    return [_stem(w) for w in _TOKEN.findall((text or "").lower())
            if w not in _CLOSED and _stem(w)]


def _norm(vec: Dict[str, float]) -> Dict[str, float]:
    n = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / n for k, v in vec.items()}


def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


class SemanticHub:
    """Distributed concept features with similarity-gated kind inheritance."""

    def __init__(self, data_root: str = "", lam: float = 0.35,
                 margin: float = 0.16, max_features: int = 48) -> None:
        self.lam = lam
        self.margin = margin
        self.max_features = max_features
        self.features: Dict[str, Dict[str, float]] = {}
        self.kind_of: Dict[str, str] = {}
        self.gloss_kind: Dict[str, str] = {}
        self._cooccur: Dict[str, Dict[str, float]] = {}
        if data_root:
            self.load_resources(data_root)

    def load_resources(self, root: str) -> None:
        defs_path = os.path.join(root, "data", "definitions.jsonl")
        if os.path.exists(defs_path):
            try:
                with open(defs_path, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        c = str(row.get("concept") or "").strip().lower()
                        txt = str(row.get("text") or "")
                        if c and txt:
                            self.observe_definition(c, txt)
            except Exception:
                pass
        attr_path = os.path.join(root, "data", "attribute_classes.json")
        if os.path.exists(attr_path):
            try:
                data = json.load(open(attr_path, encoding="utf-8"))
                for c, rec in data.items():
                    vals = rec.get("values") if isinstance(rec, dict) else rec
                    if not vals:
                        continue
                    v = self.features.setdefault(c.strip().lower(), {})
                    for w in vals:
                        s = _stem(str(w))
                        if s:
                            v[s] = v.get(s, 0.0) + 0.5
            except Exception:
                pass
        wn_path = os.path.join(root, "data", "wordnet_fallback.json.gz")
        if os.path.exists(wn_path):
            try:
                wn = json.load(gzip.open(wn_path, "rt", encoding="utf-8"))
                for lemma, words in (wn.get("gloss") or {}).items():
                    c = str(lemma).strip().lower()
                    v = self.features.setdefault(c, {})
                    for w in words:
                        s = _stem(str(w))
                        if s:
                            v[s] = v.get(s, 0.0) + 0.35
            except Exception:
                pass
        for c, v in list(self.features.items()):
            self.features[c] = _norm(v)

    # ── live write side ─────────────────────────────────────────────────────
    def observe_definition(self, concept: str, text: str) -> None:
        c = str(concept or "").strip().lower()
        if not c or not text:
            return
        vec = self.features.setdefault(c, {})
        for s in _stems(text):
            vec[s] = vec.get(s, 0.0) + 1.0
        self.features[c] = _norm(vec)
        m = _HEAD_AFTER_IS.search(text)
        if m and c not in self.kind_of:
            # Head noun of the copula complement: the last content token
            # before a relative/participial/prepositional break.
            raw = [w.lower() for w in _TOKEN.findall(m.group(1))]
            chunk: List[str] = []
            for w in raw:
                if w in _KIND_BREAK:
                    break
                chunk.append(w)
            toks = [_stem(w) for w in chunk if w not in _CLOSED and _stem(w)]
            if toks:
                kind = toks[-1]
                if kind != _stem(c):
                    self.kind_of[c] = kind

    def observe_text(self, text: str, window: int = 5) -> None:
        toks = _stems(text)
        for i, w in enumerate(toks):
            ctx = self._cooccur.setdefault(w, {})
            for j in range(max(0, i - window), min(len(toks), i + window + 1)):
                if j == i:
                    continue
                c = toks[j]
                if c and c != w:
                    ctx[c] = ctx.get(c, 0.0) + 1.0

    # ── features and inheritance ────────────────────────────────────────────
    def direct_features(self, concept: str) -> Dict[str, float]:
        c = str(concept or "").strip().lower()
        if not c:
            return {}
        if c in self.features:
            return dict(self.features[c])
        # Multiword concept: union of known part features.
        parts = [p for p in re.split(r"\s+", c) if p]
        if len(parts) > 1:
            acc: Dict[str, float] = {}
            for p in parts:
                for k, v in self.features.get(_stem(p), {}).items():
                    acc[k] = acc.get(k, 0.0) + v
            if acc:
                return _norm(acc)
        # Distributional co-occurrence or morphological lemma (plural) only.
        for cand in (c, _stem(c)):
            if cand in self._cooccur:
                return _norm(self._cooccur[cand])
            if cand in self.features:
                return dict(self.features[cand])
        return {}

    def _similar_exemplars(self, concept: str, vec: Dict[str, float], k: int = 3
                           ) -> List[Tuple[str, float]]:
        scored = []
        for c, fv in self.features.items():
            if c == concept or not fv:
                continue
            sim = _cos(vec, fv)
            if sim >= 0.35:
                scored.append((c, sim))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def inherited_features(self, concept: str) -> Dict[str, float]:
        c = str(concept or "").strip().lower()
        base = self.direct_features(c)
        out: Dict[str, float] = {k: (1.0 - self.lam) * v for k, v in base.items()}
        parents: List[str] = []
        if c in self.kind_of:
            parents.append(self.kind_of[c])
        # Similar exemplars act as additional kind sources, gated by similarity.
        for ex, sim in self._similar_exemplars(c, base, k=2):
            parents.append(ex)
            if ex in self.kind_of:
                parents.append(self.kind_of[ex])
        for p in parents:
            pf = self.direct_features(p) if p in self.features else self.features.get(p, {})
            if not pf:
                continue
            sim = _cos(base, pf) if base else 0.5
            if sim < 0.15 and p != self.kind_of.get(c):
                continue
            w = self.lam * (0.5 + 0.5 * sim)
            for k, v in pf.items():
                out[k] = out.get(k, 0.0) + w * v
        return _norm(out)

    def describe(self, concept: str, top_k: int = 4) -> Optional[dict]:
        """Return the most salient features if inheritance support clears margin."""
        c = str(concept or "").strip().lower()
        if not c:
            return None
        feats = self.inherited_features(c)
        if not feats:
            return None
        direct = _cos(_norm(self.direct_features(c)), feats) if self.direct_features(c) else 0.0
        top = sorted(feats.items(), key=lambda kv: -kv[1])[:top_k]
        confidence = max((v for _k, v in top), default=0.0)
        if confidence < self.margin:
            return None
        kind = self.kind_of.get(c) or self.kind_of.get(_stem(c))
        parts = [k for k, _v in top if k != kind and k != _stem(c)]
        spec = " ".join(parts[:top_k - 1]) if parts else ""
        if kind and spec:
            text = f"{c} is a kind of {kind} that involves {spec}."
        elif kind:
            text = f"{c} is a kind of {kind}."
        else:
            # Without an induced kind edge or inherited exemplar support a
            # feature bag is not a grounded description: abstain.
            return None
        return {"concept": c, "kind": kind, "features": parts,
                "confidence": confidence, "direct_overlap": direct, "text": text,
                "inherited": bool(c not in self.features)}

    def state(self) -> dict:
        return {"features": self.features, "kind_of": self.kind_of,
                "cooccur": self._cooccur, "lam": self.lam, "margin": self.margin}

    def load_state(self, st: dict) -> None:
        self.features = {k: dict(v) for k, v in (st.get("features") or {}).items()}
        self.kind_of = dict(st.get("kind_of") or {})
        self._cooccur = {k: dict(v) for k, v in (st.get("cooccur") or {}).items()}
        self.lam = float(st.get("lam", self.lam))
        self.margin = float(st.get("margin", self.margin))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.state(), fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str, data_root: str = "") -> "SemanticHub":
        hub = cls(data_root=data_root)
        if os.path.exists(path):
            hub.load_state(json.load(open(path, encoding="utf-8")))
        return hub
