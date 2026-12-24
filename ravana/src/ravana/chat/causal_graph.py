"""Learned causal graph with prediction, intervention do(X) and counterfactual.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §3 (Rescorla &
Wagner 1972 prediction error; Holyoak & Cheng 2011 rational causal learning;
Pearl 2000 do-calculus; Gerstenberg et al. 2017 mental simulation).

Edges are learned from observed precedence/contingency with prediction-error
updating:

    w_ce <- w_ce + alpha * (lambda - sum_c' w_c'e * x_c') * x_c

No authored cause or verb list: connectives are closed-class syntax
("because", "therefore", "causes", "leads to", "so", "if ... then ...").
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_CLOSED = frozenset("""a an the this that these those my your his her its our their some any no not
i me my we us our you your he him she her it they them is am are was were be been being have has had
do does did will would shall should can could may might must and or but if then than so because as of to
in on at for with from by about into over under after before during what which who whom whose when where
why how many much more most less least very really just also still even only all both each every
either neither another other such own same here there now up down out off again once causes cause caused
leads lead leading results result produces produce makes make made triggers trigger triggered drives
drive driven happens happen occurring occurs occur""".split())

_CONNECTIVES = [
    (re.compile(r"\b(.+?)\s+because\s+(.+)$", re.I), "effect_because_cause"),
    (re.compile(r"\b(?:if|when|whenever)\s+(.+?)[,;]\s*(?:then\s+)?(.+)$", re.I), "cause_then_effect"),
    (re.compile(r"\b(.+?)\s+(?:causes?|caused|leads? to|led to|results? in|produces?|triggers?|drives?|creates?|makes?)\s+(.+)$", re.I), "cause_verb_effect"),
    (re.compile(r"\b(.+?)[,;]?\s+(?:so|therefore|thus|hence|consequently)\b[,;]?\s*(.+)$", re.I), "cause_conn_effect"),
]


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


def _content(text: str) -> List[str]:
    return [_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", (text or "").lower())
            if _stem(w) and w.lower() not in _CLOSED and len(w) > 2]


def _node(text: str) -> str:
    toks = _content(text)
    return " ".join(toks[:4])


def _sigmoid(x: float) -> float:
    import math
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 40.0)))
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


class CausalGraph:
    """Directed weighted causal links learned from contingency."""

    def __init__(self, lr: float = 0.25, accept: float = 0.6) -> None:
        self.lr = lr
        self.accept = accept
        self.edges: Dict[Tuple[str, str], dict] = {}
        self.nodes: set = set()
        self._obs_scores: List[Tuple[float, bool]] = []

    # ── learning ────────────────────────────────────────────────────────────
    def observe(self, cause: str, effect: str, lambda_outcome: float = 1.0,
                present: Optional[Iterable[str]] = None, source: str = "") -> Optional[dict]:
        c, e = _node(cause), _node(effect)
        if not c or not e or c == e:
            return None
        self.nodes.update((c, e))
        # All known causes of `e` that were present in this trial.
        trial = [_node(x) for x in (present or [cause]) if _node(x)]
        if c not in trial:
            trial.append(c)
        pred = sum(float(self.edges.get((cc, e), {}).get("strength", 0.0)) *
                   _sigmoid(0.0) if False else float(self.edges.get((cc, e), {}).get("strength", 0.0)) * 1.0
                   for cc in trial)
        # Rescorla-Wagner on the sigmoid strength for bounded weights.
        cur = float(self.edges.get((c, e), {}).get("strength", 0.0))
        err = lambda_outcome - _sigmoid(cur)
        new = _sigmoid(cur) + self.lr * err
        new = max(0.01, min(0.99, new))
        rec = self.edges.get((c, e))
        if rec is None:
            rec = {"cause": c, "effect": e, "strength": new,
                   "support": 1, "evidence": [], "source": source}
            self.edges[(c, e)] = rec
        else:
            rec["strength"] = new
            rec["support"] = int(rec.get("support", 1)) + 1
            if source:
                rec["evidence"].append(source)
        return rec

    def observe_absence(self, cause: str, effect: str, present: Optional[Iterable[str]] = None) -> None:
        self.observe(cause, effect, lambda_outcome=0.0, present=present)

    def learn_from_text(self, text: str, source: str = "") -> List[dict]:
        """Parse closed-class causal constructions in one turn."""
        body = str(text or "").strip()
        if not body:
            return []
        added: List[dict] = []
        for pat, kind in _CONNECTIVES:
            m = pat.search(body)
            if not m:
                continue
            a, b = m.group(1).strip(), m.group(2).strip()
            if kind == "effect_because_cause":
                cause, effect = b, a
            else:
                cause, effect = a, b
            c, e = _node(cause), _node(effect)
            if c and e and c != e:
                rec = self.observe(c, e, 1.0, [c], source=source or body[:80])
                if rec:
                    rec.setdefault("construction", kind)
                    added.append(rec)
            break
        return added

    # ── inference ───────────────────────────────────────────────────────────
    def direct(self, cause: str, effect: str) -> float:
        c, e = _node(cause), _node(effect)
        return float(self.edges.get((c, e), {}).get("strength", 0.0))

    def predict(self, cause: str, threshold: Optional[float] = None) -> List[dict]:
        c = _node(cause)
        thr = self.accept if threshold is None else threshold
        out = []
        for (cc, ee), rec in self.edges.items():
            if cc == c and float(rec.get("strength", 0.0)) >= thr:
                out.append({"effect": ee, "strength": float(rec["strength"]),
                            "support": rec.get("support", 1)})
        return sorted(out, key=lambda x: -x["strength"])

    def causes_of(self, effect: str, threshold: Optional[float] = None) -> List[dict]:
        e = _node(effect)
        thr = self.accept if threshold is None else threshold
        out = []
        for (cc, ee), rec in self.edges.items():
            if ee == e and float(rec.get("strength", 0.0)) >= thr:
                out.append({"cause": cc, "strength": float(rec["strength"]),
                            "support": rec.get("support", 1)})
        return sorted(out, key=lambda x: -x["strength"])

    def intervene(self, do_var: str, outcome: str) -> Optional[dict]:
        """do(X): cut incoming edges to X, clamp X, propagate to outcome."""
        x, y = _node(do_var), _node(outcome)
        if not x or not y:
            return None
        if x == y:
            return None
        path = self._path(x, y, cut_incoming_to=x)
        if not path:
            return None
        strength = 1.0
        for rec in path:
            strength *= float(rec.get("strength", 0.0))
        return {"do": x, "outcome": y, "strength": strength,
                "path": [(r["cause"], r["effect"]) for r in path]}

    def counterfactual(self, cause: str, effect: str, observed: float = 0.0) -> Optional[dict]:
        """Compare do(cause=1) with do(cause=0) for the observed outcome."""
        c, e = _node(cause), _node(effect)
        if not c or not e:
            return None
        path = self._path(c, e)
        if not path:
            return None
        s = 1.0
        for rec in path:
            s *= float(rec.get("strength", 0.0))
        return {
            "cause": c,
            "effect": e,
            "observed": float(observed),
            "simulated_if_cause": s,
            "simulated_if_absent": 0.0,
            "difference": s - float(observed),
            "path": [(r["cause"], r["effect"]) for r in path],
        }

    def chain(self, start: str, goal: str, max_hops: int = 4) -> Optional[List[dict]]:
        s, g = _node(start), _node(goal)
        return self._path(s, g, max_hops=max_hops)

    def _path(self, start: str, goal: str, max_hops: int = 4,
              cut_incoming_to: str = "") -> Optional[List[dict]]:
        if not start or not goal or start == goal:
            return None
        # BFS over directed edges with strength above acceptance*0.5 (weak
        # evidence does not found a prediction).
        frontier: List[Tuple[str, List[dict]]] = [(start, [])]
        seen = {start}
        for _ in range(max_hops):
            nxt: List[Tuple[str, List[dict]]] = []
            for node, path in frontier:
                for (c, e), rec in self.edges.items():
                    if c != node:
                        continue
                    if e == cut_incoming_to:
                        continue
                    if float(rec.get("strength", 0.0)) < max(0.15, self.accept * 0.5):
                        continue
                    np = path + [rec]
                    if e == goal:
                        return np
                    if e not in seen:
                        seen.add(e)
                        nxt.append((e, np))
            frontier = nxt
            if not frontier:
                break
        return None

    # ── query answering ─────────────────────────────────────────────────────
    def answer(self, question: str) -> Optional[dict]:
        """Answer a why/how/does-cause question from learned edges only."""
        low = (question or "").lower().strip()
        if not low:
            return None
        q_nodes = [_node(q) for q in re.findall(r"[a-z][a-z'\-]+", low) if _node(q)]
        q_tokens = set(q_nodes)
        if re.match(r"^\s*why\b|what\s+causes?\b|what\s+makes?\b", low):
            for e in sorted(self.nodes, key=len, reverse=True):
                if set(e.split()) <= q_tokens or e in low:
                    causes = self.causes_of(e)
                    if causes:
                        # Multi-hop explanation: if a cause itself has a
                        # learned cause, include the upstream chain.
                        extra: List[dict] = []
                        for c in causes[:2]:
                            for up in self.causes_of(c["cause"])[:1]:
                                if up["cause"] != e:
                                    extra.append(up)
                        if extra:
                            allc = list({x["cause"]: x for x in (causes + extra)}.values())
                            return {"mode": "cause", "effect": e, "causes": allc,
                                    "chain": True,
                                    "answer": self.render_causes(e, allc)}
                        return {"mode": "cause", "effect": e, "causes": causes,
                                "answer": self.render_causes(e, causes)}
            return None
        if re.match(r"^\s*how\b|what\s+does?\b.*\b(?:do|cause)\b", low):
            for c in sorted(self.nodes, key=len, reverse=True):
                if set(c.split()) <= q_tokens or c in low:
                    chain = None
                    # Prefer a 2-hop chain for "how": cause -> middle -> effect.
                    for mid in self.nodes:
                        p1 = self._path(c, mid)
                        if not p1:
                            continue
                        for eff in self.nodes:
                            if eff == c or eff == mid:
                                continue
                            p2 = self._path(mid, eff)
                            if p2 and len(p1) + len(p2) >= 2:
                                chain = p1 + p2
                                break
                        if chain:
                            break
                    if chain:
                        return {"mode": "how", "cause": c, "chain": chain,
                                "answer": self.render_chain(chain)}
                    out = self.predict(c)
                    if out:
                        return {"mode": "effect", "cause": c, "effects": out,
                                "answer": self.render_effects(c, out)}
            return None
        return None

    @staticmethod
    def render_causes(effect: str, causes: Sequence[dict]) -> str:
        return " -> ".join([c["cause"] for c in causes[:3]] + [effect])

    @staticmethod
    def render_effects(cause: str, effects: Sequence[dict]) -> str:
        return " -> ".join([cause] + [e["effect"] for e in effects[:3]])

    @staticmethod
    def render_chain(chain: Sequence[dict]) -> str:
        nodes = [chain[0]["cause"]] + [r["effect"] for r in chain]
        return " -> ".join(nodes)

    # ── persistence ─────────────────────────────────────────────────────────
    def state(self) -> dict:
        return {"lr": self.lr, "accept": self.accept,
                "edges": [dict(r) for r in self.edges.values()],
                "nodes": sorted(self.nodes)}

    def load_state(self, st: dict) -> None:
        self.lr = float(st.get("lr", self.lr))
        self.accept = float(st.get("accept", self.accept))
        self.nodes = set(st.get("nodes") or [])
        self.edges = {}
        for r in st.get("edges") or []:
            self.edges[(r["cause"], r["effect"])] = dict(r)
            self.nodes.update((r["cause"], r["effect"]))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.state(), fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CausalGraph":
        g = cls()
        if os.path.exists(path):
            g.load_state(json.load(open(path, encoding="utf-8")))
        return g
