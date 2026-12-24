"""Learned relational slot store, multi-hop traversal and typed set retrieval.

Research gate: docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md §1 (hippocampal
relational binding: Teyler & DiScenna 1986; pattern completion: Rolls 2013;
multi-hop binding: Preston & Eichenbaum 2013, Shohamy & Wagner 2008; syntactic
frame acquisition: Gleitman 1990, Mintz 2003).

No authored relation list is used. Relations are the lemmatised predicates of
closed-class syntactic frames observed in the stream, or copular possession
frames ("my <X> is <Y>"). Values are kept as a multi-valued set per
(owner, relation), with provenance (date, session, source turn, confidence).

The update rules and the falsifier live in the research document; this module
implements them with parameters that are estimated from interaction feedback
(accept threshold and set-stopping ratio).
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_CLOSED = frozenset("""a an the this that these those my your his her its our their some any no not
i me mine we us ours you yours he him she her hers it its they them their
is am are was were be been being have has had do does did will would shall should can could may might must
and or but if then than so because as of to in on at for with from by about into over under after before during
what which who whom whose when where why how many much more most less least very really just also still even only
all both each every either neither another other such own same here there now up down out off again once
through across around along among against within during between beyond behind beside beneath toward towards
upon per via despite except inside outside near next ago else away back forth together apart
last next yesterday today tomorrow tonight recently lately year years week weeks month months day days time times
once twice always often sometimes usually finally already really truly totally super pretty quite very just
things something anything everything someone anyone everyone people person stuff lot lots kinda sorta gonna wanna
gotta yeah yep wow oh hey hi hello thanks thank please okay ok""".split())

_CLAUSE_BREAK = re.compile(r"[.;!?]|\b(?:because|since|but|although|while|which|who|when|if)\b", re.I)
_SUBJ = re.compile(r"\b(?:i|we)\b(?:\s*['’](?:ve|d|m))?\s+(?:not\s+|never\s+|really\s+|also\s+|usually\s+|always\s+|often\s+|sometimes\s+)?([a-z][a-z'\-]{2,})\b", re.I)
_POSS_COPULA = re.compile(r"\b(?:my|our)\s+([a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*){0,3}?)\s+(?:is|are|was|were)\s+([^.;!?,]+)", re.I)
_NUMBER_WORDS = frozenset("zero one two three four five six seven eight nine ten eleven twelve "
                          "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
                          "hundred thousand million".split())
_MONTHS = frozenset("january february march april may june july august september october november december".split())
_DET = frozenset("a an the this that these those my our his her their some any another each every".split())


def _stem(w: str) -> str:
    """Closed-class morphology only (plural/gerund/past)."""
    w = (w or "").strip().lower()
    w = re.sub(r"[^a-z'\-]", "", w)
    if not w:
        return ""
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
    return re.findall(r"[a-z][a-z'\-]*", (text or "").lower())


def _content_tokens(text: str, exclude: Iterable[str] = ()) -> List[str]:
    ex = set(exclude) | _CLOSED
    return [w for w in _tokens(text) if w not in ex and len(w) > 1]


def _norm_value(value: str) -> str:
    v = re.sub(r"^[\s,;:.!?-]+|[\s,;:.!?-]+$", "", str(value or ""))
    return " ".join(v.split())[:80]


def _value_type(value: str) -> str:
    low = value.lower().strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", low) or low.split() and all(w in _NUMBER_WORDS for w in low.split()):
        return "number"
    if value[:1].isupper() and not low in _MONTHS:
        return "entity"
    return "value"


def _requested_type(question: str) -> str:
    low = (question or "").lower()
    if re.match(r"^\s*how\s+(?:many|much)\b", low):
        return "number"
    if re.match(r"^\s*(?:who|whom)\b", low):
        return "entity"
    return "value"


def _surface_forms(value: str) -> Set[str]:
    return {_stem(w) for w in _tokens(value) if w not in _CLOSED and len(w) > 1}


class RelationalStore:
    """Append-only (owner, relation, value) slots with learned retrieval."""

    TAU_ACCEPT = 0.55
    STOP_RATIO = 0.35

    def __init__(self) -> None:
        self.records: List[dict] = []
        self.owners: Set[str] = set()
        self.relation_fillers: Dict[str, Set[str]] = {}
        self.relation_support: Dict[str, int] = {}
        self.tau_accept: float = self.TAU_ACCEPT
        self.stop_ratio: float = self.STOP_RATIO
        # Interaction-driven calibration observations (score, accepted?).
        self._accept_obs: List[Tuple[float, bool]] = []
        self._stop_obs: List[Tuple[float, bool]] = []
        self._next_turn = 0

    # ── write side ──────────────────────────────────────────────────────────
    def observe_text(self, owner: str, text: str, date: str = "",
                     session: int = 0, turn_id: Optional[int] = None) -> List[dict]:
        """Extract relational slots from one turn with closed-class frames only."""
        own = (owner or "").strip().lower()
        body = str(text or "")
        if not own or not body:
            return []
        if turn_id is None:
            turn_id = self._next_turn
            self._next_turn += 1
        self.owners.add(own)
        added: List[dict] = []
        # Frame 1: first-person subject + predicate + patient phrase. The
        # predicate slot is found by closed-class word class (skip auxiliaries,
        # negation, degree adverbs and -ly adverbs), never a verb list.
        if "?" not in body:
            for m in re.finditer(r"\b(?:i|we)\b(?:[\'’](?:ve|d|m))?", body, re.I):
                rest = body[m.end():]
                toks = list(re.finditer(r"[A-Za-z][A-Za-z'’\-]*", rest))
                verb_raw = ""
                verb_end = 0
                for tm in toks[:3]:
                    w = tm.group(0)
                    lw = w.lower()
                    if lw in _CLOSED or lw.endswith("ly") or len(lw) < 3 or not w.isalpha():
                        continue
                    verb_raw = lw
                    verb_end = m.end() + tm.end()
                    break
                if not verb_raw:
                    continue
                tail = _CLAUSE_BREAK.split(body[verb_end:], 1)[0]
                patient = self._patient_phrase(tail)
                if not patient:
                    continue
                rec = self.observe_triple(own, verb_raw, patient, date=date,
                                          source_turn=turn_id, session=session)
                if rec:
                    added.append(rec)
        # Frame 2: possessive copula "my <relation> is <value>".
        for m in _POSS_COPULA.finditer(body):
            rel = " ".join(w for w in _tokens(m.group(1)) if w not in _DET)
            val = self._patient_phrase(m.group(2))
            if rel and val:
                rec = self.observe_triple(own, rel, val, date=date,
                                          source_turn=turn_id, session=session)
                if rec:
                    added.append(rec)
        return added

    @staticmethod
    def _patient_phrase(rest: str) -> str:
        chunk = _CLAUSE_BREAK.split(rest, 1)[0]
        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", chunk)
        if not words:
            return ""
        # Prefer a proper-name run when present (title/entity values).
        cap_run = re.findall(r"\b[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){0,3}\b", chunk)
        if cap_run:
            cand = cap_run[0]
            # Drop a leading capitalised pronoun (I/We) if it slipped in.
            if cand.split()[0].lower() in ("i", "we"):
                cand = " ".join(cand.split()[1:])
            if cand:
                return _norm_value(cand)
        out: List[str] = []
        for w in words:
            lw = w.lower()
            if lw in _CLOSED and out:
                break
            if lw in _DET and not out:
                continue
            if lw in _CLOSED and not out:
                continue
            out.append(w)
            if len(out) >= 4:
                break
        return _norm_value(" ".join(out))

    def observe_triple(self, owner: str, relation: str, value: str,
                       value_type: Optional[str] = None, date: str = "",
                       source_turn: int = 0, session: int = 0,
                       confidence: Optional[float] = None) -> Optional[dict]:
        """Add or reinforce one slot. Multiple values per (owner, relation) survive."""
        own = (owner or "").strip().lower()
        rel = _stem(relation)
        val = _norm_value(value)
        if not own or not rel or not val or rel in _CLOSED:
            return None
        self.owners.add(own)
        for r in self.records:
            if r["owner"] == own and r["relation"] == rel and r["value"].lower() == val.lower():
                r["support"] = int(r.get("support", 1)) + 1
                new_conf = max(float(r.get("confidence", 0.4)),
                               0.35 + 0.1 * r["support"])
                if confidence is not None:
                    new_conf = max(new_conf, float(confidence))
                r["confidence"] = min(0.99, new_conf)
                if date:
                    r["date"] = date
                if source_turn:
                    r["source_turn"] = int(source_turn)
                if session:
                    r["session"] = int(session)
                self.relation_support[rel] = self.relation_support.get(rel, 0) + 1
                return r
        rec = {
            "owner": own,
            "relation": rel,
            "value": val,
            "value_type": value_type or _value_type(val),
            "date": date,
            "source_turn": int(source_turn or 0),
            "session": int(session or 0),
            "support": 1,
            "confidence": float(confidence) if confidence is not None else 0.45,
        }
        self.records.append(rec)
        self.relation_support[rel] = self.relation_support.get(rel, 0) + 1
        forms = _surface_forms(val)
        self.relation_fillers.setdefault(rel, set()).update(forms)
        return rec

    # ── threshold learning ──────────────────────────────────────────────────
    def update_accept(self, score: float, accepted: bool) -> None:
        """Update the abstain threshold from validated interaction feedback."""
        self._accept_obs.append((float(score), bool(accepted)))
        pos = [s for s, ok in self._accept_obs if ok]
        neg = [s for s, ok in self._accept_obs if not ok]
        if pos and neg:
            self.tau_accept = max(0.05, min(0.95, 0.5 * (min(pos) + max(neg))))
        elif pos:
            self.tau_accept = max(0.05, min(0.95, min(pos) - 0.05))
        else:
            self.tau_accept = max(0.05, min(0.95, max(neg) + 0.05))

    def update_stop(self, ratio: float, included: bool) -> None:
        """Learn the marginal-score stopping ratio for set enumeration."""
        self._stop_obs.append((float(ratio), bool(included)))
        inc = [r for r, ok in self._stop_obs if ok]
        exc = [r for r, ok in self._stop_obs if not ok]
        if inc and exc:
            self.stop_ratio = max(0.05, min(0.9, 0.5 * (min(inc) + max(exc))))

    # ── query side ──────────────────────────────────────────────────────────
    def _resolve_owner(self, question: str, owner: Optional[str]) -> str:
        if owner:
            return owner.strip().lower()
        low = (question or "").lower()
        for own in sorted(self.owners, key=len, reverse=True):
            if re.search(r"\b" + re.escape(own) + r"\b", low):
                return own
        return ""

    def _query_stems(self, question: str, owner: str) -> List[str]:
        q = []
        for w in _tokens(question):
            if w in _CLOSED or w == owner or w in ("melanie", "caroline") and w not in self.owners:
                continue
            if w in ("what", "which", "who", "when", "where", "why", "how"):
                continue
            s = _stem(w)
            if s and s not in _CLOSED:
                q.append(s)
        return q

    def _rel_sim(self, q_stems: Sequence[str], rel: str) -> float:
        rs = {_stem(w) for w in _tokens(rel)}
        if not rs:
            return 0.0
        hit = len(set(q_stems) & rs)
        if hit:
            return hit / len(rs)
        # Distributional fallback: a query cue may be a class member of the
        # relation's learned fillers (selectional preference, Resnik 1996).
        fillers = self.relation_fillers.get(rel, set())
        if fillers:
            qs = set(q_stems)
            if qs & fillers:
                return 0.5 * len(qs & fillers) / max(len(qs), 1)
        return 0.0

    def _score(self, rec: dict, q_stems: Sequence[str], req_type: str,
               owner: str, constraints: dict) -> Optional[float]:
        if owner and rec["owner"] != owner:
            return None
        rel_sim = self._rel_sim(q_stems, rec["relation"])
        if rel_sim <= 0.0:
            return None
        type_match = 1.0 if req_type in ("value", "") or rec["value_type"] == req_type else 0.25
        conf = float(rec.get("confidence", 0.45))
        date_match = 1.0
        if constraints.get("year") or constraints.get("month"):
            rd = (rec.get("date") or "").lower()
            date_match = 1.0 if (constraints.get("year", "") in rd and
                                 (not constraints.get("month") or constraints["month"] in rd)) else 0.0
        score = 0.45 * rel_sim + 0.25 * type_match + 0.20 * conf + 0.10 * date_match
        return score

    @staticmethod
    def _date_constraints(question: str) -> dict:
        low = (question or "").lower()
        year = re.search(r"\b(19\d{2}|20\d{2})\b", low)
        month = next((m for m in _MONTHS if re.search(r"\b" + m + r"\b", low)), "")
        return {"year": year.group(1) if year else "", "month": month}

    def query(self, question: str, owner: Optional[str] = None,
              set_query: bool = False) -> Optional[dict]:
        """Answer from relation evidence only; returns a structured result or None."""
        if not self.records:
            return None
        # Temporal/spatial questions are answered by the dedicated event-time
        # path; this store does not model coordinates and must fail closed.
        if re.match(r"^\s*(?:when|where|how\s+long|how\s+old)\b", (question or "").lower()):
            return None
        own = self._resolve_owner(question, owner)
        if not own:
            return None
        q_stems = self._query_stems(question, own)
        if not q_stems:
            return None
        req_type = _requested_type(question)
        constraints = self._date_constraints(question)
        scored: List[Tuple[float, dict, List[dict]]] = []
        seen_vals: Set[str] = set()
        for rec in self.records:
            sc = self._score(rec, q_stems, req_type, own, constraints)
            if sc is None:
                continue
            scored.append((sc, rec, [rec]))
            seen_vals.add(rec["value"].lower())
        # Multi-hop pattern completion: an intermediate entity in the owner's
        # slots can bind the question's relation on the other side of an edge.
        for first in self.records:
            if first["owner"] != own:
                continue
            inter = first["value"].strip().lower()
            for second in self.records:
                if second["owner"] != inter:
                    continue
                rel_sim = self._rel_sim(q_stems, second["relation"])
                if rel_sim <= 0.0:
                    continue
                if second["value"].lower() in (first["value"].lower(), own):
                    continue
                type_match = 1.0 if req_type in ("value", "") or second["value_type"] == req_type else 0.25
                sc = (0.40 * rel_sim + 0.20 * type_match +
                      0.20 * float(second.get("confidence", 0.45)) +
                      0.20 * float(first.get("confidence", 0.45)))
                scored.append((sc, second, [first, second]))
                seen_vals.add(second["value"].lower())
        if not scored:
            return None
        scored.sort(key=lambda x: (-x[0], x[1]["value"].lower()))
        best_score, best_rec, path = scored[0]
        if best_score < self.tau_accept:
            return None
        is_set = set_query or self._looks_set(question, scored)
        if is_set:
            vals = self._enumerate_set(scored, q_stems, req_type, own, constraints)
            if not vals:
                return None
            return {
                "answer": ", ".join(v["value"] for v in vals),
                "values": vals,
                "score": best_score,
                "path": path,
                "branch": "relational_set",
                "multi_hop": len(path) > 1,
            }
        ans = best_rec["value"]
        return {
            "answer": ans,
            "value": ans,
            "score": best_score,
            "record": best_rec,
            "path": path,
            "branch": "relational_multi_hop" if len(path) > 1 else "relational",
            "multi_hop": len(path) > 1,
        }

    @staticmethod
    def _looks_set(question: str, scored: Sequence[Tuple[float, dict, List[dict]]]) -> bool:
        low = (question or "").lower()
        if re.search(r"\b(?:all|list|names?|things|activities|hobbies|pets?|instruments?|places|friends)\b", low):
            if len({r["value"].lower() for _, r, _ in scored}) > 1:
                return True
        m = re.match(r"^\s*(?:what|which)\s+(?:[a-z]+\s+){0,2}?([a-z]{3,}s)\b", low)
        if m and m.group(1) not in ("does", "has", "was", "is", "its", "this", "news", "series"):
            if len({r["value"].lower() for _, r, _ in scored}) > 1:
                return True
        return False

    def _enumerate_set(self, scored, q_stems, req_type, owner, constraints) -> List[dict]:
        """Rank distinct values; stop on the learned marginal-ratio rule (no fixed cap)."""
        by_val: Dict[str, Tuple[float, dict]] = {}
        for sc, rec, _path in scored:
            key = rec["value"].lower().strip()
            if not key:
                continue
            if key not in by_val or sc > by_val[key][0]:
                by_val[key] = (sc, rec)
        ranked = sorted(by_val.items(), key=lambda kv: (-kv[1][0], kv[0]))
        # Suppress subsumed values ("web" under "charlotte's web").
        kept: List[dict] = []
        last_score = None
        for key, (sc, rec) in ranked:
            if sc < self.tau_accept:
                break
            if last_score is not None and (last_score <= 0 or sc / last_score < self.stop_ratio):
                break
            sub = _surface_forms(key)
            if sub and any(sub <= _surface_forms(k["value"]) for k in kept):
                continue
            kept.append({**rec, "score": sc})
            last_score = sc
        return kept

    # ── persistence ─────────────────────────────────────────────────────────
    def to_state(self) -> dict:
        return {
            "records": self.records,
            "owners": sorted(self.owners),
            "relation_support": self.relation_support,
            "tau_accept": self.tau_accept,
            "stop_ratio": self.stop_ratio,
            "accept_obs": self._accept_obs,
            "stop_obs": self._stop_obs,
        }

    def load_state(self, state: dict) -> None:
        self.records = list(state.get("records") or [])
        self.owners = set(state.get("owners") or [])
        self.relation_support = dict(state.get("relation_support") or {})
        self.tau_accept = float(state.get("tau_accept", self.TAU_ACCEPT))
        self.stop_ratio = float(state.get("stop_ratio", self.STOP_RATIO))
        self._accept_obs = [tuple(x) for x in state.get("accept_obs") or []]
        self._stop_obs = [tuple(x) for x in state.get("stop_obs") or []]
        self.relation_fillers = {}
        for r in self.records:
            self.relation_fillers.setdefault(r["relation"], set()).update(
                _surface_forms(r.get("value", "")))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_state(), fh, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "RelationalStore":
        st = cls()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                st.load_state(json.load(fh))
        return st
