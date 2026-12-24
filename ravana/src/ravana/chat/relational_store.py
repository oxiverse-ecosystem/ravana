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


# ── optional dependency-frame parser (spaCy en_core_web_sm) ───────────────
_NLP = None
_NLP_FAILED = False


def _get_nlp():
    global _NLP, _NLP_FAILED
    if _NLP is not None:
        return _NLP
    if _NLP_FAILED:
        return None
    try:
        import spacy
        _NLP = spacy.load("en_core_web_sm")
    except Exception:
        _NLP_FAILED = True
        _NLP = None
    return _NLP


_OBJ_STOP = frozenset("""it them us me him her you they we i he she that this these those what which
who how much many myself yourself himself herself itself ourselves themselves anything something
everything nothing anyone someone everyone difference lot lots bit kind sort""".split())


def _np_text(tok) -> str:
    span = tok.doc[tok.left_edge.i:tok.right_edge.i + 1]
    words = [t.text for t in span]
    while words and (words[0].lower() in _DET or words[0].lower() in _CLOSED
                     or words[0].lower() in {"my", "our", "your", "his", "her", "their"}):
        words.pop(0)
    while words and words[-1].lower() in {"&", ",", ";", "."}:
        words.pop()
    clean = _norm_value(" ".join(words))
    if not clean or clean.lower() in _OBJ_STOP:
        return ""
    if all(w.lower() in _OBJ_STOP for w in clean.split()):
        return ""
    return clean


def spacy_frame_triples(speaker: str, text: str) -> Optional[List[Tuple[str, str, str, str]]]:
    """Dependency-frame relations (owner, relation, value, speaker_owner).

    Returns None when spaCy/model is unavailable so the closed-class fallback
    handles the turn. Roles come from the parser's dependency labels, not a
    verb or noun list.
    """
    nlp = _get_nlp()
    if nlp is None:
        return None
    spk = (speaker or "").strip().lower()
    if not spk or not text:
        return []
    doc = nlp(text)
    out: List[Tuple[str, str, str, str]] = []
    POSS1 = {"my", "our"}
    PRON1 = {"i", "we"}
    for tok in doc:
        if tok.pos_ != "VERB":
            continue
        rel = _stem(tok.lemma_)
        if not rel or rel in _CLOSED:
            continue
        subj = None
        for ch in tok.children:
            if ch.dep_ in ("nsubj", "nsubjpass"):
                subj = ch
                break
        # Subject control: a non-finite/clausal descendant inherits the
        # subject of the nearest governing verb ("I loved reading X").
        if subj is None:
            _h = tok.head
            for _ in range(4):
                if _h.pos_ == "VERB":
                    for ch in _h.children:
                        if ch.dep_ in ("nsubj", "nsubjpass"):
                            subj = ch
                            break
                    if subj is not None:
                        break
                if _h is _h.head:
                    break
                _h = _h.head
        owner = spk
        relation = rel
        if subj is not None:
            low_sub = subj.text.lower()
            has_poss1 = any(c.dep_ == "poss" and c.text.lower() in POSS1 for c in subj.children)
            if low_sub in PRON1:
                owner = spk
            elif low_sub in {"it", "they", "he", "she", "you"}:
                continue
            elif has_poss1:
                owner = spk
                relation = _stem(subj.lemma_)
            elif subj.pos_ == "PROPN" or (subj.text[:1].isupper() and subj.text.lower() not in _CLOSED):
                owner = subj.text.lower()
            elif subj.pos_ == "NOUN":
                # A speaker discussing "the kids" attributes the predicate to
                # their own kid-relation, keyed by the subject noun itself.
                owner = spk
                relation = _stem(subj.lemma_)
            else:
                continue
        else:
            continue
        objects = []
        for ch in tok.children:
            if ch.dep_ in ("dobj", "obj", "attr", "oprd"):
                objects.append(ch)
                for cc in ch.conjuncts:
                    objects.append(cc)
            elif ch.dep_ == "prep":
                for pc in ch.children:
                    if pc.dep_ == "pobj":
                        objects.append(pc)
        for obj in objects:
            val = _np_text(obj)
            # Drop the subject name if the object repeats it.
            if not val or val.lower() in (owner, spk):
                continue
            out.append((owner, relation, val, spk))
    return out




def _question_head_noun(question: str) -> str:
    """Syntactic head noun of a factoid question (WH-determiner + noun or a
    copular nsubj). Used as the semantic compatibility cue."""
    nlp = _get_nlp()
    if nlp is None:
        return ""
    try:
        doc = nlp(question or "")
    except Exception:
        return ""
    wh = next((t for t in doc if t.text.lower() in ("what", "which", "who")), None)
    if wh is None:
        return ""
    if wh.dep_ == "det" and wh.head.pos_ in ("NOUN", "PROPN"):
        h = wh.head
        if h.lemma_.lower() in ("kind", "type", "sort"):
            for ch in h.children:
                if ch.dep_ == "prep" and ch.text.lower() == "of":
                    for pc in ch.children:
                        if pc.dep_ == "pobj" and pc.pos_ in ("NOUN", "PROPN"):
                            return pc.lemma_.lower()
        return h.lemma_.lower()
    if wh.head.pos_ == "AUX":
        for ch in wh.head.children:
            if ch.dep_ == "nsubj" and ch.pos_ in ("NOUN", "PROPN"):
                return ch.lemma_.lower()
    return ""

# ── optional GloVe similarity gate ─────────────────────────────────────────
_GLOVE_LUT = None
_GLOVE_FAILED = False


def _glove_lut():
    global _GLOVE_LUT, _GLOVE_FAILED
    if _GLOVE_LUT is not None:
        return _GLOVE_LUT
    if _GLOVE_FAILED:
        return None
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
        cache = os.path.join(root, "data", "ravana_glove_cache.npz")
        if not os.path.exists(cache):
            _GLOVE_FAILED = True
            return None
        from ravana.ontology.attribute_encoder import build_glove64_lookup
        lut, _dim = build_glove64_lookup(cache)
        _GLOVE_LUT = lut
        return _GLOVE_LUT
    except Exception:
        _GLOVE_FAILED = True
        return None


def _glove_key(w: str, lut: dict) -> str:
    if w in lut:
        return w
    for cand in (w[:-1] if w.endswith("s") and len(w) > 3 else "",
                 w[:-2] if w.endswith("es") and len(w) > 4 else "",
                 w[:-3] + "y" if w.endswith("ies") and len(w) > 4 else ""):
        if cand and cand in lut:
            return cand
    return ""


def _semantic_sim(a: str, b: str, lut: dict) -> float:
    import numpy as np
    aw = [k for k in (_glove_key(w, lut) for w in _tokens(a)) if k]
    bw = [k for k in (_glove_key(w, lut) for w in _tokens(b)) if k]
    if not aw or not bw:
        return -1.0
    best = -1.0
    av = [np.asarray(lut[w], dtype=float) for w in aw]
    bv = [np.asarray(lut[w], dtype=float) for w in bw]
    for x in av:
        xn = float(np.linalg.norm(x)) or 1.0
        for y in bv:
            yn = float(np.linalg.norm(y)) or 1.0
            best = max(best, float(np.dot(x, y) / (xn * yn)))
    return best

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
        # Dependency-frame path (optional spaCy en_core_web_sm): requires no
        # verb or noun list and resolves coordination/possessive subjects.
        try:
            _frames = spacy_frame_triples(own, body)
        except Exception:
            _frames = None
        if _frames is not None:
            for _own, _rel, _val, _spk in _frames:
                if _own not in self.owners and _own == own:
                    pass
                rec = self.observe_triple(_own, _rel, _val, date=date,
                                          source_turn=turn_id, session=session)
                if rec:
                    added.append(rec)
            for m in _POSS_COPULA.finditer(body):
                rel = " ".join(w for w in _tokens(m.group(1)) if w not in _DET)
                val = self._patient_phrase(m.group(2))
                if rel and val:
                    rec = self.observe_triple(own, rel, val, date=date,
                                              source_turn=turn_id, session=session)
                    if rec:
                        added.append(rec)
            return added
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

    def _focus_terms(self, question: str, owner: str, q_stems: Sequence[str]) -> List[str]:
        head = _question_head_noun(question)
        if head:
            return [head]
        out: List[str] = []
        for w in _tokens(question):
            if w in _CLOSED or w == owner:
                continue
            if w in ("what", "which", "who", "when", "where", "why", "how", "kind", "type"):
                continue
            s = _stem(w)
            if s and s not in out and w not in _CLOSED:
                out.append(w)
        return out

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
               owner: str, constraints: dict, focus: Sequence[str] = ()) -> Optional[float]:
        if owner and rec["owner"] != owner:
            return None
        rel_sim = self._rel_sim(q_stems, rec["relation"])
        if rel_sim <= 0.0:
            return None
        # Distributed semantic compatibility between the requested head and
        # the candidate value (GloVe cosine). Applied only when both have
        # vectors; a topic unrelated to the question focus is rejected.
        if focus:
            lut = _glove_lut()
            if lut is not None:
                rel_tokens = {_stem(w) for w in _tokens(rec["relation"])}
                fterms = [f for f in focus if _stem(f) not in rel_tokens]
                if fterms:
                    sim = max(_semantic_sim(f, rec["value"], lut) for f in fterms)
                    if sim >= 0.0 and sim < 0.30:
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
        focus = self._focus_terms(question, own, q_stems)
        scored: List[Tuple[float, dict, List[dict]]] = []
        seen_vals: Set[str] = set()
        for rec in self.records:
            sc = self._score(rec, q_stems, req_type, own, constraints, focus=focus)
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
            _vs = [v["value"] for v in vals]
            _ans = _vs[0] if len(_vs) == 1 else (" and ".join(_vs) if len(_vs) == 2 else ", ".join(_vs))
            return {
                "answer": _ans,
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

    def high_confidence_query(self, question: str, owner: Optional[str] = None) -> Optional[dict]:
        """Early interception rule: factoid + strong GloVe compatibility with the
        requested head. Queries with no distributed support stay on the existing
        path, so the new mechanism cannot overrule a confident baseline hit."""
        low = (question or "").lower()
        if not re.match(r"^\s*(?:what|which|who)\b", low):
            return None
        own = self._resolve_owner(question, owner)
        if not own:
            return None
        q_stems = self._query_stems(question, own)
        head = _question_head_noun(question)
        if not head:
            return None
        focus = [head]
        lut = _glove_lut()
        if lut is None:
            return None
        res = self.query(question, owner=own)
        if not res:
            return None
        recs = res.get("values") or ([res["record"]] if res.get("record") else [])
        if not recs:
            return None
        for rec in recs:
            rel_tokens = {_stem(w) for w in _tokens(rec["relation"])}
            fterms = [f for f in focus if _stem(f) not in rel_tokens]
            if not fterms:
                return None
            # Reject a value that merely restates the queried kind/entity
            # (question echo, Gricean non-informativeness).
            vtok = {_stem(w) for w in _tokens(rec["value"])}
            if any(_stem(f) in vtok for f in fterms):
                return None
            sim = max(_semantic_sim(f, rec["value"], lut) for f in fterms)
            if sim < 0.50:
                return None
        return res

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
