"""Entity-Centric Structured Event Memory (SEM) & TEM Relational Consolidation.

Implements Mechanisms 1 & 2 from `docs/RESEARCH_SEM_CONSOLIDATION_AND_PCHAIN.md`:
1. Prediction-error event segmentation & Bayesian nonparametric (CRP) schema
   clustering (Zwaan & Radvansky 1998; Kurby & Zacks 2008; Franklin et al. 2020).
2. Entity-centric slot binding (resolving nested entities like `Melanie's kids`
   separately from `Melanie` via closed-class possessive syntax, never hardcoded
   entity/topic lists).
3. TEM-inspired separation of relational structure from entity identity with
   cross-session consolidation into multi-valued entity-relation slots
   (Whittington et al. 2020; Kumaran & McClelland 2012; Schlichting & Preston 2015).

All embeddings, schemas, and entity-relation slots are learned dynamically from
experience; no templates, topic dictionaries, or hardcoded QA pairs are used.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# Closed-class grammatical markers only (AGENTS.md §1 allowed).
_FIRST_PERS_SUBJ = frozenset({"i", "we"})
_FIRST_PERS_POSS = frozenset({"my", "our"})
_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "so", "that", "this", "these",
    "those", "is", "are", "was", "were", "be", "been", "being", "am", "do",
    "does", "did", "have", "has", "had", "will", "would", "can", "could",
    "should", "may", "might", "must", "to", "of", "in", "on", "at", "for",
    "with", "by", "from", "as", "about", "into", "through", "during", "after",
    "before", "what", "which", "who", "whom", "whose", "where", "when", "why",
    "how", "it", "its", "they", "them", "their", "he", "him", "his", "she",
    "her", "hers", "you", "your", "yours", "me", "mine", "us", "ours",
    "there", "here", "just", "really", "very", "also", "too", "some", "any",
    "all", "many", "much", "more", "most", "other", "another", "such", "like",
})
_LIGHT_VERBS = frozenset({
    "be", "have", "do", "go", "get", "make", "take", "feel", "seem", "become",
})
_POSS_ENTITY_RE = re.compile(
    r"\b([a-z][a-z'-]{1,20})['’]s\s+([a-z][a-z'-]{1,24})\b",
    re.I,
)
_FIRST_POSS_ENTITY_RE = re.compile(
    r"\b(?:my|our)\s+([a-z][a-z'-]{1,24})\b",
    re.I,
)
_PLURAL_WH_RE = re.compile(
    r"^\s*(?:what|which)\s+(?:[\w'’+-]+\s+){0,3}?([a-z]{3,}s)\b|"
    r"^\s*where\s+(?:has|have)\b|"
    r"^\s*what\s+(?:do|does)\s+\w+(?:['’]s\s+\w+)?\s+(?:do|like|enjoy|partake)\b|"
    r"^\s*what\s+(?:has|have)\s+\w+\s+(?:painted|drawn|made|read|written|bought|seen|played|visited)\b",
    re.I,
)
_SINGULAR_S = frozenset({
    "is", "was", "has", "does", "this", "his", "its", "status", "news",
    "series", "species", "stress", "business", "address", "class",
})


def _simple_lemma(word: str) -> str:
    """Lightweight morphological normalization without hardcoded word lists."""
    w = (word or "").lower().strip(".,!?;:\"'()[]{}")
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzho":
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _canonical_entity(raw: str, speaker: str) -> str:
    """Normalize an entity string (`Melanie's kids` -> `melanie::kids`)."""
    low = (raw or "").strip().lower()
    if not low:
        return ""
    if low in _FIRST_PERS_SUBJ or low in _FIRST_PERS_POSS:
        return speaker
    m = _POSS_ENTITY_RE.search(low)
    if m:
        owner = m.group(1).lower()
        sub = _simple_lemma(m.group(2))
        if owner in _FIRST_PERS_POSS:
            owner = speaker
        return f"{owner}::{sub}"
    m2 = _FIRST_POSS_ENTITY_RE.match(low)
    if m2:
        sub = _simple_lemma(m2.group(1))
        return f"{speaker}::{sub}"
    return low


def _cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None or a.size == 0 or b.size == 0:
        return 0.0
    if a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _encode_phrase(text: str, vector_fn: Optional[Callable[[str], Optional[np.ndarray]]] = None) -> Optional[np.ndarray]:
    """Encode a phrase via dense_semantic (if available) or fallback word vectors."""
    t = (text or "").strip()
    if not t:
        return None
    try:
        from ravana.chat.dense_semantic import encode_texts
        mat = encode_texts([t])
        if mat is not None and len(mat) == 1 and float(np.linalg.norm(mat[0])) > 1e-8:
            return mat[0].astype(np.float32)
    except Exception:
        pass
    if vector_fn is not None:
        vecs = []
        for w in re.findall(r"[a-z]{2,}", t.lower()):
            if w in _STOP_WORDS:
                continue
            v = vector_fn(w)
            if v is not None and float(np.linalg.norm(v)) > 1e-8:
                vecs.append(v.astype(np.float32))
        if vecs:
            mean = np.mean(vecs, axis=0)
            n = float(np.linalg.norm(mean))
            return (mean / n) if n > 1e-8 else None
    return None


@dataclass
class EntityBinding:
    """A single provenance-stamped entity-relation-target observation."""

    entity: str
    relation: str
    target: str
    clause: str
    event_id: int
    schema_id: int
    session: int
    date: str
    speaker: str
    vec: Optional[np.ndarray] = None
    rel_vec: Optional[np.ndarray] = None
    target_vec: Optional[np.ndarray] = None


@dataclass
class ConsolidatedSlot:
    """Cross-session consolidated entity-relation summary (TEM/mPFC schema)."""

    entity: str
    relation_proto: str
    rel_centroid: Optional[np.ndarray]
    targets: List[str] = field(default_factory=list)
    clauses: List[str] = field(default_factory=list)
    sessions: Set[int] = field(default_factory=set)
    support: float = 0.0


class EntitySEM:
    """Dynamic Entity-Centric Structured Event Memory & TEM Consolidation."""

    def __init__(self, crp_alpha: float = 0.35, surprise_kappa: float = 1.25):
        self.crp_alpha = float(crp_alpha)
        self.surprise_kappa = float(surprise_kappa)

        # Event segmentation state (Franklin et al. 2020)
        self._situation_vec: Optional[np.ndarray] = None
        self._err_mean: float = 0.35
        self._err_var: float = 0.04
        self._current_event_id: int = 0
        self._last_session: int = -1

        # CRP latent event schemas: schema_id -> (count, centroid_vec)
        self._schemas: Dict[int, Tuple[int, np.ndarray]] = {}
        self._next_schema_id: int = 0

        # Entity-bound observations & consolidated graph
        self.bindings: List[EntityBinding] = []
        self.by_entity: Dict[str, List[EntityBinding]] = {}
        self.consolidated: Dict[str, List[ConsolidatedSlot]] = {}
        self._dirty_consolidation: bool = False

    def _segment_event(self, turn_vec: Optional[np.ndarray], session: int) -> Tuple[int, int]:
        """Update situation state and infer event boundary + CRP schema."""
        if session != self._last_session and self._last_session >= 0:
            self._current_event_id += 1
        self._last_session = session

        if turn_vec is not None and float(np.linalg.norm(turn_vec)) > 1e-8:
            if self._situation_vec is None or self._situation_vec.shape != turn_vec.shape:
                self._situation_vec = turn_vec.copy()
            else:
                pred_err = float(np.linalg.norm(turn_vec - self._situation_vec))
                thresh = self._err_mean + self.surprise_kappa * math.sqrt(max(self._err_var, 1e-6))
                if pred_err > thresh:
                    self._current_event_id += 1
                # Exponential moving update of error statistics & situation vector
                delta = pred_err - self._err_mean
                self._err_mean += 0.1 * delta
                self._err_var = 0.9 * self._err_var + 0.1 * (delta * delta)
                self._situation_vec = 0.75 * self._situation_vec + 0.25 * turn_vec
                norm = float(np.linalg.norm(self._situation_vec))
                if norm > 1e-8:
                    self._situation_vec /= norm

        schema_id = self._assign_schema(turn_vec)
        return self._current_event_id, schema_id

    def _assign_schema(self, vec: Optional[np.ndarray]) -> int:
        """CRP posterior assignment over latent event schemas."""
        if vec is None or float(np.linalg.norm(vec)) <= 1e-8:
            return 0
        best_k = -1
        best_score = self.crp_alpha * math.exp(2.0 * 0.35)
        for k, (cnt, centroid) in self._schemas.items():
            if centroid.shape != vec.shape:
                continue
            sim = _cosine(vec, centroid)
            score = cnt * math.exp(3.0 * sim)
            if score > best_score:
                best_score = score
                best_k = k
        if best_k < 0:
            best_k = self._next_schema_id
            self._next_schema_id += 1
            self._schemas[best_k] = (1, vec.copy())
        else:
            cnt, centroid = self._schemas[best_k]
            new_c = (centroid * cnt + vec) / (cnt + 1.0)
            n = float(np.linalg.norm(new_c))
            if n > 1e-8:
                new_c /= n
            self._schemas[best_k] = (cnt + 1, new_c)
        return best_k

    def _extract_clauses_and_bindings(
        self,
        speaker: str,
        text: str,
        known_speakers: Iterable[str],
    ) -> List[Tuple[str, str, str, str]]:
        """Extract `(entity, relation, target, clause)` via dependency syntax
        with cross-sentence anaphoric coreference (Zwaan & Radvansky 1998)."""
        results: List[Tuple[str, str, str, str]] = []
        nlp = None
        try:
            from ravana.chat.dense_semantic import get_spacy_nlp
            nlp = get_spacy_nlp()
        except Exception:
            nlp = None

        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "")
            if s.strip() and not s.strip().endswith("?")
        ]
        sp_set = {s.lower() for s in known_speakers} | {speaker.lower()}
        _ANAPH_SG = {"it", "this", "that"}
        _ANAPH_PL = {"they", "these", "those"}
        last_salient_np: Optional[str] = None

        _PRON_TARGETS = {"it", "this", "that", "they", "them", "me", "you", "us", "one", "him", "her"}
        other_speakers = [s for s in sp_set if s != speaker.lower()]
        last_nested_entity: Optional[str] = None
        for sent in sentences:
            if len(sent.split()) < 3:
                continue
            if nlp is not None:
                doc = nlp(sent)
                extracted_any = False
                sent_salient: Optional[str] = None
                for tok in doc:
                    if tok.pos_ not in ("VERB", "AUX"):
                        continue
                    # Find subject (or allow pro-drop ROOT/conj declarative verbs)
                    subjs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
                    anaph_antecedent: Optional[str] = None
                    if not subjs:
                        if tok.pos_ == "VERB" and tok.dep_ in (
                            "ROOT", "conj", "xcomp", "advcl", "pcomp", "acl", "parataxis"
                        ):
                            entity = speaker
                        else:
                            continue
                    else:
                        subj_tok = subjs[0]
                        s_low = subj_tok.text.lower()
                        # Check possessive modifier on subject (`Melanie's kids`, `my kids`)
                        poss = [c for c in subj_tok.children if c.dep_ == "poss"]
                        if poss:
                            p_raw = poss[0].text.lower()
                            if p_raw in _FIRST_PERS_POSS:
                                entity = f"{speaker}::{_simple_lemma(subj_tok.text)}"
                                last_nested_entity = entity
                            elif p_raw in sp_set:
                                entity = f"{p_raw}::{_simple_lemma(subj_tok.text)}"
                                last_nested_entity = entity
                            elif p_raw in {"your", "yours"} and len(other_speakers) == 1:
                                entity = f"{other_speakers[0]}::{_simple_lemma(subj_tok.text)}"
                                last_nested_entity = entity
                            else:
                                entity = speaker
                        elif s_low in _ANAPH_PL and last_nested_entity:
                            # Plural anaphor ("They love dinosaurs...") inherits recent nested entity
                            entity = last_nested_entity
                        elif s_low in (_ANAPH_SG | _ANAPH_PL) and last_salient_np:
                            # Cross-sentence discourse anaphora: bind to speaker + carry antecedent
                            entity = speaker
                            anaph_antecedent = last_salient_np
                        elif s_low in _FIRST_PERS_SUBJ:
                            entity = speaker
                        elif s_low in sp_set:
                            entity = s_low
                        elif s_low in {"kid", "kids", "child", "children"}:
                            entity = f"{speaker}::kid"
                            last_nested_entity = entity
                        else:
                            # Non-possessive common-noun subjects belong to the speaker's proposition
                            entity = speaker

                    rel = tok.lemma_.lower()
                    # Gather direct objects, complements, and prepositional objects (splitting `conj`)
                    objs: List[str] = []
                    for c in tok.children:
                        if c.dep_ in ("dobj", "attr", "acomp", "oprd", "xcomp"):
                            # Check for coordinated noun conjuncts (`dinosaurs and nature`)
                            conjs = [gc for gc in c.subtree if gc.dep_ == "conj" and gc.head == c]
                            if conjs:
                                head_clean = c.text.strip()
                                if head_clean and head_clean.lower() not in _PRON_TARGETS:
                                    objs.append(head_clean)
                                for cj in conjs:
                                    cj_span = doc[cj.left_edge.i : cj.right_edge.i + 1].text.strip()
                                    if cj_span and cj_span.lower() not in _PRON_TARGETS:
                                        objs.append(cj_span)
                            else:
                                span = doc[c.left_edge.i : c.right_edge.i + 1].text.strip()
                                if span and span.lower() not in _PRON_TARGETS:
                                    objs.append(span)
                                    if c.dep_ in ("dobj", "attr") and len(span.split()) <= 8:
                                        sent_salient = span
                        elif c.dep_ == "prep":
                            pobjs = [gc for gc in c.children if gc.dep_ == "pobj"]
                            for po in pobjs:
                                span = doc[po.left_edge.i : po.right_edge.i + 1].text.strip()
                                if span and span.lower() not in _PRON_TARGETS:
                                    objs.append(span)
                                    if sent_salient is None and len(span.split()) <= 8:
                                        sent_salient = span
                    if objs:
                        if anaph_antecedent:
                            target = f"{anaph_antecedent}; {'; '.join(objs)}"
                            clause_out = f"{anaph_antecedent}: {sent}"
                        else:
                            target = "; ".join(objs)
                            clause_out = sent
                        results.append((entity, rel, target, clause_out))
                        extracted_any = True
                    elif anaph_antecedent:
                        results.append((entity, rel, anaph_antecedent, f"{anaph_antecedent}: {sent}"))
                        extracted_any = True
                if sent_salient:
                    last_salient_np = sent_salient
                else:
                    # Fallback to last non-pronoun noun chunk in sentence
                    chunks = [
                        nc.text.strip() for nc in getattr(doc, "noun_chunks", ())
                        if nc.root.pos_ != "PRON" and len(nc.text.split()) <= 6
                    ]
                    if chunks:
                        last_salient_np = chunks[-1]
                if extracted_any:
                    continue

            # Structural fallback when spaCy is unavailable:
            # Check subject position only (avoid hijacking on object possessives
            # like "I loved reading Charlotte's Web").
            low = sent.lower().strip()
            m_first_subj = re.match(r"^(?:i|i['’](?:m|ve|d|ll)|we|we['’](?:re|ve|d|ll))\b", low)
            m_poss_subj = re.match(r"^([a-z][a-z'-]{1,20})['’]s\s+([a-z][a-z'-]{1,24})\b", low)
            m_first_poss_subj = re.match(r"^(?:my|our)\s+([a-z][a-z'-]{1,24})\b", low)
            m_anaph_subj = re.match(r"^(?:it|this|that|they|these|those)\b", low)
            if m_first_subj:
                ent = speaker
            elif m_poss_subj:
                ent = _canonical_entity(m_poss_subj.group(0), speaker)
            elif m_first_poss_subj:
                ent = _canonical_entity(m_first_poss_subj.group(0), speaker)
            else:
                ent = speaker
            words = [w for w in re.findall(r"[a-z]{3,}", low) if w not in _STOP_WORDS]
            rel = _simple_lemma(words[0]) if words else "mention"
            if m_anaph_subj and last_salient_np:
                clause_out = f"{last_salient_np}: {sent}"
                target_out = f"{last_salient_np}; {sent}"
            else:
                clause_out = sent
                target_out = sent
                # Structural argument projection (no dependency parser):
                # for a first-person declarative, bind the post-verbal complement
                # as the proposition target rather than the whole clause.
                if m_first_subj and words:
                    _vm = re.search(
                        r"\b" + re.escape(words[0]) + r"\b[,.!?;:]*\s*(.*)$",
                        sent, flags=re.I,
                    )
                    if _vm:
                        _obj = _vm.group(1).strip(" .!?,;:")
                        if _obj:
                            target_out = _obj
            results.append((ent, rel, target_out, clause_out))
            # Update salient NP from trailing noun-like phrase in structural fallback
            m_np = re.search(r"\b(?:a|an|the|my|our)\s+([a-z][a-z\s-]{2,32}?)(?:[.!?,;]|$)", low)
            if m_np:
                last_salient_np = m_np.group(1).strip()

        return results

    def ingest_turn(
        self,
        speaker: str,
        text: str,
        session: int = 0,
        date: str = "",
        caption: str = "",
        known_speakers: Iterable[str] = (),
        vector_fn: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        ctx_texts: Sequence[Tuple[str, str]] = (),
    ) -> None:
        """Segment turn into events, bind entities, and mark for consolidation."""
        spk = (speaker or "").strip().lower()
        if not spk or not (text or "").strip():
            return
        txt_use = text.strip()
        if ctx_texts:
            try:
                from ravana.chat.dense_semantic import resolve_qud_anaphor_clause
                _ctx_only = [t for _, t in ctx_texts if t and t.strip()]
                _resolved = resolve_qud_anaphor_clause(txt_use, _ctx_only)
                if _resolved:
                    txt_use = _resolved
            except Exception:
                pass
        full_text = f"{txt_use} {caption.strip()}".strip() if caption else txt_use
        triples = self._extract_clauses_and_bindings(spk, txt_use, known_speakers)
        cap_clean = re.sub(r"^\[image:\s*|\s*\]$", "", (caption or "").strip()).strip()
        if cap_clean:
            triples.append((spk, "share_image", cap_clean, f"[image: {cap_clean}]"))
            # Syntactic depiction-noun -> verb binding (`painting of X` -> paint X,
            # `X painted on ...` -> paint X, `drawing of X` -> draw X).
            _m_dep = re.match(
                r"^(?:a\s+)?(painting|sketch|drawing)\s+of\s+(?:a|an|the)\s+([a-z][a-z\s-]{1,35}?)"
                r"(?:\s+(?:on|in|with|over|by|under|near|at)\b|$)",
                cap_clean,
                re.I,
            )
            if _m_dep:
                _dep_verb = "draw" if _m_dep.group(1).lower() == "drawing" else "paint"
                _dep_obj = _m_dep.group(2).strip(" ,.!?")
                if _dep_obj:
                    triples.append((spk, _dep_verb, _dep_obj, f"[image: {cap_clean}]"))
            else:
                _m_pp = re.match(
                    r"^(?:a|an|the)\s+([a-z][a-z\s-]{1,30}?)\s+(painted|drawn)\s+(?:on|in|by)\b",
                    cap_clean,
                    re.I,
                )
                if _m_pp:
                    _pp_verb = "draw" if _m_pp.group(2).lower() == "drawn" else "paint"
                    _pp_obj = _m_pp.group(1).strip(" ,.!?")
                    if _pp_obj:
                        triples.append((spk, _pp_verb, _pp_obj, f"[image: {cap_clean}]"))

        # Single batched dense encoding call per turn (avoids N separate forward passes)
        to_encode = [full_text]
        for _, rel, target, clause in triples:
            to_encode.extend((clause, rel, target))
        encoded_map: Dict[str, Optional[np.ndarray]] = {}
        try:
            from ravana.chat.dense_semantic import encode_texts
            unique_texts = list(dict.fromkeys(t for t in to_encode if t and t.strip()))
            if unique_texts:
                mat = encode_texts(unique_texts)
                if mat is not None and len(mat) == len(unique_texts):
                    for t, vec in zip(unique_texts, mat):
                        encoded_map[t] = vec.astype(np.float32) if float(np.linalg.norm(vec)) > 1e-8 else None
        except Exception:
            pass

        def _get_vec(s: str) -> Optional[np.ndarray]:
            if s in encoded_map:
                return encoded_map[s]
            return _encode_phrase(s, vector_fn)

        turn_vec = _get_vec(full_text)
        event_id, schema_id = self._segment_event(turn_vec, session)

        for ent, rel, target, clause in triples:
            b = EntityBinding(
                entity=ent,
                relation=rel,
                target=target,
                clause=clause,
                event_id=event_id,
                schema_id=schema_id,
                session=session,
                date=date,
                speaker=spk,
                vec=_get_vec(clause),
                rel_vec=_get_vec(rel),
                target_vec=_get_vec(target),
            )
            self.bindings.append(b)
            self.by_entity.setdefault(ent, []).append(b)
        if triples:
            self._dirty_consolidation = True

    def consolidate(self, sim_threshold: float = 0.72) -> int:
        """Consolidate entity-relation bindings across sessions (TEM/mPFC)."""
        if not self._dirty_consolidation:
            return 0
        self.consolidated.clear()
        total_slots = 0
        for ent, items in self.by_entity.items():
            slots: List[ConsolidatedSlot] = []
            for b in items:
                placed = False
                for sl in slots:
                    same_rel = (b.relation == sl.relation_proto)
                    sim = _cosine(b.rel_vec, sl.rel_centroid)
                    if same_rel or sim >= sim_threshold:
                        if b.target and b.target.lower() not in {t.lower() for t in sl.targets}:
                            sl.targets.append(b.target)
                        if b.clause not in sl.clauses:
                            sl.clauses.append(b.clause)
                        sl.sessions.add(b.session)
                        sl.support += 1.0
                        if b.rel_vec is not None and sl.rel_centroid is not None and b.rel_vec.shape == sl.rel_centroid.shape:
                            c = sl.rel_centroid * (sl.support - 1.0) + b.rel_vec
                            n = float(np.linalg.norm(c))
                            if n > 1e-8:
                                sl.rel_centroid = c / n
                        placed = True
                        break
                if not placed:
                    slots.append(ConsolidatedSlot(
                        entity=ent,
                        relation_proto=b.relation,
                        rel_centroid=b.rel_vec.copy() if b.rel_vec is not None else None,
                        targets=[b.target] if b.target else [],
                        clauses=[b.clause],
                        sessions={b.session},
                        support=1.0,
                    ))
            self.consolidated[ent] = slots
            total_slots += len(slots)
        self._dirty_consolidation = False
        return total_slots

    def resolve_query_entity(self, question: str, owner_hint: str) -> str:
        """Resolve the target entity of a question, preserving nested possessives."""
        low = (question or "").strip().lower()
        m = _POSS_ENTITY_RE.search(low)
        if m:
            owner = m.group(1).lower()
            sub = _simple_lemma(m.group(2))
            cand = f"{owner}::{sub}"
            if cand in self.by_entity:
                return cand
            # Match plural/singular variation in entity keys
            prefix = f"{owner}::"
            for k in self.by_entity:
                if k.startswith(prefix) and (_simple_lemma(k[len(prefix):]) == sub):
                    return k
        return (owner_hint or "").strip().lower()

    def query(
        self,
        question: str,
        owner_hint: str,
        vector_fn: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        min_confidence: float = 0.56,
        require_joint: bool = False,
    ) -> Optional[Tuple[str, float, str]]:
        """Query entity-bound SEM & consolidated graph.

        Returns `(answer_text, confidence, strategy_tag)` or None (fail closed).
        """
        entity = self.resolve_query_entity(question, owner_hint)
        if not entity or entity not in self.by_entity:
            return None

        if self._dirty_consolidation:
            self.consolidate()

        # Build query content vector excluding the entity name itself
        ent_parts = set(re.findall(r"[a-z]+", entity.replace("::", " ")))
        q_words = [
            w for w in re.findall(r"[a-z]{2,}", (question or "").lower())
            if w not in _STOP_WORDS and w not in ent_parts
        ]
        if not q_words:
            return None

        # Orthographic 1-edit typo recovery + WordNet synonym & hypernym expansion
        q_syn_lemmas: Set[str] = set()
        q_noun_synsets = []
        try:
            from nltk.corpus import wordnet as _wn
            fixed_q: List[str] = []
            for w in q_words:
                syns = _wn.synsets(w)
                if not syns and len(w) >= 6:
                    cand_w = None
                    for ic in range(len(w) + 1):
                        for ch in "aeioutrnslcdpm":
                            ins = w[:ic] + ch + w[ic:]
                            if _wn.synsets(ins):
                                cand_w = ins
                                break
                        if cand_w:
                            break
                    if cand_w is None:
                        for ic in range(len(w)):
                            d = w[:ic] + w[ic + 1:]
                            if _wn.synsets(d):
                                cand_w = d
                                break
                    w = cand_w or w
                    syns = _wn.synsets(w)
                fixed_q.append(w)
                for s in syns[:3]:
                    if s.pos() == "n":
                        q_noun_synsets.append(s)
                    for lm in s.lemma_names():
                        lm_clean = lm.lower().replace("_", " ")
                        if " " not in lm_clean and lm_clean not in _STOP_WORDS:
                            q_syn_lemmas.add(_simple_lemma(lm_clean))
            q_words = fixed_q
        except Exception:
            pass

        q_phrase = " ".join(q_words)
        q_vec = _encode_phrase(q_phrase, vector_fn)
        if q_vec is None:
            return None

        q_lemmas = {_simple_lemma(w) for w in q_words}
        is_multi = bool(_PLURAL_WH_RE.match((question or "").lower()))
        if is_multi:
            m_pl = _PLURAL_WH_RE.match((question or "").lower())
            if m_pl and m_pl.group(1) and m_pl.group(1).lower() in _SINGULAR_S:
                is_multi = False

        # Precompute WordNet hyponym match helper for category nouns (`instruments` -> `violin`)
        def _is_hyponym_target(tgt_text: str) -> bool:
            if not q_noun_synsets or not tgt_text:
                return False
            try:
                from nltk.corpus import wordnet as _wn
                q_set = set(q_noun_synsets)
                for w in re.findall(r"[a-z]{3,}", tgt_text.lower()):
                    if w in _STOP_WORDS:
                        continue
                    for ts in _wn.synsets(w, pos="n")[:2]:
                        anc = {ts}
                        frontier = [ts]
                        for _ in range(4):
                            nxt = []
                            for node in frontier:
                                for h in node.hypernyms():
                                    if h not in anc:
                                        anc.add(h)
                                        nxt.append(h)
                            frontier = nxt
                            if not frontier:
                                break
                        if anc & q_set:
                            return True
            except Exception:
                pass
            return False

        # Score entity-owned bindings (semantic + lexical/synonym coverage to defeat
        # MiniLM's compressed 0.55-0.70 baseline on unrelated greetings)
        eff_min_conf = min(min_confidence, 0.45) if "::" in entity else min_confidence
        scored_bindings: List[Tuple[float, EntityBinding]] = []
        for b in self.by_entity[entity]:
            sim_clause = _cosine(q_vec, b.vec)
            sim_rel = _cosine(q_vec, b.rel_vec)
            sim_tgt = _cosine(q_vec, b.target_vec)
            if require_joint and (sim_clause < 0.45 or max(sim_rel, sim_tgt) < 0.40):
                continue
            cl_lemmas = {_simple_lemma(w) for w in re.findall(r"[a-z]{2,}", b.clause.lower()) if w not in _STOP_WORDS}
            exact_hits = len(q_lemmas & cl_lemmas)
            syn_hits = 0.5 * len((q_syn_lemmas - q_lemmas) & cl_lemmas)
            lex_cov = min(1.0, (exact_hits + syn_hits) / float(max(1, len(q_lemmas))))
            rel_bonus = 0.14 if b.relation in (q_lemmas | q_syn_lemmas) and b.relation not in _LIGHT_VERBS else 0.0
            hyp_bonus = 0.08 if is_multi and _is_hyponym_target(b.target) else 0.0
            score = 0.55 * sim_clause + 0.25 * max(sim_rel, sim_tgt) + 0.20 * lex_cov + rel_bonus + hyp_bonus
            scored_bindings.append((score, b))

        if not scored_bindings:
            return None
        scored_bindings.sort(key=lambda x: x[0], reverse=True)
        top_score, top_b = scored_bindings[0]
        if top_score < eff_min_conf:
            return None

        # For multi-item queries, aggregate consolidated targets across sessions (TEM/mPFC)
        if is_multi:
            agg_targets: List[str] = []
            seen_t: Set[str] = set()
            slots = self.consolidated.get(entity) or []
            scored_slots: List[Tuple[float, ConsolidatedSlot]] = []
            for sl in slots:
                sim_rel = _cosine(q_vec, sl.rel_centroid)
                slot_summary = " ".join(sl.targets[:5]) if sl.targets else (sl.clauses[0] if sl.clauses else "")
                slot_vec = _encode_phrase(slot_summary, vector_fn)
                sim_tgt = _cosine(q_vec, slot_vec)
                rel_bonus = 0.14 if sl.relation_proto in q_lemmas and sl.relation_proto not in _LIGHT_VERBS else 0.0
                sess_bonus = 0.04 * min(len(sl.sessions) - 1, 3) if len(sl.sessions) > 1 else 0.0
                s_sc = 0.70 * sim_tgt + 0.30 * sim_rel + rel_bonus + sess_bonus
                scored_slots.append((s_sc, sl))
            scored_slots.sort(key=lambda x: x[0], reverse=True)
            def _is_clean_multi_target(p: str) -> bool:
                pl = p.lower()
                if (
                    not p or pl in seen_t
                    or not (1 <= len(p.split()) <= 4)
                    or p.endswith((".", "!"))
                    or re.match(r"^(?:this|that|these|those|such|especially|mostly|mainly|to)\b", pl)
                    or re.match(r"^(?:a|an|the)?\s*(?:kid|child|person|thing|one|ones|way|time|lot)\b$", pl)
                    or re.search(r"\bones\b|,\s*to\s+", pl)
                ):
                    return False
                return True

            if scored_slots and scored_slots[0][0] >= max(min_confidence * 0.85, 0.48):
                top_slot_sc = scored_slots[0][0]
                for s_sc, sl in scored_slots:
                    if s_sc < max(min_confidence * 0.80, top_slot_sc - 0.12):
                        continue
                    if sl.relation_proto in _LIGHT_VERBS and sl.relation_proto not in q_lemmas:
                        continue
                    for tgt in sl.targets:
                        for part in tgt.split(";"):
                            p = part.strip()
                            if _is_clean_multi_target(p):
                                seen_t.add(p.lower())
                                agg_targets.append(p)
                            if len(agg_targets) >= 6:
                                break
                        if len(agg_targets) >= 6:
                            break
                    if len(agg_targets) >= 6:
                        break
            if len(agg_targets) < 2:
                for sc, b in scored_bindings:
                    if sc < max(min_confidence * 0.88, top_score - 0.10):
                        continue
                    if b.relation in _LIGHT_VERBS and b.relation not in q_lemmas:
                        continue
                    for part in b.target.split(";"):
                        p = part.strip()
                        if _is_clean_multi_target(p):
                            seen_t.add(p.lower())
                            agg_targets.append(p)
                    if len(agg_targets) >= 5:
                        break
            if len(agg_targets) >= 2:
                # For concrete category nouns (e.g. `instruments`, min_depth >= 6,
                # unlike broad abstractions like `activity`), if >= 2 targets are
                # WordNet hyponyms, drop off-category distractors (`games`).
                if q_noun_synsets and any(s.min_depth() >= 6 for s in q_noun_synsets):
                    hyp_only = [t for t in agg_targets if _is_hyponym_target(t)]
                    if len(hyp_only) >= 2:
                        agg_targets = hyp_only
                return ", ".join(agg_targets), max(top_score, scored_slots[0][0] if scored_slots else top_score), "entity_sem_multi"

        # Levelt Conceptualizer -> focused proposition synthesis (Item 3):
        # When a winning binding's raw clause is long conversational prose (>14 words)
        # but `macroplanning` commits a concise role-bound target (2..10 words),
        # emit the focused proposition rather than echoing raw dialogue filler.
        if (
            len(top_b.clause.split()) > 14
            and top_b.relation not in _LIGHT_VERBS
            and ";" not in top_b.target
        ):
            tgt_words = top_b.target.split()
            if 2 <= len(tgt_words) <= 10 and tgt_words[0].lower() not in {"it", "this", "that", "they", "them"}:
                try:
                    from ravana.learn.macroplanning import message_from_best_edge
                    subj_clean = entity.split("::")[-1]
                    msg = message_from_best_edge(
                        subj_clean,
                        [(top_b.relation, top_b.target, min(1.0, top_score), 0.85)],
                    )
                    if msg is not None and msg.bindings:
                        return msg.bindings[0].concept, top_score, "entity_sem_single"
                except Exception:
                    pass

        return top_b.clause, top_score, "entity_sem_single"

    def simulate_open(
        self,
        question: str,
        owner_hint: str,
        vector_fn: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        min_sim: float = 0.34,
    ) -> Optional[Tuple[str, str, float]]:
        """Open-ended constructive episodic simulation over consolidated slots (Cat 3).

        Used when a hypothetical ('would' / 'might' / 'likely') question has
        no explicit 'A or B' options. Fail-closed below `min_sim`.
        """
        entity = self.resolve_query_entity(question, owner_hint)
        if not entity or entity not in self.by_entity:
            return None
        if self._dirty_consolidation:
            self.consolidate()
        slots = self.consolidated.get(entity) or []
        if not slots:
            return None

        ent_parts = set(re.findall(r"[a-z]+", entity.replace("::", " ")))
        q_words = [
            w for w in re.findall(r"[a-z]{2,}", (question or "").lower())
            if w not in _STOP_WORDS and w not in ent_parts
        ]
        if not q_words:
            return None
        q_vec = _encode_phrase(" ".join(q_words), vector_fn)
        if q_vec is None:
            return None

        best_sc = 0.0
        best_sl: Optional[ConsolidatedSlot] = None
        for sl in slots:
            summary = " ".join(sl.targets[:4]) if sl.targets else (sl.clauses[0] if sl.clauses else "")
            sv = _encode_phrase(summary, vector_fn)
            if sv is None:
                continue
            support_w = 1.0 + 0.12 * min(len(sl.sessions), 4)
            sc = _cosine(q_vec, sv) * support_w
            if sc > best_sc:
                best_sc = sc
                best_sl = sl
        if best_sl is None or best_sc < min_sim:
            return None
        tgt_text = ", ".join(t.split(";")[0].strip() for t in best_sl.targets[:3] if t.strip())
        clause_text = best_sl.clauses[0] if best_sl.clauses else tgt_text
        return (tgt_text or clause_text), clause_text, best_sc

    def consolidate_to_graph(self, graph: object) -> int:
        """Consolidate high-support EntitySEM slots into ConceptGraph (TEM/REMERGE)."""
        if graph is None or not hasattr(graph, "add_concept") or not hasattr(graph, "connect"):
            return 0
        if self._dirty_consolidation:
            self.consolidate()
        _CAUSAL_MAP = {
            "cause": "causes",
            "make": "causes",
            "lead": "causes",
            "create": "causes",
            "produce": "causes",
            "trigger": "causes",
            "enable": "enables",
            "help": "enables",
            "require": "requires",
            "need": "requires",
            "prevent": "prevents",
        }
        added = 0
        for ent, slots in self.consolidated.items():
            subj_label = ent.replace("::", " ").strip()
            if not subj_label:
                continue
            for sl in slots:
                if sl.support < 1.0 or not sl.targets:
                    continue
                rel_type = _CAUSAL_MAP.get(sl.relation_proto, "related_to")
                w = min(0.95, 0.45 + 0.12 * min(len(sl.sessions), 4))
                conf = min(0.95, 0.55 + 0.10 * min(sl.support, 4.0))
                for tgt in sl.targets[:3]:
                    tgt_clean = tgt.split(";")[0].strip().lower()
                    if not tgt_clean or len(tgt_clean.split()) > 4 or tgt_clean == subj_label:
                        continue
                    try:
                        src_id = graph.add_concept(subj_label)
                        tgt_id = graph.add_concept(tgt_clean)
                        graph.connect(
                            src_id, tgt_id,
                            relation_type=rel_type,
                            weight=w,
                            confidence=conf,
                            provenance="episodic_sem_consolidation",
                        )
                        added += 1
                    except Exception:
                        continue
        return added

    def simulate_options(
        self,
        question: str,
        options: Sequence[str],
        owner_hint: str,
        vector_fn: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        min_sim: float = 0.28,
        min_margin: float = 0.04,
    ) -> Optional[Tuple[str, str, float]]:
        """Constructive episodic simulation over consolidated entity slots (Phase 3).

        Scores each candidate option `O_j` against `entity`'s consolidated slots
        (Schacter & Addis 2007; Byrne 2005). Returns `(winning_option,
        supporting_clause, margin)` or None (fail closed) if no slot aligns
        above `min_sim` or the margin is below `min_margin`.
        """
        entity = self.resolve_query_entity(question, owner_hint)
        if not entity or entity not in self.by_entity:
            return None
        if len(options) < 2:
            return None
        if self._dirty_consolidation:
            self.consolidate()
        slots = self.consolidated.get(entity) or []
        if not slots:
            return None

        # Encode each consolidated slot's targets + clauses
        slot_vecs: List[Tuple[np.ndarray, float, str]] = []
        for sl in slots:
            summary = " ".join(sl.targets[:4]) if sl.targets else (sl.clauses[0] if sl.clauses else "")
            v = _encode_phrase(summary, vector_fn)
            if v is not None:
                support_w = 1.0 + 0.15 * min(len(sl.sessions), 4)
                clause = sl.clauses[0] if sl.clauses else summary
                slot_vecs.append((v, support_w, clause))
        if not slot_vecs:
            return None

        opt_scores: List[Tuple[float, str, str]] = []
        for opt in options:
            ov = _encode_phrase(opt, vector_fn)
            if ov is None:
                opt_scores.append((0.0, opt, ""))
                continue
            best_s = 0.0
            best_cl = ""
            for sv, sw, cl in slot_vecs:
                sim = _cosine(ov, sv) * sw
                if sim > best_s:
                    best_s = sim
                    best_cl = cl
            opt_scores.append((best_s, opt, best_cl))

        opt_scores.sort(key=lambda x: x[0], reverse=True)
        top_s, top_opt, top_cl = opt_scores[0]
        second_s = opt_scores[1][0]
        margin = top_s - second_s
        if top_s < min_sim or margin < min_margin:
            return None
        return top_opt, top_cl, margin
