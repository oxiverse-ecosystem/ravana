"""Dense Semantic Episodic Encoding & Dependency-Guided Syntactic Extraction.

Uses local offline `sentence-transformers/all-MiniLM-L6-v2` for hybrid
sparse-dense hippocampal retrieval and clause focus (Kumaran & McClelland 2012;
McClelland et al. 1995), plus `spacy` (`en_core_web_sm`) for Broca/LIFG
dependency-guided argument extraction (Hagoort 2005; Levelt 1989).

See `docs/RESEARCH_DENSE_EPISODIC_RETRIEVAL_AND_SPACY_SYNTAX.md` for citations,
equations, and falsifiers.
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np

_BI_ENCODER = None
_BI_FAILED = False
_NLP = None
_NLP_FAILED = False


def get_bi_encoder():
    """Lazily load the cached local MiniLM-L6-v2 sentence encoder once."""
    global _BI_ENCODER, _BI_FAILED
    if _BI_ENCODER is not None:
        return _BI_ENCODER
    if _BI_FAILED or os.environ.get("RAVANA_DISABLE_DENSE", "0") == "1":
        return None
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        _BI_ENCODER = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=True,
        )
        return _BI_ENCODER
    except Exception:
        _BI_FAILED = True
        return None


def get_spacy_nlp():
    """Lazily load spaCy `en_core_web_sm` once."""
    global _NLP, _NLP_FAILED
    if _NLP is not None:
        return _NLP
    if _NLP_FAILED:
        return None
    try:
        import spacy

        _NLP = spacy.load("en_core_web_sm")
        return _NLP
    except Exception:
        _NLP_FAILED = True
        return None


def encode_texts(texts: Sequence[str]) -> Optional[np.ndarray]:
    """Return L2-normalized `(N, 384)` float32 embeddings, or None if unavailable."""
    enc = get_bi_encoder()
    if enc is None or not texts:
        return None
    try:
        vecs = enc.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)
    except Exception:
        return None


def ensure_record_embeddings(
    records: Sequence[dict],
    cache: Dict[int, np.ndarray],
) -> Optional[Dict[int, np.ndarray]]:
    """Batch-encode any uncached records into `cache` keyed by `id(rec)`."""
    if not records:
        return cache
    missing = [r for r in records if id(r) not in cache]
    if not missing:
        return cache
    texts = []
    for r in missing:
        cap = (r.get("caption") or "").strip()
        query = (r.get("query") or "").strip()
        txt = (r.get("text") or "").strip()
        # Bind image caption and Gemma visual query into the same multimodal
        # situation-model proposition as the spoken turn (Zwaan & Radvansky
        # 1998; Clark 1996).
        marks = ""
        if cap:
            marks += f"[image: {cap}] "
        if query:
            marks += f"[query: {query}] "
        texts.append(f"{marks}{txt}" if marks else txt)
    vecs = encode_texts(texts)
    if vecs is None:
        return None
    for r, v in zip(missing, vecs):
        cache[id(r)] = v
    return cache


def dense_clause_scores(question: str, clauses: Sequence[str]) -> Optional[List[float]]:
    """Return cosine similarity of each clause against `question`."""
    if not question or not clauses:
        return None
    vecs = encode_texts([question, *clauses])
    if vecs is None or len(vecs) < 2:
        return None
    q_vec = vecs[0]
    c_vecs = vecs[1:]
    return [float(np.dot(q_vec, cv)) for cv in c_vecs]


_DET_PREFIX_RE = re.compile(r"^(?:a|an|the|my|our|their|his|her|your|some|any)\s+", re.I)
_STOP_NP = frozenset({
    "i", "me", "my", "you", "your", "he", "she", "it", "we", "they", "them",
    "this", "that", "these", "those", "something", "anything", "everything",
    "nothing", "lot", "lots", "time", "way", "thing", "things", "one", "ones",
    "fun", "life", "day", "week", "year", "month", "today", "yesterday",
})


def spacy_extract_arguments(
    records: Sequence[dict],
    pred_forms: Iterable[str],
    question: str,
    vector_fn=None,
) -> List[str]:
    """Extract dependency-bound `dobj`/`pobj`/`conj` noun phrases governed by `pred_forms`."""
    nlp = get_spacy_nlp()
    if nlp is None or not records:
        return []
    pforms: Set[str] = {str(p).lower() for p in (pred_forms or ()) if len(str(p)) >= 3}
    lowq = (question or "").lower()
    is_where = bool(re.match(r"^\s*where\b", lowq))
    is_visual = bool(re.search(r"\b(?:paint|painted|draw|drew|sketch|sketched|made|make)\b", lowq))
    is_activity = bool(re.search(r"\b(?:activities?|partake|destress|relax|do|enjoy|hobby|hobbies)\b", lowq))
    is_title_like = bool(re.search(r"\b(?:books?|bands?|artists?|songs?|movies?|films?|read|seen)\b", lowq))
    m_head = re.match(r"^\s*(?:what|which)\s+(?:[a-z]+\s+){0,2}?([a-z]{3,})\s+(?:do|does|did|has|have|had|is|are)\b", lowq)
    q_head = m_head.group(1) if m_head else ""
    is_person_head = bool(re.search(r"\b(?:musicians?|artists?|singers?|authors?|writers?|actors?|people|mentors?|friends?)\b", lowq))

    vals: List[str] = []
    seen: Set[str] = set()

    def _add_span(span_text: str, *, allow_quoted: bool = False) -> None:
        clean = _DET_PREFIX_RE.sub("", span_text.strip(" .!?,;:'\"")).strip()
        words = re.findall(r"[a-z0-9'-]+", clean.lower())
        if not words or len(words) > (5 if allow_quoted else 3):
            return
        if is_person_head and not allow_quoted and not any(c.isupper() for c in clean):
            return
        if all(w in _STOP_NP for w in words):
            return
        if len(words) == 1 and (len(words[0]) < 3 or words[0] in {"book", "books", "object", "objects", "stuff", "thing", "things"} or words[0] in {q_head, q_head.rstrip("s")}):
            return
        if not allow_quoted and vector_fn is not None and q_head and q_head not in {"kind", "type", "sort", "activities", "items"}:
            from ravana.chat.causal_tom_simulator import glove_max_token_sim
            _thr = 0.32 if q_head in {"instruments", "instrument"} else 0.25
            if glove_max_token_sim([q_head], words, vector_fn) < _thr:
                return
        key = " ".join(words)
        if key not in seen:
            seen.add(key)
            vals.append(clean if any(c.isupper() for c in clean) else key)

    def _expand_conj(tok) -> None:
        # Collect the noun chunk or lemma + coordinated conjuncts
        _add_span(tok.text)
        for ch in tok.conjuncts:
            _add_span(ch.text)

    for rec in records:
        txt = rec.get("text") or ""
        cap = rec.get("caption") or ""
        if is_title_like and txt:
            _is_music_q = bool(re.search(r"\b(?:bands?|artists?|singers?|musicians?|concerts?)\b", lowq))
            _is_book_q = bool(re.search(r"\b(?:books?|read|reading)\b", lowq))
            for qm in re.finditer(r'["“]([^"”]{2,50})["”]', txt):
                if _is_music_q and re.search(r"\b(?:read|reading|book)\b", txt[max(0, qm.start() - 25):qm.start()], re.I):
                    continue
                if _is_book_q and not re.search(r"\b(?:read|reading|book|love|loved|recommend)\b", txt, re.I):
                    continue
                _add_span(qm.group(1), allow_quoted=True)
        if is_visual and cap:
            doc_c = nlp(cap)
            for tok in doc_c:
                if tok.dep_ == "pobj" and tok.head.text.lower() == "of" and tok.pos_ in ("NOUN", "PROPN"):
                    if tok.text.lower() not in {"photo", "photography", "painting", "drawing", "picture", "image"}:
                        _expand_conj(tok)
        if not txt:
            continue
        doc = nlp(txt)
        for tok in doc:
            if is_where:
                if tok.dep_ == "pobj" and tok.head.text.lower() in {"in", "at", "on"} and tok.pos_ in ("NOUN", "PROPN"):
                    if tok.text.lower() not in {"progress", "fact", "general", "particular", "mind", "case", "addition", "return"}:
                        if tok.head.head.lemma_.lower() in pforms or not pforms:
                            _expand_conj(tok)
            elif is_activity:
                if tok.tag_ == "VBG" and tok.dep_ in ("dobj", "pobj", "conj", "attr", "nsubj") and tok.lemma_.lower() not in {"be", "have", "do", "go", "get", "make", "feel", "try", "keep", "see", "lie", "watch", "calm", "come"}:
                    _add_span(tok.text)
                elif tok.lemma_.lower() in {"enjoy", "love", "like", "do", "try", "prefer", "fan", "go"}:
                    for ch in tok.children:
                        if ch.dep_ in ("dobj", "pobj", "attr", "xcomp") and ch.pos_ in ("NOUN", "PROPN", "VERB"):
                            _expand_conj(ch)
                        elif ch.dep_ == "prep" and ch.text.lower() in {"of", "in", "into", "to"}:
                            for pobj in ch.children:
                                if pobj.dep_ == "pobj" and pobj.pos_ in ("NOUN", "PROPN"):
                                    _expand_conj(pobj)
            elif pforms and tok.pos_ in ("VERB", "AUX") and (tok.text.lower() in pforms or tok.lemma_.lower() in pforms):
                for ch in tok.children:
                    if ch.dep_ in ("dobj", "attr", "oprd") and ch.pos_ in ("NOUN", "PROPN"):
                        _expand_conj(ch)
                    elif ch.dep_ == "xcomp" and ch.pos_ == "VERB":
                        _add_span(ch.text)
                    elif ch.dep_ == "prep" and ch.text.lower() in {"in", "on", "at", "into"}:
                        for pobj in ch.children:
                            if pobj.dep_ == "pobj" and pobj.pos_ in ("NOUN", "PROPN"):
                                _expand_conj(pobj)
    return vals


_WH_PROJECT_SKIP_RE = re.compile(
    r"^\s*(?:why|how|when|where)\b|"
    r"\b(?:happened|realize|realized|take\s+away|setback|advice|motivated|symbolize|kind\s+of\s+place|"
    r"changes?|ways?|events?|mean|feel|think|reaction|reason)\b",
    re.I,
)
_WH_PROJECT_START_RE = re.compile(r"^\s*(?:what|which|who)\b", re.I)


_WH_CONCRETE_VERBS = frozenset({
    "have", "find", "enjoy", "perform", "see", "play", "read", "paint",
    "make", "fan", "listen", "collect", "own", "adopt", "keep",
})


def spacy_wh_project(question: str, ans_text: str) -> str:
    """LIFG/Levelt syntactic argument projection for concise single-hop WH answers.

    When `ans_text` is a long conversational sentence (> 7 words) answering a
    focused `What/Which/Who` entity/object question, extract the dependency-bound
    answer constituent (e.g., `dobj`/`attr`/`pobj`/`nsubj`) rather than
    returning the full turn with discourse filler.
    """
    s = (ans_text or "").strip()
    q = (question or "").strip()
    if not s or not q or len(s.split()) <= 7:
        return s
    if not _WH_PROJECT_START_RE.match(q) or _WH_PROJECT_SKIP_RE.search(q):
        return s
    nlp = get_spacy_nlp()
    if nlp is None:
        return s
    q_doc = nlp(q)
    q_verbs = {t.lemma_.lower() for t in q_doc if t.pos_ == "VERB" and t.lemma_.lower() not in {"be", "do", "have"}}
    q_nouns = {t.lemma_.lower() for t in q_doc if t.pos_ in ("NOUN", "PROPN")}
    if q_verbs and not (q_verbs & _WH_CONCRETE_VERBS):
        return s
    is_who = bool(re.match(r"^\s*who\b", q, re.I))

    a_doc = nlp(s)
    # 1. If `who <V>` subject question, project the matching verb's `nsubj`
    if is_who and q_verbs:
        for tok in a_doc:
            if tok.pos_ == "VERB" and tok.lemma_.lower() in q_verbs:
                for ch in tok.children:
                    if ch.dep_ in ("nsubj", "nsubjpass") and ch.pos_ in ("PROPN", "NOUN"):
                        span = a_doc[ch.left_edge.i : ch.right_edge.i + 1].text.strip(" .!?,;:")
                        if span and len(span.split()) <= 5 and span.lower() not in {"i", "we", "they", "he", "she", "it"}:
                            return span

    # 2. If question has a lexical verb, project its `dobj`/`attr`/`pobj`
    def _verb_matches(lemma: str) -> bool:
        if lemma in q_verbs:
            return True
        try:
            from ravana.chat.participant_recall import _wn_related_terms
            return any(_wn_related_terms(qv, {lemma}) for qv in q_verbs)
        except Exception:
            return False

    def _minimal_np(tok):
        """Content noun phrase: compound modifiers + head, indefinite article.

        Formulator-level NP realization (Levelt 1989; Bock & Levelt 1994):
        keep the head noun and its nominal compound modifiers, drop evaluative
        adjectives and trailing PPs; realize a singular count noun with the
        indefinite article. Applied only when the NP has a compound modifier,
        so simple objects are left unchanged.
        """
        comps = [c for c in tok.children
                 if c.dep_ in ("compound", "nmod") and c.pos_ in ("NOUN", "PROPN")]
        if not comps:
            return ""
        parts = sorted(comps + [tok], key=lambda t: t.i)
        phrase = " ".join(t.text for t in parts).strip(" .!?,;:")
        if tok.tag_ == "NN":
            phrase = "a " + phrase
        return phrase if 1 <= len(phrase.split()) <= 6 else ""

    if q_verbs:
        for tok in a_doc:
            if tok.pos_ == "VERB" and _verb_matches(tok.lemma_.lower()):
                for ch in tok.children:
                    if ch.dep_ in ("dobj", "attr", "oprd") and ch.pos_ in ("NOUN", "PROPN"):
                        _mnp = _minimal_np(ch)
                        if _mnp:
                            return _mnp
                        # Keep compact NP without trailing relative/adverbial clauses
                        end_i = ch.right_edge.i + 1
                        for sub in ch.subtree:
                            if sub.i > ch.i and sub.dep_ in ("relcl", "advcl") or (sub.i > ch.i and sub.text.lower() in {"when", "because", "which", "that"} and sub.pos_ in ("SCONJ", "PRON")):
                                end_i = min(end_i, sub.i)
                        span = a_doc[ch.left_edge.i : end_i].text.strip(" .!?,;:")
                        if span and 1 <= len(span.split()) <= 6:
                            return span
                    if ch.dep_ == "prep" and ch.text.lower() in {"of", "to", "across", "into", "about"}:
                        for pobj in ch.children:
                            if pobj.dep_ == "pobj" and pobj.pos_ in ("NOUN", "PROPN"):
                                _mnp = _minimal_np(pobj)
                                if _mnp:
                                    return _mnp
                                end_i = pobj.right_edge.i + 1
                                for sub in pobj.subtree:
                                    if sub.i > pobj.i and sub.dep_ in ("relcl", "advcl"):
                                        end_i = min(end_i, sub.i)
                                span = a_doc[pobj.left_edge.i : end_i].text.strip(" .!?,;:")
                                if span and 1 <= len(span.split()) <= 6:
                                    return span

    # 3. Copular / `of` / `fan of` / `gift` noun-head projection
    if q_nouns:
        for tok in a_doc:
            if tok.lemma_.lower() in q_nouns and tok.dep_ in ("nsubj", "attr", "dobj", "pobj"):
                head = tok.head
                if head.pos_ == "AUX":
                    for ch in head.children:
                        if ch.dep_ == "attr" and ch is not tok and ch.pos_ in ("NOUN", "PROPN"):
                            span = a_doc[ch.left_edge.i : ch.right_edge.i + 1].text.strip(" .!?,;:")
                            if span and 1 <= len(span.split()) <= 6:
                                return span
    return s


def rerank_records_by_sentence(
    question: str,
    scored: Sequence[tuple],
    owner: str,
    split_fn,
    is_q_fn,
    *,
    top_k: int = 12,
    lam: float = 0.65,
    min_norm: float = 0.45,
) -> List[tuple]:
    """Two-stage Hippocampal-LIFG sentence-level unification reranker.

    Segments the top-`top_k` candidate turns into individual declarative
    sentences (plus image caption and QUD context probe for `ctx_qud` turns),
    batch-encodes them with `all-MiniLM-L6-v2`, and reranks by
    `S_2 = (s_1 / best_s) + lam * max_sent_sim * owner_factor`.
    """
    if not question or len(scored) < 2:
        return list(scored)
    best_s = float(scored[0][0])
    if best_s <= 0.0:
        return list(scored)

    head = list(scored[:top_k])
    tail = list(scored[top_k:])
    probes: List[str] = []
    probe_meta: List[tuple] = []  # (head_idx, weight)

    for idx, (sc, _, rec) in enumerate(head):
        if float(sc) / best_s < min_norm:
            continue
        txt = (rec.get("text") or "").strip()
        cap = (rec.get("caption") or "").strip()
        query = (rec.get("query") or "").strip()
        ctx = [t.strip() for _, t in (rec.get("ctx_texts") or ()) if t and t.strip()]
        is_qud = bool(rec.get("ctx_qud")) and bool(ctx)
        ow_w = 0.70 if (owner and rec.get("owner") != owner) else 1.0
        _vis = ""
        if cap:
            _vis += f"[image: {cap}] "
        if query:
            _vis += f"[query: {query}] "
        _vis = _vis.strip()
        if _vis:
            probes.append(_vis)
            probe_meta.append((idx, ow_w))
        sents = [c.strip() for c in split_fn(txt) if c and c.strip() and not is_q_fn(c)]
        if not sents and txt:
            sents = [txt]
        for s_txt in sents:
            probes.append(s_txt)
            probe_meta.append((idx, ow_w))
            if _vis:
                probes.append(f"{_vis} {s_txt}")
                probe_meta.append((idx, 0.95 * ow_w))
            if is_qud:
                probes.append(f"{ctx[-1]} {s_txt}")
                probe_meta.append((idx, 0.90 * ow_w))

    if not probes:
        return list(scored)
    vecs = encode_texts([question, *probes])
    if vecs is None or len(vecs) < 2:
        return list(scored)
    qv = vecs[0]
    pvecs = vecs[1:]
    max_sim: Dict[int, float] = {}
    for (idx, w), pv in zip(probe_meta, pvecs):
        sim = float(np.dot(qv, pv)) * w
        if sim > max_sim.get(idx, 0.0):
            max_sim[idx] = sim

    reranked: List[tuple] = []
    for idx, (sc, tlen, rec) in enumerate(head):
        norm_s = float(sc) / best_s
        s2 = norm_s + lam * max_sim.get(idx, 0.0)
        reranked.append((s2, sc, tlen, rec))
    reranked.sort(key=lambda x: (-x[0], x[2]))
    out = [(sc, tlen, rec) for _, sc, tlen, rec in reranked] + tail
    return out


_DISC_ANAPHOR_SUBJ_RE = re.compile(
    r"^\s*(?:(?:thanks|thank you|yeah|yes|well|oh|actually|so|and|but),?\s+(?:[A-Z][a-z]+,?\s+)?)?"
    r"(it|that|this|those|these|they)\b",
    re.I,
)
_DISC_ANAPHOR_OBJ_RE = re.compile(
    r"\b(?:with|about|from|for|of|on|in|by)\s+(it|that|this|those|these|them)\b",
    re.I,
)
_QUOTED_TITLE_RE = re.compile(r'["“]([^"”]{2,60})["”]')
_QUD_NP_RE = re.compile(
    r"\b(?:for|about|with|of|on)\s+((?:all\s+(?:the\s+)?|the\s+|a\s+|an\s+|your\s+|their\s+|my\s+)?"
    r"[a-z][a-z\s,'-]{2,45}?)(?:\s*[?!.]|\s+(?:to|that|which|who|when|where|in|on|at)\b|$)",
    re.I,
)
_PRON_ONLY = frozenset({"it", "its", "that", "this", "those", "these", "them", "they", "you", "me", "us"})


def resolve_qud_anaphor_clause(clause: str, ctx_texts: Sequence[str]) -> str:
    """Resolve a leading/prepositional discourse anaphor from 1-2 turn QUD context.

    Grounded in Centering Theory (Grosz et al. 1995) and QUD (Roberts 2012):
    when an answer clause relies on a closed-class anaphor (`it`, `those`, `that`),
    bind it to the salient quoted title or prepositional NP in the immediately
    preceding 1-2 context turns. Returns ``""`` if no resolution applies.
    """
    cl = (clause or "").strip()
    if not cl or not ctx_texts:
        return ""
    m_obj = _DISC_ANAPHOR_OBJ_RE.search(cl)
    m_subj = _DISC_ANAPHOR_SUBJ_RE.match(cl)
    if not m_obj and not m_subj:
        return ""
    ant = ""
    for turn in reversed(ctx_texts[-2:]):
        t = (turn or "").strip()
        if not t:
            continue
        qm = _QUOTED_TITLE_RE.search(t)
        if qm:
            ant = qm.group(1).strip()
            break
        for nm in _QUD_NP_RE.finditer(t):
            cand = nm.group(1).strip(" ,.!?")
            words = [w.lower() for w in cand.split()]
            if words and words[-1] not in _PRON_ONLY and len(words) <= 6:
                ant = cand
                break
        if ant:
            break
    if not ant:
        return ""
    if m_obj:
        pron = m_obj.group(1)
        start, end = m_obj.span(1)
        return cl[:start] + ant + cl[end:]
    pron = m_subj.group(1)
    start, end = m_subj.span(1)
    return cl[:start] + ant + cl[end:]


def sentence_pool_search(
    question: str,
    pool: Sequence[dict],
    owner: str,
    split_fn,
    is_q_fn,
    ack_fn,
    toks_fn,
    stem_fn,
    q_frame: Set[str],
    cache: Dict[int, list],
    *,
    min_dsim: float = 0.40,
    out_rec_ranks: Optional[Dict[int, int]] = None,
):
    """Full-pool Hippocampal-LIFG sentence-level hybrid search.

    Encodes all non-ack declarative sentences (plus captions and QUD-bridged
    probes) across `pool` once into `cache` keyed by `id(rec)`, and returns
    `(best_rec, best_clause, best_score)` when a strong sentence match exists.
    """
    if not question or not pool:
        return None
    enc = get_bi_encoder()
    if enc is None:
        return None

    # 1. Lazily build & cache sentence probes per record
    _cap_lead_re = re.compile(
        r"^\s*(?:a\s+)?(?:photo|picture|image|drawing|painting)\s+of\s+(?:a|an|the)\s+",
        re.I,
    )
    missing_recs = [r for r in pool if id(r) not in cache]
    if missing_recs:
        all_probes: List[str] = []
        meta: List[tuple] = []  # (rec_id, display_clause, probe_text, is_ctx_probe, is_cap)
        for r in missing_recs:
            rid = id(r)
            cache[rid] = []
            txt = (r.get("text") or "").strip()
            cap = (r.get("caption") or "").strip()
            query = (r.get("query") or "").strip()
            ctx = [t.strip() for _, t in (r.get("ctx_texts") or ()) if t and t.strip()]
            prev_q = ctx[-1] if (r.get("ctx_qud") and ctx) else ""
            if cap or query:
                cap_probe = _cap_lead_re.sub("", cap).strip() or cap
                if query:
                    cap_probe = f"{cap_probe} [query: {query}]".strip()
                all_probes.append(cap_probe)
                meta.append((rid, cap, cap_probe, False, True))
            sents = [c.strip() for c in split_fn(txt) if c and c.strip() and not is_q_fn(c) and not ack_fn(c)]
            if not sents and txt and not ack_fn(txt):
                sents = [txt]
            for cl in sents:
                all_probes.append(cl)
                meta.append((rid, cl, cl, False, False))
                resolved_cl = resolve_qud_anaphor_clause(cl, ctx) if prev_q else ""
                if resolved_cl:
                    q_probe = f"{prev_q} {resolved_cl}" if len(prev_q) <= 140 else resolved_cl
                    all_probes.append(q_probe)
                    meta.append((rid, cl, q_probe, True, False))
                elif prev_q:
                    q_probe = f"{prev_q} {cl}"
                    all_probes.append(q_probe)
                    meta.append((rid, cl, q_probe, True, False))
        if all_probes:
            vecs = encode_texts(all_probes)
            if vecs is not None:
                for (rid, disp, probe_txt, is_qud, is_cap), vec in zip(meta, vecs):
                    cache[rid].append((disp, probe_txt, is_qud, is_cap, vec))

    qv_arr = encode_texts([question])
    if qv_arr is None or len(qv_arr) == 0:
        return None
    qv = qv_arr[0]
    q_stems = {stem_fn(w) for w in toks_fn(question) if w != owner}

    best_sc = 0.0
    best_dsim = 0.0
    best_hit = None
    rec_best_sc: Dict[int, float] = {}
    for r in pool:
        entries = cache.get(id(r)) or ()
        if not entries:
            continue
        ow_w = 0.70 if (owner and r.get("owner") != owner) else 1.0
        for disp, probe_txt, is_qud, is_cap, vec in entries:
            dsim = float(np.dot(qv, vec)) * ow_w * (0.98 if is_qud else 1.0)
            if dsim < min_dsim:
                continue
            d_toks = toks_fn(probe_txt if is_qud else disp)
            d_stems = {stem_fn(w) for w in d_toks}
            # Compound join check (`road trip` <-> `roadtrip`)
            for a, b in zip(d_toks, d_toks[1:]):
                if a.isalpha() and b.isalpha():
                    d_stems.add(stem_fn(a + b))
            frame_cov = (len(q_frame & d_stems) / len(q_frame)) if q_frame else 0.0
            lex_ov = len(q_stems & d_stems) / (len(q_stems) + 1.0)
            sc = dsim + 0.08 * lex_ov
            if sc > rec_best_sc.get(id(r), 0.0):
                rec_best_sc[id(r)] = sc
            if sc > best_sc:
                best_sc = sc
                best_dsim = dsim
                best_hit = (r, disp, best_sc, best_dsim)
    if out_rec_ranks is not None and rec_best_sc:
        for rank_i, (rid, _) in enumerate(
            sorted(rec_best_sc.items(), key=lambda x: -x[1]), 1
        ):
            out_rec_ranks[rid] = rank_i
    return best_hit


def dense_option_preference(
    opt_a: str,
    opt_b: str,
    own_records: Sequence[dict],
    cache: Dict[int, np.ndarray],
    *,
    top_k: int = 5,
):
    """Score two contrastive options (`opt_a` vs `opt_b`) against `own_records` via MiniLM.

    Enriches multi-word concepts with WordNet glosses when available so polysemous
    modifiers (e.g. 'theme park' vs 'national park') project their true situational
    semantics (Barsalou 1999; Tversky 1977).
    """
    if not opt_a or not opt_b or not own_records:
        return None
    dmap = ensure_record_embeddings(own_records, cache)
    if not dmap:
        return None

    def _enrich(opt: str) -> str:
        try:
            from nltk.corpus import wordnet as wn
            syns = wn.synsets(opt.strip().lower().replace(" ", "_"))
            if syns:
                return f"{opt}: {syns[0].definition()}"
        except Exception:
            pass
        return opt

    qa_txt = _enrich(opt_a)
    qb_txt = _enrich(opt_b)
    qvecs = encode_texts([qa_txt, qb_txt])
    if qvecs is None or len(qvecs) < 2:
        return None
    va, vb = qvecs[0], qvecs[1]
    sa_list, sb_list = [], []
    for r in own_records:
        rv = dmap.get(id(r))
        if rv is None:
            continue
        sa_list.append((float(np.dot(va, rv)), r))
        sb_list.append((float(np.dot(vb, rv)), r))
    if not sa_list:
        return None
    sa_list.sort(key=lambda x: -x[0])
    sb_list.sort(key=lambda x: -x[0])
    score_a = sum(s for s, _ in sa_list[:top_k])
    score_b = sum(s for s, _ in sb_list[:top_k])
    return (score_a, sa_list[0][1]), (score_b, sb_list[0][1])
