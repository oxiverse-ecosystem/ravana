"""REMERGE Recurrent Cross-Episode Integrator with Inhibition of Return (IOR).

Implements a 2-step hippocampal-neocortical recurrent spreading loop
(Kumaran & McClelland 2012; Schlichting & Preston 2015) with session- and
lexical-cluster Inhibition of Return (Posner & Cohen 1984; Klein 2000) so
multi-item / open-set participant queries synthesize complementary episodes
across distinct sessions rather than saturating on one salient episode.

See `docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md` §3 for citations,
equations, and falsifiers.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable, List, Optional, Sequence, Set, Tuple

# Closed-class structural cues for multi-item / open-set queries (no topic lists).
_PLURAL_WH_RE = re.compile(
    r"^\s*(?:what|which)\s+(?:(?:(?!do\b|does\b|did\b|has\b|have\b|had\b|is\b|are\b|was\b|were\b)[a-z]+)\s+){0,2}?(?!do\b|does\b|did\b|has\b|have\b|had\b|is\b|are\b|was\b|were\b)([a-z]{3,}s)\b",
    re.I,
)
_OPEN_WHERE_PERF_RE = re.compile(
    r"^\s*where\s+(?:has|have)\b",
    re.I,
)
_OPEN_HABITUAL_DO_RE = re.compile(
    r"^\s*what\s+(?:do|does)\s+\w+(?:['’]s\s+\w+)?\s+(?:do|like|enjoy|partake)\b|"
    r"^\s*what\s+(?:has|have)\s+\w+\s+(?:painted|drawn|made|read|written|bought|seen|played|visited)\b",
    re.I,
)
_SINGULAR_S_EXCEPTIONS = frozenset({
    "is", "was", "has", "does", "this", "his", "its", "status", "news",
    "series", "species", "stress", "business", "address", "class",
})


def is_multi_episode_query(question: str, klass: Optional[str] = None) -> bool:
    """Return True when `question` structurally requests a multi-item/open-set answer."""
    low = (question or "").strip().lower()
    if not low:
        return False
    # "What kind/type/sort of <plural> ..." asks for a single category; the
    # plural noun is inside the `of`-complement, not the WH head.
    if re.match(r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\b", low):
        return False
    m = _PLURAL_WH_RE.match(low)
    if m:
        last_word = m.group(0).split()[-1]
        if last_word not in _SINGULAR_S_EXCEPTIONS and not last_word.endswith("ss"):
            return True
    if _OPEN_WHERE_PERF_RE.match(low):
        return True
    if _OPEN_HABITUAL_DO_RE.match(low):
        return True
    return False


def remerge_select_episodes(
    scored: Sequence[Tuple[float, int, dict]],
    *,
    class_members: Optional[Iterable[str]] = None,
    stem_fn: Optional[Callable[[str], str]] = None,
    question: str = "",
    max_episodes: int = 4,
    alpha_sess: float = 0.55,
    alpha_lex: float = 0.40,
    beta_rec: float = 1.20,
    tau_floor: float = 0.42,
) -> List[dict]:
    """Select complementary episodes across sessions via 2-step REMERGE + IOR.

    Equations (docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md §3.2):
        IOR_k(r_i) = α_sess * I[s(r_i) ∈ S_{<k}] + α_lex * |T(r_i) ∩ T_{<k}| / (|T(r_i)| + 1)
        a^(k)_i    = (a^(1)_i + β_rec * R_rel(r_i)) * max(0.1, 1 - IOR_k(r_i))

    Returns a list of selected record dicts (length 1..max_episodes).
    """
    if not scored:
        return []
    _stem = stem_fn or (lambda w: w.lower())
    c_members: Set[str] = set(class_members or ())

    # Step 1: Seed retrieval
    seed_score, _, seed_rec = scored[0]
    if seed_score <= 0.0:
        return [seed_rec]

    selected: List[dict] = [seed_rec]
    selected_ids: Set[int] = {id(seed_rec)}
    seen_sessions: Set[int] = {int(seed_rec.get("session") or 0)}
    seen_stems: Set[str] = {_stem(w) for w in (seed_rec.get("tk") or ())}

    # Precompute candidate stem sets
    cand_stems = [
        {_stem(w) for w in (rec.get("tk") or ())}
        for _, _, rec in scored
    ]

    # Step 2: Recurrent spreading with Inhibition of Return (IOR)
    _is_where_q = bool(re.match(r"^\s*where\b", (question or "").lower()))
    _spatial_pp_re = re.compile(r"\b(?:in|at|on|to)\s+(?:the\s+|a\s+|an\s+)?[a-z]{3,}\b", re.I)
    min_accept = tau_floor * float(seed_score)
    for _k in range(1, max_episodes):
        best_idx = -1
        best_act = 0.0
        for idx, (base_s, _, rec) in enumerate(scored):
            if id(rec) in selected_ids:
                continue
            if base_s <= 0.0:
                continue
            r_stems = cand_stems[idx]
            if c_members and not (r_stems & c_members) and float(base_s) < 0.65 * float(seed_score):
                continue
            sess = int(rec.get("session") or 0)

            # Session + lexical IOR
            ior_sess = alpha_sess if sess in seen_sessions else 0.0
            lex_ov = len(r_stems & seen_stems) / (len(r_stems) + 1.0)
            ior = ior_sess + alpha_lex * lex_ov

            # Neocortical relational / induced-class spread
            r_rel = 0.0
            if c_members and (r_stems & c_members):
                # Reward novel class members not yet covered by selected episodes
                novel_members = (r_stems & c_members) - seen_stems
                r_rel = min(2.0, 0.8 * len(novel_members) + 0.3 * len(r_stems & c_members))
            if _is_where_q and _spatial_pp_re.search(rec.get("text") or ""):
                r_rel += 1.0

            act = (float(base_s) + beta_rec * r_rel) * max(0.1, 1.0 - ior)
            if act > best_act:
                best_act = act
                best_idx = idx

        if best_idx < 0 or best_act < min_accept:
            break

        picked = scored[best_idx][2]
        selected.append(picked)
        selected_ids.add(id(picked))
        seen_sessions.add(int(picked.get("session") or 0))
        seen_stems.update(cand_stems[best_idx])

    return selected


def remerge_order_scored_candidates(
    scored: Sequence[Tuple[float, int, dict]],
    *,
    class_members: Optional[Iterable[str]] = None,
    stem_fn: Optional[Callable[[str], str]] = None,
    min_score: float = 0.0,
    max_episodes: int = 4,
) -> List[Tuple[float, int, dict]]:
    """Reorder set candidates only when eligible cross-session class evidence exists.

    The incoming score floor is preserved before recurrent spreading, and the original
    ranking is returned unchanged when no induced-class candidate from another session
    can support integration.
    """
    if len(scored) < 2:
        return list(scored)
    _stem = stem_fn or (lambda w: w.lower())
    c_members = {_stem(w) for w in (class_members or ())}
    if not c_members:
        return list(scored)

    eligible = [item for item in scored if float(item[0]) >= float(min_score)]
    if len(eligible) < 2:
        return list(scored)

    seed_session = int(eligible[0][2].get("session") or 0)
    class_candidates = [
        item for item in eligible[1:]
        if ({_stem(w) for w in (item[2].get("tk") or ())} & c_members)
    ]
    if not any(int(item[2].get("session") or 0) != seed_session
               for item in class_candidates):
        return list(scored)

    spread_scored = [eligible[0], *class_candidates]
    selected = remerge_select_episodes(
        spread_scored,
        class_members=c_members,
        stem_fn=_stem,
        max_episodes=max_episodes,
    )
    if len(selected) < 2:
        return list(scored)

    by_record_id = {id(item[2]): item for item in spread_scored}
    return [by_record_id[id(record)] for record in selected]


_STOP_ARG = frozenset({
    "i", "me", "my", "mine", "you", "your", "he", "him", "his", "she", "her",
    "it", "its", "we", "us", "our", "they", "them", "their", "this", "that",
    "these", "those", "a", "an", "the", "some", "any", "lot", "lots", "fun",
    "time", "way", "thing", "things", "something", "anything", "everything",
    "nothing", "one", "ones", "all", "both", "more", "most", "much", "many",
    "very", "really", "just", "also", "too", "here", "there", "now", "then",
    "today", "yesterday", "last", "next", "new", "good", "great", "awesome",
    "nice", "cool", "other", "another", "same", "own",
})
_IMG_OF_RE = re.compile(
    r"\b(?:photo(?:graphy)?|painting|drawing|picture|image)\s+of\s+"
    r"(?:a|an|the)\s+([a-z][a-z\s'-]{2,28}?)(?=\s+(?:over|with|in|on|at|against|and)\b|[.!?,;\]]|$)",
    re.I,
)
_QUOTED_TITLE_RE = re.compile(r'["“]([^"”]{2,50})["”]')


def extract_predicate_values(
    records: Sequence[dict],
    question: str,
    pred_forms: Iterable[str],
    nouns: Optional[Set[str]] = None,
    vector_fn: Optional[Callable[[str], object]] = None,
) -> List[str]:
    """Distill 1-3 word canonical entity/activity values from selected episodes (Levelt 1989).

    Uses only closed-class syntactic frames (quoted titles, visual-depiction `of <NP>`,
    spatial PP complements for `Where`, and direct-object NPs of `pred_forms`).
    """
    lowq = (question or "").lower()
    pforms = {str(p).lower() for p in (pred_forms or ()) if len(str(p)) >= 3}
    is_where = bool(re.match(r"^\s*where\b", lowq))
    is_visual = bool(re.search(r"\b(?:paint|painted|draw|drew|sketch|sketched)\b", lowq))
    is_book_q = bool(re.search(r"\b(?:books?|read|reading)\b", lowq))
    is_music_q = bool(re.search(r"\b(?:bands?|artists?|singers?|musicians?|concerts?|seen)\b", lowq))
    is_music_person_q = bool(re.search(
        r"\b(?:bands?|artists?|singers?|musicians?)\b", lowq))
    is_title_like = is_book_q or is_music_q

    vals: List[str] = []
    seen: Set[str] = set()

    m_head = re.match(r"^\s*(?:what|which)\s+(?:[a-z]+\s+){0,2}?([a-z]{3,})\s+(?:do|does|did|has|have|had|is|are)\b", lowq)
    q_head = m_head.group(1) if m_head else ""

    def _add(ph: str) -> None:
        clean = re.sub(
            r"^(?:(?:a|an|the|my|our|their|some)\s+|(?:painting|drawing|photo(?:graphy)?|picture)\s+of\s+)+",
            "",
            ph.strip(" .!?,;:'\""),
            flags=re.I,
        ).strip()
        words = [w for w in re.findall(r"[a-z0-9'-]+", clean.lower()) if w not in _STOP_ARG]
        if not words or len(words) > 3:
            return
        if len(words) == 1 and len(words[0]) < 3:
            return
        if vector_fn is not None and q_head and q_head not in {"kind", "type", "sort", "activities", "items"}:
            from ravana.chat.causal_tom_simulator import glove_max_token_sim
            _thr = 0.32 if q_head in {"instruments", "instrument"} else 0.25
            if glove_max_token_sim([q_head], words, vector_fn) < _thr:
                return
        key = " ".join(words)
        if key not in seen:
            seen.add(key)
            vals.append(clean if any(c.isupper() for c in clean) else key)

    for rec in records:
        txt = rec.get("text") or ""
        cap = rec.get("caption") or ""
        if is_title_like:
            for qm in _QUOTED_TITLE_RE.finditer(txt):
                if is_music_q and re.search(r"\b(?:read|reading|book)\b", txt[max(0, qm.start() - 25):qm.start()], re.I):
                    continue
                # Possessive artist + quoted work ("Ed Sheeran's 'Perfect'")
                # names the artist's work, not the queried artist/band entity.
                if is_music_person_q and re.search(r"['’]s\s*$", txt[:qm.start()]):
                    continue
                if is_book_q and not re.search(r"\b(?:read|reading|book|love|loved|recommend)\b", txt, re.I):
                    continue
                _add(qm.group(1))
            if is_music_person_q:
                # Identificational copular answer to a prior WH question:
                # "It was Matt Patterson." (person/group entity binding).
                for pm in re.finditer(
                    r"\b(?:it|that|this)\s+(?:was|were|is|are)\s+"
                    r"((?:[A-Z][a-z'\-]+\s+){0,2}[A-Z][a-z'\-]+)\b",
                    txt,
                ):
                    _add(pm.group(1))
        if is_visual and cap:
            for im in _IMG_OF_RE.finditer(cap):
                _add(im.group(1))
        if is_where:
            for sm in re.finditer(
                r"\b(?:in|at|on)\s+(?:the\s+|a\s+|an\s+)?([a-z]{3,})\b",
                txt.lower(),
            ):
                w = sm.group(1)
                if w not in _STOP_ARG and w not in {"progress", "fact", "general", "mind"} and (not nouns or w in nouns):
                    _add(w)
            continue
        if pforms:
            p_pat = "|".join(re.escape(p) for p in sorted(pforms, key=len, reverse=True))
            for vm in re.finditer(
                rf"\b(?:{p_pat})\s+(?:(?:a|an|the|my|our|their|some)\s+)?"
                rf"([a-z][a-z'-]{{2,}}(?:\s+[a-z][a-z'-]{{2,}})?)"
                rf"(?=[.!?,;]|\s+(?:and|or|with|for|to|in|on|at|when|while|as|since|because)\b|$)",
                txt,
                re.I,
            ):
                _add(vm.group(1))
    return vals
