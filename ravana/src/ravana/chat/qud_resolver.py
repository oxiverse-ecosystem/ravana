"""QUD Discourse Adjacency Resolver (Roberts 2012; Garrod & Pickering 2004).

When a recall query's highest lexical match is an interlocutor's prompt or
echoing question turn (e.g., "How do you prioritize self-care?"), human
comprehension resolves the Question Under Discussion (QUD) from the target
participant's immediately adjacent response turn in the same session rather
than returning the echoing prompt itself.

See `docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md` §2 for citations,
equations, and falsifiers.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_INTERROGATIVE_START = re.compile(
    r"^\s*(?:what|which|who|whom|where|when|why|how|do|does|did|"
    r"is|are|was|were|have|has|had|can|could|would|should|will)\b",
    re.I,
)


def is_interlocutor_qud_prompt(
    rec: dict,
    owner: str,
    q_stems: Set[str],
    stem_fn: Callable[[str], str],
    echo_threshold: float = 0.45,
) -> Tuple[bool, float]:
    """Return `(is_prompt, echo_ratio)` for an interlocutor turn relative to `owner`.

    A turn is a QUD prompt for `owner` when:
    1. It was spoken by someone OTHER than `owner`, and
    2. It is structurally interrogative (marked `question`, ends with `?`, or
       starts with a closed-class interrogative) AND raises a question whose
       content overlaps the current query (`overlap >= 2 or echo_ratio >=
       echo_threshold`).
    A declarative turn that merely echoes query stems is NOT a QUD prompt: it is
    an assertion by its speaker (e.g. a first-person answer about their own
    possession), so propagating its activation to the next speaker's turn would
    mistake a statement for an information request (Roberts 2012, QUD is
    interrogative).
    """
    if not owner or rec.get("owner") == owner:
        return False, 0.0
    text = (rec.get("text") or "").strip()
    if not text:
        return False, 0.0
    r_stems = {stem_fn(w) for w in (rec.get("tk") or ())}
    if not q_stems or not r_stems:
        return False, 0.0
    overlap = len(r_stems & q_stems)
    if overlap == 0:
        return False, 0.0
    echo_ratio = overlap / max(len(q_stems), 1)
    is_q = bool(
        rec.get("question")
        or text.endswith("?")
        or _INTERROGATIVE_START.match(text)
    )
    if is_q and (overlap >= 2 or echo_ratio >= echo_threshold):
        return True, echo_ratio
    return False, echo_ratio


def resolve_qud_adjacency(
    records: Sequence[dict],
    scored: List[Tuple[float, int, dict]],
    owner: str,
    q_stems: Iterable[str],
    stem_fn: Callable[[str], str],
    *,
    lam: float = 0.85,
    gamma: float = 0.75,
    echo_threshold: float = 0.45,
    max_delta: int = 2,
) -> Tuple[List[Tuple[float, int, dict]], bool]:
    """Propagate activation from interlocutor QUD prompts to adjacent `owner` replies.

    Equation (docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md §2.2):
        S_QUD(r_{t+Δ} | Q) = S_0(r_{t+Δ} | Q) + λ * γ^(Δ - 1) * S_0(r_t | Q)

    Returns `(updated_scored, qud_fired)`.
    """
    if not owner or not records or not scored:
        return scored, False
    # Only propagate QUD adjacency when an interlocutor's prompt/turn is
    # currently outranking `owner` (preventing false adjacency boosts when
    # `owner` already has a direct-match #1 episode).
    if scored[0][2].get("owner") == owner:
        return scored, False
    q_set = {s for s in q_stems if s}
    if not q_set:
        return scored, False
    eff_lam = lam

    score_by_id: Dict[int, float] = {id(rec): float(sc) for sc, _, rec in scored}
    rec_by_id: Dict[int, dict] = {id(rec): rec for _, _, rec in scored}
    boosts: Dict[int, float] = {}
    suppressed: Set[int] = set()

    for idx, rec in enumerate(records):
        is_prompt, echo_ratio = is_interlocutor_qud_prompt(
            rec, owner, q_set, stem_fn, echo_threshold=echo_threshold
        )
        if not is_prompt:
            continue
        rid = id(rec)
        # Base prompt activation: use its scored BM25 if present, else a conservative
        # lexical-echo estimate scaled by echo_ratio.
        prompt_s = score_by_id.get(rid, 0.0)
        if prompt_s <= 0.0:
            r_stems = {stem_fn(w) for w in (rec.get("tk") or ())}
            overlap = len(r_stems & q_set)
            prompt_s = 1.8 * overlap * echo_ratio
        if prompt_s <= 0.0:
            continue

        sess = rec.get("session")
        propagated = False
        for delta in range(1, max_delta + 1):
            j = idx + delta
            if j >= len(records):
                break
            nxt = records[j]
            if nxt.get("session") != sess:
                break
            if nxt.get("owner") != owner:
                continue
            if nxt.get("ack") or nxt.get("question"):
                continue
            transfer = eff_lam * (gamma ** (delta - 1)) * prompt_s
            nid = id(nxt)
            if transfer > boosts.get(nid, 0.0):
                boosts[nid] = transfer
            rec_by_id[nid] = nxt
            propagated = True
            break  # First non-ack, non-question owner response resolves the QUD

        if propagated and rid in score_by_id:
            suppressed.add(rid)

    if not boosts and not suppressed:
        return scored, False

    updated: List[Tuple[float, int, dict]] = []
    seen: Set[int] = set()
    for sc, tlen, rec in scored:
        rid = id(rec)
        seen.add(rid)
        new_sc = float(sc)
        if rid in suppressed:
            new_sc *= 0.5
        if rid in boosts:
            new_sc += boosts[rid]
        updated.append((new_sc, tlen, rec))

    for nid, boost in boosts.items():
        if nid not in seen:
            nxt = rec_by_id[nid]
            updated.append((boost, len(nxt.get("text") or ""), nxt))

    updated.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return updated, True


_DISC_ANAPHOR_RE = re.compile(
    r"\b(?:this|that|it|they|them)\b",
    re.I,
)
_ACTION_ANAPHOR_RE = re.compile(
    r"\b(?:did|do|does|done)\s+(?:it|this|that)\b",
    re.I,
)
_GREETING_LEAD_RE = re.compile(
    r"^\s*(?:thanks?(?:\s+so\s+much)?|thank\s+you|hey|hi|hello|yeah|yep|yup|"
    r"yes|oh|wow|sure|cool|awesome|great|glad|sorry)(?:\s+[A-Z][a-z]+)?[!,.]*\s*",
    re.I,
)
_ANTE_ACTION_RE = re.compile(
    r"\b(?:went\s+(?:on|for|to)\s+(?:a|an|the)\s+[a-z][a-z\s'-]{2,35}(?=[.!?,;]|\s+(?:with|and|to|yesterday|today)\b|$)|"
    r"went\s+[a-z]{3,}ing\b|"
    r"took\s+(?:a|an|the)\s+[a-z][a-z\s'-]{2,30}(?=[.!?,;]|\s+(?:with|and|to|yesterday|today)\b|$))",
    re.I,
)


def has_discourse_anaphor(text: str) -> bool:
    """Return True when `text` contains a closed-class discourse anaphor."""
    return bool(_DISC_ANAPHOR_RE.search(text or ""))


def tcm_context_stems(
    records: Sequence[dict],
    rec_idx: int,
    stem_fn: Callable[[str], str],
    *,
    rho: float = 0.60,
    window: int = 4,
) -> Dict[str, float]:
    """Compute intra-session decaying temporal context weights (Howard & Kahana 2002).

    Accumulates stems from the preceding `window` turns within the same session,
    decayed by `rho ** delta` and reset at session boundaries (Zacks et al. 2007).
    """
    if rec_idx <= 0 or rec_idx >= len(records):
        return {}
    sess = records[rec_idx].get("session")
    weights: Dict[str, float] = {}
    for delta in range(1, window + 1):
        j = rec_idx - delta
        if j < 0:
            break
        prev = records[j]
        if prev.get("session") != sess:
            break
        decay = rho ** delta
        for w in prev.get("tk") or ():
            st = stem_fn(w)
            if st and decay > weights.get(st, 0.0):
                weights[st] = decay
    return weights


def resolve_action_anaphor(
    records: Sequence[dict],
    rec: dict,
    focused_clause: str,
    question: str,
    owner: str,
) -> str:
    """Resolve a bare action anaphor (`did it`, `do it`) from same-session antecedents.

    Implements Centering / backward-looking center binding (Grosz et al. 1995)
    for `What did X do ...` queries when the retrieved turn uses anaphoric `it`.
    """
    if not focused_clause or not _ACTION_ANAPHOR_RE.search(focused_clause):
        return focused_clause
    lowq = (question or "").lower()
    if not re.match(r"^\s*what\s+(?:did|do|does)\b", lowq):
        return focused_clause
    try:
        idx = records.index(rec)
    except ValueError:
        return focused_clause
    sess = rec.get("session")
    for delta in range(1, 5):
        j = idx - delta
        if j < 0:
            break
        prev = records[j]
        if prev.get("session") != sess:
            break
        blob = " ".join(
            part for part in (prev.get("caption") or "", prev.get("text") or "") if part
        )
        m = _ANTE_ACTION_RE.search(blob)
        if m:
            ante = _GREETING_LEAD_RE.sub("", m.group(0)).strip(" .!?,;")
            if ante and ante.lower() not in focused_clause.lower():
                return f"{ante} — {focused_clause}"
        cap = (prev.get("caption") or "").strip()
        if cap:
            cap_clean = re.sub(
                r"^(?:a\s+)?(?:photo(?:graphy)?|picture|image)\s+of\s+",
                "",
                cap,
                flags=re.I,
            ).strip(" .!?,;")
            if cap_clean and cap_clean.lower() not in focused_clause.lower():
                return f"{cap_clean} — {focused_clause}"
    return focused_clause


_MATRIX_MENTAL_Q_RE = re.compile(
    r"^\s*what\s+(?:did|does|do|has|have)\s+\w+\s+(?:realize|notice|learn|think|say|believe|feel)\b",
    re.I,
)
_MATRIX_THAT_RE = re.compile(
    r"^[^.!?]{3,50}\b(?:realize|realizes|realized|realizing|notice|notices|noticed|"
    r"learn|learns|learned|think|thinks|thought|believe|believes|believed|feel|feels|felt)\s+that\s+(.+)$",
    re.I,
)
_HEDGE_LEAD_RE = re.compile(
    r"^(?:it['’]s\s+tough|btw,?\s*recently|thankfully|honestly|actually|well),?\s*[.!]?\s+",
    re.I,
)
_VOCATIVE_LEAD_RE = re.compile(r"^[A-Z][a-z]{1,15}[!,]\s+")
_NONRES_REL_RE = re.compile(r",\s+(?:which|who)\s+[^.!?]{8,}(?:\.|$)", re.I)


def distill_answer_core(ans_text: str, question: str) -> str:
    """Levelt (1989) Formulator syntactic core distillation for Cat 4 answers.

    1. Strips leading conversational vocatives (`Caroline!`) and hedges
       (`It's tough.`, `BTW, recently`) when a substantive main clause follows.
    2. Unwraps `X realized that <P>` into `<P>` for `What did X realize?`.
    3. Prunes trailing non-restrictive `, which ...` / `, who ...` clauses.
    4. Applies LIFG/Levelt syntactic argument projection (`spacy_wh_project`).
    """
    s = (ans_text or "").strip()
    if not s or len(s.split()) <= 5:
        return s
    # 0. Strip leading conversational vocative if substantive remainder exists
    s_no_voc = _VOCATIVE_LEAD_RE.sub("", s).strip()
    if s_no_voc and len(s_no_voc.split()) >= 4:
        s = s_no_voc
    # 1. Strip conversational hedge lead if substantive remainder exists,
    # preserving affective/evaluative stance (`Thankfully`) for reaction/feel queries.
    if not re.search(r"\b(?:reaction|feel|felt|feelings?)\b", question or "", re.I):
        s_no_hedge = _HEDGE_LEAD_RE.sub("", s).strip()
        if s_no_hedge and len(s_no_hedge.split()) >= 4:
            s = s_no_hedge
    # 2. Matrix complement unwrapping for mental-state questions
    if _MATRIX_MENTAL_Q_RE.match(question or ""):
        m_that = _MATRIX_THAT_RE.match(s)
        if m_that and len(m_that.group(1).split()) >= 3:
            s = m_that.group(1).strip()
    # 3. Trailing non-restrictive relative clause pruning
    s_no_rel = _NONRES_REL_RE.sub("", s).strip()
    if s_no_rel and len(s_no_rel.split()) >= 4:
        s = s_no_rel
    # 4. LIFG/Levelt syntactic argument projection
    from ravana.chat.dense_semantic import spacy_wh_project
    s = spacy_wh_project(question, s)
    return s
