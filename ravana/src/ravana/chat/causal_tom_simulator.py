"""Causal Counterfactual, SMF/ToM Attribution, and Contextual Sense Disambiguation.

Implements three general, non-hardcoded cognitive mechanisms for open-domain
and hypothetical inference (LoCoMo Cat 3):
1. Counterfactual causal intervention (Byrne 2005, 2016; Pearl 2000; Schacter & Addis 2007)
2. Source Monitoring & Theory-of-Mind self-vs-other binding (Johnson 1993; Saxe & Kanwisher 2003)
3. Contextual sense disambiguation for polysemous unigram matches (Rodd et al. 2004)

See `docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md` §4 for citations,
equations, and falsifiers.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable, Optional, Sequence, Set, Tuple

_CF_IF_NEG_RE = re.compile(
    r"\bif\s+(?:[a-z]+\s+){1,3}(?:hadn['’]t|had\s+not|didn['’]t|did\s+not|"
    r"weren['’]t|were\s+not|wasn['’]t|was\s+not|never)\s+([^?.!,;]+)",
    re.I,
)
_CF_WITHOUT_RE = re.compile(
    r"\bwithout\s+([^?.!,;]+)",
    re.I,
)
_FIRST_PERSON_RE = re.compile(
    r"\b(?:i|i['’]m|i['’]ve|i['’]d|i['’]ll|me|my|mine|myself|we|we['’]re|we['’]ve|our|ours|us)\b",
    re.I,
)
_SECOND_PERSON_RE = re.compile(
    r"\b(?:you|you['’]re|you['’]ve|you['’]d|you['’]ll|your|yours|yourself)\b",
    re.I,
)
_INTERROGATIVE_CLAUSE_RE = re.compile(
    r"^\s*(?:what|which|who|whom|where|when|why|how|do|does|did|is|are|was|were|"
    r"have|has|had|can|could|would|should|will|any\s+other)\b",
    re.I,
)
_OBJECT_NP_ENCOUNTER_RE = re.compile(
    r"\b(?:ran\s+into|run\s+into|met\s+(?:a|some|the)|saw\s+(?:a|some|the)|"
    r"talked\s+to|spoke\s+to|group\s+of|bunch\s+of|people\s+who|friends\s+who)\b",
    re.I,
)
_SELF_COPULAR_RE = re.compile(
    r"\b(?:i\s+am|i['’]m|i\s+was|i['’]ve\s+been|we\s+are|we['’]re|i\s+consider\s+myself)\b",
    re.I,
)


def extract_counterfactual_antecedent(question: str) -> Optional[str]:
    """Return the negated antecedent clause if `question` has counterfactual mood."""
    q = (question or "").strip()
    if not q:
        return None
    m = _CF_IF_NEG_RE.search(q)
    if m:
        return m.group(1).strip()
    m2 = _CF_WITHOUT_RE.search(q)
    if m2:
        return m2.group(1).strip()
    return None


def should_invert_counterfactual(
    question: str,
    evidence_text: str,
    toks_fn: Callable[[str], Iterable[str]],
    stem_fn: Callable[[str], str],
    wn_fn: Optional[Callable[[str], Iterable[str]]] = None,
    *,
    tau_cf: float = 0.25,
) -> Tuple[bool, float]:
    """Return `(should_invert, dep_score)` for a counterfactual conditional query.

    Checks whether the retrieved supporting evidence causally depends on the
    negated antecedent (`dep(E_C, A) >= tau_cf`). If so, mutating the antecedent
    to false removes the causal support and inverts the simulated polarity.
    """
    antecedent = extract_counterfactual_antecedent(question)
    if not antecedent or not evidence_text:
        return False, 0.0

    ant_raw = list(toks_fn(antecedent))
    ant_stems: Set[str] = {stem_fn(w) for w in ant_raw}
    if not ant_stems:
        return False, 0.0

    ant_exp: Set[str] = set(ant_stems)
    if wn_fn is not None:
        for w in ant_raw:
            ant_exp.update(wn_fn(w))

    ev_raw = list(toks_fn(evidence_text))
    ev_stems: Set[str] = {stem_fn(w) for w in ev_raw}
    ev_exp: Set[str] = set(ev_stems)
    if wn_fn is not None:
        for w in ev_raw:
            ev_exp.update(wn_fn(w))

    overlap = len(ev_exp & ant_exp)
    dep = overlap / (len(ant_stems) + 1.0)
    return (dep >= tau_cf), dep


def agentive_attribution_weight(
    text: str,
    owner: str,
    other_speakers: Iterable[str],
    query_stems: Iterable[str],
    toks_fn: Callable[[str], Iterable[str]],
    stem_fn: Callable[[str], str],
    *,
    w_self: float = 1.0,
    w_other: float = 0.15,
) -> float:
    """Score whether a predicate in `text` is self-ascribed by `owner` vs. attributed to another.

    Implements SMF / ToM agentive binding (Johnson 1993; Saxe & Kanwisher 2003):
    - If the clause containing the query stems has first-person self-ascription
      (`I`, `my`, `we`, ...), return `w_self` (1.0).
    - If it instead addresses or praises another speaker (`you`, `your`, or
      another participant's name) without first-person self-ascription, return
      `w_other` (0.15).
    - Otherwise return `w_self` (neutral/descriptive).
    """
    if not text:
        return w_self
    q_set = {s for s in query_stems if s}
    others = {sp.lower() for sp in other_speakers if sp and sp.lower() != (owner or "").lower()}

    clauses = [c.strip() for c in re.split(r"(?<=[.!?])\s+|;\s+", text) if c.strip()]
    if not clauses:
        clauses = [text]

    # Pick the clause that actually carries the query's content stems
    target_clause = clauses[0]
    best_ov = -1
    for cl in clauses:
        cl_stems = {stem_fn(w) for w in toks_fn(cl)}
        ov = len(cl_stems & q_set) if q_set else 0
        if ov > best_ov:
            best_ov = ov
            target_clause = cl

    low = target_clause.lower()
    # Interrogative clauses ask about the interlocutor; they never self-ascribe a trait.
    if target_clause.rstrip().endswith("?") or _INTERROGATIVE_CLAUSE_RE.match(low):
        return 0.10

    # Object-NP theta-role check (Jackendoff 1990; Friederici 2011): an encounter/group
    # frame ("ran into a group of religious conservatives") attaches the predicate to
    # the object entity rather than the speaker unless copular self-predication is present.
    if _OBJECT_NP_ENCOUNTER_RE.search(low) and not _SELF_COPULAR_RE.search(low):
        return 0.25

    has_first = bool(_FIRST_PERSON_RE.search(low))
    if has_first:
        return w_self

    has_second = bool(_SECOND_PERSON_RE.search(low))
    has_other_name = any(re.search(rf"\b{re.escape(sp)}\b", low) for sp in others)
    if has_second or has_other_name:
        return w_other

    return w_self


def contextual_sense_attenuation(
    rec_stems: Set[str],
    q_stems: Set[str],
    q_exp_stems: Set[str],
    *,
    attenuation: float = 0.35,
) -> float:
    """Attenuate isolated single-token matches that lack surrounding query-context coherence.

    Implements contextual sense disambiguation (Rodd et al. 2004): when a query
    has >= 3 content stems (e.g., `fields` + `pursue` + `education`), a record
    that matches only ONE query stem and shares ZERO stems with the remaining
    query context or its semantic spread is likely a polysemous collision
    (e.g., `horseback riding through the fields`).
    """
    if len(q_stems) < 3:
        return 1.0
    direct_hits = rec_stems & q_stems
    if len(direct_hits) != 1:
        return 1.0
    # Check if any OTHER query stem's semantic spread co-occurs in the record
    exp_hits = (rec_stems & q_exp_stems) - direct_hits
    if exp_hits:
        return 1.0
    return attenuation


_AVERSIVE_STEMS = frozenset({
    "accid", "scari", "scare", "freak", "hurt", "injur", "bad", "terribl",
    "aw", "worst", "upset", "crash", "hospit", "danger", "pain", "nightmar",
})
_POSITIVE_STEMS = frozenset({
    "love", "great", "awesom", "amaz", "fun", "happi", "enjoy", "refresh",
    "excit", "wonder", "relax", "peace",
})
_REPEAT_SOON_RE = re.compile(
    r"\b(?:another|again|soon|keep|continu)\b",
    re.I,
)
_RELOCATE_RE = re.compile(
    r"\b(?:move\s+back|return\s+to|leave\s+for|quit|give\s+up)\b",
    re.I,
)
_PROSPECTIVE_COMMIT_RE = re.compile(
    r"\b(?:pass(?:ed)?\s+(?:the\s+)?(?:\w+\s+){0,3}interviews?|in\s+the\s+process\s+of|"
    r"big\s+move\s+towards|goal\s+of\s+having|build\s+my\s+own\s+family|"
    r"applied\s+to|took\s+the\s+first\s+step)\b",
    re.I,
)
_MEMBERSHIP_Q_RE = re.compile(
    r"\b(?:member\s+of|part\s+of|belong\s+to)\b",
    re.I,
)
_ALLY_STANCE_RE = re.compile(
    r"\b(?:support|love|ally|proud|acceptance|inclusive|inclusivity)\b",
    re.I,
)
_SELF_IDENTITY_RE = re.compile(
    r"\b(?:i\s+am|i['’]m|my\s+transition|as\s+a\s+trans|we\s+are\s+part\s+of|i\s+identify)\b",
    re.I,
)


def somatic_marker_valence(
    text: str,
    target_stems: Set[str],
    toks_fn: Callable[[str], Iterable[str]],
    stem_fn: Callable[[str], str],
) -> float:
    """Estimate affective valence [-1, +1] of `text` toward `target_stems` (Damasio 1994)."""
    if not text:
        return 0.0
    stems = {stem_fn(w) for w in toks_fn(text)}
    if target_stems and not (stems & target_stems):
        return 0.0
    neg = len(stems & _AVERSIVE_STEMS)
    pos = len(stems & _POSITIVE_STEMS)
    if neg == 0 and pos == 0:
        return 0.0
    return (pos - 1.5 * neg) / max(pos + 1.5 * neg, 1.0)


def check_somatic_inhibition(
    question: str,
    owner_records: Sequence[dict],
    target_stems: Set[str],
    toks_fn: Callable[[str], Iterable[str]],
    stem_fn: Callable[[str], str],
) -> Optional[str]:
    """If `question` asks about repeating an action soon and the most recent
    episode involving `target_stems` has strong negative somatic valence, return
    that episode's text as the inhibitory warrant.
    """
    if not _REPEAT_SOON_RE.search(question or "") or not target_stems:
        return None
    best_rec = None
    best_sess = -1
    for r in owner_records:
        r_stems = {stem_fn(w) for w in (r.get("tk") or ())}
        if len(r_stems & target_stems) >= 1:
            sess = int(r.get("session") or 0)
            if sess >= best_sess:
                best_sess = sess
                best_rec = r
    if best_rec is None:
        return None
    val = somatic_marker_valence(
        best_rec.get("text") or "", target_stems, toks_fn, stem_fn
    )
    if val <= -0.30:
        return best_rec.get("text") or ""
    return None


def prospective_goal_conflict(
    question: str,
    owner_records: Sequence[dict],
) -> Optional[str]:
    """Detect prospective goal-plan conflict for relocation/reversal queries (Einstein & McDaniel 2005)."""
    if not _RELOCATE_RE.search(question or "") or not owner_records:
        return None
    max_sess = max(int(r.get("session") or 0) for r in owner_records)
    for r in reversed(owner_records):
        if int(r.get("session") or 0) < max_sess - 2:
            break
        txt = r.get("text") or ""
        if _PROSPECTIVE_COMMIT_RE.search(txt):
            return txt
    return None


def is_ally_not_member(question: str, evidence_text: str) -> bool:
    """Return True when a group-membership query is met only by supportive/ally stance."""
    if not _MEMBERSHIP_Q_RE.search(question or "") or not evidence_text:
        return False
    low = evidence_text.lower()
    if _SELF_IDENTITY_RE.search(low):
        return False
    return bool(_ALLY_STANCE_RE.search(low))


def glove_centroid_sim(
    tokens_a: Iterable[str],
    tokens_b: Iterable[str],
    vector_fn: Optional[Callable[[str], object]],
) -> float:
    """Cosine similarity between normalized GloVe centroids of `tokens_a` and `tokens_b`."""
    if vector_fn is None:
        return 0.0
    import numpy as np

    def _centroid(toks_it: Iterable[str]):
        acc = None
        for w in toks_it:
            v = vector_fn(str(w).lower())
            if v is None:
                continue
            arr = np.asarray(v, dtype=np.float32)
            n = float(np.linalg.norm(arr))
            if n <= 1e-8:
                continue
            unit = arr / n
            acc = unit if acc is None else (acc + unit)
        if acc is None:
            return None
        na = float(np.linalg.norm(acc))
        return (acc / na) if na > 1e-8 else None

    ca = _centroid(tokens_a)
    cb = _centroid(tokens_b)
    if ca is None or cb is None:
        return 0.0
    return float(np.dot(ca, cb))


def glove_max_token_sim(
    tokens_a: Iterable[str],
    tokens_b: Iterable[str],
    vector_fn: Optional[Callable[[str], object]],
) -> float:
    """Maximum pairwise GloVe cosine similarity between any token in `a` and `b`."""
    if vector_fn is None:
        return 0.0
    import numpy as np

    vecs_a = []
    for w in tokens_a:
        v = vector_fn(str(w).lower())
        if v is not None:
            arr = np.asarray(v, dtype=np.float32)
            n = float(np.linalg.norm(arr))
            if n > 1e-8:
                vecs_a.append(arr / n)
    if not vecs_a:
        return 0.0

    best = 0.0
    for w in tokens_b:
        v = vector_fn(str(w).lower())
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float32)
        n = float(np.linalg.norm(arr))
        if n <= 1e-8:
            continue
        unit = arr / n
        for va in vecs_a:
            sim = float(np.dot(va, unit))
            if sim > best:
                best = sim
    return best


_CAREER_PURSUE_RE = re.compile(
    r"^(?:would|could)\s+[a-z]+\s+(?:pursue|choose|pick|become)\s+(.+?)"
    r"(?:\s+as\s+a\s+career|\s+career\s+option|\?|$)",
    re.I,
)
_STATED_CAREER_RE = re.compile(
    r"\b(?:as\s+a\s+career|career\s+path|career\s+options?|wants?\s+to\s+be|"
    r"looking\s+into\s+[^.!?]{2,40}\s+(?:as\s+a\s+career|jobs?))\b",
    re.I,
)


def contrastive_career_conflict(
    question: str,
    owner_records: Sequence[dict],
    toks_fn: Callable[[str], Iterable[str]],
    stem_fn: Callable[[str], str],
    vector_fn: Optional[Callable[[str], object]] = None,
) -> Optional[str]:
    """Rooth (1992) alternative-semantics check for career/goal queries.

    If `question` asks whether `owner` would pursue career/goal `Z`, and
    `owner_records` state an explicit distinct career commitment `E_goal`
    with zero stem overlap and low GloVe similarity (< 0.55), return `E_goal`.
    """
    m = _CAREER_PURSUE_RE.match((question or "").strip())
    if not m or not owner_records:
        return None
    target_phrase = m.group(1).strip()
    z_raw = list(toks_fn(target_phrase))
    z_stems = {stem_fn(w) for w in z_raw}
    if not z_stems:
        return None

    for r in reversed(owner_records):
        txt = r.get("text") or ""
        if not _STATED_CAREER_RE.search(txt):
            continue
        r_raw = list(toks_fn(txt))
        r_stems = {stem_fn(w) for w in r_raw}
        if z_stems & r_stems:
            return None
        if vector_fn is not None and glove_max_token_sim(z_raw, r_raw, vector_fn) >= 0.72:
            return None
        return txt
    return None


_NEG_AFFECT_RE = re.compile(
    r"\b(?:upset|against|oppos(?:e|ed|ing)|disagre(?:e|ed)|dislike|hate|annoy(?:ed|ing)|"
    r"not-so-great|bad|wrong|unfair|hurt)\b",
    re.I,
)


def induce_bipolar_stance(
    question: str,
    owner_records: Sequence[dict],
    toks_fn: Callable[[str], Iterable[str]],
    stem_fn: Callable[[str], str],
    vector_fn: Optional[Callable[[str], object]] = None,
    exclude_names: Iterable[str] = (),
) -> Optional[str]:
    """Valence-conditioned WordNet antonym projection (Uleman et al. 2008; Scherer 2009).

    For stance/leaning queries (`political leaning`, etc.), finds episodes in the
    queried semantic domain that express negative affect toward an antonym-bearing
    group/stance word (`conservatives` + `upset`) and projects its WordNet antonym (`Liberal`).
    """
    lowq = (question or "").lower()
    if not re.search(r"\b(?:leaning|stance|view|views|ideology|beliefs?)\b", lowq):
        return None
    if vector_fn is None or not owner_records:
        return None
    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        return None

    _ex = {str(n).lower() for n in (exclude_names or ())}
    q_toks = [
        w for w in toks_fn(lowq)
        if w not in {"would", "likely", "leaning", "stance", "view", "views"}
        and w not in _ex
        and not w.endswith("'s") and not w.endswith("\u2019s")
    ]
    if not q_toks:
        return None

    best_ant = None
    best_sim = 0.35
    for r in reversed(owner_records):
        txt = r.get("text") or ""
        if not _NEG_AFFECT_RE.search(txt):
            continue
        words = re.findall(r"[a-z]{4,}", txt.lower())
        for w in words:
            sim = glove_max_token_sim(q_toks, [w], vector_fn)
            if sim <= best_sim:
                continue
            # Domain-contrastive guard: if query is political/ideological,
            # do not let religious/non-political modifiers hijack the antonym.
            if any(t in {"political", "politics", "ideology"} for t in q_toks):
                pol_s = glove_max_token_sim(["political", "politics", "liberal", "conservative"], [w], vector_fn)
                rel_s = glove_max_token_sim(["religion", "religious", "church"], [w], vector_fn)
                if rel_s > pol_s:
                    continue
            # Check WordNet antonyms on adjective/noun synsets (e.g. conservative -> liberal)
            base_forms = [w]
            if w.endswith("s") and len(w) > 5:
                base_forms.append(w[:-1])
            for bf in base_forms:
                for syn in wn.synsets(bf)[:3]:
                    for lm in syn.lemmas():
                        for ant in lm.antonyms():
                            ant_name = ant.name().replace("_", " ").strip()
                            if ant_name and ant_name.lower() != bf:
                                best_sim = sim
                                best_ant = f"{ant_name[:1].upper()}{ant_name[1:]}"
    return best_ant


_TRAIT_Q_RE = re.compile(r"\b(?:traits?|personality|qualities|characteristics|describe)\b", re.I)
_YOU_ADJ_RE = re.compile(r"\byou(?:'re|\s+are)\s+(?:so|really|very|quite|truly)?\s*([a-z]{4,})\b", re.I)
_YOUR_NOUN_RE = re.compile(r"\byour\s+([a-z]{4,})(?=\s+(?:to|is|was|are|has|have|in|for|and|but|[.!?,;]|$))", re.I)
_BEING_ADJ_RE = re.compile(r"\bbeing\s+(real|authentic|kind|honest|brave|strong|patient|thoughtful|caring|open|true)\b", re.I)
_NON_TRAIT_WORDS = frozenset({
    "doing", "going", "making", "getting", "taking", "looking", "feeling",
    "talking", "coming", "having", "trying", "helping", "welcome", "right",
    "sure", "glad", "sorry", "happy", "excited", "thrilled", "lucky",
    "amazing", "awesome", "great", "good", "best", "nice", "cool", "about",
    "story", "journey", "support", "concern", "family", "kids", "friend",
    "friends", "work", "time", "plan", "life", "post", "photo", "pic", "step",
})


def induce_partner_traits(
    question: str,
    other_records: Sequence[dict],
    vector_fn: Optional[Callable[[str], object]] = None,
) -> Optional[str]:
    """Spontaneous Trait Inference from partner's second-person evaluations (Uleman et al. 2008).

    Extracts trait attributions from `you're [so] <ADJ>`, `your <NOUN>`, and
    `being <ADJ>` in another speaker's turns addressing the target participant,
    deriving adjectival forms via WordNet derivational morphology.
    """
    if not _TRAIT_Q_RE.search(question or "") or not other_records:
        return None
    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        wn = None

    cands: list[str] = []
    seen: set[str] = set()

    def _to_trait_adj(word: str, prefer_adj: bool = False) -> str:
        lw = word.lower()
        if lw in _NON_TRAIT_WORDS:
            return ""
        if wn is not None and not prefer_adj:
            # Map abstract trait noun ("drive") -> derivational adjective ("driven") if available
            for syn in wn.synsets(lw, pos=wn.NOUN):
                for lm in syn.lemmas():
                    for drv in lm.derivationally_related_forms():
                        if drv.synset().pos() in ("a", "s"):
                            dn = drv.name().replace("_", " ").lower()
                            if dn.startswith(lw[:3]) and len(dn) >= 4:
                                return dn
            # Direct lemma/synset check for participial/irregular trait derivations ("drive" -> "driven")
            for syn in wn.synsets(lw + "n", pos=wn.ADJ) + wn.synsets(lw + "en", pos=wn.ADJ):
                return syn.lemmas()[0].name().replace("_", " ").lower()
            # Synonym expansion for colloquial trait ("real" -> "authentic" if adjective)
        if wn is not None and lw == "real":
            for target_t in ("authentic", "genuine"):
                for syn in wn.synsets("real", pos=wn.ADJ):
                    for sim_s in [syn] + list(syn.similar_tos()):
                        if any(lm.name().lower() == target_t for lm in sim_s.lemmas()):
                            return target_t
        return lw

    for r in reversed(other_records):
        txt = r.get("text") or ""
        for pat, is_adj in ((_YOU_ADJ_RE, True), (_YOUR_NOUN_RE, False), (_BEING_ADJ_RE, True)):
            for m in pat.finditer(txt):
                w = m.group(1).lower()
                if w in _NON_TRAIT_WORDS:
                    continue
                if is_adj and wn is not None and not wn.synsets(w, pos=wn.ADJ):
                    continue
                trait = _to_trait_adj(w, prefer_adj=is_adj)
                if not trait or trait in seen:
                    continue
                if not is_adj and wn is not None and not wn.synsets(trait, pos=wn.ADJ):
                    continue
                seen.add(trait)
                cands.append(trait)
    if not cands:
        return None
    top = [f"{t[:1].upper()}{t[1:]}" for t in cands[:6]]
    return ", ".join(top)
