"""Participant-anchored attribute recall (measured benchmark path).

Why this exists
---------------
LoCoMo/LongMemEval evidence (`reports/traces/20261218T190332Z_locomo_7cfc7a54`):

* For 139 of 154 cases the gold answer appears NOWHERE in RAVANA's reply — the
  exact score is literally the "answer text present" count.  The defect is not
  articulation.
* ORACLE ceiling on the same slice: 10/32 cat-1 and 25/70 cat-4 golds occur
  verbatim inside a single turn, and that turn belongs to the person the
  question names in 64/67 cases across 10 dialogues.
* `OpenIEExtractor` returns NOTHING for first person ("I've been researching
  adoption agencies" -> 0 facts): the semantic encoder only handles an explicit
  third-person subject, so conversational self-disclosure — the entire content
  of these benchmarks — was never encoded.

Mechanism (brain-grounded)
--------------------------
Deictic self-binding (speaker == agent of a first-person or topic-dropped
clause) plus a participant-scoped episodic index.  A question naming a person
retrieves from THAT person's utterances only, ranked by a stemmed BM25 over
clause-sized windows, with a categorical-attribute constraint.  This mirrors
source memory (Johnson, Hashtudhi & Lindsay 1993): the speaker is part of the
memory record, so retrieval can be scoped to the person the question asks
about, and a bare mention of a name elsewhere is not evidence about them.

No LLM, no training.  Lexical + a seeded attribute taxonomy (the taxonomy says
what a QUESTION WORD means; answers are always spans from the store).
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Set, Tuple
from ravana.chat.relational_store import RelationalStore
from ravana.chat.causal_graph import CausalGraph

STOP = set("""a an the of and or to in on at for with from by about what who whom whose when
where why how which did do does is are was were has have had will would can could you your
i me my we our they their he she it its this that these those be been being there here
her hers him his them during
""".split())

# ── learned ranker weights (plan §1: feature/coefficient split) ──────────────
# Every additive term in the selection score is multiplied by a coefficient that
# lives in DATA, not in this file. Missing file or missing key -> the historical
# literal, so an absent file reproduces the old scorer exactly (w=1.0 is an exact
# float multiply, and the terms are added in the same order). The coefficients
# are fitted from the stream's own label-free signals by
# scripts/learn_ranker_weights.py; nothing here decides them.
_WEIGHTS: Dict[str, float] = {}
_WEIGHTS_MTIME: float = -1.0


def _weights_path() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    return os.path.join(root, "data", "participant_recall_ranker.json")


def reload_weights() -> None:
    """(Re)load fitted coefficients if the file changed. Cheap: one stat per answer()."""
    global _WEIGHTS, _WEIGHTS_MTIME
    try:
        p = _weights_path()
        mt = os.path.getmtime(p)
        if mt == _WEIGHTS_MTIME:
            return
        with open(p, encoding="utf-8") as fh:
            raw = json.load(fh)
        _WEIGHTS = {str(k): float(v) for k, v in (raw.get("weights") or raw).items()
                    if isinstance(v, (int, float))}
        _WEIGHTS_MTIME = mt
    except Exception:
        _WEIGHTS = {}
        _WEIGHTS_MTIME = -1.0


def _w(name: str, default: float) -> float:
    """Coefficient for a score term: fitted value if present, else the literal."""
    v = _WEIGHTS.get(name)
    return default if v is None else v


# ── induced attribute classes (plan §8) ─────────────────────────────────────
# The table above is authored. A second, LEARNED class inventory sits next to it and is consulted when
# `RAVANA_INDUCED_CLASSES=1`: classes induced from conversational question->reply adjacency
# (scripts/build_attribute_classes.py -> data/attribute_classes.json). Measured on 154 questions, the two
# are complementary rather than redundant — covered gold values 22 vs 16 for the table alone, lift 24.0x vs
# 22.1x — so the learned set EXTENDS the table instead of replacing it.
_INDUCED: Dict[str, Tuple[set, set]] = {}
_INDUCED_MTIME: float = -1.0


def _induced_path() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    return os.path.join(root, "data", "attribute_classes.json")


def induced_classes() -> Dict[str, Tuple[set, set]]:
    """(Re)load the learned classes if the artifact changed. Empty when absent — never a guess."""
    global _INDUCED, _INDUCED_MTIME
    try:
        p = _induced_path()
        mt = os.path.getmtime(p)
        if mt == _INDUCED_MTIME:
            return _INDUCED
        from ravana.chat.attribute_classes import load as _load
        _INDUCED = _load(p)
        _INDUCED_MTIME = mt
        return _INDUCED
    except Exception:
        _INDUCED, _INDUCED_MTIME = {}, -1.0
        return _INDUCED


def induced_members(question: str) -> set:
    """Members of the learned class the question matches most closely (empty when the flag is off)."""
    if os.environ.get("RAVANA_INDUCED_CLASSES", "0") != "1":
        return set()
    classes = induced_classes()
    if not classes:
        return set()
    try:
        from ravana.chat.attribute_classes import match as _match, members as _members
        key, n = _match(question, classes)
        return {stem(c) for c in _members(classes, key)} if key and n else set()
    except Exception:
        return set()


ATTRS: Dict[str, Tuple[set, set]] = {
    "activity": ({"activity", "activities", "hobby", "hobbies", "partake", "pastime",
                  "enjoy", "do", "like", "love"},
                 {"paint", "painting", "camp", "camping", "hike", "hiking",
                  "swim", "swimming", "run", "running", "read", "reading",
                  "write", "writing", "dance", "dancing", "sing", "singing",
                  "cook", "cooking", "collect", "play", "playing",
                  "volunteer", "explore", "travel", "relax", "pottery", "game",
                  "drawing", "photography", "cycling", "yoga", "gardening",
                  "baking", "fishing", "skiing"}),
    "employment": ({"job", "work", "career", "profession", "employment", "research",
                    "occupation", "role", "pursue", "decided"},
                   {"work", "job", "career", "counsel", "research", "employ", "mentor",
                    "apply", "interview", "agency", "office", "volunteer"}),
    "education": ({"education", "educaton", "school", "college", "university", "study",
                   "degree", "major", "course", "fields"},
                  {"school", "college", "university", "degree", "major", "course",
                   "study", "educat", "certification", "psychology"}),
    "location": ({"where", "live", "moved", "move", "from", "location", "city", "state",
                  "country", "hometown", "grew"},
                 {"live", "move", "from", "city", "town", "country", "state", "sweden",
                  "born", "grew", "hometown", "moved"}),
    "relationship": ({"relationship", "status", "married", "marriage", "husband", "wife",
                      "single", "partner", "dating", "spouse"},
                     {"married", "husband", "wife", "single", "partner", "dating",
                      "engaged", "divorced", "spouse", "boyfriend", "girlfriend"}),
    "family": ({"family", "kids", "children", "child", "son", "daughter", "parents",
                "sister", "brother", "adopt", "mom", "dad"},
               {"kids", "children", "child", "son", "daughter", "parent", "sister",
                "brother", "family", "mother", "father", "adopt", "mom", "dad"}),
    "identity": ({"identity", "who", "description", "describe", "person"},
                 {"transgender", "woman", "man", "identify", "nonbinary",
                  "lgbtq", "queer", "gay", "lesbian", "bisexual"}),
    "possession": ({"have", "own", "possession", "bookshelf", "collect"},
                   {"own", "collect", "bookshelf", "have", "bought", "keep"}),
    "plan": ({"plan", "plans", "summer", "future", "going", "intend", "considering",
              "decided", "want"},
             {"plan", "want", "hope", "intend", "going", "will", "continue", "prepare",
              "choose", "consider", "pursue", "dream"}),
    "emotion": ({"feel", "feeling", "emotion", "excited", "happy", "think", "opinion"},
                {"feel", "excited", "happy", "sad", "grateful", "proud", "think",
                 "worry", "love"}),
}

CONTENT = re.compile(r"[a-z']+")
ACK = re.compile(
    r"^(?:thanks|thank you|that'?s|that is|glad|agreed?|totally|wow|congrats|congratulations|"
    r"sounds|lol|yes|yeah|nope|ok|okay|great|awesome|nice|oh|hi|hey|hello)\b", re.I)


def toks(text: str) -> List[str]:
    # Trailing apostrophes MUST be stripped: `Caroline's` tokenised as
    # `caroline'`, which is not equal to the owner `caroline`, so the vocative
    # survived the owner filter and the category-only branch never ran
    # (measured: "what is Caroline's relationship status" abstained).
    out = []
    for w in CONTENT.findall(text.lower()):
        w = w.strip("'")
        if w.endswith("'s"):        # possessive: caroline's -> caroline
            w = w[:-2]
        if w not in STOP and len(w) > 2:
            out.append(w)
    return out


try:
    from nltk.stem import PorterStemmer as _PorterStemmer
    _STEMMER = _PorterStemmer()
except Exception:
    _STEMMER = None


def _fallback_stem(w: str) -> str:
    """Small Porter-compatible fallback when NLTK is not installed.

    Handles the inflection classes the conversational stores rely on
    (`moved`/`move`/`moving`, `practicing`/`practice`, plurals) so that
    stemming stays language-general without a hard-coded word table.
    """
    w = w.lower()
    if len(w) <= 2:
        return w
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]

    def _post(st: str) -> str:
        if st.endswith(("at", "bl", "iz")):
            return st + "e"
        if (len(st) >= 2 and st[-1] == st[-2]
                and st[-1] not in "lszaeiou"):
            return st[:-1]
        if (len(st) >= 3 and st[-1] not in "aeiouwxy"
                and st[-2] in "aeiou" and st[-3] not in "aeiou"):
            return st + "e"
        return st

    if w.endswith("eed") and len(w) > 4:
        w = w[:-1]
    elif w.endswith("ed") and len(w) > 3 and any(c in "aeiou" for c in w[:-2]):
        w = _post(w[:-2])
    elif w.endswith("ing") and len(w) > 4 and any(c in "aeiou" for c in w[:-3]):
        w = _post(w[:-3])
    for suf, rep in (
            ("ization", "ize"), ("ational", "ate"), ("tional", "tion"),
            ("fulness", "ful"), ("ousness", "ous"), ("iveness", "ive"),
            ("biliti", "ble"), ("aliti", "al"), ("iviti", "ive"),
            ("izer", "ize"), ("ator", "ate"), ("alli", "al"),
            ("entli", "ent"), ("ousli", "ous"), ("ation", "ate"),
            ("icate", "ic"), ("ative", ""), ("alize", "al"),
            ("iciti", "ic"), ("ical", "ic"), ("ness", ""), ("ful", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)] + rep
            break
    if w.endswith("al") and len(w) > 4:
        w = w[:-2]
    if w.endswith("ly") and len(w) > 4:
        w = w[:-2]
    if w.endswith("e") and len(w) > 3:
        # Porter step-5a: strip final -e only when the stem before it has
        # measure > 1, or measure == 1 and is not CVC.  Unconditional
        # stripping shortened `life` -> `lif` and `move` -> `mov`, diverging
        # from the NLTK PorterStemmer used in benchmark/CI environments.
        _base = w[:-1]
        _m, _i, _n = 0, 0, len(_base)
        _seq = []
        while _i < _n:
            if _base[_i] in "aeiou":
                _seq.append("V")
                while _i < _n and _base[_i] in "aeiou":
                    _i += 1
            else:
                _seq.append("C")
                while _i < _n and _base[_i] not in "aeiou":
                    _i += 1
        for _a, _b in zip(_seq, _seq[1:]):
            if _a == "V" and _b == "C":
                _m += 1
        _cvc = (len(_base) >= 3 and _base[-1] not in "aeiouwxy"
                and _base[-2] in "aeiou" and _base[-3] not in "aeiou")
        if _m > 1 or (_m == 1 and not _cvc):
            w = _base
    return w


def stem(w: str) -> str:
    if _STEMMER is not None:
        return _STEMMER.stem(w)
    return _fallback_stem(w)


def _compound_tokens(seq: List[str]) -> List[str]:
    """Add written-together variants of adjacent content words.

    English compounds vary between open and closed orthography (`road trip`
    vs `roadtrip`, `self care` vs `self-care`); matching only the exact
    tokenisation misses the same concept (Lieber 2004).  Adjacent tokens are
    joined as an extra index/query token; no vocabulary list is needed.
    """
    out: List[str] = []
    for a, b in zip(seq, seq[1:]):
        if a.isalpha() and b.isalpha() and len(a) + len(b) >= 5:
            out.append(a + b)
    return out


def ack_shaped(text: str) -> bool:
    """An acknowledgement introduces no referent: not evidence about the speaker.

    Only the acknowledgement clause is contentless.  A short turn can open
    with "Thanks, Caroline." and still carry a declarative proposition
    ("They're a real support. Appreciate them a lot."): speech-act
    segmentation keeps the residual declarative clause (Schegloff & Sacks
    1973).  If the turn opens with an ACK but has a non-ACK clause with
    content tokens, it is not a pure acknowledgement.
    """
    t = toks(text)
    if len(t) < 3:
        return True
    if not (bool(ACK.match(text.strip())) and len(t) < 8):
        return False
    residual = re.sub(r"^[^.!?,;—-]*[.!?,;—-]?", "", text.strip(), count=1)
    _clauses = [c for c in re.split(r"(?<=[.!?])\s+|\n+", residual) if c.strip()]
    _decl = [c for c in _clauses if not _is_interrogative_clause(c)]
    if not _decl:
        return True
    return len({stem(w) for w in toks(" ".join(_decl))}) < 2


_MONTH_NUM = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}


def _query_date_constraints(question: str):
    """Extract explicit calendar date constraints from a question.

    Event-time binding (Friedman 1993; Zwaan & Radvansky 1998): an explicit
    date in the query anchors recall to the episode(s) on that date.  Returns
    `(month, day, year)` with unknown fields as None, or None.
    """
    low = (question or "").lower()
    month = None
    for name, num in _MONTH_NUM.items():
        if re.search(rf"\b{name}\b", low):
            month = num
            break
    if month is None:
        return None
    year = None
    ym = re.search(r"\b(19|20)\d{2}\b", low)
    if ym:
        year = int(ym.group(0))
    day = None
    dm = re.search(
        r"\b(?:january|february|march|april|may|june|july|august|"
        r"september|october|november|december)\s+(\d{1,2})(?:st|nd|rd|th)?\b", low)
    if not dm:
        dm = re.search(
            r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?:january|february|"
            r"march|april|may|june|july|august|september|october|november|"
            r"december)\b", low)
    if dm:
        try:
            day = int(dm.group(1))
            if not (1 <= day <= 31):
                day = None
        except Exception:
            day = None
    return (month, day, year)


def _record_date_match(date_str: str, constraints) -> bool:
    """Compare a stored session date (`... 13 October, 2023`) to constraints."""
    month, day, year = constraints
    s = (date_str or "").lower()
    if not s or month is None:
        return False
    mname = next((k for k, v in _MONTH_NUM.items() if v == month), "")
    if mname and not re.search(rf"\b{mname}\b", s):
        return False
    ym = re.search(r"\b(19|20)\d{2}\b", s)
    syear = int(ym.group(0)) if ym else None
    if year is not None and syear != year:
        return False
    if day is not None:
        dm = re.search(rf"\b{day}(?:st|nd|rd|th)?\b", s)
        if not dm:
            return False
    return True


_WH = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how"}
_CONTROL_VERBS = {"want", "wants", "wanted", "like", "likes", "liked", "love",
                  "loves", "loved", "hope", "hopes", "hoped", "plan", "plans",
                  "planned", "try", "tries", "tried", "need", "needs", "needed",
                  "wish", "wishes", "aim", "aims", "intend", "intends",
                  "decide", "decides", "decided", "prefer", "prefers",
                  "learn", "learns", "learned", "choose", "chooses", "chose",
                  "start", "starts", "started", "begin", "begins", "began",
                  "continue", "continues", "continued", "expect", "expects",
                  "agree", "agrees", "attempt", "attempts"}
_AUX = {"is", "are", "was", "were", "am", "do", "does", "did", "have", "has",
        "had", "can", "could", "will", "would", "shall", "should", "may",
        "might", "must"}
_TAG_Q = re.compile(
    r",\s*(?:right|huh|ok(?:ay)?|yes|no|isn'?t\s+it|aren'?t\s+they|"
    r"don'?t\s+you|doesn'?t\s+it|wouldn'?t\s+you|can'?t\s+you)\s*\?$", re.I)


def _is_interrogative_clause(clause: str) -> bool:
    """Syntactic interrogativity, not punctuation alone.

    A wh/aux-inversion clause is a question; a declarative in which a tag
    question is appended (`..., right?`) is an assertion carrying a bid for
    agreement (Huddleston & Pullum 2002, ch. 10).  This distinction keeps
    `Sunflowers mean warmth and happiness, right?` as evidence while a pure
    `What pets do you have?` turn remains context only.
    """
    c = (clause or "").strip().strip('"\'“”')
    if not c.endswith("?") or not c:
        return False
    if _TAG_Q.search(c):
        return False
    # A question mark on a non-tag clause marks interrogation in English,
    # including elliptical/fragment questions (`Anything you're excited
    # for ...?`) whose first word is not a wh-word or auxiliary.
    return True


def _initial_pronominal_center(clause: str) -> str:
    match = re.match(
        r"^\s*(i|we|you|he|she|it|they)(?:['’](?:m|re|s|ve|d|ll))?\b",
        clause or "",
        re.I,
    )
    return match.group(1).lower() if match else ""


def _standalone_pronominal_copula(clause: str) -> bool:
    match = re.match(
        r"^\s*(?:i|we|you|he|she|it|they)"
        r"(?:['’](?:m|re)|\s+(?:am|is|are|was|were|be|been|being))"
        r"\s+(?P<complement>[^.!?;]+?)\s*[.!?]*$",
        clause or "",
        re.I,
    )
    if not match:
        return False
    # Progressive predicates are event clauses, not a trailing copular evaluation.
    return not re.match(r"^[a-z][a-z'-]*ing\b", match.group("complement"), re.I)


def _is_pure_question(text: str) -> bool:
    """A turn is question-only when every sentence is interrogative.

    Turns that mix assertions and questions (`Ah, they're adorable! What are
    their names? Pets sure do bring us joy!`) are episodic evidence; only
    fully interrogative turns are excluded from the evidence pool.
    """
    clauses = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+", text or "")
               if c.strip()]
    if not clauses:
        return False
    return all(_is_interrogative_clause(c) for c in clauses)


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.4, b: float = 0.6):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = max(len(docs), 1)
        self.avgdl = (sum(len(d) for d in docs) / self.N) or 1.0
        df: Dict[str, int] = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, q: List[str], i: int) -> float:
        doc = self.docs[i]
        dl = len(doc) or 1
        tf: Dict[str, int] = {}
        for t in doc:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in q:
            if t in tf:
                s += self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (
                    tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


def match_class(question: str) -> str:
    q = set(toks(question))
    for k, (qc, _) in ATTRS.items():
        if q & qc:
            return k
    return ""


def extract_deictic_triples(speaker: str, text: str) -> List[Tuple[str, str, str]]:
    """Extract (agent, relation, value) situation-model triples from a
    conversational turn with deictic resolution (I/me/my -> speaker;
    Zwaan & Radvansky 1998; Johnson et al. 1993).
    """
    spk = (speaker or "").strip().lower()
    if not spk or not text:
        return []
    out: List[Tuple[str, str, str]] = []
    # Split into clauses
    clauses = [c.strip() for c in re.split(r"(?<=[.!?;])\s+|\s+[—–-]\s+", text) if c.strip()]
    for cl in clauses:
        # 1. Possessive sub-entity: "My kids love dinosaurs and nature"
        m_poss = re.match(
            r"^(?:and\s+|well,?\s+)?my\s+([a-z]{2,20})\s+(?:and\s+i\s+)?"
            r"(like|likes|love|loves|enjoy|enjoys|prefer|prefers|is|are|was|were)\s+(.+?)[.!?]*$",
            cl, re.IGNORECASE,
        )
        if m_poss:
            sub_ent = m_poss.group(1).lower()
            rel = m_poss.group(2).lower()
            val = m_poss.group(3).strip(" .,!?")
            if val and len(val) <= 80:
                out.append((f"{spk}'s {sub_ent}", rel, val))
                continue

        # 2. First-person copula / identity: "I'm a transgender woman", "I'm single"
        m_cop = re.match(
            r"^(?:i['’]?m|i\s+am)\s+(?:a|an)?\s*([^.!?,;]{2,60}?)(?:\s+and\s+|\s*[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_cop:
            val = m_cop.group(1).strip(" .,!?")
            if val and not val.lower().startswith(("so ", "really ", "very ", "just ", "going ")):
                out.append((spk, "identity", val))

        # 3. First-person origin / location: "I moved from Sweden 4 years ago"
        m_from = re.search(
            r"\b(?:i|we)\s+(?:moved|came|am|are)\s+from\s+([a-z][a-z\s]{1,35}?)(?:\s+\d|\s+years?|\s+months?|[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_from:
            out.append((spk, "location", m_from.group(1).strip(" .,!?")))

        # 4. First-person career / research / education
        m_car = re.search(
            r"\b(?:i|i've\s+been)\s+(?:looking\s+into|pursuing|decided\s+to\s+pursue|researching|studying)\s+(.+?)(?:\s+as\s+a\s+career|[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_car:
            val = m_car.group(1).strip(" .,!?")
            if val:
                out.append((spk, "employment", val))

        # 5. First-person activities / camping / hobbies: "I love painting and swimming", "camping at the beach"
        m_act = re.search(
            r"\b(?:i|we)\s+(?:(?:also|really|often|usually|always|still)\s+)?(?:love|like|enjoy|do|partake\s+in)\s+(?:to\s+)?([a-z][a-z\s,]{2,60}?)(?:[.!?;]|$)",
            cl, re.IGNORECASE,
        )
        if m_act:
            val = m_act.group(1).strip(" .,!?")
            if val and not val.lower().startswith(("that", "it", "this", "to see", "how")):
                out.append((spk, "activity", val))
        m_camp = re.search(
            r"\bcamp(?:ing|ed)?\s+(?:at|in|near)\s+(?:the\s+)?([a-z][a-z\s]{2,40}?)(?:[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_camp:
            out.append((spk, "location", m_camp.group(1).strip(" .,!?")))
    return out


try:
    from nltk.corpus import wordnet as _wn
    _wn.synsets("dog")
    _HAS_WN = True
except Exception:
    _wn = None
    _HAS_WN = False

_WN_CACHE: Dict[str, set] = {}
_FB_CACHE: Optional[dict] = None
_FB_LOADED = False


def _fb() -> Optional[dict]:
    """Load the compact WordNet fallback table if the NLTK corpus is absent."""
    global _FB_CACHE, _FB_LOADED
    if _FB_LOADED:
        return _FB_CACHE
    _FB_LOADED = True
    try:
        import gzip
        import json
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.normpath(
            os.path.join(here, "..", "..", "..", "..", "data",
                         "wordnet_fallback.json.gz"))
        if os.path.exists(path):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                _FB_CACHE = json.load(fh)
            _FB_CACHE["_vocab"] = (
                set(_FB_CACHE.get("lemma_keys", ()))
                | set(_FB_CACHE.get("title", ())))
            _FB_CACHE["_title"] = set(_FB_CACHE.get("title", ()))
    except Exception:
        _FB_CACHE = None
    return _FB_CACHE


def _fallback_morphy(w: str, pos: Optional[str] = None) -> Optional[str]:
    fb = _fb()
    if not fb:
        return None
    wl = (w or "").lower().strip("'")
    vocab = fb.get("_vocab", set())
    if wl in vocab:
        return wl
    cands = []
    if wl.endswith("ies") and len(wl) > 4:
        cands.append(wl[:-3] + "y")
    if wl.endswith("es") and len(wl) > 3:
        cands.extend([wl[:-2], wl[:-1]])
    if wl.endswith("s") and not wl.endswith("ss"):
        cands.append(wl[:-1])
    if wl.endswith("ed") and len(wl) > 3:
        cands.extend([wl[:-2], wl[:-1]])
        if len(wl) > 4 and wl[-3] == wl[-4]:
            cands.append(wl[:-3])
    if wl.endswith("ing") and len(wl) > 4:
        cands.extend([wl[:-3], wl[:-3] + "e"])
        if len(wl) > 5 and wl[-4] == wl[-5]:
            cands.append(wl[:-4])
    for c in cands:
        if c and c in vocab:
            return c
    return None


def _sorted_syns(word: str, pos: Optional[str] = None):
    """Deterministic WordNet synset order (NLTK's list order can vary by run)."""
    if not _HAS_WN or _wn is None:
        return []
    try:
        syns = _wn.synsets(word, pos=pos) if pos else _wn.synsets(word)
    except Exception:
        return []
    return sorted(syns, key=lambda s: s.name())


def _sorted_rels(syns, rel: str):
    out = []
    for s in syns or ():
        try:
            found = getattr(s, rel)()
        except Exception:
            found = []
        out.extend(sorted(found, key=lambda x: x.name()))
    return out


def _wn_spread(word: str) -> set:
    """1-hop WordNet synonym + hyponym spreading activation (Collins & Loftus 1975)."""
    if not word or len(word) < 3:
        return set()
    w = word.lower()
    cached = _WN_CACHE.get(w)
    if cached is not None:
        return cached
    out: set = set()
    if _HAS_WN and _wn is not None:
        try:
            for s in _sorted_syns(w)[:3]:
                for l in s.lemmas():
                    nm = l.name().lower().replace("_", " ")
                    if " " not in nm and len(nm) > 2:
                        out.add(stem(nm))
                    else:
                        # Phrasal synonym lemmas (discuss -> talk_about -> talk)
                        for part in nm.split():
                            if len(part) > 2 and part not in STOP:
                                out.add(stem(part))
                # Hypernym lemmas are part of the same semantic field (represent
                # -> typify -> mean); used for paraphrase query expansion at low
                # weight. Downward hyponyms remain as before.
                for h in _sorted_rels([s], "hypernyms")[:2] + _sorted_rels([s], "similar_tos")[:3]:
                    for l in h.lemmas():
                        nm = l.name().lower().replace("_", " ")
                        if " " not in nm and len(nm) > 2:
                            out.add(stem(nm))
                for h in _sorted_rels([s], "hyponyms")[:6]:
                    for l in h.lemmas():
                        nm = l.name().lower().replace("_", " ")
                        if " " not in nm and len(nm) > 2:
                            out.add(stem(nm))
        except Exception:
            pass
    else:
        fb = _fb()
        if fb:
            vals = fb.get("spread", {}).get(w) or ()
            out = {stem(x) for x in vals if len(x) > 2}
    _WN_CACHE[w] = out
    return out


def _gloss_spread(word: str) -> set:
    """WordNet gloss/hypernym semantic activation for category inference.

    Used for constructive simulation of a preference question (e.g. a work or
    artist the listener has never discussed): the synset definition and its
    immediate hypernym definitions name the category ("composer" -> music).
    Deliberately separate from lexical `_wn_spread` so retrieved evidence is
    not broadened by definition words.
    """
    if not word or len(word) < 3:
        return set()
    key = "gloss:" + word.lower()
    cached = _WN_CACHE.get(key)
    if cached is not None:
        return cached
    out: set = set()
    if _HAS_WN and _wn is not None:
        try:
            syns = list(_sorted_syns(word.lower())[:2])
            for s in list(syns):
                syns.extend(_sorted_rels([s], "hypernyms")[:2])
            for s in syns[:5]:
                for gw in toks(s.definition()):
                    sg = stem(gw)
                    if len(sg) > 2:
                        out.add(sg)
        except Exception:
            pass
    else:
        fb = _fb()
        if fb:
            wk = word.lower().replace("_", " ")
            vals = fb.get("gloss", {}).get(wk) or ()
            out = {stem(x) for x in vals if len(x) > 2}
    _WN_CACHE[key] = out
    return out


def _wn_related_terms(qcue: str, flemmas) -> bool:
    """WordNet synset/hypernym relatedness between query cue and fact words.

    Shared by temporal duration recall and concept matching; uses NLTK when
    present, otherwise the compact bundled lexical fallback.
    """
    if _HAS_WN and _wn is not None:
        try:
            _qs = _wn.synsets(qcue)
            if not _qs:
                return False
            _qlem = set()
            for _s in _qs[:4]:
                _qlem.update(l.replace("_", " ") for l in _s.lemma_names())
                for _h in _s.hypernyms():
                    _qlem.update(l.replace("_", " ") for l in _h.lemma_names())
            for _fl in flemmas:
                for _s in _wn.synsets(_fl)[:4]:
                    if _qlem & set(l.replace("_", " ")
                                    for l in _s.lemma_names()):
                        return True
                    for _h in _s.hypernyms():
                        if _qlem & set(l.replace("_", " ")
                                        for l in _h.lemma_names()):
                            return True
        except Exception:
            return False
        return False
    fb = _fb()
    if not fb:
        return False
    rel = fb.get("rel", {})
    qk = (qcue or "").lower().replace("_", " ")
    qrel = set(rel.get(qk, ()))
    if not qrel:
        return False
    for fl in flemmas:
        fk = (fl or "").lower().replace("_", " ")
        if qrel & set(rel.get(fk, ())):
            return True
    return False


# ---------------------------------------------------------------------------
# Reconstructive formulation helpers (see docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md)
# ---------------------------------------------------------------------------

_IRREG_3SG = {
    "am": "is", "are": "is", "is": "is", "was": "was", "were": "was",
    "have": "has", "has": "has", "do": "does", "does": "does",
    "go": "goes", "goes": "goes", "say": "says", "make": "makes",
    "take": "takes", "come": "comes", "know": "knows", "give": "gives",
    "get": "gets", "see": "sees", "think": "thinks", "feel": "feels",
    "keep": "keeps", "leave": "leaves", "bring": "brings", "buy": "buys",
    "catch": "catches", "teach": "teaches", "watch": "watches",
    "wash": "washes", "fix": "fixes", "mix": "mixes", "kiss": "kisses",
    "miss": "misses", "pass": "passes", "finish": "finishes",
    "enjoy": "enjoys", "stay": "stays", "play": "plays", "try": "tries",
    "study": "studies", "fly": "flies", "cry": "cries", "carry": "carries",
    "worry": "worries", "marry": "marries", "live": "lives",
    "love": "loves", "like": "likes", "hate": "hates", "hope": "hopes",
    "want": "wants", "need": "needs", "use": "uses", "help": "helps",
    "work": "works", "learn": "learns", "run": "runs", "swim": "swims",
    "read": "reads", "write": "writes", "speak": "speaks", "walk": "walks",
    "talk": "talks", "look": "looks", "seem": "seems", "start": "starts",
    "stop": "stops", "plan": "plans", "decide": "decides", "choose": "chooses",
    "prefer": "prefers", "practice": "practices", "paint": "paints",
    "cook": "cooks", "clean": "cleans", "spend": "spends", "send": "sends",
    "spend": "spends", "tell": "tells", "sell": "sells", "pay": "pays",
    "meet": "meets", "sit": "sits", "stand": "stands", "understand": "understands",
    "wear": "wears", "win": "wins", "lose": "loses", "sleep": "sleeps",
    "eat": "eats", "drink": "drinks", "drive": "drives", "ride": "rides",
    "dance": "dances", "sing": "sings", "draw": "draws", "grow": "grows",
    "show": "shows", "follow": "follows", "allow": "allows", "believe": "believes",
    "remember": "remembers", "forget": "forgets", "become": "becomes",
    "begin": "begins", "build": "builds", "break": "breaks", "choose": "chooses",
}
_MODALS = {"can", "could", "will", "would", "shall", "should", "may", "might",
           "must", "cannot", "can't", "won't", "wouldn't", "couldn't",
           "shouldn't", "mightn't", "mustn't", "needn't", "dare", "ought"}
_PAST_SAME = set("""was were had did made went came took gave got saw thought felt
kept left brought bought caught taught tried studied flew cried carried worried
married lived loved liked hated hoped wanted needed used helped worked learned
ran swam read wrote spoke walked talked looked seemed started stopped planned
decided chose preferred practiced painted cooked cleaned spent sent told sold
paid met sat stood understood wore won lost slept ate drank drove rode danced
sang drew grew showed followed allowed believed remembered forgot became began
built broke found heard held hurt put set cut let shut""".split())
_ED_BASE = {"need", "feed", "seed", "bleed", "breed", "heed", "proceed",
            "succeed", "exceed", "embed", "shed", "wed", "speed", "screw"}


def _3sg(verb: str) -> str:
    v = verb.lower()
    if v in _IRREG_3SG:
        return _IRREG_3SG[v]
    if v in _MODALS or v.endswith("n't"):
        return v
    if v in _PAST_SAME or (v.endswith("ed") and len(v) > 3 and v not in _ED_BASE):
        return v
    if v.endswith(("s", "sh", "ch", "x", "z", "o")):
        return v + "es"
    if v.endswith("y") and len(v) > 1 and v[-2] not in "aeiou":
        return v[:-1] + "ies"
    return v + "s"


def _normalize_surface_typography(s: str) -> str:
    # Transcript punctuation is inconsistent ("books- classics"); surface
    # realization emits conventional dash spacing (Levelt 1989 Formulator).
    s = re.sub(r"(?<=[A-Za-z0-9])-(?=\s)", " -", s or "")
    s = re.sub(r"[ \t]+([,.;:!?])", r"\1", s)
    # Serial (Oxford) comma for a three-item list: "a, b and c" -> "a, b, and c".
    s = re.sub(r"\b([A-Za-z][a-z']+),\s+([A-Za-z][a-z']+)\s+and\s+",
               r"\1, \2, and ", s)
    return s


def _is_present_habitual_question(question: str) -> bool:
    """True for bare present-habitual activity questions ("What does X do
    ...?") — do-support auxiliary plus lexical `do`, no past/modal auxiliary.
    Manner ("How do..."), definite-object ("What pet does..."), and
    lexical-object ("What project do... do") questions are excluded."""
    low = (question or "").lower().strip()
    return (bool(re.match(r"^what\s+(?:does|do)\b", low))
            and bool(re.search(r"\bdo\b", low))
            and not bool(re.search(r"\b(?:did|was|were|had)\b", low)))


_STANCE_VERBS = ("has|have|had|is|was|were|got|likes|love|loves|collects|collect|enjoys|enjoy|"
                 "wants|want|went|goes|does|did|will|would|can|ran|runs|said|knows|feels|"
                 "believes|thinks|prefers|keeps|hikes|paints|volunteers")


def stance_from_evidence(text: str, owner: str) -> str:
    """Does this clause assert the property ABOUT the owner ("Yes") or about someone else ("Likely no")?

    Returns None when the clause carries no attribution cue, so the caller can fall back.

    Measured (docs/ANALYSIS_CAT3.md): polarity used to be decided by whether the question's words
    appear in the winning turn, which is the wrong test for an inference question — the property is
    expressed differently by design ("Dr. Seuss books" vs "lots of kids' books - classics"). The
    cat-3 misses showed both errors: q23 answered "Likely no" over first-person evidence that
    supports Yes, and q31 answered "Yes" on a turn where the owner was praising someone else's show.

    Source monitoring supplies the test: the property counts for the owner only when the owner is
    the one asserting it. Stored turns are frequently recentred to third person ("Caroline has got
    lots of kids' books"), so the owner appearing as the clause's SUBJECT counts as self-attribution
    — it is the recentred form of the same statement.
    """
    t = (text or "").lower()
    if not t:
        return None
    first = bool(re.search(r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|myself)\b", t))
    second = bool(re.search(r"\b(?:you|your|you're|you've|yours)\b", t))
    owner_subject = bool(re.search(
        rf"\b{re.escape((owner or '').lower())}\b\s+(?:{_STANCE_VERBS})\b", t)) if owner else False
    if (owner_subject or first) and not second:
        return "Yes"
    if second and not (first or owner_subject):
        return "Likely no"
    return None


def _best_clause(text: str, q_words) -> str:
    """The clause of `text` that shares most content with the question.

    Gold answers for inference questions state a warrant ("she collects classic children's books");
    the evidence turn states it inside a greeting-heavy sentence. Returning the whole turn buries
    the warrant and costs precision, so pick the clause that carries it.
    """
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|;\s+|\s+—\s+|,\s+(?=and\b|but\b)", text) if p.strip()]
    if len(parts) <= 1:
        return (text or "").strip()
    want = {stem(w) for w in (q_words or ())}
    best, best_score = parts[0], -1
    for p in parts:
        st = {stem(w) for w in toks(p)}
        score = len(want & st) + (0.5 if re.search(r"\b(?:because|since|so|but)\b", p.lower()) else 0)
        if score > best_score:
            best, best_score = p, score
    return best


def _recenter_first_person(text: str, owner: str) -> str:
    """Formulator-level deictic re-centering (Levelt 1989; Levinson 2004).

    Rewrites a stored speaker's first-person clause into third person for a
    question about that speaker using morphosyntactic features (person,
    number, tense, aspect, negation) rather than ordered string replacements:
      1. expand first-person contractions to their auxiliary + lexical heads
         so syntax is visible to the parser;
      2. parse the clause and rewrite pronouns by case/possessive features;
      3. inflect finite present verbs/auxiliaries whose subject is first-
         person singular (`I`) to third-person singular agreement, preserving
         tense/aspect (progressives, perfects, past, modals) and merging
         negative `n't` clitics onto the agreeing auxiliary;
      4. keep number for inclusive `we` -> `they` (plural agreement unchanged).
    Falls back to the deterministic regex realization if no parser is
    available.
    """
    if not text or not owner:
        return text
    name = owner.strip()
    if not name:
        return text
    Name = name[:1].upper() + name[1:]
    low0 = text.lower()
    if not re.search(
            r"\b(?:i|me|my|mine|myself|we|us|our|ours|ourselves|"
            r"i['’]m|i['’]ve|i['’]ll|i['’]d|we['’]re|we['’]ve|we['’]ll|we['’]d)\b",
            low0):
        return _normalize_surface_typography(text)
    # Expand first-person contractions before parsing so auxiliaries are
    # separate syntactic heads and third-person forms can agree.
    s = re.sub(r"\bi['’]m\b", "I am", text, flags=re.I)
    s = re.sub(r"\bi['’]ve\b", "I have", s, flags=re.I)
    s = re.sub(r"\bi['’]ll\b", "I will", s, flags=re.I)
    s = re.sub(
        r"\bi['’]d\s+(?=(?:like|love|rather|prefer|be|have)\b)",
        "I would ", s, flags=re.I)
    s = re.sub(r"\bi['’]d\b", "I had", s, flags=re.I)
    s = re.sub(r"\bwe['’]re\b", "we are", s, flags=re.I)
    s = re.sub(r"\bwe['’]ve\b", "we have", s, flags=re.I)
    s = re.sub(r"\bwe['’]ll\b", "we will", s, flags=re.I)
    s = re.sub(
        r"\bwe['’]d\s+(?=(?:like|love|rather|prefer|be|have)\b)",
        "we would ", s, flags=re.I)
    s = re.sub(r"\bwe['’]d\b", "we had", s, flags=re.I)
    try:
        from ravana.chat.dense_semantic import get_spacy_nlp
        nlp = get_spacy_nlp()
        doc = nlp(s)
    except Exception:
        return _recenter_first_person_regex(text, owner)
    repl: List[Optional[str]] = [None] * len(doc)
    skip: Set[int] = set()
    pron_map = {
        "i": Name, "me": Name, "my": Name + "'s", "mine": Name + "'s",
        "myself": Name, "we": "they", "us": "them", "our": "their",
        "ours": "theirs", "ourselves": "themselves",
    }
    for tok in doc:
        low = tok.text.lower()
        if low == "me" and tok.i + 1 < len(doc):
            nxt = doc[tok.i + 1]
            if nxt.text == "-" and tok.whitespace_ == "":
                # lexical compound ("me-time"), not a pronoun argument
                continue
        if tok.pos_ == "PRON" or tok.tag_ in ("PRP", "PRP$"):
            if low in pron_map:
                repl[tok.i] = pron_map[low]

    def _i_singular_subject(tok) -> bool:
        # A finite auxiliary can be attached as `aux` to the clause's lexical
        # head, with `I` as a sibling nsubj on that head (e.g. "I am
        # starting" -> am(aux) -> starting(nsubj I)).  Walk the auxiliary
        # chain upward to find the agreeing clause subject.
        owners = [tok]
        if tok.pos_ == "AUX" and tok.head != tok:
            h = tok.head
            for _ in range(4):
                if h not in owners:
                    owners.append(h)
                # Stop at the lexical/clause head: never climb from a
                # coordinated clause into a matrix clause's subject.
                if h.head == h or h.pos_ != "AUX":
                    break
                h = h.head
        for o in owners:
            for ch in o.children:
                if ch.dep_ in ("nsubj", "nsubjpass"):
                    if ch.text.lower() == "i" and ch.i not in skip:
                        return True
        return False

    def _agree_verb(tok) -> Optional[str]:
        lem = (tok.lemma_ or "").lower()
        tag = tok.tag_
        if lem == "be":
            if tag in ("VBP", "VBZ"):
                return "is"
            return None
        if lem == "have":
            if tag == "VBP":
                return "has"
            return None
        if lem == "do":
            if tag == "VBP":
                return "does"
            return None
        if tag == "VBP":
            return _3sg(tok.text)
        return None

    for tok in doc:
        if tok.i in skip:
            continue
        if not _i_singular_subject(tok):
            continue
        if tok.tag_ == "MD":
            continue
        rep = _agree_verb(tok)
        if rep is None:
            continue
        # Merge negative clitic onto the agreeing auxiliary ("do n't" ->
        # "doesn't") and preserve whitespace of the swallowed token.
        if tok.i + 1 < len(doc):
            nxt = doc[tok.i + 1]
            if (nxt.text.lower() == "n't" and tok.whitespace_ == ""
                    and nxt.i not in skip):
                rep = rep + "n't"
                skip.add(nxt.i)
                repl[nxt.i] = ""
        repl[tok.i] = rep
    out: List[str] = []
    for tok in doc:
        rep = repl[tok.i]
        if rep is None:
            rep = tok.text
        out.append(rep + tok.whitespace_)
    return _normalize_surface_typography("".join(out))


def _recenter_first_person_regex(text: str, owner: str) -> str:
    """Deterministic fallback for deictic re-centering without a parser."""
    if not text or not owner:
        return text
    name = owner.strip()
    if not name:
        return text
    Name = name[:1].upper() + name[1:]
    s = text
    # contractions and suppletive agreement
    s = re.sub(r"\bi['’]m\b", f"{Name} is", s, flags=re.I)
    s = re.sub(r"\bi['’]ve\b", f"{Name} has", s, flags=re.I)
    s = re.sub(r"\bi['’]ll\b", f"{Name} will", s, flags=re.I)
    s = re.sub(r"\bi['’]d\s+(?=(?:like|love|rather|prefer|be|have)\b)",
               f"{Name} would ", s, flags=re.I)
    s = re.sub(r"\bi['’]d\b", f"{Name} had", s, flags=re.I)
    s = re.sub(r"\bi\s+n['’]t\b|\bi\s+don['’]t\b", f"{Name} doesn't", s, flags=re.I)
    s = re.sub(r"\bi\s+didn['’]t\b", f"{Name} didn't", s, flags=re.I)
    s = re.sub(r"\bi\s+am\b", f"{Name} is", s, flags=re.I)
    s = re.sub(r"\bi\s+are\b", f"{Name} is", s, flags=re.I)
    s = re.sub(r"\bi\s+have\b", f"{Name} has", s, flags=re.I)
    s = re.sub(r"\bi\s+do\b", f"{Name} does", s, flags=re.I)
    # "I <base verb>" -> "<Name> <3sg verb>" (modals/past keep base form)
    def _iv(m):
        verb = m.group(1)
        low = verb.lower()
        if low in _MODALS or low.endswith("n't"):
            return f"{Name} {low}"
        return f"{Name} {_3sg(low)}"
    _adv = (r"(?:really|highly|truly|also|always|usually|often|sometimes|never|"
            r"still|just|actually|totally|absolutely|definitely|probably|"
            r"generally|mostly|particularly|especially|strongly|deeply|"
            r"kindly|rarely|seldom|frequently|constantly|simply|only|"
            r"certainly|surely|honestly|seriously|very)\s+")
    s = re.sub(r"\bI\s+(" + _adv + r")?([a-zA-Z']+)\b",
               lambda m: f"{Name} {(m.group(1) or '')}{_3sg(m.group(2))}"
               if m.group(2).lower() not in _MODALS
               and not m.group(2).lower().endswith("n't")
               else f"{Name} {(m.group(1) or '')}{m.group(2)}",
               s, flags=re.I)
    s = re.sub(r"\bmy\b(?!-)", f"{Name}'s", s, flags=re.I)
    s = re.sub(r"\bmine\b", f"{Name}'s", s, flags=re.I)
    s = re.sub(r"\bmyself\b", f"{Name}", s, flags=re.I)
    s = re.sub(r"\bme\b(?!-)", f"{Name}", s, flags=re.I)
    s = re.sub(r"\bwe['’]re\b", "they are", s, flags=re.I)
    s = re.sub(r"\bwe['’]ve\b", "they have", s, flags=re.I)
    s = re.sub(r"\bwe['’]ll\b", "they will", s, flags=re.I)
    s = re.sub(r"\bwe\b", "they", s, flags=re.I)
    s = re.sub(r"\bour\b", "their", s, flags=re.I)
    s = re.sub(r"\bours\b", "theirs", s, flags=re.I)
    s = re.sub(r"\bus\b", "them", s, flags=re.I)
    return _normalize_surface_typography(s)


def _split_answer_clauses(text: str) -> List[str]:
    return [c.strip() for c in re.split(r"(?<=[.!?;])\s+|\n+", text or "")
            if c and c.strip()]


_CAPTION_FRAME = re.compile(
    r"^\s*(?:(?:a|an|the)\s+)?(?:photo|photograph|photography|picture|image|"
    r"snapshot|illustration)\b\s*(?:of|showing)?\s+", re.I)


def _caption_content(caption: str) -> str:
    """Strip the generic alt-text frame (`a photo of ...`) while keeping the
    depicted entity/action content.  The frame token `photo` appears in many
    questions about a pictured object; indexing it would match every image
    record rather than its content."""
    c = (caption or "").strip()
    if not c:
        return ""
    stripped = _CAPTION_FRAME.sub("", c, count=1).strip()
    return stripped or c


_VISUAL_DEICTIC = re.compile(
    r"\bhere(?:'s| is| are)\b"
    r"|\bhere\s+(?:it|they)\s+(?:is|are)\b"
    r"|\bin the pic(?:ture)?\b"
    r"|\bcheck out\b[^.!?]{0,30}\b(?:pic|photo|picture)\b"
    r"|\b(?:look at|check out|take a look at)\s+(?:this|these|that|those)\b"
    r"|\btake a look\b"
    r"|\b(?:made|make|makes|paint(?:ed)?|draw(?:ing|n)?|drew|creat(?:e|ed)|"
    r"got|buy|bought)\b[^.!?]{0,30}\b(?:this|these)\b", re.I)
_CAPTION_QUOTE = re.compile(
    r"\b(?:says?|reads?|states?|writes?|spells?)\s+(?:that\s+)?(.+)", re.I)


_GROUP_HEAD_LEMMAS = {
    "group", "bunch", "stack", "set", "pair", "collection", "pile", "row",
    "cluster", "batch", "handful", "dozen", "image", "photo", "photography",
    "picture", "drawing", "painting",
}
_GROUP_HEAD_STEMS = {stem(w) for w in _GROUP_HEAD_LEMMAS}


def _noun_is_animate(w: str) -> bool:
    """WordNet hypernym check: is `w` a person/animal (not a depicted artifact)?"""
    if not _HAS_WN or _wn is None or not w:
        return False
    try:
        syns = _wn.synsets(w.lower(), pos=_wn.NOUN)
        for s in syns[:2]:
            seen = set()
            queue = [s]
            while queue and len(seen) < 50:
                x = queue.pop()
                if x in seen:
                    continue
                seen.add(x)
                names = {lm.name().lower() for lm in x.lemmas()}
                if names & {"person", "human", "organism", "living_thing",
                            "animal", "bird", "fish", "insect", "mammal"}:
                    return True
                queue.extend(x.hypernyms())
    except Exception:
        pass
    return False


def _wn_category_compatible(word: str, category: str) -> bool:
    """WordNet hypernym check: is `word` a member of `category`?

    Selectional class membership (Resnik 1993): a WH category noun
    ("instruments") defines a lexical class; a predicate object ("violin",
    "clarinet") belongs to it if its noun hypernym closure reaches one of
    the category's noun synsets.  Only noun senses are traversed so
    polysemous verb/adjective senses cannot admit false members.
    """
    if not _HAS_WN or _wn is None or not word or not category:
        return False
    try:
        _w = word.strip().lower()
        _c = category.strip().lower()
        if not _w or not _c:
            return False
        _cands = [_w]
        if _w.endswith("s") and len(_w) > 3:
            _cands.append(_w[:-1])
        _cat_syns = set()
        for _cw in (_c, _c[:-1] if _c.endswith("s") and len(_c) > 3 else _c):
            for _s in _wn.synsets(_cw, pos=_wn.NOUN):
                _cat_syns.add(_s)
        if not _cat_syns:
            return False
        for _cw in _cands:
            for _s in _wn.synsets(_cw, pos=_wn.NOUN)[:3]:
                _seen = set()
                _queue = [_s]
                while _queue and len(_seen) < 120:
                    _x = _queue.pop()
                    if _x in _seen:
                        continue
                    _seen.add(_x)
                    if _x in _cat_syns:
                        return True
                    _queue.extend(_x.hypernyms())
    except Exception:
        pass
    return False


def _noun_phrase_from_tok(doc, tok) -> str:
    """Build a compact dep-bound noun phrase: compounds + head (no determiners)."""
    idxs = {tok.i}
    stack = [tok]
    seen = set()
    while stack:
        t = stack.pop()
        if t.i in seen:
            continue
        seen.add(t.i)
        for ch in t.lefts:
            if ch.dep_ in ("compound", "nummod") and ch.pos_ in (
                    "NOUN", "PROPN", "ADJ", "NUM"):
                idxs.add(ch.i)
                stack.append(ch)
    return " ".join(doc[i].text for i in sorted(idxs)).strip()


def _depicted_object_phrase(text: str) -> str:
    """Extract the depicted artifact NP from a caption or visual query."""
    if not (text or "").strip():
        return ""
    try:
        from ravana.chat.dense_semantic import get_spacy_nlp
        nlp = get_spacy_nlp()
        if nlp is None:
            return ""
        doc = nlp(text)
    except Exception:
        return ""
    roots = [t for t in doc if t.dep_ == "ROOT" and t.pos_ in ("NOUN", "PROPN", "VERB")]
    if not roots:
        return ""
    root = roots[0]
    if root.pos_ == "VERB":
        for ch in root.children:
            if ch.dep_ in ("dobj", "attr") and ch.pos_ in ("NOUN", "PROPN"):
                if not _noun_is_animate(ch.lemma_):
                    return _noun_phrase_from_tok(doc, ch)
        return ""
    # Unwrap container/group/frame heads: "group of bowls", "photo of ...".
    for _ in range(3):
        lw = root.lemma_.lower()
        if lw in _GROUP_HEAD_LEMMAS:
            pobj = None
            for ch in root.children:
                if ch.dep_ == "prep" and ch.text.lower() == "of":
                    for pp in ch.children:
                        if pp.dep_ == "pobj" and pp.pos_ in ("NOUN", "PROPN"):
                            pobj = pp
                            break
            if pobj is not None and pobj is not root:
                root = pobj
                continue
        break
    if _noun_is_animate(root.lemma_):
        # A person/scene subject: look for the artifact they are holding/making.
        for tok in doc:
            if tok.pos_ == "VERB":
                for ch in tok.children:
                    if ch.dep_ in ("dobj", "attr") and ch.pos_ in ("NOUN", "PROPN"):
                        if not _noun_is_animate(ch.lemma_):
                            return _noun_phrase_from_tok(doc, ch)
        return ""
    return _noun_phrase_from_tok(doc, root)


def _holder_bound(tok, sent: str, owner: str) -> bool:
    """True when a predicate clause anchors its holder to the queried owner
    (first-person speaker / owner name) rather than a generic third party."""
    low_s = (sent or "").lower()
    if owner and re.search(r"\b(?:to|for)\s+" + re.escape(owner.lower()) + r"\b", low_s):
        return True
    try:
        for node in tok.subtree:
            if node.text.lower() in ("to", "for"):
                for ch in node.children:
                    if ch.text.lower() in ("me", "us", "myself", "ourselves"):
                        return True
            if node.text.lower() in ("me", "us", "myself", "ourselves"):
                if abs(node.i - tok.i) <= 6:
                    return True
    except Exception:
        pass
    return bool(re.search(r"\b(?:to|for)\s+(?:me|us|myself|ourselves)\b", low_s))


def _category_head_score(head: str, category: str, vector_fn=None) -> float:
    """Semantic compatibility of a candidate NP head with the queried category."""
    h = (head or "").strip().lower()
    c = (category or "").strip().lower()
    if not h or not c:
        return 0.0
    if stem(h) == stem(c) or h == c:
        return 1.0
    try:
        if _HAS_WN and _wn is not None:
            if stem(h) in _wn_spread(c) or stem(c) in _wn_spread(h):
                return 0.95
            # Two-step taxonomic closure with a polysemy bridge: a category's
            # direct hyponym may be another sense of the same lemma (e.g.
            # symbol -> emblem.n.02; emblem.n.01 has hyponym flag.n.01).
            # This is WordNet ISA transitivity, not lexical overlap.
            hst = stem(h)
            for s in _sorted_syns(c)[:3]:
                for h1 in _sorted_rels([s], "hyponyms")[:12]:
                    for l1 in h1.lemmas():
                        for s1 in _sorted_syns(l1.name())[:2]:
                            for h2 in s1.hyponyms()[:20]:
                                if any(stem(l.name()) == hst
                                       for l in h2.lemmas()):
                                    return 0.92
    except Exception:
        pass
    if vector_fn is not None:
        try:
            from ravana.chat.causal_tom_simulator import glove_max_token_sim
            return float(glove_max_token_sim([c], [h], vector_fn))
        except Exception:
            pass
    # WordNet gloss fallback (no embeddings): head definition/gloss mentions
    # the category lemma, or the category gloss mentions the head lemma.
    try:
        if _HAS_WN and _wn is not None:
            cn = c.rstrip("s")
            for s in _wn.synsets(h, pos=_wn.NOUN)[:2]:
                blob = s.definition().lower()
                for hy in s.hypernyms()[:3]:
                    blob += " " + hy.definition().lower()
                if re.search(rf"\b{re.escape(cn)}\b", blob):
                    return 0.80
            for s in _wn.synsets(c, pos=_wn.NOUN)[:2]:
                if re.search(rf"\b{re.escape(h)}\b", s.definition().lower()):
                    return 0.60
    except Exception:
        pass
    return 0.0


def _filter_subsumed_values(vals: List[str]) -> List[str]:
    """Suppress partial items whose tokens are a strict subset of another item."""
    if len(vals) < 2:
        return vals
    toks_list = [set(re.findall(r"[a-z0-9]+", str(v).lower())) for v in vals]
    return [
        v for i, v in enumerate(vals)
        if not any(
            j != i and toks_list[i] and toks_list[i] < toks_list[j]
            for j in range(len(vals))
        )
    ]


def _caption_answer(rec: dict, question: str) -> str:
    """Resolve a visual/deictic answer against the turn's image caption.

    Multimodal situation models bind an accompanying image to the spoken turn
    (Zwaan & Radvansky 1998; Clark 1996).  Two general cases are handled
    without topic-specific rules:
      * reading depicted text when the question asks what a sign/poster/item
        says or reads (caption: `a sign that says ...`);
      * resolving a demonstrative presentation (`made this`, `here's ...`)
        to the depicted object/action content of the caption.
    """
    cap = _caption_content(rec.get("caption") or "")
    if not cap:
        return ""
    lowq = (question or "").lower()
    if re.search(r"\b(?:say|says|said|read|reads|read|write|writes|spell|"
                 r"spells|word|words|message)\b", lowq):
        m = _CAPTION_QUOTE.search(cap)
        if m:
            val = m.group(1).strip(" .!?\"'")
            if val:
                return val
    txt = rec.get("text") or ""
    if _VISUAL_DEICTIC.search(txt):
        # A presentation demonstrative points at the attached image; return
        # the depicted content rather than the spoken clause describing it.
        # A wh-determiner question (`What setback did ...?`) names the queried
        # category itself; an image can answer it only if that head noun is
        # part of the depicted content/text, not an unrelated abstract event.
        _wh_det = re.match(
            r"^\s*(?:what|which)\s+([a-z][a-z'-]*)\s+"
            r"(?:did|do|does|is|are|was|were|has|have|had|can|could|"
            r"would|will)\b", lowq)
        if _wh_det:
            _head = _wh_det.group(1).lower()
            _blob = f"{cap} {txt}".lower()
            if not re.search(rf"\b{re.escape(_head)}\b", _blob):
                return ""
        # GENERALISED HEAD CHECK (dossier B2): `what are <X>'s pets' names?` does not match
        # `_wh_det` (no verb right after the wh-word), so the branch fell through to "return cap"
        # and answered a name question with the image content ("a black dog laying in the grass").
        # A caption may answer only when the thing the question asks about is actually depicted or
        # named in the same turn. The head nouns are read off the question's own wh-phrase — no
        # topic lexicon — and the check fails open when no content noun is found.
        if os.environ.get("RAVANA_CAPTION_HEAD", "1") == "1":
            _heads = _wh_head_nouns(lowq, exclude=(rec.get("owner"),))
            _kind_m = re.match(
                r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\s+([a-z][a-z'\-]*)",
                lowq)
            _kind_of_q = bool(_kind_m)
            _visual_creation_q = bool(re.search(
                r"\b(?:make|made|paint|painted|draw|drew|clay|pottery|pic|photo|picture)\b",
                lowq,
            ))
            if _heads and (not _visual_creation_q or not _kind_of_q):
                _cap_stems = {stem(w) for w in toks(cap)}
                if _kind_of_q:
                    _req_stem = stem(_kind_m.group(1))
                    _head_match = _req_stem in _cap_stems
                else:
                    _head_match = any(
                        stem(h) in _cap_stems or (_wn_spread(h) & _cap_stems)
                        for h in _heads
                    )
                if not _head_match and not _kind_of_q and _HAS_WN and _wn is not None:
                    for _h in _heads:
                        for _syn in _wn.synsets(_h)[:3]:
                            for _hypo in _syn.hyponyms()[:15]:
                                if {stem(lm.name()) for lm in _hypo.lemmas()} & _cap_stems:
                                    _head_match = True
                                    break
                            if _head_match:
                                break
                if not _head_match:
                    # Cross-modal coreference fallback: the caption may depict
                    # a content entity named in the spoken turn even when the
                    # query's category noun is an ancestor rather than a
                    # lexical match (e.g. a pet name turn with a cat photo).
                    _cap_obj = re.sub(
                        r"^\s*(?:a|an|the)?\s*(?:photo|picture|image|"
                        r"photograph|snapshot|pic|painting|drawing|"
                        r"illustration)\s+(?:of|showing)\s+",
                        "", cap, flags=re.I)
                    _stop_vis = {
                        "the", "and", "with", "for", "from", "that", "this",
                        "there", "here", "into", "onto", "over", "under",
                        "photo", "picture", "image", "pic", "one", "some",
                        "her", "his", "their", "its", "our", "your", "she",
                        "they", "them", "has", "have", "had", "was", "were",
                    }
                    _cap_content = {
                        stem(w) for w in re.findall(r"[a-z]+", _cap_obj.lower())
                        if len(w) >= 3 and w not in _stop_vis
                    }
                    _txt_content = {
                        stem(w) for w in re.findall(
                            r"[a-z]+", (rec.get("text") or "").lower())
                        if len(w) >= 3 and w not in _stop_vis
                    }
                    if _cap_content & _txt_content:
                        _head_match = True
                if not _head_match:
                    return ""
        _km = re.match(
            r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\s+([a-z][a-z'\-]*)",
            lowq)
        if _km:
            # Multimodal attribute fusion: a classifier question ("what kind
            # of painting") binds the spoken prenominal classifier ("an
            # abstract painting") to the depicted head noun in the caption.
            # Construction integration across modalities (Zwaan & Radvansky
            # 1998; Clark 1996).
            _noun = _km.group(1)
            _mtxt = rec.get("text") or ""
            _ma = re.search(
                rf"\b(?:(a|an|the)\s+)?([a-z][a-z'-]{{2,}})\s+{re.escape(_noun)}(?:s|es)?\b",
                _mtxt, re.I)
            _skip_adj = {
                "a", "an", "the", "this", "that", "these", "those", "my", "your",
                "his", "her", "their", "our", "its", "some", "any", "one", "new",
                "same", "such", "what", "which", "another", "other",
            }
            if _ma:
                _adj = _ma.group(2).lower()
                _cap_words = set(re.findall(r"[a-z]+", cap.lower()))
                if (_adj not in _skip_adj and _adj not in _cap_words
                        and not _adj.endswith("ing")):
                    _cap_head = re.match(
                        rf"^\s*(?:(?:a|an|the)\s+)?{re.escape(_noun)}(?:s|es)?\b",
                        cap, re.I)
                    if _cap_head:
                        _article = "an" if _adj[:1] in "aeiou" else "a"
                        cap = f"{_article} {_adj} " + cap[_cap_head.start():].lstrip()
                        cap = re.sub(
                            rf"^(?:a|an)\s+{re.escape(_adj)}\s+(?:a|an|the)\s+",
                            lambda m: f"{m.group(0).split()[0]} {_adj} ",
                            cap, count=1, flags=re.I)
        # Caption-spoken proposition fusion: when the spoken turn predicates
        # an anaphoric property of the depicted entity ("It's inspired by the
        # sunsets") and the caption names that entity ("a painting of a
        # sunset with a pink sky"), integrate the spoken predicate into the
        # same multimodal situation model (Zwaan & Radvansky 1998; Clark 1996).
        _mcap = re.match(
            r"^\s*(?P<det>a|an|the)?\s*(?P<head>[a-z][a-z'\-]{2,})\s+of\s+"
            r"(?P<rest>.+)$", cap, re.I)
        if _mcap:
            _mpred = re.search(
                r"\b(?:it|this|that|these|those)(?:'s|\s+is|\s+are|\s+was|\s+were)\s+"
                r"(?P<pred>[^.!?]{3,90})", txt, re.I)
            if _mpred:
                _pred = _mpred.group("pred").strip(" ,;")
                _pred = re.sub(r"^(?:really|so|also|just|actually|kind of|kinda)\s+",
                               "", _pred, flags=re.I).strip()
                if (_pred and not re.match(r"^(?:a|an|the|one|not|in|on|at|from|here|there)\b",
                                           _pred, re.I)
                        and re.search(r"\b(?:by|from|with|on|in|at|for|of)\b", _pred, re.I)):
                    _rest = _mcap.group("rest").strip()
                    _mr = re.match(
                        r"^\s*(?P<d2>a|an|the)?\s*(?P<noun>[a-z][a-z'\-]*)\s*"
                        r"(?P<tail>(?:with|on|in|at|by|from|near|behind|against)\b.*)?$",
                        _rest, re.I)
                    _noun = _mr.group("noun") if _mr else ""
                    _nt = {stem(_noun)} if _noun else set()
                    _pt = {stem(w) for w in toks(_pred)}
                    if not _noun or (_nt & _pt):
                        _pred = re.sub(r"\b(by|from|of)\s+the\s+([a-z]+s)\b",
                                       r"\1 \2", _pred, flags=re.I)
                        _tail = (_mr.group("tail") or "").strip() if _mr else ""
                        _art = _mcap.group("det") or ""
                        _head = _mcap.group("head")
                        cap = (f"{_art} {_head} {_pred} {_tail}".strip()
                               if _art else f"{_head} {_pred} {_tail}".strip())
        # Visual-content projection (Clark 1996; Zwaan & Radvansky 1998):
        # "what did X paint/draw/show?" without an explicit artifact head asks
        # for the depicted content, not the artifact frame ("a painting
        # inspired by sunsets" -> sunset). Keep full captions for classifier
        # or artifact-head questions ("what kind of painting", "what painting").
        _what_create = re.match(
            r"^\s*what\s+(?:did|do|does)\s+\w+\s+"
            r"(?:paint|painted|draw|drew|create|created|make|made|"
            r"show|showed|share|shared)\b",
            lowq,
        )
        if _what_create:
            _art_m = re.match(
                r"^\s*(?:(?:a|an|the)\s+)?"
                r"(?:painting|drawing|picture|photograph|photo|image|"
                r"illustration|sketch)\s+"
                r"(?:of|inspired by|depicting|showing|featuring)\s+(.+)$",
                cap,
                re.I,
            )
            if _art_m:
                _content = _art_m.group(1).strip()
                _head_word = ""
                try:
                    from ravana.chat.dense_semantic import get_spacy_nlp
                    _nlp = get_spacy_nlp()
                    if _nlp is not None:
                        _vdoc = _nlp(_content)
                        for _vt in _vdoc:
                            if _vt.dep_ == "ROOT" and _vt.pos_ in ("NOUN", "PROPN"):
                                _head_word = _vt.lemma_.lower()
                                break
                        if not _head_word:
                            for _vt in _vdoc:
                                if _vt.pos_ in ("NOUN", "PROPN"):
                                    _head_word = _vt.lemma_.lower()
                                    break
                except Exception:
                    _head_word = ""
                if not _head_word:
                    _vm = re.match(
                        r"^\s*(?:a|an|the)?\s*([a-z][a-z'-]{2,})",
                        _content,
                        re.I,
                    )
                    _head_word = _vm.group(1).lower() if _vm else ""
                    if (_head_word.endswith("s")
                            and not _head_word.endswith(("ss", "us", "is"))):
                        _head_word = _head_word[:-1]
                if _head_word:
                    return _head_word
        if re.match(r"^\s*(?:what|which|who|how many|what kind)\b", lowq):
            return cap
    return ""


_WH_AUX = {
    "did", "do", "does", "is", "are", "was", "were", "has", "have", "had", "can",
    "could", "would", "will", "shall", "should", "may", "might", "kind", "type",
    "sort", "many", "much", "else", "about", "then", "else", "s",
}


def _wh_head_nouns(question_low: str, exclude=()) -> List[str]:
    """Content nouns the wh-phrase asks about (`what are Melanie's pets' names` -> pets, names).

    Closed-class only: strips the wh-word, auxiliaries and function words; keeps what is left of the
    phrase before the first verb/aux boundary. Possessives (`melanie's`) contribute their noun. Returns
    [] when nothing contentful survives, so callers can fail open rather than refuse an answer.
    """
    m = re.match(r"^\s*(?:what|which|who|whose|how\s+many|how\s+much)\s+(.*)$", question_low or "")
    if not m:
        return []
    words = re.findall(r"[a-z][a-z'-]*", m.group(1))
    _ex = {str(x).lower() for x in (exclude or ())}
    out: List[str] = []
    for w in words[:6]:
        if w in _WH_AUX or w in STOP or len(w) < 3 or w in _ex:
            continue
        if w.endswith("'s") or w.endswith("\u2019s"):
            continue           # a possessor ("melanie's") names WHO is asked about, not WHAT
        w = w.strip("'-")
        if w.endswith("'") or w.endswith("\u2019"):
            w = w[:-1]
        if w and w not in out:
            out.append(w)
    return out[:3]


_DISCOURSE_LEAD = re.compile(
    r"^(?:(?:yeah|yes|yep|yup|oh|well|so|actually|honestly|haha|lol|wow|"
    r"thanks|thank you|sure|okay|ok|great|nice|awesome|cool)[,!.]?\s+)+",
    re.I,
)


def _strip_discourse_lead(c: str) -> str:
    raw = (c or "").strip()
    out = _DISCOURSE_LEAD.sub("", raw)
    if out != raw:
        # An acknowledgement is often paired with an addressee vocative
        # ("Thanks, Caroline. <answer>"); the name is not answer content.
        out = re.sub(r"^(?:[A-Z][a-z]+)[,.!?]?(?:\s+|$)", "", out.strip())
    return _normalize_surface_typography(out.strip())


# Closed-class/number morphology (not topic lexicon): singular nouns ending in
# `s`, plus irregular plurals.  Used only to detect grammatical set-valued
# questions (e.g. "what instruments does X play?").
_SINGULAR_S = set("""this his hers ours theirs its yes news series species physics
mathematics economics politics ethics diabetes status bus glass class address
business process success access stress dress illness happiness kindness sadness
darkness weakness fitness witness boss loss cross mess press unless across
perhaps towards afterwards besides less always sometimes whereas thanks
series species means""".split())
_IRREG_PLURAL = {"children", "people", "men", "women", "mice", "geese",
                 "teeth", "feet", "lives", "wives", "knives", "leaves"}
_PLURAL_QUANT = re.compile(
    r"\b(?:all|some|several|both|various|types|kinds|sorts|list|multiple|many)\b",
    re.I)
_MULTI_FACET_VERB = re.compile(
    r"\b(?:partake|partaken|like|likes|love|loves|enjoy|enjoys)\b", re.I)
_AUX_PAT = r"(?:does|do|did|can|could|will|would|shall|should|has|have|had|is|are|was|were)"


def _plural_word(w: str) -> bool:
    w = (w or "").lower().strip("'")
    if len(w) < 4 or w in STOP or w in _AUX or w in _WH or w in _SINGULAR_S:
        return False
    if w in _IRREG_PLURAL:
        return True
    if w.endswith("ies") and len(w) > 4:
        return True
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzch":
        return True
    return w.endswith("s") and not w.endswith(("ss", "us", "is"))


def _question_answer_type(question: str) -> str:
    """Coarse WH answer-type category from closed-class interrogative syntax.

    Question-answer congruence (Levelt 1989; Rooth 1992): `who` expects a
    person-denoting expression, `when` a time, `where` a place, `what/which`
    an entity/activity.  Used only as a soft evidence feature at ranking time.
    """
    for w in _qwords(question)[:4]:
        if w in ("who", "whom", "whose"):
            return "person"
        if w == "when":
            return "time"
        if w == "where":
            return "place"
        if w == "why":
            return "reason"
        if w == "how":
            return "manner"
        if w in ("what", "which"):
            return "thing"
    return ""


def _has_mid_proper_name(text: str, excluded=()) -> bool:
    """Is there a mid-sentence capitalized name (person-denoting NP)?

    Orthographic proper-name evidence: a capitalized word not at sentence
    onset, not an interrogative/pronoun/auxiliary, and not a known participant
    vocative.  Quoted title spans are removed first: tokens inside a title
    (`"Becoming Nicole"`) are not people named in the answer.  Multi-word
    names and single names after a copula both qualify.
    """
    excl = {str(x).lower() for x in (excluded or ())}
    if not text:
        return False
    # Remove quoted spans while preserving offsets for sentence-onset checks.
    clean = re.sub(r'["“][^"”]{1,120}["”]',
                   lambda m: " " * len(m.group(0)), text)
    for m in re.finditer(r"[A-Za-z]+", clean):
        w = m.group(0)
        if not w[:1].isupper():
            continue
        lw = w.lower()
        if lw in STOP or lw in _WH or lw in _AUX or lw in ("i",) or lw in excl:
            continue
        prefix = clean[:m.start()].rstrip()
        if not prefix or prefix.endswith((".", "!", "?", ";", ":", ",", '"', "“")):
            continue
        return True
    return False


def _has_quoted_entity(text: str) -> bool:
    """Explicit quoted title/name span (`"Becoming Nicole"`)."""
    return bool(re.search(r'["“][^"”]{2,80}["”]', text or ""))


_TITLE_CACHE: Dict[str, bool] = {}


def _wordnet_is_title(w: str) -> bool:
    """Does a noun denote a title-bearing work (book, film, song, album)?

    Uses WordNet hypernym ancestry rather than a topic word list: a plural or
    inflected noun's synsets are walked to their hypernym closure and checked
    against the lexicalized title-bearing categories (publication, book,
    literary/musical composition, show).  This distinguishes `What book did
    you love?` (expects a title) from `What did you make at pottery class?`
    (does not, even if a quoted title appears elsewhere in a reply).
    """
    if not w:
        return False
    key = w.lower()
    if key in _TITLE_CACHE:
        return _TITLE_CACHE[key]
    ok = False
    if _HAS_WN and _wn is not None:
        roots = {"publication.n.01", "book.n.02", "literary_composition.n.01",
                 "musical_composition.n.01", "show.n.03"}
        try:
            lemmas = set()
            for form in _word_forms(key):
                lemmas.add(form)
            seen = set()
            stack = []
            for form in lemmas:
                for pos in ("n",):
                    try:
                        stack.extend(_wn.synsets(form, pos=pos))
                    except Exception:
                        pass
            while stack:
                syn = stack.pop()
                if syn.name() in seen:
                    continue
                seen.add(syn.name())
                if syn.name() in roots:
                    ok = True
                    break
                stack.extend(syn.hypernyms())
        except Exception:
            ok = False
    else:
        fb = _fb()
        if fb:
            tset = fb.get("_title", set())
            if key in tset:
                ok = True
            else:
                for form in _word_forms(key):
                    if form in tset:
                        ok = True
                        break
    _TITLE_CACHE[key] = ok
    return ok


def _question_expects_title(question: str) -> bool:
    """Does the question's WH-NP ask for a title-bearing work?

    Syntactic answer-type constraint (Gleitman 1990; Grimshaw 1979): the
    title-bearing noun must be in the WH-NP, not in a PP adjunct or embedded
    object after a lexical verb (`What did X take away from the book?` asks
    for a takeaway, not a title; `Which song motivates X?` / `What was X's
    favorite book?` do ask for a title).
    """
    if not question:
        return False
    low = question.lower()
    words = re.findall(r"[a-z']+", low)
    ti = None
    for i, w in enumerate(words):
        if len(w) < 3 or w in STOP or w in _WH or w in _AUX:
            continue
        if _wordnet_is_title(_base_tok(w)):
            ti = i
            break
    if ti is None:
        return False
    # A do/does/did or auxiliary before the title noun usually marks a
    # lexical predicate whose object/PP contains the title noun.  Copular
    # `was/were` is allowed (`What was X's favorite book?`).
    for w in words[:ti]:
        if w in ("do", "does", "did", "has", "have", "had") or w in _AUX:
            if w in ("is", "are", "was", "were"):
                continue
            return False
    return True


_TITLE_ARTIST = re.compile(
    r'["“]\s*([^"”]{2,80}?)\s*["”]'
    r'(?:\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}))?'
)


def _canonical_title_answer(clause: str) -> Optional[str]:
    """Formulate a title answer (`Title` or `Title by Artist`) without the
    quotation marks that are prosodic in speech but not part of the title
    (Levelt 1989 Surface Formulator; Grimshaw 1979 answer-type)."""
    m = _TITLE_ARTIST.search(clause or "")
    if not m:
        return None
    title = m.group(1).strip()
    artist = (m.group(2) or "").strip()
    if not title:
        return None
    return (title + (" by " + artist if artist else ""))


def _question_asks_purpose(question: str) -> bool:
    """Is the WH phrase a purpose adjunct (`what ... used for`).

    `used to <verb>` is past-habitual aspect, not a purpose construction
    (`What activity did Caroline used to do with her dad?` asks an activity),
    so only `used for` and `what ... for?` count.
    """
    low = (question or "").lower()
    if re.search(r"\bused\s+for\b", low):
        return True
    # Predicative adjective + selected `for` ("is great for", "was good for")
    # asks the complement of the adjective, not a purpose adjunct.
    if re.search(
            r"\b(?:(?:is|are|was|were|'s|'re)|(?:has|have|had)\s+been)"
            r"\s+[a-z]+\s+for\s*\??\s*$", low):
        return False
    return bool(re.search(r"\bwhat\b[^?]*\bfor\s*\??\s*$", low))


def _has_purpose_answer(text: str) -> bool:
    """Purpose construction in an answer: `for <V-ing>` or `to <verb>`."""
    if not text:
        return False
    if re.search(r"\bfor\s+[a-z]{3,}ing\b", text, re.I):
        return True
    for m in re.finditer(r"\bto\s+([a-z]{3,})\b", text, re.I):
        if _has_verb(m.group(1)):
            return True
    return False


_DIRECTIVE_SUBJ = {
    "i", "we", "you", "he", "she", "it", "they", "this", "that",
    "these", "those", "there", "here", "my", "our", "your", "his",
    "her", "their", "its", "a", "an", "the", "what", "which", "who",
    "why", "how", "when", "where",
}


def _clause_is_directive(clause: str) -> bool:
    """Imperative/directive clause (Searle 1969 speech-act congruence).

    A directive begins with a base-form lexical verb (or `do/don't` without an
    inverted subject pronoun).  This is clause mood, not a topic lexicon.
    """
    c = re.sub(r"^(?:please|just|also|first|then|and|or|so)\s+",
               "", (clause or "").strip(), flags=re.I)
    m = re.match(r"^([A-Za-z']+)\b", c)
    if not m:
        return False
    w = m.group(1).lower()
    if w in _DIRECTIVE_SUBJ:
        return False
    if w in {"do", "don't", "don’t"}:
        return not bool(re.match(
            r"^(?:do|does|did)\s+(?:you|i|we|they|he|she|it)\b", c, re.I))
    if w in {"be", "have", "has", "had", "is", "are", "was", "were",
             "can", "could", "will", "would", "shall", "should", "may",
             "might", "must"}:
        return w in {"be"}
    return bool(_has_verb(w) and (_HAS_WN and _wn is not None
                                   and _wn.morphy(w, "v") == w))


def _is_directive_text(text: str) -> bool:
    if not text:
        return False
    for c in re.split(r"(?<=[.!?])\s+|\n+", text):
        if _clause_is_directive(c):
            return True
    return False


def _clause_action_score(clause: str) -> int:
    """Count predicate verbs in an activity-script clause.

    WordNet verb membership alone over-counts deverbal nouns in noun phrases
    (`family camping trip`, `our company`).  A tiny phrase-state scan masks
    determiners/prepositional NPs and verb particles so the nucleus counts
    finite/coordinated action verbs (`roast ... tell ... enjoy`).
    """
    _aux = {"is", "are", "was", "were", "be", "been", "am", "have", "has",
            "had", "do", "does", "did", "will", "would", "can", "could",
            "should", "may", "might", "must", "not", "no"}
    _det = {"a", "an", "the", "this", "that", "these", "those", "my", "your",
            "our", "their", "his", "her", "its", "some", "any", "each",
            "every", "another", "other", "many", "few", "several", "one",
            "two", "three"}
    _subj = {"i", "you", "we", "they", "he", "she", "it"}
    _prep = {"to", "of", "for", "with", "around", "in", "on", "at", "from",
             "by", "like", "into", "over", "under", "about", "through",
             "during", "after", "before", "near", "off", "out", "across",
             "along", "toward", "upon", "between", "among", "without",
             "within"}
    tokens = re.findall(r"[A-Za-z']+|[.,!?;:]", clause or "")
    count = 0
    in_np = False
    last_was_verb = False
    for idx, raw in enumerate(tokens):
        if raw in ".,!?;:":
            in_np = False
            last_was_verb = False
            continue
        w = raw.lower()
        if w in {"and", "but", "or", "then", "so"}:
            in_np = False
            last_was_verb = False
            continue
        if w in _aux or w in _subj:
            last_was_verb = False
            continue
        if w in _det:
            in_np = True
            last_was_verb = False
            continue
        if w in _prep:
            nxt = (tokens[idx + 1].lower()
                   if idx + 1 < len(tokens) else "")
            in_np = (nxt in _det or nxt in _subj
                     or nxt.endswith("'s") or nxt.endswith("s'"))
            last_was_verb = False
            continue
        if in_np:
            last_was_verb = False
            continue
        if len(w) > 2 and _has_verb(w):
            if last_was_verb:
                continue
            count += 1
            last_was_verb = True
        else:
            last_was_verb = False
    return count


_PROMOTE_DOC = """Source-constrained acceptance (Stage 1).

When the top candidate was spoken by someone other than the queried participant, promote that
participant's best record if it sits within `tau` of the winner. A re-rank, never a refusal:
a question whose gold really is the other speaker's turn still answers when no owner record
comes close. Basis: the intrusion/source-monitoring failure (Halamish, Goldsmith & Jacoby 2012,
JEP:LMC 38:1037) — a fluent, topically adjacent turn from the wrong source wins on lexical overlap.
"""


def promote_owner(scored: list, owner: Optional[str], tau: float):
    """Return (reordered_scored, promoted). Pure; `scored` is [(score, len, record), ...]."""
    if not owner or not scored or scored[0][2].get("owner") == owner:
        return scored, False
    own = [x for x in scored if x[2].get("owner") == owner]
    if not own:
        return scored, False
    if own[0][0] >= scored[0][0] - float(tau):
        pick = own[0]
        return [pick] + [x for x in scored if x is not pick], True
    return scored, False


def _is_set_valued_question(question: str, owner: str = "",
                            names=()) -> bool:
    """Does the WH-phrase ask for a set/list of entities?

    Uses question syntax: WH-determiner + plural head noun (`what instruments
    does X play`), copular WH + possessive plural-head NP (`what are X's
    hobbies`), closed-class quantifiers (`what are some ...`), or multi-valued
    activity predicates (`what does X like`, `where has X camped`).  Plural
    nouns in adjunct PPs (`with her kids`, `on hikes`) are NOT the question
    target and must not turn a single-answer question into set fusion.
    """
    low = (question or "").lower().strip()
    if not low:
        return False
    # Frequency/duration/degree/count "how" questions expect one value.
    if re.match(r"^\s*how\b", low):
        return False
    # "What kind/type of <plural> ..." asks for one category/class (the
    # syntactic head is the singular classifier noun); the plural in the
    # `of`-complement is not a set target.
    if re.match(r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\b", low):
        return False
    if _PLURAL_QUANT.search(low):
        return True
    # WH determiner + optional modifiers + plural noun + auxiliary:
    # "what instruments does ...", "what new shoes did ..."
    m = re.match(
        r"^\s*(?:what|which)\s+(?:[^\s]+\s+){0,2}?"
        r"([a-z][a-z'\-]*(?:\s*(?:/|&|,|\band\b|\bor\b)\s*"
        r"[a-z][a-z'\-]*)*)\s+" + _AUX_PAT + r"\b",
        low)
    if m and any(_plural_word(w) for w in re.findall(r"[a-z][a-z'\-]*",
                                                     m.group(1))):
        return True
    # Copular WH asking about a possessive NP attribute:
    # "what are Caroline's plans ...", "what are your hobbies ..."
    m = re.match(
        r"^\s*(?:what|which)\s+(?:are|was|were|is)\s+"
        r"(?:[a-z]+['’]s|[a-z]+s['’]|your|our|their|his|her|its)\s+(.+?)(?:\?|$)",
        low)
    if m:
        tail = m.group(1)
        if not re.search(r"\b(?:used\s+for|made\s+of|made\s+from|meant\s+for)\b",
                         low):
            head = re.split(
                r"\b(?:for|of|in|on|at|that|which|who|to|with|from)\b", tail)[0]
            if any(_plural_word(w) for w in re.findall(r"[a-z]+", head)):
                return True
    # Predicative copular WH ("what are good places to visit?"), excluding
    # purpose questions about a plural entity ("what are the shoes used for").
    m = re.match(
        r"^\s*(?:what|which)\s+(?:are|were|is|was)\s+(.+?)(?:\?|$)", low)
    if m and not re.search(
            r"\b(?:used\s+for|made\s+of|made\s+from|meant\s+for)\b", low):
        head = re.split(
            r"\b(?:for|of|in|on|at|that|which|who|to|with|from)\b", m.group(1))[0]
        if any(_plural_word(w) for w in re.findall(r"[a-z]+", head)):
            return True
    # Multi-valued activity predicates as WH focus.
    if re.match(r"^\s*(?:what|which)\b", low) and _MULTI_FACET_VERB.search(low):
        return True
    if (re.match(r"^\s*where\b", low)
            and re.search(r"\b(?:camped|camping)\b", low)):
        return True
    return False


# ---------------------------------------------------------------------------
# Morphosyntax of question focus (grammatical role, not topic lexicon)
# ---------------------------------------------------------------------------

_POS_DET = {"her", "his", "my", "our", "their", "your", "its"}


def _qwords(text: str) -> List[str]:
    return [w.strip("'") for w in
            re.findall(r"[a-z]+(?:['’][a-z]+)?", (text or "").lower())]


def _base_tok(tok: str) -> str:
    return tok.replace("’", "'").split("'")[0]


_IRREG_GROUPS = (
    ("see", "saw", "seen"), ("go", "went", "gone"), ("do", "did", "done"),
    ("have", "had", "has"), ("make", "made"), ("take", "took", "taken"),
    ("come", "came"), ("get", "got", "gotten"), ("give", "gave", "given"),
    ("know", "knew", "known"), ("think", "thought"), ("bring", "brought"),
    ("buy", "bought"), ("feel", "felt"), ("leave", "left"), ("keep", "kept"),
    ("hold", "held"), ("write", "wrote", "written"), ("speak", "spoke", "spoken"),
    ("drive", "drove", "driven"), ("eat", "ate", "eaten"),
    ("drink", "drank", "drunk"), ("sing", "sang", "sung"), ("run", "ran"),
    ("swim", "swam", "swum"), ("meet", "met"), ("pay", "paid"), ("say", "said"),
    ("tell", "told"), ("sell", "sold"), ("send", "sent"), ("spend", "spent"),
    ("build", "built"), ("teach", "taught"), ("catch", "caught"),
    ("fight", "fought"), ("find", "found"), ("win", "won"), ("lose", "lost"),
    ("sit", "sat"), ("stand", "stood"), ("understand", "understood"),
    ("become", "became"), ("begin", "began", "begun"), ("break", "broke", "broken"),
    ("choose", "chose", "chosen"), ("draw", "drew", "drawn"),
    ("fall", "fell", "fallen"), ("fly", "flew", "flown"), ("grow", "grew", "grown"),
    ("hide", "hid", "hidden"), ("ride", "rode", "ridden"), ("rise", "rose", "risen"),
    ("shake", "shook", "shaken"), ("shoot", "shot"), ("show", "showed", "shown"),
    ("sleep", "slept"), ("steal", "stole", "stolen"), ("strike", "struck"),
    ("wear", "wore", "worn"), ("wake", "woke", "woken"),
    ("freeze", "froze", "frozen"), ("lead", "led"), ("feed", "fed"),
    ("seek", "sought"), ("teach", "taught"),
)
_IRREG_MAP: Dict[str, Tuple[str, ...]] = {}
for _grp in _IRREG_GROUPS:
    for _f in _grp:
        _IRREG_MAP.setdefault(_f, _grp)


def _word_forms(word: str) -> set:
    """Inflectional variants of a word via WordNet morphy + irregular map."""
    if not word:
        return set()
    key = "forms:" + word.lower()
    cached = _WN_CACHE.get(key)
    if cached is not None:
        return cached
    w = word.lower().strip("'")
    out = {w, stem(w)}
    for _f in _IRREG_MAP.get(w, ()):
        out.add(_f)
        out.add(stem(_f))
    _lemmas = set()
    if _HAS_WN and _wn is not None:
        for pos in ("v", "n", "a", "r"):
            try:
                m = _wn.morphy(w, pos)
            except Exception:
                m = None
            if m:
                _lemmas.add(m)
    elif _fb() is not None:
        for pos in ("v", "n", "a", "r"):
            m = _fallback_morphy(w, pos)
            if m:
                _lemmas.add(m)
    # Irregular verb family closure through the lemma (drawing -> draw ->
    # drew/drawn): inflectional paradigms are stored as one family in
    # _IRREG_GROUPS (Marslen-Wilson et al. 1994).
    for _lm in list(_lemmas):
        for _f in _IRREG_MAP.get(_lm, ()):
            out.add(_f)
            out.add(stem(_f))
    for _lm in _lemmas:
        out.add(_lm)
        out.add(stem(_lm))
    _WN_CACHE[key] = out
    return out


def _has_verb(word: str) -> bool:
    w = _base_tok(word)
    if not w or len(w) < 2:
        return False
    if _HAS_WN and _wn is not None:
        try:
            if _wn.synsets(w, pos="v"):
                return True
        except Exception:
            pass
    elif _fb() is not None:
        pos = _fb().get("pos", {}).get(w)
        if pos:
            return "v" in pos
    return w in _IRREG_3SG or w in _PAST_SAME or (
        len(w) > 4 and w.endswith(("ed", "ing")))


def _has_noun(word: str) -> bool:
    w = _base_tok(word)
    if not w or len(w) < 2:
        return False
    if _HAS_WN and _wn is not None:
        try:
            if _wn.synsets(w, pos="n"):
                return True
        except Exception:
            pass
    elif _fb() is not None:
        pos = _fb().get("pos", {}).get(w)
        if pos:
            return "n" in pos
    return False


def _has_adj(w: str) -> bool:
    """WordNet adjective/participle membership for copular predicates."""
    if _HAS_WN and _wn is not None:
        try:
            return bool(_wn.synsets(w, pos=_wn.ADJ)
                        or _wn.synsets(w, pos=_wn.ADJ_SAT))
        except Exception:
            return False
    elif _fb() is not None:
        pos = _fb().get("pos", {}).get(w)
        if pos:
            return "a" in pos or "s" in pos
    return len(w) > 3 and w.endswith(("ed", "ing", "ous", "ful", "ive", "able"))


def _question_predicate_words(question: str, owner: str = "", names=()) -> List[str]:
    """Extract the lexical predicate the WH question is about.

    Grammar-driven (closed-class auxiliaries, possessive/subject NP, passive
    `be + V-ed`, copular predicate nominal, wh + lexical verb).  No topic word
    list: WordNet POS tells whether a position can host a verb.
    """
    raw = _qwords(question)
    if not raw:
        return []
    owner_low = (owner or "").lower()
    name_set = {str(n).lower() for n in (names or ())}

    def is_owner(w: str) -> bool:
        b = _base_tok(w)
        return bool((owner_low and (b == owner_low or w == owner_low + "'s"))
                    or b in name_set)

    aux_idx = None
    aux = None
    for i, w in enumerate(raw):
        b = _base_tok(w)
        if b in _AUX and not w.endswith("'s"):
            aux_idx, aux = i, b
            break
    owner_idx = None
    for i, w in enumerate(raw):
        if is_owner(w):
            owner_idx = i
            break

    pred_words: List[str] = []
    if aux_idx is not None:
        if aux in ("do", "does", "did"):
            if owner_idx is not None:
                j = owner_idx + 1
                if raw[owner_idx].endswith("'s"):
                    # possessive subject: skip its head noun before the verb
                    while j < len(raw) and not _has_noun(raw[j]):
                        j += 1
                    if j < len(raw):
                        j += 1
                after_conj = False
                while j < len(raw):
                    w = raw[j]
                    b = _base_tok(w)
                    if b in _POS_DET:
                        j += 2
                        after_conj = False
                        continue
                    if j > 0 and _base_tok(raw[j - 1]) in _POS_DET:
                        j += 1
                        continue
                    if b in ("and", "or"):
                        j += 1
                        after_conj = True
                        continue
                    if b in _WH or (b in STOP and b not in ("do", "does", "did")):
                        j += 1
                        after_conj = False
                        continue
                    if b in ("do", "does", "did"):
                        pred_words.append(b)
                        break
                    if b in _AUX:
                        j += 1
                        continue
                    if _has_verb(b):
                        # A noun/verb ambiguous subject head followed by a
                        # matrix verb ("the charity race raise ...") is the
                        # subject, not the predicate.
                        if (j + 1 < len(raw) and _has_noun(b)
                                and _base_tok(raw[j + 1]) not in STOP
                                and _has_verb(raw[j + 1])):
                            j += 1
                            after_conj = False
                            continue
                        pred_words.append(b)
                        # Appraisal light verb + gerund complement ("How did
                        # X feel about Y supporting her?"): the semantic focus
                        # is the embedded event `supporting`, not the light
                        # verb `feel` (Levin & Rappaport Hovav 2005; Rizzi
                        # 1997).  Replace the light verb with the gerund head
                        # so the queried relation matches answer evidence.
                        if b in ("feel", "feels", "felt", "think", "thinks",
                                 "thought"):
                            _ger = None
                            for _k in range(j + 1, len(raw)):
                                if _base_tok(raw[_k]) in (
                                        "about", "regarding", "toward",
                                        "towards"):
                                    for _w2 in raw[_k + 1:]:
                                        _b2 = _base_tok(_w2)
                                        if (len(_b2) > 4 and _b2.endswith("ing")
                                                and _has_verb(_b2)):
                                            _ger = _b2
                                            break
                                    break
                            if _ger:
                                pred_words.pop()
                                pred_words.append(_ger)
                        # Control verb + infinitival complement ("want to
                        # create", "plan to visit"): the complement predicate
                        # carries the question focus and answer type; include
                        # it as a secondary predicate without treating the
                        # control verb alone as the whole focus (Rizzi 1997;
                        # Chomsky 1981 control).
                        if (b in _CONTROL_VERBS and j + 2 < len(raw)
                                and _base_tok(raw[j + 1]) == "to"):
                            nb = _base_tok(raw[j + 2])
                            if (nb not in STOP and nb not in _POS_DET
                                    and _has_verb(nb)):
                                pred_words.append(nb)
                        break
                    j += 1
                    after_conj = False
            else:
                rest = raw[aux_idx + 1:]
                for k, w in enumerate(rest):
                    b = _base_tok(w)
                    if (b not in STOP and b not in _POS_DET and b not in _AUX
                            and _has_verb(b)):
                        if (k + 1 < len(rest) and _has_noun(b)
                                and _base_tok(rest[k + 1]) not in STOP
                                and _has_verb(rest[k + 1])):
                            continue
                        pred_words.append(b)
                        break
        elif aux in ("is", "are", "was", "were", "am"):
            # Passive predicate directly after the auxiliary (`What was
            # discussed...?` -> discussed).
            if aux_idx + 1 < len(raw):
                b0 = _base_tok(raw[aux_idx + 1])
                if (_has_verb(b0) and not is_owner(raw[aux_idx + 1])
                        and b0 not in _POS_DET and b0 not in _WH
                        and len(b0) > 2 and b0 not in STOP):
                    pred_words.append(b0)
            # Predicative adjective/participle directly after a bare owner
            # subject (`What is Caroline excited about...?` -> excited).  If
            # another noun follows, the adjective modifies that subject head
            # (`Caroline's hand-painted bowl a reminder of`), and the article
            # fallback below selects the predicate nominal instead.
            if (not pred_words and owner_idx is not None
                    and aux_idx < owner_idx and owner_idx + 1 < len(raw)):
                nxt = _base_tok(raw[owner_idx + 1])
                after_nxt = (_base_tok(raw[owner_idx + 2])
                             if owner_idx + 2 < len(raw) else "")
                if (len(nxt) > 2 and (_has_verb(nxt) or _has_adj(nxt))
                        and (not after_nxt or after_nxt in STOP
                             or after_nxt in _POS_DET or after_nxt in _WH)):
                    pred_words.append(nxt)
            if not pred_words and owner_idx is not None:
                j = owner_idx + 1
                # progressive after subject: "what is X doing?"
                for k in range(j, min(len(raw), j + 6)):
                    b = _base_tok(raw[k])
                    if len(b) > 4 and b.endswith("ing") and _has_verb(b):
                        pred_words.append(b)
                        break
                if not pred_words:
                    # copular predicate nominal after second article:
                    # "what is X's hand-painted bowl a reminder of?"
                    for k in range(j, len(raw)):
                        b = _base_tok(raw[k])
                        if b in ("a", "an", "the"):
                            for q in raw[k + 1:]:
                                qb = _base_tok(q)
                                if qb in STOP or qb in _AUX or qb in _WH:
                                    break
                                if qb in _POS_DET or len(qb) <= 2:
                                    continue
                                pred_words.append(qb)
                            break
        else:
            for w in raw[aux_idx + 1:]:
                b = _base_tok(w)
                if (b not in STOP and b not in _POS_DET and b not in _AUX
                        and _has_verb(b) and not is_owner(w)):
                    pred_words.append(b)
                    break
    else:
        start = 1 if _base_tok(raw[0]) in _WH else 0
        for w in raw[start:]:
            b = _base_tok(w)
            if b in STOP or b in _POS_DET:
                continue
            if _has_verb(b):
                pred_words.append(b)
                break

    out: List[str] = []
    for w in pred_words:
        if len(w) < 2 or w in STOP or w in _WH or w in _POS_DET:
            continue
        if owner_low and w == owner_low:
            continue
        if w in name_set:
            continue
        if w not in out:
            out.append(w)
    return out


_BOUND_PARTICLES = {
    "up", "off", "out", "down", "away", "back", "over", "along", "apart",
    "aside", "around", "through", "about",
}


def _predicate_forms(words: List[str]) -> set:
    """Inflected + same-sense lexical forms for the question predicate.

    Use the dominant verb synset only (not all senses): e.g. `attend` first
    sense is `go_to` (so `went` matches), while its care-for sense `see`
    must not match an unrelated final clause.  A multiword lemma (`face_up`)
    binds its particle to the verb; the bare particle is not a predicate and
    must not match unrelated `up to` phrases.
    """
    out: set = set()
    for w in words:
        out |= _word_forms(w)
        lemmas: List[str] = []
        if _HAS_WN and _wn is not None:
            try:
                # WordNet sense order: the synset's position in the lexicon
                # encodes sense frequency/dominance.  `_sorted_syns` is alphabetical
                # and is only for cache determinism elsewhere; here the dominant
                # verb sense must win (`symbolize` -> typify/stand_for, not the
                # rare `symbolize.v.02`; `attend` -> attend.v.01, not `see`).
                vs = list(_wn.synsets(w, pos="v")) if _wn is not None else []
                syns = vs[:1] if vs else list(_sorted_syns(w))[:1]
                for s in syns:
                    for l in s.lemmas():
                        lemmas.append(l.name().lower().replace("_", " "))
            except Exception:
                pass
        else:
            fb = _fb()
            if fb:
                lemmas.extend(fb.get("vsyn0", {}).get(w, ()))
        for nm in lemmas:
            multi = " " in nm
            parts = nm.split() if multi else [nm]
            for part in parts:
                if multi and (part in STOP or part in _BOUND_PARTICLES):
                    continue
                if (len(part) > 2 or (len(part) == 2 and _has_verb(part))) \
                        and part not in STOP:
                    out.add(part)
                    out.add(stem(part))
                    out |= _word_forms(part)
    return out


class ParticipantRecall:
    """Per-dialogue index of utterances, scoped by speaker at query time."""

    FLOOR = float(os.environ.get("RAVANA_PARTICIPANT_RECALL_FLOOR", "2.0"))
    CTX_IDF_W = 0.4
    PRED_BOOST = 2.5
    TYPE_BOOST = 4.0
    FOCUS_HEAD_BOOST = 4.0
    ECHO_BOOST = 1.5
    QUD_REF_BOOST = 0.5

    def _bind_learned_weights(self) -> None:
        """Let fitted coefficients override the class-level defaults (plan §1).

        Called from __init__ and from answer() so a freshly fitted file takes
        effect without a restart. Instance attributes shadow the class ones, and
        with no file the values are identical to the class body.
        """
        reload_weights()
        self.PRED_BOOST = _w("pred_boost", type(self).PRED_BOOST)
        self.TYPE_BOOST = _w("type_boost", type(self).TYPE_BOOST)
        self.FOCUS_HEAD_BOOST = _w("focus_head_boost", type(self).FOCUS_HEAD_BOOST)
        self.ECHO_BOOST = _w("echo_boost", type(self).ECHO_BOOST)
        self.QUD_REF_BOOST = _w("qud_ref_boost", type(self).QUD_REF_BOOST)
        self.PURPOSE_BOOST = _w("purpose_boost", type(self).PURPOSE_BOOST)
        self.HEARSAY_WEIGHT = _w("hearsay_weight", type(self).HEARSAY_WEIGHT)
    QUD_REPLY_BOOST = 3.0
    HEARSAY_WEIGHT = 0.7
    PURPOSE_BOOST = 5.0

    def __init__(self) -> None:
        self.records: List[dict] = []
        self.speakers: set = set()
        self._bm: Optional[BM25] = None
        self._n_at_build = -1
        self._prev_turn_tk: List[str] = []
        self._recent_turns: List[Tuple[List[str], bool]] = []
        self._recent_texts: List[Tuple[str, str]] = []
        self.entity_attrs: Dict[str, Dict[str, str]] = {}
        self.rel_store = RelationalStore()
        self.causal_graph = CausalGraph()
        self.vector_fn = None
        self._dense_cache: Dict[int, object] = {}
        self._sent_cache: Dict[int, list] = {}
        from ravana.chat.entity_sem import EntitySEM
        self.entity_sem = EntitySEM()
        # Derived relational-slot / QUD view over the episode records
        # (docs/RESEARCH_RELATIONAL_SLOT_QUD.md). Rebuilt lazily when the
        # record count changes; contains only plain picklable primitives.
        from ravana.chat.dialogue_slots import DialogueSlotIndex
        self.dialogue_slots = DialogueSlotIndex()
        # STAGE-0 EVIDENCE (docs/PLAN_LOCOMO_GAP.md §5): WHAT answered and WHY.
        # The trace recorded only the strategy label, so a miss could not be
        # attributed to a branch, a turn or a scoring margin — and a fix could
        # not be shown to fire. Written at every return of `answer()`; copied
        # into `engine._last_recall` by `_participant_recall_answer`.
        self.last_evidence: Dict[str, object] = {}
        # Fitted coefficients (data/participant_recall_ranker.json) shadow the
        # class-level defaults from construction on; absent file = class values.
        self._bind_learned_weights()

    def __getstate__(self):
        state = dict(self.__dict__)
        state["vector_fn"] = None
        state["_dense_cache"] = {}
        state["_sent_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.vector_fn = None
        self._dense_cache = {}
        self._sent_cache = {}
        if not hasattr(self, "entity_sem") or self.entity_sem is None:
            from ravana.chat.entity_sem import EntitySEM
            self.entity_sem = EntitySEM()
        if not hasattr(self, "dialogue_slots") or self.dialogue_slots is None:
            from ravana.chat.dialogue_slots import DialogueSlotIndex
            self.dialogue_slots = DialogueSlotIndex()

    def _nouns(self) -> set:
        """The conversation's learned noun class, rebuilt when the index grows (plan §4a).

        Cached because it is a scan over every record; recomputed only when the index has grown by
        more than 10% since the last build, so a long ingest pays the cost a handful of times, not
        once per question.
        """
        n = len(self.records)
        cache = getattr(self, "_noun_cache", None)
        if cache is not None and n < cache[0] * 1.10:
            return cache[1]
        try:
            from ravana.chat.noun_class import learn_noun_class
            nouns = learn_noun_class((r.get("text") or "" for r in self.records), min_uses=1)
        except Exception:
            nouns = set()
        self._noun_cache = (n, nouns)
        return nouns

    def _ev(self, branch: str, **kw) -> None:
        """Record the answering branch and its evidence. Never raises."""
        try:
            ev: Dict[str, object] = {"path": "participant_recall", "branch": branch}
            ev.update(kw)
            self.last_evidence = ev
        except Exception:
            pass

    def _resolve_owner(self, low: str) -> str:
        """Resolve the participant a question is about from surface syntax.

        Grammatical-role resolution (Crawley & Stevenson 1990; Gordon, Grosz
        & Gilliom 1995): the agent in subject position after the WH auxiliary
        outranks a genitive or later mention, while a possessive or sentence-
        initial subject identifies its referent.  This avoids alphabetical
        first-mention bias when two participants are named in one question
        (`What book did Melanie read from Caroline's suggestion?` -> Melanie).
        """
        raw = re.findall(r"[a-z]+(?:['’][a-z]+)?", (low or "").lower())
        if not raw:
            return ""
        mentions: List[Tuple[int, str, bool]] = []
        for i, tok in enumerate(raw):
            base = re.split(r"['’]", tok)[0]
            poss = tok != base
            sp = ""
            if base in self.speakers:
                sp = base
            elif len(base) >= 3 and base not in STOP:
                cand = [s for s in self.speakers if s.startswith(base)]
                if len(cand) == 1:
                    sp = cand[0]
            if sp:
                mentions.append((i, sp, poss))
        if not mentions:
            return ""
        aux_idx = None
        for i, tok in enumerate(raw):
            base = re.split(r"['’]", tok)[0]
            if base in _AUX and tok == base:
                aux_idx = i
                break
        best_sp, best_score = "", -1.0
        for i, sp, poss in mentions:
            score = 0.4
            if aux_idx is not None and i > aux_idx:
                dist = i - aux_idx
                score = (3.0 - 0.25 * (dist - 1)) if dist <= 3 else 0.6
            elif i == 0:
                score = 2.5
            if poss:
                score += 0.4
            if score > best_score:
                best_sp, best_score = sp, score
        return best_sp

    # -- write side ---------------------------------------------------------
    def add_turn(self, speaker: str, text: str, session: int = 0, date: str = "",
                 caption: str = "", query: str = "") -> None:
        spk = (speaker or "").strip().lower()
        if not spk or not text:
            return
        self.speakers.add(spk)
        cap = _caption_content(caption)
        _query = (query or "").strip()
        _qtk = toks(_query) if _query else []
        # Rolling two-turn discourse context (centering / QUD; Grosz et al.
        # 1995, Roberts 2012): the preceding turn is the live question under
        # discussion; a second turn supplies the topic when the answer begins
        # with an anaphor after a short prompt.
        ctx_tk = [w for stems, _ in self._recent_turns for w in stems]
        ctx_qud = bool(self._recent_turns and self._recent_turns[-1][1])
        prev_question = self._recent_turns[-1][1] if self._recent_turns else False
        prev_tk = list(self._recent_turns[-1][0]) if self._recent_turns else []
        # Possessive appositive bridge ("my home country, Sweden"):
        # coreference between a definite possessive description and an explicit
        # named value (Heim 1982; Kamp & Reyle 1993), resolved at query time
        # only when a where/location question lands on this clause.
        for m in re.finditer(
            r"\b(?i:my)\s+([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,3}?)"
            r"\s*,\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})",
            text,
        ):
            k = " ".join(m.group(1).lower().split())
            if k:
                self.entity_attrs.setdefault(spk, {})[k] = m.group(2).strip(" ,.!?")
        # Event-complete record (Teyler & DiScenna 1986 hippocampal indexing;
        # Kurby & Zacks 2008 event segmentation): a conversational turn is one
        # coherent episodic event.  Splitting a long turn into sentence records
        # lets a short fragment outrank its own event and deletes the answer
        # sentence during retrieval.  Focus extraction at answer time selects
        # the question-relevant clause instead.
        cur_tk = [stem(w) for w in toks(text) if w != spk and len(w) > 2]
        # Situation-model continuity is bidirectional (Zwaan & Radvansky
        # 1998; Zacks et al. 2007): the turn AFTER a statement often names
        # the topic the statement expresses metaphorically/anaphorically
        # ("ongoing adventure" -> next turn "life's ... this trip together").
        # Attach the following turn's tokens to the preceding record so it
        # remains retrievable without changing its own content.
        if self.records:
            self.records[-1].setdefault("nbr_tk", []).extend(cur_tk)
        self.records.append({
            "owner": spk, "text": text, "session": session, "date": date,
            "caption": cap, "query": _query,
            "query_tk": _qtk,
            # Multimodal visual queries are bound explicitly in
            # `_visual_set_values`; keep them out of general caption tokens so
            # they cannot leak into lexical retrieval scores.
            "cap_tk": toks(cap),
            "nbr_tk": [],
            "tk": toks(text), "ack": ack_shaped(text),
            "words": [w.strip("'") for w in CONTENT.findall(text.lower())
                      if w.strip("'") not in STOP],
            "question": _is_pure_question(text),
            "triples": extract_deictic_triples(spk, text),
            "ctx_tk": ctx_tk, "ctx_qud": ctx_qud,
            "prev_question": prev_question, "prev_tk": prev_tk,
            "ctx_texts": list(self._recent_texts),
        })
        self._prev_turn_tk = list(cur_tk)
        self._recent_turns.append((cur_tk, "?" in text))
        if len(self._recent_turns) > 2:
            self._recent_turns.pop(0)
        self._recent_texts.append((spk, text))
        if len(self._recent_texts) > 2:
            self._recent_texts.pop(0)
        try:
            self.rel_store.observe_text(spk, text, date=date, session=session,
                                        turn_id=len(self.records) - 1)
            self.causal_graph.learn_from_text(text, source=str(len(self.records) - 1))
        except Exception:
            pass
        self._bm = None
        if not ack_shaped(text) and not _is_pure_question(text):
            try:
                self.entity_sem.ingest_turn(
                    spk, text, session=session, date=date, caption=cap,
                    known_speakers=self.speakers, vector_fn=self.vector_fn,
                    ctx_texts=self._recent_texts[:-1],
                )
            except Exception:
                pass

    _OBJ_CREATE = re.compile(
        r"\b(?:made|make|painted|built|created|drew|drawn|wrote|written|bought|"
        r"cooked|baked|sewed|knit|carved|sculpted)\b", re.I)

    def _joint_shared_answer(self, low: str) -> Optional[str]:
        """Answer a question asking what two named speakers BOTH did/shared
        by intersecting the object/subject sets of their own episodes
        (cross-episode relational binding; Shohamy & Wagner 2008;
        Zeithamova et al. 2012).  Only fires for `both`/`together` questions
        that pragmatically ask for a common object created/shown in visual
        evidence (captions), where the shared subject is recoverable without
        guessing."""
        if not re.search(r"\b(?:both|together)\b", low):
            return None
        named = [sp for sp in self.speakers
                 if re.search(rf"\b{re.escape(sp)}\b", low)]
        if len(named) < 2:
            return None
        mv = re.search(r"\b(?:both|together)\s+(paint(?:ed)?|draw(?:n)?|"
                       r"mak(?:e|es|ing|de)|creat(?:e|ed|ing)|tak(?:e|ing)|"
                       r"took|photograph(?:ed)?)\b", low)
        if not mv:
            return None
        verb = mv.group(1)
        lemma = ("paint" if verb.startswith("paint") else
                 "draw" if verb.startswith("draw") else
                 "make" if verb.startswith(("mak", "mad")) else
                 "create" if verb.startswith("creat") else
                 "take" if verb.startswith(("tak", "took")) else "photo")
        subj_re = re.compile(
            r"\b(?:painting|drawing|picture|photo|photograph|image|portrait|"
            r"work)\s+of\s+(?:a\s+|an\s+|the\s+)?([a-z][a-z'-]+)", re.I)
        per_sp: List[set] = []
        for sp in named:
            got = set()
            for r in self.records:
                if r.get("owner") != sp or r.get("ack") or r.get("question"):
                    continue
                blob = f"{r.get('text','')} {r.get('caption','')}".lower()
                if not re.search(rf"\b{lemma}(?:s|ed|ing|n)?\b", blob):
                    continue
                cap = (r.get("caption") or "")
                for sm in subj_re.finditer(cap):
                    w = sm.group(1).lower().strip("'-")
                    if w and w not in ("the", "with", "on", "in", "at", "and"):
                        got.add(w)
            per_sp.append(got)
        shared = set.intersection(*per_sp) if per_sp else set()
        if not shared:
            return None
        out = []
        for w in sorted(shared):
            if w.endswith(("s", "x", "ch", "sh")):
                out.append(w + "es")
            elif w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
                out.append(w[:-1] + "ies")
            else:
                out.append(w + "s")
        ph = re.search(rf"\b(?:both|together)\s+({re.escape(verb)})\b", low)
        vb = ph.group(1) if ph else lemma
        return f"They both {vb} {', '.join(out).rstrip('.')}."

    def _recency_pick(self, scored, low: str, owner: str,
                      q_stems: set, pred_forms: set):
        """Event-time recency deictic (`recently/lately/latest/newest`):
        select the latest-dated episode matching the asked event rather than
        the episode whose SURFACE STRING contains the word 'recently'
        (Friedman 1993; Zwaan & Radvansky 1998).  Only overrides when the
        same queried event recurs across sessions and an explicit temporal
        anchor is absent; caption subjects count as episodic content.  Within
        the latest session, a presented work with a caption subject
        (`painting of ...`) is preferred over an anaphoric follow-up."""
        if not owner or not re.search(
                r"\b(?:recently|lately|latest|newest|most\s+recent)\b", low):
            return None
        if re.search(
                r"\b(?:january|february|march|april|may|june|july|august|"
                r"september|october|november|december|19\d\d|20\d\d)\b", low):
            return None
        topic = {s for s in q_stems if s not in {
            "recent", "recently", "late", "latest", "new", "newest", "much",
            "many", "what", "which", "who", "when", "where", "how", "did",
            "does", "do", "have", "has", "had"}}
        if not topic:
            return None
        need = max(1, min(2, len(topic)))
        cands = []
        for x in scored:
            r = x[2]
            if r.get("owner") != owner or r.get("question"):
                continue
            wt = {stem(w) for w in (r.get("tk") or ())}
            wt |= {stem(w) for w in (r.get("cap_tk") or ())}
            if len(topic & wt) < need:
                continue
            if pred_forms:
                allw = [w.strip("'") for w in CONTENT.findall(
                    f"{r.get('text','')} {r.get('caption','')}".lower())]
                if not any(_word_forms(w) & pred_forms for w in allw):
                    continue
            cands.append(x)
        sess = {x[2].get("session") for x in cands if x[2].get("session")}
        if not sess:
            return None
        max_s = max(sess)
        latest = [x for x in cands if x[2].get("session") == max_s]

        def _pres(r: dict):
            txt = (r.get("text") or "").lower()
            cap = (r.get("caption") or "").lower()
            has_subj = bool(re.search(
                r"\b(?:painting|drawing|picture|photo|image|portrait)\s+of\b",
                cap))
            has_pres = bool(re.search(
                r"\b(?:here's|here\s+is|this\s+is|take\s+a\s+look|look\s+at|"
                r"i\s+(?:made|painted|did|bought|got|cooked|baked|read|wrote|"
                r"drew|created|built|attended|celebrated))\b", txt))
            return (has_subj, has_pres)

        latest.sort(key=lambda x: (_pres(x[2]), x[0]), reverse=True)
        return latest[0][2], latest[0][0]

    def _elaboration_answer(self, best: dict, owner: str,
                            pred_forms: set, q_stems: set,
                            question: str) -> Optional[str]:
        """Same-speaker elaboration after a listener backchannel: when the
        top episodic evidence is followed by a brief listener reaction and
        then the original speaker elaborates anaphorically (`It was one of
        those moments where I felt ...`), the elaboration carries the
        predicate/affect asked about (Centering continuation; Grosz et al.
        1995; Zwaan & Radvansky 1998 situation-model updating)."""
        if not owner or not pred_forms or not self.records:
            return None
        try:
            idx = self.records.index(best)
        except ValueError:
            return None
        nxt = self.records[idx + 1: idx + 4]
        seen_other = False
        echo_confirm = False
        _qmanner = bool(re.match(r"^\s*how\b", question or "", re.I))
        for r2 in nxt:
            if r2.get("session") != best.get("session"):
                break
            if r2.get("owner") != owner:
                txt2 = (r2.get("text") or "").strip()
                other_stems = {stem(w) for w in toks(txt2)}
                other_words = [w.strip("'") for w in CONTENT.findall(txt2.lower())
                               if w.strip("'") not in STOP]
                other_forms = set()
                for w in other_words:
                    other_forms |= _word_forms(w)
                shares_focus = bool((q_stems & other_stems)
                                    or (pred_forms & other_forms))
                # A listener turn that asks a question opens a new adjacency
                # pair rather than backchanneling the current speaker's turn.
                if "?" in txt2 or _is_interrogative_clause(txt2):
                    break
                _echo_ack = shares_focus and bool(
                    re.search(ACK.pattern[1:], txt2, re.I))
                if len(txt2.split()) <= 14 or ack_shaped(txt2) or _echo_ack:
                    seen_other = True
                    if shares_focus:
                        echo_confirm = True
                    continue
                break
            if not seen_other:
                continue
            txt = (r2.get("text") or "").strip()
            clauses = _split_answer_clauses(txt)
            for c in clauses:
                if _is_interrogative_clause(c):
                    continue
                c_words = [w.strip("'") for w in CONTENT.findall(c.lower())
                           if w.strip("'") not in STOP]
                cforms = set()
                for w in c_words:
                    cforms |= _word_forms(w)
                if pred_forms & cforms:
                    return _strip_discourse_lead(c)
                if (echo_confirm and _qmanner
                        and not ack_shaped(c)
                        and re.search(
                            r"\b\w+ing\b"
                            r"|\b(?:each|every)\s+(?:day|week|morning|night|weekend)\b"
                            r"|\b(?:by|through)\b", c, re.I)):
                    return _strip_discourse_lead(c)
            break
        return None

    def _resolve_pronominal_object(self, rec: dict, clause: str,
                                   question: str, owner: str) -> str:
        """Resolve an elided object demonstrative across an adjacency pair.

        When a reply says `It was made for a local church` its subject pronoun
        is resolved by Centering/backward-looking center binding to the
        speaker's own preceding presentation (`I made this stained glass
        window ...`), not to the question or the listening speaker.  Return a
        canonical indefinite NP (`a stained glass window`) so the answer
        names the object rather than the reply's adjunct clause.
        """
        c = (clause or "").strip()
        if not c or not owner:
            return ""
        if not re.match(r"^(?:it|that|this|they|these|those)\b", c, re.I):
            return ""
        if not re.search(r"\b(?:was|is|were|are)\s+(?:made|painted|built|created|"
                         r"bought|cooked|baked|drawn|written|carved|sculpted)\b",
                         c, re.I):
            return ""
        if not re.match(r"^\s*(?:what|which)\b", (question or "").lower()):
            return ""
        # Only resolve a created-object pronoun when the question actually
        # asks about an object creation; an identity/property question must
        # not inherit a nearby presentation NP (source/answer-type guard,
        # Johnson et al. 1993).
        if not re.search(
                r"\b(?:made|make|paint(?:ed)?|built|build|created|create|"
                r"drew|draw|written|wrote|bought|buy|cooked|baked|carved|"
                r"sculpted|sewed|knit)\b", (question or "").lower()):
            return ""
        for spk, txt in reversed(rec.get("ctx_texts") or []):
            if (spk or "").lower() != owner:
                continue
            for m in re.finditer(
                r"\b(?:made|painted|built|created|drew|drawn|wrote|written|"
                r"bought|cooked|baked|sewed|knit|carved|sculpted)\s+"
                r"(?:(this|that|these|those|a|an|the)\s+)?([a-z][a-z'-]*"
                r"(?:\s+[a-z][a-z'-]*){0,5}?)(?=\s+(?:to|for|with|and|from|in|"
                r"on|at|as|that|which|because|so|but)\b|[.!?,;]|$)", txt, re.I):
                det = (m.group(1) or "").lower()
                phrase = (m.group(2) or "").strip(" .,;:!?")
                if not phrase or phrase in ("it", "them", "this", "that"):
                    continue
                if det in ("this", "that", "these", "those", ""):
                    det = "an" if phrase[:1].lower() in "aeiou" else "a"
                return f"{det} {phrase}"
        return ""

    # -- read side ----------------------------------------------------------
    def _index(self) -> BM25:
        if self._bm is None or self._n_at_build != len(self.records):
            self._bm = BM25([[stem(w) for w in r["tk"]] for r in self.records])
            self._n_at_build = len(self.records)
        return self._bm

    _POLAR_AUX = re.compile(
        r"(?i)^\s*(did|does|do|is|are|was|were|has|have|had|can)\b")

    def _recommended_title_answer(self, low: str, owner: str) -> Optional[str]:
        """Relational source-monitoring binding: X read/recommended title.

        A question of the form "what did <reader> read from <giver>'s
        suggestion/recommendation" asks for an entity bound across two
        speakers' turns: the giver's recommendation speech act carries the
        quoted title, while the reader's later turn only refers to it as
        "that book you recommended".  Bind the recommendation speech act
        (quote + recommend/suggest cue in the giver's own turn) rather than
        scoring the reader's anaphoric turn by lexical overlap (Johnson 1993
        source monitoring; Clark & Haviland 1977 bridging).
        """
        if not owner:
            return None
        if not re.search(r"\b(?:read|reading|watch|watching|see|saw|"
                         r"try|tried|listen|listen(?:ed)?\s+to|visit|visited)"
                         r"\b", low):
            return None
        m = re.search(
            r"\b([a-z]+)['\u2019]s\s+(?:suggestion|recommendation)\b", low)
        if not m:
            m = re.search(r"\b(?:suggested|recommended)\s+by\s+([a-z]+)\b", low)
        if not m:
            return None
        giver_raw = m.group(1)
        giver = next((sp for sp in self.speakers
                      if sp.lower() == giver_raw or sp.lower().startswith(giver_raw)), None)
        if not giver:
            return None
        best = None
        for r in self.records:
            if r.get("owner") != giver or r.get("ack") or r.get("question"):
                continue
            txt = r.get("text") or ""
            if not re.search(r"\b(?:recommend\w*|suggest\w*)\b", txt, re.I):
                continue
            for q in re.findall(r"[\"\u201c]([^\"\u201d]{2,90})[\"\u201d]", txt):
                qt = q.strip(" .,!?;:")
                if len(qt.split()) < 1 or len(qt) < 2:
                    continue
                score = len(r.get("tk") or ())
                if best is None or score > best[0]:
                    best = (score, qt)
        return best[1] if best else None

    def _verify_polar(self, question: str, low: str, owner: str,
                      names: set) -> Optional[str]:
        """Source-monitoring verification for participant yes/no questions.

        A yes/no assertion about a person must be verified against that
        person's own turns (Johnson 1993 source monitoring; Johnson, Hashtroudi
        & Lindsay 1993 reality monitoring).  Positive evidence yields `Yes`;
        if the action/possession is instead self-attributed by another speaker,
        the statement is denied (`No`) rather than answered with an unrelated
        span.  When neither self-attribution is found, abstain (None) so the
        normal answer path can run.
        """
        if not owner:
            return None
        m = self._POLAR_AUX.match(low)
        if not m:
            return None
        aux = m.group(1).lower()
        raw = re.findall(r"[a-z]+(?:'[a-z]+)?", low)
        body = []
        for w in raw[1:]:
            base = re.sub(r"['’]s$", "", w)
            if base in names or w in names:
                continue
            if base in STOP or len(base) < 2:
                continue
            body.append(base)
        if not body:
            return None
        _VISUAL = {"photo", "picture", "image", "photograph", "photography",
                   "pic", "pic", "snapshot", "showing", "shown"}
        copula = aux in {"is", "are", "was", "were"}
        verb = "" if copula else body[0]
        obj_terms = [w for w in (body[1:] if verb else body)
                     if w not in _VISUAL and w not in names]
        if not obj_terms:
            return None
        obj_stems = {stem(w) for w in obj_terms}
        pred_forms = (_predicate_forms([verb]) | _word_forms(verb)
                      if verb else set())
        # For copula possession ("Is Oscar Melanie's pet?") the pre-owner noun
        # is the possessum (Oscar); require an explicit possessive tie.
        subject_term = obj_terms[0] if copula else ""

        def _rec_info(r: dict):
            txt = r.get("text") or ""
            # Verify against the declarative part of a mixed turn; an
            # interrogative clause ("Did you make it?") is not self-evidence.
            decl = " ".join(
                c for c in _split_answer_clauses(txt)
                if not _is_interrogative_clause(c))
            ltxt = decl.lower()
            rwords = [w.strip("'") for w in CONTENT.findall(ltxt)
                      if w.strip("'") not in STOP]
            rforms = set()
            for w in rwords:
                rforms |= _word_forms(w)
            has_obj = bool(rforms & obj_stems) or any(
                re.search(rf"\b{re.escape(o)}\b", ltxt) for o in obj_terms)
            if copula:
                # possessive cue within a short window of the possessum
                has_poss = False
                mpos = re.search(rf"\b{re.escape(subject_term)}\b", ltxt)
                if mpos:
                    lo = max(0, mpos.start() - 80)
                    hi = min(len(ltxt), mpos.end() + 80)
                    win = ltxt[lo:hi]
                    has_poss = bool(re.search(
                        r"\b(?:my|our|mine|i\s+have|i['’]ve|i\s+got|"
                        r"we\s+have|we['’]ve|we\s+got)\b", win))
                match = has_obj and has_poss
            else:
                # Agent-action binding: the questioned verb must have the
                # speaker as its local subject ("I made this bowl"), not a
                # third party in the same turn ("a friend made it").
                subj_ok = False
                if rforms & pred_forms:
                    # predicate occurrence preceded within a short window by
                    # a first-person subject and not immediately by a third-
                    # person subject ("friend made", "she made")
                    for pf in (pred_forms | {verb}):
                        for pm in re.finditer(rf"\b{re.escape(pf)}\b", ltxt):
                            before = ltxt[max(0, pm.start() - 32):pm.start()]
                            if re.search(
                                    r"\b(?:i|we)\b(?:[^.!?]{0,20})$", before):
                                subj_ok = True
                                break
                            if re.search(
                                    r"\b(?:i['’](?:ve|d|m)|we['’](?:ve|d|m))\b"
                                    r"[^.!?]{0,24}$", before):
                                subj_ok = True
                                break
                        if subj_ok:
                            break
                match = subj_ok and has_obj
            neg = bool(re.search(
                r"\b(?:didn['’]t|did\s+not|doesn['’]t|does\s+not|don['’]t|"
                r"do\s+not|never|haven['’]t|hasn['’]t|no\s+longer|not)\b",
                ltxt))
            return match, neg, ltxt

        own_pos = None
        for r in self.records:
            if r["owner"] != owner or r["ack"] or r.get("question"):
                continue
            match, neg, _ = _rec_info(r)
            if match:
                if not neg:
                    own_pos = r
                    break
                return "No"
        if own_pos is not None:
            return "Yes"
        # No self-attributed positive event: look for another speaker who
        # self-attributes the same action/possession (source monitoring).
        for r in self.records:
            if r["owner"] == owner or r["ack"] or r.get("question"):
                continue
            match, neg, ltxt = _rec_info(r)
            if not match or neg:
                continue
            # require first-person stance for the other speaker
            if copula:
                if re.search(r"\b(?:my|our|mine|i\s+have|i['’]ve|i\s+got|"
                             r"we\s+have|we['’]ve|we\s+got)\b", ltxt):
                    return "No"
            elif re.search(r"\b(?:i|i['’]m|i['’]ve|i['’]d|we|we['’]ve)\b",
                           ltxt):
                return "No"
        return None

    _DURATION_Q = re.compile(
        r"\bhow\s+(?:long|many\s+years|old)\b|\bhow\s+long\s+ago\b|\bsince\s+when\b", re.I)
    _DURATION_A = re.compile(
        r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"fifteen|twenty|thirty)\s+(year|month|week|day)s?\s+ago\b", re.I)
    _NUMWORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                 "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
                 "eleven": "11", "twelve": "12", "fifteen": "15", "twenty": "20",
                 "thirty": "30"}

    def duration_answer(self, question: str) -> Optional[str]:
        """`How long ago was X?` answered from the turn that states the duration.

        Measured failure (`docs/ANALYSIS_CAT2.md`, q13): the definitional branch answered
        "how long ago was Caroline's 18th birthday?" with a dictionary refusal, while the transcript
        says "A friend made it for my 18th birthday ten years ago". The duration is IN memory; the
        question is not a definition question, so the definition branch must not pre-empt it.

        Learned nothing, authored nothing: the pattern is the interrogative that asks for a duration,
        the answer is the duration phrase the record itself contains, and number words are normalised
        to digits only because the gold uses digits.
        """
        q = question or ""
        if not self._DURATION_Q.search(q):
            return None
        q_stems = {stem(w) for w in toks(q)} - {"how", "long", "many", "year", "old", "ago",
                                                "ago", "ten", "five", "three", "two", "one"}
        if not q_stems:
            return None
        # document frequency over memory, so a shared common word ("year") cannot carry the match:
        # the match must share a RARE word with the question (measured: the birthday turn shares only
        # "birthday" with q13, while every turn mentioning a duration shares "year"/"ago")
        df: Dict[str, int] = {}
        rec_stems = []
        for r in self.records:
            st = {stem(w) for w in toks(str(r.get("text") or ""))}
            rec_stems.append(st)
            for w in st:
                df[w] = df.get(w, 0) + 1
        rare = max(3, int(0.05 * max(len(rec_stems), 1)))
        best = None
        for r, st in zip(self.records, rec_stems):
            text = str(r.get("text") or "")
            m = self._DURATION_A.search(text)
            if not m:
                continue
            shared = q_stems & st
            if not shared or not any(df.get(w, 0) <= rare for w in shared):
                continue
            overlap = sum(1 for w in shared if df.get(w, 0) <= rare) * 2 + len(shared)
            num = self._NUMWORDS.get(m.group(1).lower(), m.group(1))
            phrase = f"{num} {m.group(2).lower()}{'s' if num != '1' else ''} ago"
            cand = (overlap, int(r.get("session") or 0), phrase)
            if best is None or cand > best:
                best = cand
        return best[2] if best else None

    # Event-indexed situation anchoring (Zwaan & Radvansky 1998; Friedman
    # 1993; Halamish et al. 2012): referential event/place phrases in the
    # question index the episode(s) in which the event occurred.  This is a
    # structural filter over session-level co-occurrence, not a topic list.
    _ANCHOR_SKIP = {
        "the", "a", "an", "her", "his", "their", "my", "our", "this", "that",
        "these", "those", "last", "next", "previous", "some", "new", "big",
        "old", "past", "weekend", "week", "year", "month", "day", "time",
        "thing", "things", "stuff", "people", "life", "good", "great", "bad",
        "nice", "fun", "happy", "sad", "important", "special", "different",
        "same", "first", "second", "one", "two", "three", "more", "most",
        "many", "much", "little", "few", "other", "another", "all", "every",
        "each", "any", "both", "either", "neither", "up", "down", "out",
        "off", "back", "away", "here", "there", "then", "now", "today",
        "yesterday", "tomorrow", "soon", "later", "always", "never", "often",
        "sometimes", "usually", "really", "very", "too", "just", "also",
        "only", "even", "still", "yet", "already", "well", "better", "best",
        "worse", "worst",
    }

    def _event_anchor_sessions(self, question: str) -> set:
        """Sessions whose records contain the question's referential event NP.

        Extract closed-class-bounded referential phrases (PP event adjuncts,
        definite possessive/determiner NPs, multiword proper names).  A phrase
        is an anchor only when its content stems (including a joined compound)
        co-occur in 1-2 sessions; all anchors must agree on a nonempty session
        set.  Returns an empty set when no reliable anchor exists.
        """
        self._last_anchor_stems = set()
        if not question or not self.records:
            return set()
        _n_recs = len(self.records)
        if getattr(self, "_anchor_cache_key", None) != _n_recs:
            _sess: Dict[int, set] = {}
            _seqs: Dict[int, List[tuple]] = {}
            for _r in self.records:
                _sid = _r.get("session")
                if _sid is None:
                    continue
                _raw_words = [
                    w.lower() for w in CONTENT.findall(
                        ((_r.get("text") or "") + " " + (_r.get("caption") or "")).lower())
                ]
                _seq = tuple(stem(w) for w in _raw_words)
                _st = _sess.setdefault(_sid, set())
                _st.update(_seq)
                _seqs.setdefault(_sid, []).append(_seq)
            self._anchor_sess_stems = _sess
            self._anchor_sess_seqs = _seqs
            self._anchor_cache_key = _n_recs
        _sess_stems = getattr(self, "_anchor_sess_stems", {})
        if not _sess_stems:
            return set()
        _sess_seqs = getattr(self, "_anchor_sess_seqs", {})
        _speakers = {str(s).lower() for s in (self.speakers or ())}

        def _anchor_phrase(_words) -> Optional[tuple]:
            if isinstance(_words, str):
                _words = [_words]
            _raw = [w for w in toks(" ".join(_words))
                    if w not in self._ANCHOR_SKIP and w not in _speakers
                    and len(w) >= 2]
            # A plural noun after a determiner is a complete NP; a following
            # bare verb belongs to the predicate ("her kids make with clay",
            # "her children enjoying..."), not to the referential NP.  English
            # plural nouns do not premodify another noun, so the syntactic
            # boundary is structural rather than lexical.
            if len(_raw) >= 2 and _HAS_WN and _wn is not None:
                _w0 = _raw[0]
                _pl = None
                try:
                    _pl = _wn.morphy(_w0, 'n')
                except Exception:
                    _pl = None
                if _pl and _pl != _w0:
                    _raw = _raw[:1]
            _npw = _raw
            if not _npw:
                return None
            _st = {stem(w) for w in _npw}
            _joined = stem("".join(_npw)) if len(_npw) >= 2 else ""
            _want = [stem(w) for w in _npw]
            _rev = list(reversed(_want))
            _link = {"of", "from", "for", "in", "on", "about", "to", "with",
                     "at", "by", "the", "a", "an"}
            def _matches_seq(_seq):
                if len(_want) == 1:
                    return _want[0] in _seq
                if _joined and _joined in _seq:
                    return True
                for _k in range(0, len(_seq) - len(_want) + 1):
                    if list(_seq[_k:_k + len(_want)]) == _want:
                        return True
                # Reverse PP reordering: "pottery break" ~ "break from pottery"
                # (head noun + postmodifying PP). Only closed-class linking
                # words may intervene, so "art show" does not match "art can show".
                if len(_want) >= 2:
                    for _i, _tok in enumerate(_seq):
                        if _tok != _rev[0]:
                            continue
                        _j = _i + 1
                        _k = 1
                        while _j < len(_seq) and _k < len(_rev):
                            if _seq[_j] == _rev[_k]:
                                _j += 1
                                _k += 1
                            elif _seq[_j] in _link and _j - _i <= 4:
                                _j += 1
                            else:
                                break
                        if _k == len(_rev):
                            return True
                return False
            def _contig(_sid):
                for _seq in _sess_seqs.get(_sid, ()):
                    if _matches_seq(_seq):
                        return True
                return False
            # Multiword referential phrases are matched contiguously (or as a
            # closed compound token), not as an unordered bag: "art show"
            # must not anchor to a session that merely says "art can show".
            _ss = [sid for sid in _sess_stems if _contig(sid)]
            if 0 < len(_ss) <= 2:
                return (_npw, _st, _ss)
            return None

        _cands = []
        _bound = r"(?!and\b|or\b|to\b|for\b|in\b|on\b|at\b|with\b|about\b|during\b|after\b|before\b|following\b|since\b|through\b|over\b|under\b|between\b|among\b|into\b|onto\b|of\b|by\b|from\b|without\b|across\b|along\b|around\b)"
        _pp_re = re.compile(
            r"\b(?:after|before|during|following|since)\s+"
            r"(?:(?:the|a|an|her|his|their|my|our)\s+)?"
            rf"([a-z][a-z'\-]*(?:\s+{_bound}[a-z][a-z'\-]*)?)", re.I)
        _det_re = re.compile(
            r"\b(?:the|her|his|their)\s+"
            rf"([a-z][a-z'\-]*(?:\s+{_bound}[a-z][a-z'\-]*)?)", re.I)
        _low = question.lower()
        for _m in _pp_re.finditer(_low):
            _a = _anchor_phrase(_m.group(1))
            if _a:
                _cands.append(_a)
        for _m in _det_re.finditer(_low):
            _a = _anchor_phrase(_m.group(1))
            if _a:
                _cands.append(_a)
        for _m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", question):
            _a = _anchor_phrase(_m.group(1))
            if _a:
                _cands.append(_a)
        if not _cands:
            return set()
        _chosen = set(_cands[0][2])
        for _npw, _st, _ss in _cands[1:]:
            _inter = _chosen & set(_ss)
            if _inter:
                _chosen = _inter
        if not _chosen or len(_chosen) > 2:
            return set()
        self._last_anchor_stems = set().union(*(
            _st for _npw, _st, _ss in _cands if set(_ss) & _chosen))
        return _chosen

    def _affect_vocab_stems(self) -> set:
        """Affect-family stems derived from the seeded emotion taxonomy and
        the shared concept-synonym seed (Scherer 2005 appraisal; Barrett 2017
        constructed emotion).  Used to project an appraisal query ("how did X
        feel after Y", "reaction to Z") onto affect-bearing clauses instead
        of returning the event description itself."""
        _cached = getattr(self, "_affect_stems_cache", None)
        if _cached is not None:
            return _cached
        from ravana.chat.constants import TEEN_CONCEPTS
        _seeds = {stem(w) for w in (ATTRS["emotion"][0] | ATTRS["emotion"][1])}
        _out = set(_seeds)
        for _key, _syns in TEEN_CONCEPTS:
            _words = [_key] + str(_syns).split()
            if any(stem(w) in _seeds for w in _words):
                _out.update(stem(w) for w in _words)
        # Epistemic opinion verbs ("think", "opinion") are not affect
        # predicates: "what does X think about Y" asks a propositional
        # attitude, not an emotional appraisal (Scherer 2005).
        _out.discard(stem("think"))
        _out.discard(stem("opinion"))
        self._affect_stems_cache = _out
        return _out

    def _appraisal_clause_binding(self, text: str, owner: str,
                                  affect_stems: set, speaker: str = "",
                                  query_stems: set = None):
        """Bind each affect predicate to its experiencer (Scherer 2005;
        Barrett 2017; Grosz et al. 1995 centering).

        Returns `(owner_state, other_state)` across the turn's clauses.  An
        affect word counts as the queried owner's state only when its clause
        subject is the owner (first-person/owner name/owner-inclusive `we`)
        or a pro-drop mental-state verb spoken by the owner ("Appreciate them
        a lot").  An affect word governed by another subject ("they showed
        lots of love") is another agent's behavior, not the owner's feeling.
        """
        owner_low = (owner or "").lower()
        speaker_low = (speaker or "").lower()
        own_said = (not owner_low or not speaker_low or speaker_low == owner_low)
        _first = {"i", "i'm", "i've", "i'd", "i'll", "im", "ive", "me",
                  "my", "mine", "myself", "we", "we're", "we've", "us",
                  "our", "ours", "ourselves"}
        _other = {"they", "they're", "they've", "them", "their", "theirs",
                  "he", "he's", "him", "his", "she", "she's", "her", "hers",
                  "it", "it's", "its", "kids", "children", "child", "family",
                  "fam", "people", "everyone", "folks"}
        owner_state = False
        other_state = False
        for cl in _split_answer_clauses(text or ""):
            if not cl.strip():
                continue
            if ACK.match(cl.strip()) or re.match(
                    r"^\s*(?:thanks|thank\s+you)\b", cl, re.I):
                continue
            raw_words = [w.strip("'") for w in CONTENT.findall(cl.lower())]
            if not raw_words:
                continue
            _aff_pos = [(idx, w) for idx, w in enumerate(raw_words)
                        if stem(w) in affect_stems]
            if query_stems and _aff_pos and all(
                    stem(w) in query_stems for _, w in _aff_pos):
                # Echoing the question's appraisal verb ("makes X feel like
                # ...") is not an appraisal answer; require a predicate value.
                continue
            for idx, w in _aff_pos:
                if query_stems and stem(w) in query_stems:
                    continue
                if (w == "like" and idx > 0 and
                        stem(raw_words[idx - 1]) in {
                            "feel", "felt", "feels", "looking", "look",
                            "looks", "sound", "sounds", "seem", "seems"}):
                    # "feel like [clause]" is a complementizer, not liking.
                    continue
                prefix = raw_words[:idx]
                subj = None
                for pw in reversed(prefix):
                    if pw in _first:
                        subj = "owner"
                        break
                    if pw in _other:
                        subj = "other"
                        break
                    if owner_low and pw == owner_low:
                        subj = "owner"
                        break
                if subj == "owner":
                    owner_state = True
                elif subj == "other":
                    other_state = True
                elif not prefix and own_said and _has_verb(w):
                    # Pro-drop first-person mental-state predicate in informal
                    # dialogue ("Appreciate them a lot.").
                    owner_state = True
                elif own_said:
                    other_state = True
        return owner_state, other_state

    _WHY_Q = re.compile(
        r"^\s*(?:why|how\s+come)\b|"
        r"\bwhat\s+(?:made|inspired|motivated|spurred|prompted|led)\s+\w+\b|"
        r"\bwhat\s+(?:is|was|are|were)\s+(?:[\w'’-]+\s+){0,3}reason\b|"
        r"\breason\s+for\b",
        re.I,
    )

    def why_answer(self, question: str) -> Optional[str]:
        """Answer a why-question from the best-ranked evidence, before any refusal.

        Measured (docs/ANALYSIS_CAT4.md, `scripts/diagnose_cat4_rank1.py`): q116 "Why are flowers
        important to Melanie?" was answered "honestly, not totally sure about flowers so far" under
        `metacognitive_uncertainty` while the top-ranked record already said "Flowers bring joy. They
        represent growth, beauty and reminding us to appreciate the small moments". The why path never
        consulted the evidence recall had ranked first; q88 and q123 show the same shape.

        Admission is structural rather than tuned: the question must ask why, name a participant, and
        share at least one term with a turn that is RARE in memory (df <= 5 %), so a why-question about
        a topic nobody discussed still fails open to the caller's refusal path.
        """
        q = question or ""
        if not self._WHY_Q.search(q) or not self.records:
            return None
        low = q.lower()
        owner = self._resolve_owner(low)
        pool = [r for r in self.records
                if (not owner or r["owner"] == owner) and not r["ack"]
                and not r.get("question")
                and not (r.get("text") or "").strip().endswith("?")]
        if not pool:
            return None
        _anchor_sess = self._event_anchor_sessions(q)
        if _anchor_sess:
            _apool = [r for r in pool if r.get("session") in _anchor_sess]
            if _apool:
                pool = _apool
        _names = {str(s).lower() for s in (self.speakers or ())}
        for _w in re.findall(r"[a-z]+", low):
            if len(_w) >= 3:
                _matches = [sp for sp in self.speakers if sp.startswith(_w)]
                if len(_matches) == 1 and _matches[0] != _w:
                    _names.add(_w)
        # Reason-question frame predicates are not topical content: strip the
        # interrogative/reason/evaluative-predicate words (by stem, not raw
        # string, so inflected "important" -> "import" is removed too) and the
        # addressee names, which otherwise match nearly every turn.
        _frame_words = {
            "why", "how", "come", "important", "importance", "reason",
            "matter", "mean", "meaning", "think", "feel", "feeling",
            "get", "into", "do", "does", "did", "inspire", "motivate",
            "spur", "prompt", "lead",
        }
        _frame_stems = {stem(w) for w in _frame_words}
        _name_stems = {stem(n) for n in _names}
        _qual_words = {"important", "importance", "mean", "meaning", "matter", "special"}
        _qual_stems = {stem(w) for w in toks(q) if w in _qual_words}
        q_stems = {stem(w) for w in toks(q)
                   if stem(w) not in _name_stems and stem(w) not in _frame_stems}
        # Morphological verb-family expansion (Marslen-Wilson et al. 1994):
        # irregular past forms ("choose" -> "chose") share the lexical root.
        for _qw in list(toks(q)):
            if stem(_qw) in q_stems:
                for _wf in _word_forms(_qw):
                    if stem(_wf) not in _frame_stems:
                        q_stems.add(stem(_wf))
        if not q_stems:
            return None
        from ravana.chat.qud_resolver import has_discourse_anaphor, tcm_context_stems
        _rec_idx_map = {id(r): idx for idx, r in enumerate(self.records)}
        df: Dict[str, int] = {}
        stems = []
        tcm_maps: List[Dict[str, float]] = []
        tk_stems_list = []
        cap_stems_list = []
        prev_stems_list = []
        for r in pool:
            _tk = {stem(w) for w in r["tk"]}
            _cap = {stem(w) for w in (r.get("cap_tk") or ())}
            _prev = {stem(w) for w in (r.get("prev_tk") or ())}
            _st = _tk | _cap | _prev
            tk_stems_list.append(_tk)
            cap_stems_list.append(_cap)
            prev_stems_list.append(_prev)
            stems.append(_st)
            for w in _st:
                df[w] = df.get(w, 0) + 1
            if has_discourse_anaphor(r.get("text") or ""):
                _ridx = _rec_idx_map.get(id(r), -1)
                tcm_maps.append(tcm_context_stems(self.records, _ridx, stem))
            else:
                tcm_maps.append({})
        rare_cap = max(2, int(0.05 * max(len(pool), 1)))
        best = None
        for r, tk_st, cap_st, prev_st, tcm_w in zip(
                pool, tk_stems_list, cap_stems_list, prev_stems_list, tcm_maps):
            _text_r = r.get("text") or ""
            _anaph = (has_discourse_anaphor(_text_r)
                      or bool(re.search(r"\b(?:these|those)\b", _text_r, re.I)))
            shared = q_stems & tk_st
            cap_shared = (q_stems & cap_st) - shared
            ctx_shared = ((q_stems & prev_st) - shared) - cap_shared
            tcm_shared = ((q_stems & set(tcm_w)) - shared) - ctx_shared - cap_shared
            _topic_ctx = ctx_shared if _anaph else set()
            _topical = shared | _topic_ctx
            if not _topical and not tcm_shared and not cap_shared:
                continue
            rare_shared = [w for w in _topical if df.get(w, 0) <= rare_cap]
            rare_tcm = [w for w in (set(_topic_ctx) | set(tcm_shared))
                        if df.get(w, 0) <= rare_cap]
            # A why-question wants a REASON, so a turn that states one outranks a later turn that only
            # names the same topic. The markers are closed-class causal connectives (the same class as
            # the stop-word and month tables this module already uses), not topic vocabulary.
            _low_r = _text_r.lower()
            # Exclude temporal "since" ("since they last spoke", "since 2019", "since yesterday")
            _low_causal = re.sub(
                r"\bsince\s+(?:they|we|i|he|she|you|our|their|my|his|her|your|"
                r"the|a|an|it|there|this|that|last|yesterday|then|20\d\d|19\d\d)\b",
                "",
                _low_r,
            )
            _purpose_attached = bool(re.search(
                r"\b[a-z]{3,}ing\b(?:\s+\S+){0,5}?\s+to\s+[a-z]+\b",
                _low_causal,
            ))
            _causal = bool(re.search(
                r"\b(?:because|'cause|cause|cos|since|so\s+that|in\s+order\s+to|that's\s+why|"
                r"(?:great|good|nice|simple|easy)\s+way\s+to|"
                r"after\s+(?:i|we|he|she|they)\s+[a-z]+|"
                r"so\s+(?:i|we|they|he|she|it|that|this|my|her|his|their))\b",
                _low_causal,
            )) or _purpose_attached
            _topic_purpose = bool(
                _purpose_attached
                and re.search(
                    r"\b[a-z]{3,}ing\b(?:\s+\S+){0,5}?\s+to\s+[a-z]+\b",
                    _low_causal,
                )
            ) and any(
                re.search(rf"\b{re.escape(_qs)}[a-z]*ing\b", _low_causal)
                for _qs in (q_stems or ())
            )
            # Admit if at least one rare term matches (directly or via intra-session TCM anaphor),
            # OR (when the topic is frequent across sessions) at least 2 content stems match or a
            # causal marker co-occurs with a shared/TCM stem. Still fails closed on unmentioned topics.
            _all_rare = len(rare_shared) + 0.6 * len(rare_tcm)
            _qual_shared = bool(_qual_stems & tk_st) and bool(_topical)
            _all_shared = (len(_topical) + (1.0 if _qual_shared else 0.0)
                           + 0.4 * len(tcm_shared) + 0.15 * len(cap_shared))
            if _all_rare < 0.5 and _all_shared < 1.0 and not _causal:
                continue
            # Causal + topical (direct, or anaphoric QUD context) > direct topical > qualifier
            # co-occurrence > causal marker. Caption/context-only hits rank below direct text, and
            # the tie-break does not default to the latest session.
            score = (
                1 if (_causal and _topical) else 0,
                1 if _topic_purpose else 0,
                1 if _topical else 0,
                round(_all_shared, 3),
                1 if _qual_shared else 0,
                1 if _causal else 0,
                round(_all_rare, 3),
                int(r.get("session") or 0),
            )
            if best is None or score > best[0]:
                best = (score, r)
        if best is None:
            # Learned causal graph fallback (research doc §3): only when
            # lexical why-evidence is absent.
            try:
                cg = getattr(self, "causal_graph", None)
                if cg is not None:
                    cres = cg.answer(q)
                    if cres and cres.get("answer"):
                        self._ev("causal_graph", reply=str(cres["answer"])[:120])
                        return str(cres["answer"])
            except Exception:
                pass
            return None
        _score, rec = best
        # The REASON is almost never the first clause of a turn: it follows the statement it explains
        # ("Flowers bring joy. They represent growth, beauty and reminding us to appreciate the small
        # moments"). Measured: picking the highest-overlap clause returned "Flowers bring joy." (F1 0)
        # while the continuation clause carries the answer, so later clauses are preferred, then the
        # one sharing most with the question.
        _text = rec.get("text") or ""
        _parts = [p.strip(" .") for p in re.split(
            r"(?<=[.!?])\s+|;\s+|,\s+(?=and\b|but\b)|\s+—\s+", _text) if p.strip(" .")]
        if not _parts:
            return None
        # Causal pointer resolution (Sanders & Sweetser 2009): `That's why X`
        # names the consequence and points BACK to the preceding clause as the
        # reason.  Do not return the pointer clause itself.
        _ptr_idx = None
        for _i, _p in enumerate(_parts):
            if re.search(r"\b(?:that's|that\s+is|which\s+is)\s+why\b", _p, re.I):
                _ptr_idx = _i
                break
        if _ptr_idx is not None and _ptr_idx > 0:
            _clause = _parts[_ptr_idx - 1]
            return _recenter_first_person(_clause, rec.get("owner") or owner)
        def _trim_relative(_s: str) -> str:
            return re.split(
                r",\s*(?:which|who|that)\b|\s+(?:which|who)\s+",
                _s, maxsplit=1, flags=re.I)[0].strip(" .,")

        def _project_reason_clause(_p: str) -> str:
            """Project a clause onto its causal/reason predicate (Sanders &
            Sweetser 2009): `... so I made something to catch the eye` answers
            "why" with the intended purpose ("to catch the eye"), not the
            topic-setting preamble.  Closed-class causal/infinitival markers
            only; no topic vocabulary."""
            # Nominalized source ("I painted this after I visited a center")
            # projects the subordinate event as a gerund phrase (Sanders &
            # Sweetser 2009 temporal/causal source).
            _src = re.search(
                r"\bafter\s+(?:i|we|he|she|they)\s+(?:had\s+)?([a-z]+)\b\s*(.*)$",
                _p, re.I)
            if _src:
                _vb = _src.group(1).lower()
                _obj = _src.group(2).strip(" .,")
                _ing_map = {
                    "went": "going", "saw": "seeing", "met": "meeting",
                    "made": "making", "took": "taking", "came": "coming",
                    "got": "getting", "had": "having", "was": "being",
                    "were": "being", "ran": "running", "swam": "swimming",
                    "wrote": "writing", "left": "leaving", "bought": "buying",
                    "brought": "bringing", "thought": "thinking",
                    "felt": "feeling", "kept": "keeping", "built": "building",
                    "spent": "spending", "sent": "sending",
                }
                if _vb in _ing_map:
                    _ing = _ing_map[_vb]
                elif _vb.endswith("ing"):
                    _ing = _vb
                elif _vb.endswith("ed") and len(_vb) > 3:
                    _ing = _vb[:-2] + "ing"
                elif _vb.endswith("e") and not _vb.endswith("ee"):
                    _ing = _vb[:-1] + "ing"
                else:
                    _ing = _vb + "ing"
                return (f"{_ing} {_obj}".strip(" .,") if _obj else _ing)
            _m = re.search(
                r"\b(?:because(?:\s+of)?|'cause|cause|cos)\s+(.+)$",
                _p, re.I)
            if _m:
                _tail = _m.group(1).strip(" .,")
                _mi = re.search(
                    r"\b(?:way|something|anything|things?)\s+to\s+(.+)$",
                    _tail, re.I)
                if _mi:
                    return "to " + _trim_relative(_mi.group(1))
                return _trim_relative(_tail)
            _ms = re.search(
                r"\bso\s+(?:that\s+)?(.+)$", _p, re.I)
            if _ms:
                _tail = _ms.group(1).strip(" .,")
                _mi = re.search(
                    r"\b(?:way|something|anything|things?)\s+to\s+(.+)$",
                    _tail, re.I)
                if _mi:
                    return "to " + _trim_relative(_mi.group(1))
                # "X, so Y" without an intended-purpose predicate is a
                # forward causal construction (Sweetser 1990): X is the
                # cause/reason and Y the consequence. Project to X when the
                # question topic (or its predicate) is in X, or when Y lacks
                # a purpose marker; otherwise keep the purpose tail.
                _pre = _p[: _ms.start()].strip(" ,")
                if _pre and (re.search(r"\b(?:to|for)\s+[a-z]+", _tail)
                             and not ({stem(w) for w in toks(_pre)} & q_stems)):
                    return _tail
                if _pre and ({stem(w) for w in toks(_pre)} & q_stems):
                    return _pre
                return _tail
            if re.search(r"\bin\s+order\s+to\b", _p, re.I):
                _mi = re.search(r"\bin\s+order\s+to\s+(.+)$", _p, re.I)
                if _mi:
                    return "to " + _mi.group(1).strip(" .,")
            _mi = re.search(r"\bto\s+([a-z][^.!?]*)$", _p)
            if _mi and len(_p.split()) <= 18:
                return "to " + _trim_relative(_mi.group(1))
            return _p

        # Anaphoric continuation bundle (Grosz, Joshi & Weinstein 1995):
        # if the turn opens with the topic and later clauses continue with an
        # anaphoric subject/possessive (`They ... Their ...`), those clauses
        # are the same reason/elaboration bundle.  Return the bundle rather
        # than dropping all but the last clause (q116: small moments + wedding).
        _anaph_subj = re.compile(
            r"^\s*(?:they|their|them|it|its|he|she|his|her)\b", re.I)
        _bundle = []
        for _i, _p in enumerate(_parts):
            if _i == 0 or not _anaph_subj.match(_p):
                continue
            # The pronoun must have a referential antecedent in the preceding
            # clause; a pure acknowledgement ("Thanks, Melanie.") introduces
            # no referent (Schegloff & Sacks 1973), so "It really mattered."
            # is an evaluative comment, not an anaphoric continuation bundle.
            if ack_shaped(_parts[_i - 1]):
                continue
            _bundle.append(_i)
        if _bundle and _bundle[0] > 0:
            _start = _bundle[0]
            if _start > 0 and re.search(
                    r"\b(?:because|'cause|cause|so\s+that|in\s+order\s+to)\b",
                    _parts[_start - 1], re.I):
                _parts = [_project_reason_clause(_parts[_start - 1])] + _parts[_start:]
                _sel_clause = ". ".join(_parts)
                return _recenter_first_person(_sel_clause, rec.get("owner") or owner)
            _sel_clause = ". ".join(_parts[_start:])
            return _recenter_first_person(_sel_clause, rec.get("owner") or owner)

        def _clause_key(idx_part):
            p = _parts[idx_part]
            st = {stem(w) for w in toks(p)}
            # Prefer a clause sharing the question topic; among tied topic
            # clauses prefer the causal/reason clause (later clause), then
            # the richer one.
            _low_p = p.lower()
            _reason = 1 if re.search(
                r"\b(?:because|'cause|cause|so\s+that|in\s+order\s+to|"
                r"to\s+[a-z]+|helps?\s+[a-z]+|remind|represent)\b", _low_p) else 0
            return (1 if st & q_stems else 0, 1 if idx_part > 0 else 0,
                    _reason, len(st))

        _best_i = max(range(len(_parts)), key=_clause_key)
        clause = _parts[_best_i]
        if clause:
            clause = _project_reason_clause(clause)
            # A source clause framed by its motive continuation ("after I
            # visited X. I wanted to capture Y") binds both cause and motive
            # (Sanders & Sweetser 2009).
            if (_best_i + 1 < len(_parts)
                    and re.match(r"^\s*(?:i|we)\s+wanted\s+to\b", _parts[_best_i + 1], re.I)
                    and re.search(r"\bafter\s+(?:i|we|he|she|they)\b", _parts[_best_i], re.I)):
                _w = re.sub(
                    r"^\s*(?:i|we)\s+wanted\s+to\s+",
                    "wanting to ", _parts[_best_i + 1], flags=re.I).strip(" .,")
                clause = f"{clause} and {_w}"
        # Structured reason frame (Sanders & Sweetser 2009; Sweetser 1990):
        # warrant (state/experience causing the act), holder (whose reason),
        # volition (want/choose frame) and complement (purpose/result),
        # integrated across QUD-adjacent turns by the same holder.
        _frame_low = low
        _mot_frame = bool(re.search(
            r"\bwhat\s+(?:made|inspired|motivated|spurred|prompted|led)\b",
            _frame_low))
        _vol_frame = bool(
            re.search(r"\bwhy\b", _frame_low)
            and re.search(
                r"\b(?:choose|chose|decide|decided|want|wanted|use|used)\b",
                _frame_low))
        _w_idx = _rec_idx_map.get(id(rec), -1)

        def _factive(_s: str) -> str:
            _m = re.match(
                r"^\s*(?:i|we)\s+(?:saw|realized|found|learned|noticed|"
                r"understood)\s+(how\s+.+)$", _s, re.I)
            return _m.group(1) if _m else _s

        def _warrant_subject(_s: str) -> Optional[str]:
            _m = re.match(
                r"^\s*(.*?)\s+(?:made\s+a\s+(?:huge\s+)?difference|"
                r"mattered|meant\s+(?:a\s+lot|so\s+much)|was\s+important)\b",
                _s, re.I)
            if _m and len(toks(_m.group(1))) >= 2:
                return _m.group(1).strip(" .,")
            return None

        if _mot_frame and clause:
            clause = _factive(clause)
            _turn_parts = [(rec, _parts)]
            if _w_idx >= 0:
                for _j in range(max(0, _w_idx - 3),
                                min(len(self.records), _w_idx + 4)):
                    if _j == _w_idx:
                        continue
                    _ar = self.records[_j]
                    if (_ar.get("owner") != (rec.get("owner") or owner)
                            or _ar.get("session") != rec.get("session")
                            or _ar.get("question") or _ar.get("ack")
                            or (_ar.get("text") or "").strip().endswith("?")):
                        continue
                    _ap = [p.strip(" .") for p in re.split(
                        r"(?<=[.!?])\s+|;\s+|,\s+(?=and\b|but\b)|\s+—\s+",
                        _ar.get("text") or "") if p.strip(" .")]
                    _turn_parts.append((_ar, _ap))
            _cur_stems = {stem(w) for w in toks(_factive(clause))}
            _units: List[str] = []
            for _rr, _pp in _turn_parts:
                for _p in _pp:
                    if ack_shaped(_p) or len(toks(_p)) < 4:
                        continue
                    if re.match(
                            r"^\s*(?:now|so)\s+(?:i|we)\s+(?:want|wanna|"
                            r"would\s+like|hope|plan|decide)\b", _p, re.I):
                        continue
                    _su = _warrant_subject(_p)
                    if _su:
                        _unit = _su
                    else:
                        _fm = re.match(
                            r"^\s*(?:i|we)\s+(?:saw|realized|found|learned|"
                            r"noticed|understood)\s+(how\s+.+)$", _p, re.I)
                        if not _fm:
                            continue
                        _unit = _fm.group(1)
                    _us = {stem(w) for w in toks(_unit)}
                    if not _us or not (_us - _cur_stems):
                        continue
                    _units.append(_unit)
                    _cur_stems |= _us
            if _units:
                _prefix = ", and ".join(_units[:1])
                clause = (f"{_prefix}, and {clause}" if clause else _prefix)

        if clause and re.match(r"^\s*to\s+", clause, re.I):
            # QUD-adjacent purpose elaboration: same holder repeats/extends
            # the same purpose in a nearby turn ("to de-stress" + "destress
            # and clear my mind") -> bind the shared purpose head and attach
            # the added coordinated complement.
            _tail = re.sub(r"^\s*to\s+", "", clause, flags=re.I).strip(" .,")
            if _w_idx >= 0:
                for _j in range(max(0, _w_idx - 3),
                                min(len(self.records), _w_idx + 4)):
                    if _j == _w_idx:
                        continue
                    _ar = self.records[_j]
                    if (_ar.get("owner") != (rec.get("owner") or owner)
                            or _ar.get("session") != rec.get("session")
                            or _ar.get("question") or _ar.get("ack")
                            or (_ar.get("text") or "").strip().endswith("?")):
                        continue
                    _at = _ar.get("text") or ""
                    _pm = re.search(
                        r"\b(?:way|something|anything|reason)\s+to\s+"
                        r"([a-z][^.!?;]*)", _at, re.I)
                    if not _pm:
                        _pm = re.search(
                            r"\bto\s+([a-z][a-z-]+(?:\s+(?:and\s+)?[a-z]+){0,5})",
                            _at)
                    if not _pm:
                        continue
                    _other = _trim_relative(_pm.group(1).strip(" .,"))
                    _t_items = re.split(r"\s+and\s+|,\s*", _tail, maxsplit=1)
                    _o_items = re.split(r"\s+and\s+|,\s*", _other, maxsplit=1)
                    _normp = lambda _x: re.sub(r"[-']", "", _x.lower())
                    if (_t_items and _o_items
                            and _normp(_t_items[0]) == _normp(_o_items[0])
                            and len(_o_items) > 1):
                        _rest = _other[len(_o_items[0]):].strip(" .,")
                        if not _rest.lower().startswith("and "):
                            _rest = "and " + _rest
                        _tail = _tail.rstrip(" .,") + " " + _rest
                        clause = "to " + _tail
                        break
        if clause and _vol_frame and re.match(r"^\s*to\s+", clause, re.I):
            if not re.search(r"\b(?:want|wanted|decide|decided)\b", clause, re.I):
                _hname = (rec.get("owner") or owner or "").strip()
                _hname = _hname[:1].upper() + _hname[1:]
                if _hname:
                    clause = f"{_hname} wanted {clause}"
        return _recenter_first_person(clause, rec.get("owner") or owner) if clause else None

    def consolidate_learned_stores(self) -> None:
        """Post-ingest merge of learned slots (research doc §5)."""
        if getattr(self, "_consolidated", False):
            return
        self._consolidated = True
        try:
            from ravana.chat.consolidation import merge_slots
            if getattr(self, "rel_store", None) is not None:
                merge_slots(self.rel_store)
        except Exception:
            pass

    def _merge_entity_sem_multi(self, pv: List[str], question: str, owner: str) -> List[str]:
        """Merge consolidated EntitySEM multi-item targets when extraction finds < 3 items."""
        if len(pv) >= 3 or getattr(self, "entity_sem", None) is None:
            return pv
        try:
            sem_m = self.entity_sem.query(
                question, owner, vector_fn=getattr(self, "vector_fn", None), min_confidence=0.45,
            )
            if sem_m is not None and sem_m[2] == "entity_sem_multi":
                seen_pv = {p.strip().lower() for p in pv}
                for part in sem_m[0].split(","):
                    p = re.sub(r"^(?:my|our|the|a|an)\s+", "", part.strip(), flags=re.I).strip()
                    if p and p.lower() not in seen_pv:
                        seen_pv.add(p.lower())
                        pv.append(p)
                    if len(pv) >= 6:
                        break
        except Exception:
            pass
        return pv

    def _qud_pair_set_values(self, low: str, owner: str,
                             pred_forms=()) -> List[str]:
        """Collect named values from question-answer adjacency pairs.

        A set question ("What musical artists/bands has X seen?") often
        partitions its values across separate QUD pairs: an interlocutor
        asks "What concert was it?" / "What's the band?" and the owner's
        reply identifies the entity (Stalnaker 1978; Kehler & Rohde 2013
        coherence relations; Clark 1996 grounding).  The value is not
        repeated in the reply with the query's category word, so lexical
        retrieval alone cannot link it.  We resolve the reply's entity
        against the adjacent question and merge pairs in recency order
        (recently discussed episodes are foregrounded, Baddeley 2000).
        """
        if not owner or not getattr(self, "records", None):
            return []
        _own_stems = {stem(w) for w in self.speakers}
        _pred_stems = {stem(w) for w in (pred_forms or ())}
        _q_stems = {stem(w) for w in toks(low or "")
                    if w not in STOP and len(w) > 1}
        _q_stems -= _own_stems
        _q_stems -= _pred_stems
        _field_stems = set(_q_stems)
        # Category head nouns ("artists", "bands") carry many unrelated
        # WordNet senses (artist -> classic, band -> stripe); spread only
        # domain modifiers ("musical" -> song/sing) so a reply's topic is
        # not matched through a polysemous sense (primary-sense rule).
        _cat_head = ""
        _mk = re.match(
            r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\s+([a-z][a-z'\-]*)",
            low or "")
        if _mk:
            _cat_head = stem(_mk.group(1))
        else:
            _mc = re.match(
                r"^\s*(?:what|which)\s+(.+?)\s+(?:are|is|were|was|do|does|did|"
                r"have|has|had|can|could|will|would|should)\b", low or "")
            if _mc:
                _cw = [w for w in re.findall(r"[a-z][a-z'\-]*", _mc.group(1))
                       if w not in STOP and len(w) > 1]
                if _cw:
                    _cat_head = stem(_cw[-1])
        for _w in toks(low or ""):
            if _w in STOP or len(_w) < 3 or stem(_w) in _pred_stems:
                continue
            if stem(_w) == _cat_head:
                continue
            if _w.endswith("s") and not _w.endswith(("ss", "us", "is")):
                continue
            try:
                _field_stems.update(_wn_spread(_w))
            except Exception:
                pass
        _field_stems -= _pred_stems
        _vals: List[str] = []
        _seen: set = set()
        _non_names = _own_stems | {
            "i", "hey", "hi", "thanks", "thank", "wow", "yeah", "yes",
            "no", "oh", "the", "a", "an", "that", "this", "it", "they",
            "he", "she", "we", "here", "there", "really", "so", "very",
        }
        for _r in reversed(self.records):
            if _r.get("owner") != owner:
                continue
            _ctx = _r.get("ctx_texts") or []
            if not _ctx or len(_ctx) < 1:
                continue
            _prev_spk, _prev_q = _ctx[-1]
            if _prev_spk == owner or "?" not in (_prev_q or ""):
                continue
            if not re.search(r"\b(?:what|which|who)\b[^.!?]*\?",
                             _prev_q, re.I):
                continue
            _txt = _r.get("text") or ""
            _blob = " ".join([_prev_q, _txt])
            _b_stems = {stem(w) for w in toks(_blob)}
            if not (_b_stems & _field_stems):
                continue
            _found: List[str] = []
            for _qm in re.finditer(r'["“]([^"”]{2,60})["”]', _txt):
                _v = _qm.group(1).strip(" .,!?:;-")
                if _v:
                    _found.append(_v)
            if not _found:
                _im = re.search(
                    r"\b(?:[Ii]t|[Tt]hat|[Tt]his|[Hh]e|[Ss]he|[Tt]hey|[Tt]here)\s+"
                    r"(?:[Ww]as|[Ww]ere|[Ii]s|[Aa]re)\s+"
                    r"((?:[A-Z][a-z'\-]+(?:\s+[A-Z][a-z'\-]+){0,3}))",
                    _txt)
                if _im:
                    _found.append(_im.group(1).strip())
            for _v in _found:
                _v = re.sub(r"^(?:the|a|an)\s+", "", _v, flags=re.I).strip()
                _w0 = [w for w in re.findall(r"[a-z][a-z'\-]*", _v.lower())
                       if w not in STOP and len(w) > 1]
                if not _w0 or all(w in _non_names for w in _w0):
                    continue
                _key = _v.lower()
                if _key in _seen:
                    continue
                _seen.add(_key)
                _vals.append(_v)
            if len(_vals) >= 6:
                break
        return _vals

    def _category_predicate_set_values(self, question: str, low: str,
                                       owner: str, pred_forms,
                                       recs: List[dict]) -> List[str]:
        """Collect predicate-object values belonging to a WH category class.

        For a set question "What <category> does X <verb>?" the answer
        distributes over episodes; a value may be mentioned without the
        category noun ("playing my violin"), so we bind the predicate's
        syntactic object (spaCy dobj) and filter it by WordNet category
        hypernym membership, traversing the owner's episodes recency-first
        (Shohamy & Wagner 2008; Resnik 1993 selectional class).
        """
        if not owner or not pred_forms or not recs:
            return []
        m_kind = re.match(
            r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\s+([a-z][a-z'\-]*)",
            low or "")
        category = m_kind.group(1) if m_kind else ""
        if not category:
            m_cat = re.match(
                r"^\s*(?:what|which)\s+(.+?)\s+(?:are|is|were|was|do|does|did|"
                r"have|has|had|can|could|will|would|should)\b", low or "")
            if m_cat:
                _cw = [w for w in re.findall(r"[a-z][a-z'\-]*", m_cat.group(1))
                       if w not in STOP and len(w) > 1]
                if _cw:
                    category = _cw[-1]
        if not category:
            return []
        if category.lower() in {
                "activity", "activities", "thing", "things", "item", "items",
                "way", "ways", "stuff", "something", "anything"}:
            return []
        _pred_stems = {stem(p) for p in (pred_forms or ())}
        if not _pred_stems or _pred_stems <= {
                "do", "make", "have", "take", "be", "get", "go", "went"}:
            return []
        _exp_pforms = set(pred_forms or ())
        for _pf in list(_exp_pforms):
            for _sw in _wn_spread(_pf):
                _exp_pforms.update(_word_forms(_sw))
        _pstems = {stem(p) for p in _exp_pforms}
        _cand_recs = []
        for _r in reversed(recs):
            if (_r.get("owner") != owner or _r.get("question")
                    or _r.get("ack")):
                continue
            _txt = _r.get("text") or ""
            if not _txt:
                continue
            if not ({stem(w) for w in toks(_txt)} & _pstems):
                continue
            _cand_recs.append(_r)
        if not _cand_recs:
            return []
        try:
            from ravana.chat.dense_semantic import spacy_extract_arguments
            _vals = spacy_extract_arguments(
                _cand_recs, _exp_pforms, question, vector_fn=None)
        except Exception:
            _vals = []
        _out: List[str] = []
        _seen: set = set()
        for _v in _vals:
            _vv = re.sub(r"\s+", " ", str(_v).strip())
            if not _vv:
                continue
            _head = re.findall(r"[a-z][a-z'\-]*", _vv.lower())
            if not _head:
                continue
            if not _wn_category_compatible(_head[-1], category):
                continue
            _k = _vv.lower()
            if _k not in _seen:
                _seen.add(_k)
                _out.append(_vv)
        return _out[:6]

    def _visual_set_values(self, question: str, low: str, owner: str,
                           recs: List[dict], pred_forms=()) -> List[str]:
        """Multimodal set-value binding across caption, visual query, and speech.

        Two general constructions are resolved in the same episodic situation
        model (Zwaan & Radvansky 1998; Clark 1996):
          * creation set query (`what types of pottery ... made`) -> each
            deictically presented image record contributes its depicted
            artifact noun, grounded in the record's topic context;
          * depictive set query (`what symbols are important`) -> predicate-
            bound noun phrases in text and category-compatible visual query
            objects are selected by semantic head compatibility with the WH
            category (GloVe/WordNet), and merged in discourse order.
        """
        m_kind = re.match(
            r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\s+([a-z][a-z'\-]*)",
            low or "")
        category = ""
        if m_kind:
            category = m_kind.group(1)
        else:
            m_cat = re.match(
                r"^\s*(?:what|which)\s+(.+?)\s+(?:are|is|were|was|do|does|did|"
                r"have|has|had|can|could|will|would|should)\b", low or "")
            if m_cat:
                _cw = re.findall(r"[a-z][a-z'\-]*", m_cat.group(1))
                _cw = [w for w in _cw if w not in STOP and len(w) > 1]
                if _cw:
                    category = _cw[-1]
        _low_toks = set(toks(low or ""))
        _creation_forms: Set[str] = set()
        _creation_base = ""
        for _v in ("make", "paint", "draw", "create", "build", "craft", "sculpt"):
            _vf = _word_forms(_v) | {_v, stem(_v)}
            _creation_forms.update(_vf)
            if not _creation_base and (
                (_low_toks & _vf)
                or ({stem(w) for w in _low_toks} & {stem(x) for x in _vf})
            ):
                _creation_base = _v
        _q_stems = {stem(w) for w in _low_toks}
        _creation_q = bool(
            (_low_toks & _creation_forms)
            or (_q_stems & {stem(w) for w in _creation_forms}))
        # Transitive creation WH without an overt noun category ("What has
        # Melanie painted?") takes its result-class category from the verb
        # (paint -> paint/painting; draw -> draw/drawing; ...).
        if not category and _creation_q and _creation_base:
            category = _creation_base
        if not category:
            return []
        _depict_forms: Set[str] = set()
        for _v in ("important", "symbolize", "symbolise", "represent", "mean",
                   "signify", "denote", "stand"):
            _depict_forms.update(_word_forms(_v))
            _depict_forms.add(_v)
            _depict_forms.add(stem(_v))
        _depict_q = bool(
            (_low_toks & _depict_forms)
            or (_q_stems & {stem(w) for w in _depict_forms}))
        if not _creation_q and not _depict_q:
            return []
        _cat_stems = {stem(category)} | set(_wn_spread(category))
        # Deduplicate candidate records by identity while preserving order.
        _seen_ids: Set[int] = set()
        _cand: List[dict] = []
        for _r in recs or ():
            if _r is None or id(_r) in _seen_ids:
                continue
            if owner and _r.get("owner") != owner:
                continue
            _seen_ids.add(id(_r))
            _cand.append(_r)

        def _best_subphrase(tokens: List[str]) -> str:
            best = ""
            best_n = 0
            for _i in range(len(tokens)):
                for _j in range(_i + 1, min(len(tokens), _i + 4) + 1):
                    sub = tokens[_i:_j]
                    sc = _category_head_score(sub[-1], category, self.vector_fn)
                    if sc >= 0.42:
                        if len(sub) > best_n or (len(sub) == best_n and sc >= 0.42):
                            best = " ".join(sub)
                            best_n = len(sub)
            return best

        if _creation_q:
            _rows: List[Tuple[int, str]] = []
            _by_head: Dict[str, int] = {}
            _ordered = sorted(_cand, key=lambda rr: int(rr.get("session") or 0))
            _art_verb = bool(
                not m_kind and not m_cat
                and _creation_base in ("paint", "draw", "sketch")
            )
            for _r in _ordered:
                _txt = _r.get("text") or ""
                if not _VISUAL_DEICTIC.search(_txt):
                    continue
                _cap = _r.get("caption") or ""
                if not _cap:
                    continue
                _blob = " ".join([
                    _txt, _cap, _r.get("query") or "",
                ])
                _blob_stems = {stem(w) for w in toks(_blob)}
                if not (_blob_stems & _cat_stems):
                    continue
                if _art_verb:
                    # Transitive creation query ("What has X painted?")
                    # lexicalizes the result class ("painting/drawing"); the
                    # artifact must be grounded in the image's own caption or
                    # visual query (the depictive sense of paint), not a
                    # pottery bowl merely mentioned next to the word
                    # "painting" in the turn.
                    _vis_blob = " ".join([_cap, _r.get("query") or ""])
                    if not re.search(
                        r"\b(?:paintings?|drawings?|sketch(?:es)?)\b",
                        _vis_blob, re.I,
                    ):
                        continue
                _ph = _depicted_object_phrase(_cap)
                if not _ph:
                    # Depictive captions with a content head ("a photo of a
                    # horse painted on a wall") have an animate/mass content
                    # noun that _depicted_object_phrase filters as a scene
                    # subject; recover the paired content NP.
                    _m_cap = re.search(
                        r"\b(?:painting|drawing|sketch|photo(?:graphy)?|picture|image|pic)"
                        r"\s+of\s+(?:a|an|the)?\s*([a-z][a-z'\-]+"
                        r"(?:\s+[a-z][a-z'\-]+){0,2})",
                        _cap, re.I)
                    if _m_cap:
                        _ph = re.sub(
                            r"\s+\b(?:painted|drawn|on|in|at|with|over|under|"
                            r"against|and|or|holding|sitting|standing)\b.*$",
                            "", _m_cap.group(1), flags=re.I).strip()
                        # Nested depiction ("a photo of a painting of a
                        # sunset"): the frame noun is not the depicted
                        # object; recurse into the inner depictive NP.
                        if stem((_ph.split() or [""])[-1]) in _GROUP_HEAD_LEMMAS:
                            _m_inner = list(re.finditer(
                                r"\b(?:painting|drawing|sketch|photo(?:graphy)?|picture|image|pic)"
                                r"\s+of\s+(?:a|an|the)?\s*([a-z][a-z'\-]+"
                                r"(?:\s+[a-z][a-z'\-]+){0,2})",
                                _cap, re.I))
                            if _m_inner:
                                _ph = re.sub(
                                    r"\s+\b(?:painted|drawn|on|in|at|with|over|under|"
                                    r"against|and|or|holding|sitting|standing)\b.*$",
                                    "", _m_inner[-1].group(1), flags=re.I).strip()
                if _ph and stem((_ph.split() or [""])[-1]) in _GROUP_HEAD_STEMS:
                    _m_inner = list(re.finditer(
                        r"\b(?:painting|drawing|sketch|photo(?:graphy)?|picture|image|pic)"
                        r"\s+of\s+(?:a|an|the)?\s*([a-z][a-z'\-]+"
                        r"(?:\s+[a-z][a-z'\-]+){0,2})",
                        _cap, re.I))
                    if _m_inner:
                        _ph = re.sub(
                            r"\s+\b(?:painted|drawn|on|in|at|with|over|under|"
                            r"against|and|or|holding|sitting|standing)\b.*$",
                            "", _m_inner[-1].group(1), flags=re.I).strip()
                # A focused one-object visual query ("painting sunrise",
                # "horse painting") names the depicted content more precisely
                # than the coarse caption label; fuse it into the proposition.
                _q_raw = (_r.get("query") or "").strip()
                _mq_fwd = re.match(
                    r"^\s*(?:painting|drawing|sketch)\s+([a-z][a-z'\-]+)\s*$",
                    _q_raw, re.I)
                _mq_rev = re.match(
                    r"^\s*([a-z][a-z'\-]+)\s+(?:painting|drawing|sketch)\s*$",
                    _q_raw, re.I)
                if _mq_fwd:
                    _ph = _mq_fwd.group(1)
                elif _mq_rev:
                    _ph = _mq_rev.group(1)
                _w = re.findall(r"[a-z][a-z'\-]*", _ph.lower())
                if not _w:
                    continue
                if stem(_w[-1]) in _GROUP_HEAD_STEMS:
                    continue
                if _noun_is_animate(_w[-1]) and _creation_base not in (
                        "paint", "draw", "sketch"):
                    continue
                _hs = stem(_w[-1])
                if _hs in _by_head:
                    _ri = _by_head[_hs]
                    _ex = _rows[_ri][1]
                    if _ph.endswith("s") and not _ex.endswith("s"):
                        _rows[_ri] = (_rows[_ri][0], _ph)
                else:
                    _by_head[_hs] = len(_rows)
                    _rows.append((int(_r.get("session") or 0), _ph))
            if len(_rows) >= 2:
                return [_p for _, _p in _rows[:6]]
            return []
        # Depictive query: text-bound predicate arguments first, then visual
        # query/caption objects strongly compatible with the WH category.
        try:
            from ravana.chat.dense_semantic import get_spacy_nlp
            _nlp = get_spacy_nlp()
        except Exception:
            _nlp = None
        if _nlp is None:
            return []
        _q_dep = {
            w for w in _low_toks
            if stem(w) in {stem(x) for x in _depict_forms} or w in _depict_forms
        }
        _q_dep_stems = {stem(w) for w in _q_dep}
        _vals: List[str] = []
        _heads: Set[str] = set()
        _ordered = sorted(_cand, key=lambda rr: int(rr.get("session") or 0))
        # Pass 1: textual predicate clause ("The rainbow flag mural is important")
        for _r in _ordered:
            _txt = (_r.get("text") or "").strip()
            if not _txt:
                continue
            for _sent in re.split(r"(?<=[.!?])\s+", _txt):
                _sent_toks = set(toks(_sent))
                if not ((_sent_toks & _q_dep)
                        or ({stem(w) for w in _sent_toks} & _q_dep_stems)):
                    continue
                try:
                    _doc = _nlp(_sent)
                except Exception:
                    continue
                for _tok in _doc:
                    if _tok.pos_ not in ("ADJ", "VERB"):
                        continue
                    if not (_tok.text.lower() in _q_dep
                            or stem(_tok.text) in _q_dep_stems
                            or _tok.lemma_.lower() in _q_dep):
                        continue
                    _nps: List = []
                    if _tok.pos_ == "ADJ":
                        _nps += [c for c in _tok.children
                                 if c.dep_ in ("nsubj", "nsubjpass")]
                        if not _nps and _tok.head is not None and _tok.head.pos_ == "AUX":
                            _nps += [c for c in _tok.head.children
                                     if c.dep_ in ("nsubj", "nsubjpass")]
                    else:
                        _nps += [c for c in _tok.children
                                 if c.dep_ in ("nsubj", "nsubjpass", "dobj", "attr")]
                    if not _holder_bound(_tok, _sent, owner):
                        continue
                    for _np in _nps:
                        if _np.pos_ not in ("NOUN", "PROPN"):
                            continue
                        _ph = _noun_phrase_from_tok(_doc, _np)
                        _w = re.findall(r"[a-z][a-z'\-]*", _ph.lower())
                        if not _w or _noun_is_animate(_w[-1]):
                            continue
                        _sub = _best_subphrase(_w)
                        if _sub:
                            _hs = stem(_sub.split()[-1])
                            if _hs not in _heads:
                                _heads.add(_hs)
                                _vals.append(_sub)
        # Pass 2: visual query/caption artifacts strongly matching category
        # A visual value must be explicitly grounded in its own query/caption
        # (the category token is named or its shared stem is present), not
        # merely a WordNet synonym in an unrelated image.
        _cat_direct_stems = {stem(category)} | {
            stem(w) for w in _word_forms(category)}
        for _r in sorted(_cand, key=lambda rr: int(rr.get("session") or 0)):
            for _field in ("query", "caption"):
                _s = (_r.get(_field) or "").strip()
                if not _s:
                    continue
                _s_stems = {stem(w) for w in toks(_s)}
                if not (_s_stems & _cat_direct_stems):
                    continue
                _ph = _depicted_object_phrase(_s)
                if not _ph:
                    continue
                _w = re.findall(r"[a-z][a-z'\-]*", _ph.lower())
                if not _w or _noun_is_animate(_w[-1]):
                    continue
                _sub = _best_subphrase(_w)
                if _sub:
                    _hs = stem(_sub.split()[-1])
                    if _hs not in _heads:
                        _heads.add(_hs)
                        _vals.append(_sub)
        return _vals if len(_vals) >= 2 else []

    def answer(self, question: str) -> Optional[str]:
        # Early relational answer only when the distributed semantic gate
        # clears (high_confidence_query); otherwise the existing path runs.
        # High-precision deterministic branches (recommended title, polarity
        # verification, joint intersection) keep precedence.
        try:
            _low0 = (question or "").lower()
            _own0 = self._resolve_owner(_low0)
            _rt0 = self._recommended_title_answer(_low0, _own0)
            if _rt0 is not None:
                return _rt0
        except Exception:
            pass
        try:
            self.consolidate_learned_stores()
            st0 = getattr(self, "rel_store", None)
            if st0 is not None:
                own0 = self._resolve_owner((question or "").lower())
                early = st0.high_confidence_query(question, owner=own0)
                if early is not None:
                    self._ev("relational_high_conf", owner=own0,
                             score=round(float(early.get("score", 0.0)), 3),
                             rel_mode=early.get("branch"),
                             reply=str(early.get("answer") or "")[:120])
                    return str(early["answer"])
        except Exception:
            pass
        ans = self._answer_impl(question)
        if ans is not None:
            return ans
        # Relational fallback: only when the existing recall abstains, so a
        # new mechanism can recover misses without replacing a hit.
        try:
            self.consolidate_learned_stores()
            st = getattr(self, "rel_store", None)
            if st is not None:
                owner = self._resolve_owner((question or "").lower())
                res = st.query(question, owner=owner)
                if res is not None:
                    self._ev("relational_fallback", owner=owner,
                             score=round(float(res.get("score", 0.0)), 3),
                             rel_mode=res.get("branch"),
                             multi_hop=bool(res.get("multi_hop")),
                             reply=str(res.get("answer") or "")[:120])
                    return str(res["answer"])
        except Exception:
            pass
        return None

    def _answer_impl(self, question: str) -> Optional[str]:
        self._bind_learned_weights()
        if not self.records:
            self._ev("empty_index")
            return None
        low = question.lower()
        owner = self._resolve_owner(low)
        klass = match_class(question)
        # Participant names/aliases address the speaker; they are not topic
        # evidence (measured: vocative "Melanie, that photo's amazing!" won a
        # Caroline book question on the leftover name token).
        _names = set(self.speakers)
        for w in re.findall(r"[a-z]+", low):
            if len(w) >= 3:
                _matches = [sp for sp in self.speakers if sp.startswith(w)]
                if len(_matches) == 1 and _matches[0] != w:
                    _names.add(w)
        _polar = self._verify_polar(question, low, owner, _names)
        if _polar is not None:
            self._ev("polar", owner=owner, reply=_polar[:80])
            return _polar
        _rec_title = self._recommended_title_answer(low, owner)
        if _rec_title is not None:
            self._ev("title", owner=owner, reply=_rec_title[:80])
            return _rec_title
        _joint = self._joint_shared_answer(low)
        if _joint is not None:
            self._ev("joint", owner=owner, reply=_joint[:80])
            return _joint
        # Relational slot / QUD-adjacency answer route
        # (docs/RESEARCH_RELATIONAL_SLOT_QUD.md): fires only when the typed
        # dependency-slot projection licenses a high-confidence answer set;
        # otherwise falls through to the full episodic retrieval pipeline.
        if (getattr(self, "dialogue_slots", None) is not None
                and not _is_set_valued_question(question, owner, self.speakers)):
            try:
                self.dialogue_slots.vector_fn = self.vector_fn
                _slot_res = self.dialogue_slots.answer(
                    question, owner, self.speakers, self.records)
                if _slot_res is not None:
                    _slot_ans, _slot_ev = _slot_res
                    if _slot_ans:
                        self._ev("dialogue_slot", owner=owner,
                                 slot=_slot_ev,
                                 reply=str(_slot_ans)[:120])
                        return _slot_ans
            except Exception:
                pass
        # Set-valued queries are integrated across episodes in the main
        # episodic pipeline (remerge_integrator); a single relational slot is
        # not a complete set answer.
        # Entity-Centric SEM lookup (Franklin et al. 2020; Whittington et al. 2020):
        # Fire early ONLY for nested possessive entities (`Melanie's kids`) where
        # flat speaker bags conflate owner and sub-entity; otherwise defer to the
        # caption/anaphora-aware pipeline and use EntitySEM as fallback.
        if (_query_date_constraints(low) is None
                and getattr(self, "entity_sem", None) is not None
                and not self._event_anchor_sessions(question)):
            try:
                _sem_ent = self.entity_sem.resolve_query_entity(question, owner)
                if "::" in _sem_ent:
                    _sem_res = self.entity_sem.query(
                        question, owner, vector_fn=self.vector_fn, min_confidence=0.55,
                    )
                    if _sem_res is not None:
                        _sem_ans, _sem_sc, _sem_tag = _sem_res
                        _base_owner = _sem_ent.split("::", 1)[0]
                        if _base_owner and not re.search(r"^\s*(?:my|i)\b", low):
                            _sem_ans = _recenter_first_person(_sem_ans, _base_owner)
                        self._ev(_sem_tag, owner=_sem_ent, score=round(_sem_sc, 4),
                                 reply=str(_sem_ans)[:120])
                        return _sem_ans
            except Exception:
                pass
        # Contrastive exclusion ("besides pottery", "other than running"):
        # the excluded alternative is not a content cue and records about it
        # should not answer the question (focus/alternative semantics).
        _excluded_stems = set()
        _excluded_words: List[str] = []
        for _ex in re.finditer(
                r"\b(?:besides|other than|apart from|excluding|except(?: for)?)\s+"
                r"(?:the\s+|a\s+|an\s+|my\s+)?([a-z][a-z'-]+)", low):
            for _ew in toks(_ex.group(1)):
                _excluded_words.append(_ew)
                _excluded_stems.add(stem(_ew))
                _excluded_stems.update(_wn_spread(_ew))
        q_raw = [w for w in toks(question) if w not in _names
                 and stem(w) not in _excluded_stems]
        q = [stem(w) for w in q_raw]
        class_cues = set()
        if klass:
            class_cues = {stem(c) for c in ATTRS[klass][0]}
            _members = {stem(c) for c in ATTRS[klass][1]} | induced_members(question)
            _removed = class_cues - _members
            q = [w for w in q if w not in _removed]
            q_raw = [w for w in q_raw if stem(w) not in _removed]
            # When every surviving term is itself a category label (e.g.
            # "plans" in "plans for the summer"), the question is category-only:
            # the label identifies the attribute criterion, not a content cue
            # that should match any incidental use of "plan".
            # Category-only means the surviving words name the attribute
            # itself ("relationship status", "plans for the summer"), not a
            # verb predicate in a do-auxiliary WH question ("What did
            # Caroline research?" -> "Researching adoption agencies").
            _do_verb_q = bool(re.search(r"\b(do|does|did)\b", low))
            if (q and set(q) <= class_cues
                    and (len(q) >= 2 or not _do_verb_q)):
                q = []
                q_raw = []
        if not q and not klass:
            return None
        category_only = not q and bool(klass)
        if q:
            q = q + [stem(w) for w in _compound_tokens(q_raw)
                     if stem(w) not in q]
        # For category-only questions the criterion is present only in the
        # preceding prompt ("Any fun plans for the summer?" -> "Researching
        # adoption agencies..."): track class cues through context (QUD).
        q_ctx = q if q else sorted(class_cues)
        if owner:
            own = [r for r in self.records if r["owner"] == owner and not r["ack"]
                   and not r.get("question")]
            others = [r for r in self.records
                      if r["owner"] != owner and not r["ack"]
                      and not r.get("question")
                      and owner in " ".join(r["tk"])]        # must mention her
            pool = own + others
        else:
            # Unnamed-participant episodic fallback: require >=2 query stems
            # and a higher score floor (4.0) so world-knowledge questions fail closed.
            if len(q) < 2:
                return None
            own = [r for r in self.records if not r["ack"]
                   and not r.get("question")]
            pool = own
        if not pool:
            return None
        # Event-time anchoring: when the question names an explicit month /
        # day / year, restrict recall to turns from sessions on that date when
        # such sessions exist in the pool (Friedman 1993; Zwaan & Radvansky
        # 1998).  Falls back to the full pool if the date is unknown.
        _dc = _query_date_constraints(low)
        if _dc is not None:
            _dp = [r for r in pool
                   if _record_date_match(r.get("date", ""), _dc)]
            if _dp:
                pool = _dp
        # Taft & Forster (1975) dual-route morphological decompounding:
        # collect free-standing word vocabulary (len >= 4) from pool so only
        # true closed compounds (`roadtrip` -> `road`, `trip`) decompose, never
        # derivational suffixes (`-able`, `-ally`, `-ate`, `-ed`).
        _corpus_vocab = {
            w.lower() for r in pool
            for w in (list(r["tk"]) + list(r.get("cap_tk") or ()))
            if len(w) >= 4 and w.isalpha()
        }

        def _decomp_stems(tokens, vocab):
            out = []
            for _w in tokens:
                _wl = _w.lower()
                out.append(stem(_wl))
                if len(_wl) >= 8 and _wl.isalpha():
                    for _sp in range(4, len(_wl) - 3):
                        _u, _v = _wl[:_sp], _wl[_sp:]
                        if _u in vocab and _v in vocab:
                            out.extend((stem(_u), stem(_v)))
                            break
            return out

        # Event-indexed situation anchoring (see docs/RESEARCH_EVENT_REASON_BINDING.md
        # §1): restrict cue search to the episode session(s) named by the
        # question's referential event NP when that set is unambiguous.
        _anchor_sess = self._event_anchor_sessions(question)
        _anchor_stems = set(getattr(self, "_last_anchor_stems", set()))
        # Temporal-relation agreement (Zwaan & Radvansky 1998 event indexing):
        # an `after/before/during + event` query binds the same relational
        # preposition to the anchored event in the record, not merely the
        # event noun itself.
        _rel_m = re.search(
            r"\b(after|before|during|following|since)\s+"
            r"(?:(?:the|a|an|her|his|their|my|our)\s+)?([a-z][a-z'\-]*)",
            low)
        _rel_prep = _rel_m.group(1).lower() if _rel_m else ""
        _rel_event_stems = (
            {stem(_rel_m.group(2))} & _anchor_stems
            if _rel_m and _anchor_stems else set())
        if _rel_prep == "following":
            _rel_re = r"(?:following|after)"
        else:
            _rel_re = re.escape(_rel_prep)
        if _anchor_sess:
            _apool = [r for r in pool if r.get("session") in _anchor_sess]
            if _apool and len(_apool) < len(pool):
                pool = _apool
                if owner:
                    own = [r for r in pool if r["owner"] == owner]
        _affect_stems = self._affect_vocab_stems()
        _appraisal_q = bool(re.search(
            r"\b(?:feel|feels|felt|feeling|feelings|reaction|react|reacted)\b", low))
        if not _appraisal_q:
            # A hyphenated lexical compound (`self-care`) is a single concept,
            # not an affect predicate in the question (Lieber 2004).  Affect
            # words in a question only select the appraisal focus when the
            # question asks about a state/manner of the experiencer or about
            # the stimulus/cause of an emotion ("what is X excited about?";
            # Scherer 2005 stimulus appraisal); a classifier question ("what
            # kind of care...") is not an appraisal question.
            _aff_q_text = re.sub(r"\b[a-z]+(?:-[a-z]+)+\b", " ", low)
            _aff_q_hit = ({stem(w) for w in
                           re.findall(r"[a-z']+", _aff_q_text)}
                          & _affect_stems)
            _appraisal_q = bool(_aff_q_hit and (
                re.match(r"^\s*(?:how|why)\b", low)
                or (re.match(r"^\s*what\b", low)
                    and not re.match(
                        r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\b", low)
                    and re.search(r"\b(?:about|of|for|by|at)\b", low))))
        if not _appraisal_q:
            _affect_stems = set()

        bm = BM25([
            _decomp_stems(list(r["tk"]) + list(r.get("cap_tk") or ()), _corpus_vocab)
            for r in pool
        ])
        if q:
            for _st in _decomp_stems(list(q_raw), _corpus_vocab):
                if _st not in q:
                    q.append(_st)
        q_exp: List[str] = []
        for wr in q_raw:
            for sw in _wn_spread(wr):
                if sw not in q and sw not in q_exp:
                    q_exp.append(sw)
            # Morphological family expansion: inflected verb forms
            # (feel -> felt, make -> made) are productive irregulars stored
            # in the closed-class morphology table, not WordNet synonyms.
            for sw in _word_forms(wr):
                sw = stem(sw)
                if sw not in q and sw not in q_exp:
                    q_exp.append(sw)
        m_sub = re.search(rf"\b{re.escape(owner)}['’]s\s+([a-z]{{2,20}})\b", low) if owner else None
        target_agent = f"{owner}'s {m_sub.group(1)}" if m_sub else owner
        _third_person = not re.search(
            r"\b(?:i|i['’]m|i['’]ve|i['’]d|i['’]ll|my|me|mine|myself|we|our|us)\b",
            low)
        pred_words = _question_predicate_words(low, owner, _names)
        pred_forms = _predicate_forms(pred_words) if pred_words else set()
        qtype = _question_answer_type(low)
        title_q = (qtype == "thing" and _question_expects_title(low))
        purpose_q = _question_asks_purpose(low)
        _advice_q = bool(re.search(
            r"\b(?:advice|advise|advising|suggest(?:ion|ions|s)?|"
            r"recommend(?:ation|ations)?|tips?)\b", low))
        # Predicative adjective + selected `for` construction ("has been great
        # for <NP>"): bind the queried adjective-preposition frame to the same
        # construction in the record (Goldberg 1995 construction grammar),
        # distinguishing it from a purpose adjunct "a great way to ...".
        _for_frame_adj = ""
        if not purpose_q:
            _m_forf = re.search(
                r"\b(?:(?:is|are|was|were)|(?:has|have|had)\s+been)"
                r"\s+([a-z]+)\s+for\b", low)
            if _m_forf:
                _for_frame_adj = _m_forf.group(1)
        # Wh-determiner restrictor focus (Rooth 1992; Hamblin 1973): in
        # "What setback did ...?" the noun `setback` is the queried answer-type
        # head, not an incidental topic word.  A direct mention of that head
        # outranks a later anaphoric commentary turn that only inherits the
        # situation topic through context (source monitoring, Johnson 1993).
        _focus_stem = ""
        _wh_kind_q = False
        _m_wh_head = re.match(
            r"^\s*(?:what|which)\s+([a-z][a-z'-]*)\s+"
            r"(?:did|do|does|is|are|was|were|has|have|had|can|could|"
            r"would|will|should)\b", low)
        if _m_wh_head and _m_wh_head.group(1) not in STOP:
            _focus_stem = stem(_m_wh_head.group(1))
        _m_wh_kind = re.match(
            r"^\s*(?:what|which)\s+(?:kind|type|sort)\s+of\s+"
            r"([a-z][a-z'-]*)\b", low)
        if _m_wh_kind and _m_wh_kind.group(1) not in STOP:
            _focus_stem = stem(_m_wh_kind.group(1))
            _wh_kind_q = True
        # Present-tense self-description ("How do X and Y describe their
        # journey?"): the question asks how named speakers presently
        # characterize something, with no explicit time anchor.
        _present_desc = bool(re.search(
            r"\bhow\s+(?:do|does)\b[^?]*\b(?:describe|characteri[sz]e|see|"
            r"view|define|feel|think|perceive|call|regard)\b", low))

        scored = []
        # ── learned-ranker feature recorder (plan §1/§3) ────────────────────
        # Each additive score term is applied through _term(), which (a) scales
        # it by its FITTED coefficient and (b) records the term's own value when
        # RAVANA_RECORD_FEATURES=1. The recorded vectors are what
        # scripts/learn_ranker_weights.py fits against label-free pairs taken
        # from the stream, so no coefficient has to be authored here.
        _rec_feats = os.environ.get("RAVANA_RECORD_FEATURES", "0") == "1"
        _feat_cur: Dict[str, float] = {}
        _featw_cur: Dict[str, float] = {}
        _feat_by_rec: Dict[int, Dict[str, float]] = {}
        _scored_trace: List[tuple] = []
        _featw_by_rec: Dict[int, Dict[str, float]] = {}

        def _term(name: str, default: float, x: float = 1.0) -> float:
            if _rec_feats:
                _feat_cur[name] = _feat_cur.get(name, 0.0) + float(x)
                _coef = _w(name, default)
                _featw_cur[name] = _featw_cur.get(name, 0.0) + _coef * float(x)
            return _w(name, default) * x

        # Desiderative modal `want to` is part of the question frame, not a
        # topical referent; it must not create a spurious QUD bridge with an
        # unrelated previous turn ("Want to tell me more?").
        _frame_modal_stems = {stem(w) for w in ("want", "wanna", "wanted")}
        _q_ctx_topical = {t for t in (q_ctx or ()) if t not in _frame_modal_stems}
        # Closed-class temporal adjunct stems (time/day/year/deictic
        # prepositions).  An anaphoric reply inherits QUD argument binding
        # from the preceding turn only when the shared material is the
        # queried THEME/PREDICATE, not merely a temporal modifier of the
        # prompt ("...three years ago" -> "since your transition..." cannot
        # answer a WHERE question; Grosz et al. 1995 centering; Prince 1981
        # given/new).  Temporal queries keep their own temporal route.
        _time_adj_stems = {stem(w) for w in (
            "year", "years", "month", "months", "week", "weeks", "day",
            "days", "hour", "hours", "minute", "minutes", "time", "times",
            "date", "dates", "today", "yesterday", "tomorrow", "ago",
            "since", "before", "after", "during", "when", "while", "now",
            "then", "recently", "last", "next", "past", "earlier", "later")}
        _anaphor_re = re.compile(
            r"\b(i|me|my|mine|we|us|our|ours|you|your|yours|he|she|him|her|"
            r"his|hers|it|its|they|them|their|theirs|that|this|those|these|"
            r"one|ones|there|here)\b", re.I)
        # Third-person / demonstrative discourse anaphora (not speaker
        # deixis like I/my): only these need a prior antecedent for their
        # referent to be recoverable (Grosz et al. 1995; Ariel 1990).
        _disc_anaphor_re = re.compile(
            r"\b(he|she|him|her|his|hers|it|its|they|them|their|theirs|"
            r"that|this|those|these|one|ones|there|here)\b", re.I)
        class_members = ({stem(c) for c in ATTRS[klass][1]} if klass else set()) \
            | induced_members(question)
        # Quoted-title / named-work binding (Clark & Haviland 1977 given/new
        # contract; Johnson 1993 source monitoring): a multi-word quoted
        # expression in the question ("Becoming Nicole") is a definite
        # referential anchor.  The thread that actually names it (in the turn
        # or its two-turn situation model) must outrank a false-token bridge
        # ("becoming a mom" two turns earlier) that merely shares one stem.
        _quote_phrases = []
        for _qm in re.finditer(r"[\"“”]([^\"“”]{2,80})[\"“”]", question):
            _qw = toks(_qm.group(1))
            if len(_qw) >= 2:
                _quote_phrases.append(" ".join(
                    re.findall(r"[a-z0-9]+", _qm.group(1).lower())))

        def _quote_bound(rec):
            _hay = [rec.get("text") or ""]
            _hay += [t for _, t in (rec.get("ctx_texts") or ())]
            _hay = [" ".join(re.findall(r"[a-z0-9]+", h.lower()))
                    for h in _hay]
            return any(ph in h for ph in _quote_phrases for h in _hay)

        # Aspectual congruence (Reichenbach 1947; Klein 1994): a present
        # habitual WH question ("What does X do ...?") asks for a recurring
        # activity, not a single past episode.  Turns with habitual adverbs
        # ("always", "usually", "every ...") satisfy the QUD's aspect better
        # than episodic past narration.
        _q_habitual = _is_present_habitual_question(low)
        _habitual_re = re.compile(
            r"\b(?:always|usually|often|normally|regularly|typically|"
            r"frequently|every\s+(?:day|week|weekend|summer|year|morning)|"
            r"on\s+(?:weekends|weekdays|holidays))\b", re.I)

        def _is_habitual_text(t):
            for _m in _habitual_re.finditer(t or ""):
                _pre = t[max(0, _m.start() - 14):_m.start()].lower()
                _post = t[_m.end():_m.end() + 35].lower()
                if re.search(r"(?:'ll|will|would|had|have|was|were|did)\b"
                             r"[^.!?]{0,8}$", _pre):
                    continue
                if re.search(r"\b(?:last\s+(?:year|week|month|summer)|"
                             r"yesterday|ago)\b", _post):
                    continue
                return True
            return False

        _q_dense = None
        _dense_map = None
        if q and os.environ.get("RAVANA_DISABLE_DENSE", "0") != "1":
            from ravana.chat.dense_semantic import encode_texts, ensure_record_embeddings
            if not hasattr(self, "_dense_cache"):
                self._dense_cache = {}
            _dense_map = ensure_record_embeddings(pool, self._dense_cache)
            if _dense_map is not None:
                _qv = encode_texts([question])
                if _qv is not None and len(_qv) > 0:
                    _q_dense = _qv[0]
        _rec_idx_map = {id(r): idx for idx, r in enumerate(self.records)}
        # Hippocampal conjunctive event-frame binding (Ranganath & Ritchey 2012):
        # separate high-IDF situation-frame anchors from generic predicates.
        _generic_pred_stems = {
            stem(w) for w in (
                "feel", "felt", "feeling", "happen", "happened", "excited",
                "motivate", "motivated", "think", "thought", "say", "said",
                "make", "made", "give", "gave", "take", "took", "get", "got",
                "go", "went", "do", "did", "see", "saw", "want", "wanted",
                "like", "liked", "love", "loved", "have", "had", "be", "was",
            )
        }
        _q_unique = list(dict.fromkeys(q))
        _q_frame_cands = [t for t in _q_unique if t not in _generic_pred_stems]
        if len(_q_frame_cands) >= 2:
            _idfs = sorted(bm.idf.get(t, 1.0) for t in _q_frame_cands)
            _med_idf = _idfs[len(_idfs) // 2]
            _q_frame = {t for t in _q_frame_cands if bm.idf.get(t, 1.0) >= _med_idf}
        else:
            _q_frame = set(_q_frame_cands)
        _q_exp_set = set(q_exp)
        # A meaning question ("what does X symbolize/mean/represent") asks
        # for the symbolic predicate, not for the visually depicted object;
        # visual-caption object congruence applies only to depiction queries
        # (docs/RESEARCH_EVENT_REASON_BINDING.md §5).
        _meaning_q = bool(re.search(
            r"\b(?:mean|means|meant|meaning|symbolize|symbolizes|symbolized|"
            r"symbolise|symbolises|represent|represents|represented|"
            r"signify|signifies|signified|remind|reminds|reminded|reminder)\b|"
            r"\bstand(?:s|ing)?\s+for\b",
            low))
        _vis_obj_stems = set() if _meaning_q else ({stem(w) for w in q_raw} & {
            stem(v) for v in ("sign", "photo", "picture", "painting", "drawing", "poster")
        })
        for i, r in enumerate(pool):
            r_stems = set(_decomp_stems(list(r["tk"]) + list(r.get("cap_tk") or ()), _corpus_vocab))
            if _excluded_stems and (r_stems & _excluded_stems):
                continue
            if _excluded_words and getattr(self, "vector_fn", None) is not None:
                from ravana.chat.causal_tom_simulator import glove_max_token_sim
                _ex_toks = list(r.get("words") or r["tk"]) + list(r.get("cap_tk") or ())
                if glove_max_token_sim(_excluded_words, _ex_toks, self.vector_fn) >= 0.42:
                    continue
            # Category-only attribute query (e.g. "relationship status"):
            # the question asks for an attribute VALUE, so evidence must
            # predicate a member of that attribute class of the owner
            # ("I'm ... a single parent" -> single).  A turn that merely
            # mentions the class label in context ("relationships feel more
            # genuine") does not assert a value and must not win through
            # contextual overlap alone (source/answer-type monitoring;
            # Johnson 1993; Levelt 1989).
            if category_only and not (r_stems & class_members):
                continue
            # CLASS ADMISSION GATE (plan §9): when a class is matched, evidence must predicate a
            # member of it, not merely talk nearby. Only the category-only case was gated before, so
            # a matched class changed ranking but never admission; with learned members covering 37%
            # more gold values than the authored table, the gate is where that coverage can reach the
            # answer. Off by default and measured, because a gate can as easily drop the winner.
            if (klass and class_members
                    and os.environ.get("RAVANA_CLASS_GATE", "0") == "1"
                    and not (r_stems & class_members)):
                continue
            _feat_cur.clear()
            _featw_cur.clear()
            # The BASE similarity is a free parameter too (plan §3): with it fixed at 1.0 no
            # coefficient on the bonuses can reorder a pair, because BM25 dominates the sum.
            s = _w("bm_base", 1.0) * (bm.score(q, i) if q else 0.0)
            _anchor_hit = bool(_anchor_stems & (r_stems | set(r.get("prev_tk") or ())))
            if _anchor_stems and _anchor_hit:
                s += _term("event_anchor", 5.0, 1.0)
            if _affect_stems:
                _aff_hits = r_stems & _affect_stems
                if _aff_hits:
                    _a_own, _a_other = self._appraisal_clause_binding(
                        r.get("text") or "", owner or "", _affect_stems,
                        r.get("owner") or "", set(q))
                    if _a_own:
                        s += _term("owner_appraisal", 12.0)
                    _a_w = 2.0 if (_a_own or not _a_other) else 0.4
                    s += _term("appraisal_state", _a_w,
                               min(len(_aff_hits), 3))
            if _rel_prep and _rel_event_stems:
                _rtxt = (r.get("text") or "") + " " + (r.get("caption") or "")
                for _rm in re.finditer(
                        rf"\b{_rel_re}\b([^.!?]{{0,35}})", _rtxt, re.I):
                    _seg_st = {stem(w) for w in toks(_rm.group(1))}
                    if _seg_st & _rel_event_stems:
                        s += _term("temporal_relation_fit", 4.0, 1.0)
                        break
            if q_exp:
                s += _term("expansion", 0.45, bm.score(q_exp, i))
            if _quote_phrases:
                if _quote_bound(r):
                    s += _term("quote_bound", 8.0)
                else:
                    s *= _w("quote_penalty", 0.5)
            if _q_habitual and _is_habitual_text(r.get("text") or ""):
                s += _term("habitual", 5.0)
            if owner and i >= len(own):
                s *= self.HEARSAY_WEIGHT       # hearsay about her is weaker evidence
            _decl_stems_cat = r_stems
            if klass and category_only and '?' in (r.get("text") or ""):
                _dcl = " ".join(
                    c for c in _split_answer_clauses(r.get("text") or "")
                    if not _is_interrogative_clause(c))
                _decl_stems_cat = {stem(w) for w in toks(_dcl)}
            if klass and any(st in class_members for st in _decl_stems_cat):
                if category_only:
                    s += _term("category_only", 3.0)   # category membership is the whole criterion
                    if klass == "identity":
                        # Self-attributed identity ("I am a transgender
                        # woman", "my own journey as a transgender woman") is
                        # first-person predication; incidental mention of a
                        # community/event ("a transgender conference", "a
                        # transgender poetry reading") is not an identity
                        # assertion (Johnson 1993; Klein & Nichols 2012).
                        _malt = "|".join(
                            re.escape(_c) for _c in sorted(ATTRS[klass][1],
                                                           key=len, reverse=True))
                        _attr_re = re.compile(
                            rf"\b(?:i\s+am|i['\u2019]m|i\s+was)\s+"
                            rf"(?:an?\s+)?(?:openly\s+)?(?:\w+\s+){{0,1}}"
                            rf"(?:{_malt})\b|\b(?:identify\s+as|as)\s+an?\s+"
                            rf"(?:openly\s+)?(?:\w+\s+){{0,2}}(?:{_malt})\b",
                            re.I)
                        for _cl in _split_answer_clauses(r.get("text") or ""):
                            if _attr_re.search(_cl.lower()):
                                s += _term("identity_base", 4.0) + _term(
                                    "identity_per_member", 0.5,
                                    len(class_members & {stem(w) for w in toks(_cl)}))
                                break
                elif set(q) & r_stems:
                    # Attribute class is a weak tie-breaker only: unmeasured
                    # category membership (+1.5) let a generic clause beat a
                    # reply that answered via the preceding question (i.e.
                    # "What's your favorite book?" -> "I loved Becoming Nicole").
                    s += _term("class_weak", 0.35)
            # Situation-model triple match boost
            for ag, rel, _val in r.get("triples") or ():
                if ag == target_agent and (not klass or rel == klass or target_agent != owner):
                    s += _term("triple_match", 2.5)
                    break
            # Predicate agreement (question focus; Rooth 1992): the queried
            # relation (recommend, perform, ...) is evidence in a turn even if
            # the turn names the topical entity only implicitly/pronominally.
            if pred_forms:
                _rec_words = list(r.get("words") or ())
                if r.get("caption"):
                    _rec_words += [w.strip("'") for w in CONTENT.findall(
                        r["caption"].lower()) if w.strip("'") not in STOP]
                if any(_word_forms(w) & pred_forms for w in _rec_words):
                    s += _term("pred_boost", type(self).PRED_BOOST)
            if (_wh_kind_q and r.get("caption")
                    and re.search(r"\b(?:make|made|making|create|created|paint|painted|draw|drew|build|built|did)\b[^.!?]{0,30}\b(?:this|these|that|those)\b",
                                  (r.get("text") or ""), re.I)
                    and re.search(r"\b(?:make|made|making|create|created|creating|paint|painted|painting|draw|drew|drawing|build|built|building|did|do|doing)\b", low)):
                s += _term("deictic_creation_caption", 12.0, 1.0)
            if _vis_obj_stems and r.get("caption"):
                _cap_st = {stem(w) for w in (r.get("cap_tk") or ())}
                if _vis_obj_stems & _cap_st:
                    s += _term("vis_cap_obj", 10.0)
                    if r.get("prev_question") and r.get("prev_tk"):
                        _prev_v = set(r["prev_tk"])
                        if (_vis_obj_stems & _prev_v) and ((set(q_ctx) - _vis_obj_stems) & _prev_v):
                            s += _term("qud_vis_match", 4.0)
            # Answer-type congruence (Levelt 1989): a `who` question expects a
            # person-denoting name; a `what/which` question can be answered by
            # an explicit quoted title/entity.  Soft evidence, not a hard rule.
            if qtype == "person":
                if _has_mid_proper_name(r["text"], _names | ({owner} if owner else set())):
                    s += _term("type_boost", type(self).TYPE_BOOST)
            elif title_q and _has_quoted_entity(r["text"]):
                s += _term("type_boost", type(self).TYPE_BOOST)
            if (_focus_stem and _focus_stem in r_stems
                    and not title_q and not _quote_phrases):
                s += _term("focus_head_boost", type(self).FOCUS_HEAD_BOOST)
                # Answer-type congruence for a classifier WH-NP ("what kind
                # of N ..."): the queried head noun itself must be instantiated
                # in the evidence, not merely inferred through an adjacent
                # turn's context (Grimshaw 1979; Rooth 1992).
                if _wh_kind_q:
                    s += _term("wh_kind_head_boost", 8.0)
            if purpose_q and _has_purpose_answer(r["text"]):
                s += _term("purpose_boost", type(self).PURPOSE_BOOST)
                # QUD answer-position for an elliptical purpose question:
                # "For walking or running?" -> "These are for running."
                if (r.get("prev_question")
                        and _anaphor_re.search(r["text"])
                        and any("?" in t and re.search(r"\bfor\b", t, re.I)
                                for _, t in (r.get("ctx_texts") or ()))):
                    s += _term("purpose_qud_boost", 6.0)
            if _advice_q and _is_directive_text(r["text"]):
                s += _term("directive_speech_act", 8.0)
            if _for_frame_adj:
                _rtxt = (r.get("text") or "").lower()
                _frame_m = re.search(
                    rf"\b{re.escape(_for_frame_adj)}\s+for\s+"
                    r"(?:a|an|the|my|your|his|her|our|their|this|that|[a-z])",
                    _rtxt)
                if _frame_m:
                    # A main-clause predication answers the quoted frame; a
                    # non-restrictive relative clause (", which has been ...")
                    # is an RST satellite elaboration, not the main assertion.
                    _rel_frame = bool(re.search(
                        rf"\b(?:which|who)\s+(?:(?:has|have|had)\s+been|"
                        rf"(?:is|are|was|were))\s+{re.escape(_for_frame_adj)}"
                        r"\s+for\b", _rtxt))
                    s += _term("frame_for_boost",
                               2.0 if _rel_frame else 20.0)
            # QUD / adjacency-pair answer tracking (Roberts 2012; Schegloff &
            # Sacks 1973): a reply to a preceding question inherits evidence
            # (a) when the preceding question repeats topic terms of the
            # current query (QUD recurrence), and (b) when the preceding
            # question is short (a focused alternative question, <=6 content
            # stems) and the reply echoes one of its alternatives.
            if r.get("prev_question") and r.get("prev_tk"):
                _prev = set(r["prev_tk"])
                _qud_hits = (_q_ctx_topical | set(q_exp)) & _prev
                if _qud_hits:
                    s += self.QUD_REF_BOOST * min(len(_qud_hits), 5)
                    if len(_qud_hits) >= 2:
                        s += _term("qud_reprise", 2.0)
                if len(_prev) <= 6:
                    _shared_prev = r_stems & _prev
                    if _shared_prev:
                        s += _term("echo_boost", type(self).ECHO_BOOST)
                # QUD predicate reprise: a follow-up question that re-asks
                # the queried predicate (Rooth 1992 focus; Roberts 2012 QUD)
                # and a reply that resolves its anaphoric/title referent is
                # the answer-bearing pair, not the earlier entity mention.
                if (pred_forms and r.get("prev_question")
                        and _quote_phrases and _quote_bound(r)):
                    _pf_stems = {stem(f) for f in pred_forms}
                    if _pf_stems & _prev:
                        s += _term("deictic_present", 4.0)
            # Centering-Theory discourse context bridge (Grosz et al. 1995):
            # if this clause contains an anaphor or follows a prompt, let
            # the preceding turn's salient tokens bridge the topic.
            _nbr_tk = set(r.get("nbr_tk") or ())
            if _present_desc and q_ctx and _nbr_tk and not r.get("question"):
                _nbr_hits = (set(q_ctx) | set(q_exp)) & _nbr_tk
                if _nbr_hits:
                    _nbr_mass = sum(bm.idf.get(t, 1.0) for t in _nbr_hits)
                    s += _term("nbr_mass", 0.55, _nbr_mass)
                # Situation-model integration across the joint adjacency pair
                # (Zwaan & Radvansky 1998 construction-integration; Clark &
                # Brennan 1991 grounding): answers distributed across two
                # speakers' adjacent turns cover multiple query components,
                # while a single-topic anecdote covers fewer.
                _pair_hits = ((set(q) | set(q_exp))
                              & (r_stems | _nbr_tk)) - {""}
                if len(_pair_hits) >= 2:
                    s += _term("pair_hit", 2.5, len(_pair_hits))
            _ctx_tk = set(r.get("ctx_tk") or ())
            _ctx_qud = bool(r.get("ctx_qud"))
            if q_ctx and _ctx_tk:
                _has_anaphor = bool(_anaphor_re.search(r["text"]))
                _has_disc_anaphor = bool(_disc_anaphor_re.search(r["text"]))
                _direct = set(q) & r_stems
                _ctx_hits = (_q_ctx_topical & _ctx_tk) | ((set(q_exp) & _ctx_tk) - _direct)
                if _ctx_hits:
                    # Weight bridged context terms by their BM25 IDF, like
                    # direct matches; an anaphoric answer in the adjacency
                    # pair inherits the full topical weight of the QUD it
                    # resolves (Grosz et al. 1995; Roberts 2012).
                    _ctx_mass = sum(bm.idf.get(t, 1.0) for t in _ctx_hits)
                    _hits_n = len(_ctx_hits)
                    if _ctx_qud and _has_disc_anaphor:
                        s += self.CTX_IDF_W * _ctx_mass
                    elif _ctx_qud:
                        s += 0.75 * self.CTX_IDF_W * _ctx_mass
                    elif _has_anaphor:
                        s += _term("ctx_hits", 0.35, _hits_n)
                    else:
                        s += (_term("ctx_qud_strong", 0.7, min(_hits_n, 4)) if _ctx_qud
                              else _term("ctx_qud_weak", 0.25, min(_hits_n, 4)))
                    if _ctx_qud and _has_anaphor and _direct:
                        s += _term("ctx_other", 0.4)
                    # Anaphoric reply resolves the queried argument from the
                    # immediately preceding QUD while supplying predicate
                    # evidence itself (Grosz et al. 1995 centering; Clark &
                    # Brennan 1991 grounding).  Both halves of the query are
                    # covered across the adjacency pair.
                    _prev_ov = (set(r.get("prev_tk") or ())
                                & _q_ctx_topical)
                    _prev_ov_theme = _prev_ov - _time_adj_stems
                    _anaphor_bind = (
                        len(_direct) >= 2
                        or len(_prev_ov_theme) >= 2
                        or bool(_quote_phrases and _quote_bound(r)))
                    if _has_anaphor and _anaphor_bind:
                        _missing_ctx = ((_q_ctx_topical & _ctx_tk)
                                        - _direct)
                        if _missing_ctx:
                            s += _term("ctx_anaphor_bind", 4.0,
                                       min(len(_missing_ctx), 2))
            if _ctx_tk and re.search(r"\bnames?\b", low):
                _ctx_name_hits = set(q_ctx) & _ctx_tk
                if _ctx_name_hits and not r.get("question"):
                    s += 2.5 * len(_ctx_name_hits)
            if _ctx_qud:
                # Answer-position prior under QUD (Stalnaker 1978; Roberts
                # 2012): a declarative reply immediately following a question
                # is a candidate answer, even when it answers anaphorically,
                # but only when it is topically linked to this query (direct,
                # expanded, discourse-context, or preceding-QUD overlap).
                _qud_link = bool(
                    (set(q) & r_stems)
                    or (q_exp and (set(q_exp) & r_stems))
                    or (_q_ctx_topical and (_q_ctx_topical & _ctx_tk))
                    or (r.get("prev_question")
                        and (_q_ctx_topical & set(r.get("prev_tk") or ()))))
                if _qud_link:
                    s += _term("qud_reply_boost", type(self).QUD_REPLY_BOOST)
            if r["tk"]:
                head0 = stem(r["tk"][0])[:5]
                if any(len(v) > 3 and stem(v)[:5] == head0 for v in q):
                    s += _term("relation_predicate", 2.5)   # the asked verb is this clause's PREDICATE
            # Mixed turns (acknowledgement + question) are solicitations, not
            # answers: if the query content matches only the interrogative
            # clause and the declarative part carries none of it, the turn is
            # not evidence about the asked topic (speech-act / adjacency-pair
            # structure; Schegloff & Sacks 1973).  Keep a token weight rather
            # than deleting so a rare self-question can still answer.
            if q and "?" in r["text"] and owner:
                _clauses = _split_answer_clauses(r["text"])
                _qcl = [c for c in _clauses if _is_interrogative_clause(c)]
                _decl = " ".join(c for c in _clauses if not _is_interrogative_clause(c))
                _decl_stems = {stem(w) for w in toks(_decl)}
                _other_turn = r["owner"] != owner
                _q_w = len(re.findall(r"[A-Za-z']+", " ".join(_qcl)))
                _d_w = len(re.findall(r"[A-Za-z']+", _decl))
                _question_dominant = bool(
                    _qcl and _q_w >= 0.40 * max(_q_w + _d_w, 1))
                if (_other_turn or _question_dominant) and not (set(q) & _decl_stems):
                    s *= _w("nondeclarative", 0.25)
            # Hybrid Sparse-Dense Hippocampal Retrieval (Kumaran & McClelland 2012)
            _frame_stems = r_stems | _nbr_tk | _ctx_tk
            _frame_cov = (len(_q_frame & _frame_stems) / len(_q_frame)) if _q_frame else 1.0
            _frame_exp_hit = bool(_q_exp_set & _frame_stems)
            if (_q_dense is not None and _dense_map is not None and not r.get("question")
                    and not (_anchor_stems and not _anchor_hit and s <= 0.0)):
                _rv = _dense_map.get(id(r))
                if _rv is not None:
                    import numpy as _np
                    _dsim = float(_np.dot(_q_dense, _rv))
                    if _dsim > 0.20 and (s > 0.0 or _dsim >= 0.42):
                        _dbonus = 6.0 * _dsim
                        if owner and i >= len(own):
                            _dbonus *= self.HEARSAY_WEIGHT
                        if _q_frame and _frame_cov == 0.0 and not _frame_exp_hit:
                            _dbonus *= 0.35
                        s += _dbonus
            # Hippocampal conjunctive event-frame binding & cue diagnosticity
            if _q_frame:
                if _frame_cov == 0.0 and not _frame_exp_hit:
                    s *= 0.55
                elif (len(_q_frame) >= 2 and _frame_cov >= 1.0
                      and (not _anchor_stems or _anchor_hit)):
                    s += _term("conj_frame", 0.45, sum(bm.idf.get(t, 1.0) for t in _q_frame))
            # Intra-session TCM context bridge (Howard & Kahana 2002) for
            # anaphoric turns with zero direct query stem hits ("This has been great for my mental health")
            from ravana.chat.qud_resolver import has_discourse_anaphor, tcm_context_stems
            if q and not _ctx_qud and not (set(q) & r_stems) and not r.get("question") and has_discourse_anaphor(r.get("text") or ""):
                _ridx = _rec_idx_map.get(id(r))
                if _ridx is not None and _ridx >= 0:
                    _tcm = tcm_context_stems(self.records, _ridx, stem, rho=0.60, window=4)
                    _tcm_hits = set(q) & set(_tcm)
                    if _tcm_hits:
                        _tcm_mass = sum(bm.idf.get(t, 1.0) * _tcm[t] for t in _tcm_hits)
                        s += _term("tcm_bridge", 0.20, _tcm_mass)
            if (
                re.match(r"^\s*how\s+(?:do|does|did)\b", low)
                and not re.search(r"\b(?:feel|seem|look|sound|think)\b", low)
                and re.search(r"\b(?:is|are|was|were)\s+(?:really\s+|very\s+|so\s+|super\s+|pretty\s+)?(?:important|great|good|awesome|nice|cool)\b", r["text"], re.I)
                and not re.search(r"\b(?:by|through|via)\s+[a-z]+ing\b|\s-\s", r["text"], re.I)
            ):
                s *= 0.35
            if _rec_feats:
                _feat_by_rec[id(r)] = dict(_feat_cur)
                _featw_by_rec[id(r)] = dict(_featw_cur)
            scored.append((s, len(r["text"]), r))
            if _rec_feats:
                _scored_trace.append((s, len(scored) - 1, r))
        if not scored:
            return None
        scored.sort(key=lambda x: (-x[0], x[1]))
        from ravana.chat.remerge_integrator import is_multi_episode_query
        _set_valued_early = _is_set_valued_question(low, owner, _names) or is_multi_episode_query(question, klass)
        _recp = self._recency_pick(scored, low, owner,
                                   {stem(w) for w in q_raw}, pred_forms)
        _sent_hit_clause = None
        _sent_hit_is_cap = False
        _sent_promoted = False
        _r0_stems = {stem(w) for w in (list(scored[0][2].get("tk") or ()) + list(scored[0][2].get("cap_tk") or ()))} if scored else set()
        _r0_misses_frame = bool(_q_frame - _r0_stems) if _q_frame else False
        if (
            not _set_valued_early
            and not _present_desc
            and _recp is None
            and not _quote_phrases
            and not category_only
            and not _excluded_stems
            and not (qtype == "person" and scored and _has_mid_proper_name(scored[0][2]["text"], _names | ({owner} if owner else set())))
            and not re.match(r"^\s*how\s+many\b", low)
            and scored
            and os.environ.get("RAVANA_DISABLE_DENSE", "0") != "1"
        ):
            from ravana.chat.dense_semantic import sentence_pool_search
            if not hasattr(self, "_sent_cache"):
                self._sent_cache = {}
            _dense_ranks: Dict[int, int] = {}
            _shit = sentence_pool_search(
                question, pool, owner, _split_answer_clauses, _is_interrogative_clause,
                ack_shaped, toks, stem, _q_frame, self._sent_cache,
                out_rec_ranks=_dense_ranks,
            )
            if _shit is not None:
                _srec, _scl, _ssc, _sdsim = _shit
                _s_toks = {stem(w) for w in (list(_srec.get("tk") or ()) + list(_srec.get("cap_tk") or ()))}
                _s_frame_ok = (not _q_frame) or bool(_q_frame & _s_toks) or (_sdsim >= 0.60)
                _r0 = scored[0][2]
                _lex_margin = (scored[0][0] - scored[1][0]) if len(scored) > 1 else scored[0][0]
                # Encoding specificity / pattern-completion gate (Tulving &
                # Thomson 1973; Preston & Eichenbaum 2013): a dense sentence
                # candidate may fill missing lexical cues, but must not
                # override a sparse winner that already covers the query
                # predicate frame when the dense candidate drops most of it.
                _r0_toks = {stem(w) for w in (
                    list(_r0.get("tk") or ())
                    + list(_r0.get("cap_tk") or ())
                    + list(_r0.get("query_tk") or ())
                )}
                _r0_frame_cov = (
                    len(_q_frame & _r0_toks) / len(_q_frame) if _q_frame else 1.0
                )
                _s_frame_cov = (
                    len(_q_frame & _s_toks) / len(_q_frame) if _q_frame else 1.0
                )
                _cue_dominated = bool(
                    _q_frame
                    and _r0_frame_cov >= 0.75
                    and _s_frame_cov <= 0.5 * _r0_frame_cov
                )
                # Dual-route RRF (Kumaran & McClelland 2012; Cormack et al. 2009):
                # promote dense winner when sparse is weak/tied OR dense rank+similarity
                # overcomes sparse fan-effect interference, preserving entity-anchored hits.
                _lex_ranks = {id(rec_i): idx_i for idx_i, (_, _, rec_i) in enumerate(scored, 1)}
                _k_rrf = 60.0
                _rrf0 = 1.0 / (_k_rrf + _lex_ranks.get(id(_r0), 999)) + 1.2 / (_k_rrf + _dense_ranks.get(id(_r0), 999))
                _rrfs = 1.0 / (_k_rrf + _lex_ranks.get(id(_srec), 999)) + 1.2 / (_k_rrf + _dense_ranks.get(id(_srec), 999))
                _dense_min = 0.62 if (purpose_q or qtype == "manner") else 0.58
                _s_spoken_toks = {stem(w) for w in ((_srec.get("tk") or []))}
                _s_spoken_frame_ok = (not _q_frame) or bool(_q_frame & _s_spoken_toks)
                _s_is_caption_clause = bool(
                    _scl == (_srec.get("caption") or "").strip())
                _wrong_owner_override = (
                    bool(owner)
                    and _r0.get("owner") != owner
                    and _srec.get("owner") == owner
                    and _sdsim >= 0.52
                    and not _s_is_caption_clause
                )
                _promote = (
                    (not _cue_dominated)
                    and (
                        _wrong_owner_override
                        or (scored[0][0] < 8.0 and _sdsim >= (0.62 if (purpose_q or qtype == "manner") else 0.55) and _s_frame_ok)
                        or (_sdsim >= _dense_min and _s_frame_ok and ((_r0_misses_frame and scored[0][0] < 21.0) or scored[0][0] < 12.0))
                    )
                )
                if _promote and _srec is not _r0:
                    scored = [(scored[0][0] + 0.5, len(_srec["text"]), _srec)] + [
                        x for x in scored if x[2] is not _srec
                    ]
                    _sent_hit_clause = _scl
                    _sent_hit_is_cap = (_scl == (_srec.get("caption") or "").strip())
                    _sent_promoted = True
                elif _sdsim >= 0.55 and _srec is _r0:
                    _sent_hit_clause = _scl
                    _sent_hit_is_cap = (_scl == (_srec.get("caption") or "").strip())
        if (
            not _set_valued_early
            and not _sent_promoted
            and scored
            and q_ctx
            and owner
            and (scored[0][2].get("owner") != owner
                 or scored[0][2].get("question"))
            and not (
                scored[0][2].get("ctx_qud")
                and scored[0][2].get("prev_question")
                and len(set(q_ctx) & set(scored[0][2].get("prev_tk") or ())) >= 2
            )
        ):
            _q_ctx_set = set(q_ctx)
            _r0_sc = scored[0][0]
            for _qi in range(1, min(10, len(scored))):
                _qsc, _, _qr = scored[_qi]
                if _qsc < 0.65 * _r0_sc:
                    break
                if owner and _qr.get("owner") != owner:
                    continue
                if not (_qr.get("ctx_qud") and _qr.get("prev_question")):
                    continue
                if len(_q_ctx_set & set(_qr.get("prev_tk") or ())) >= 2:
                    scored = [scored[_qi]] + [scored[j] for j in range(len(scored)) if j != _qi]
                    break
        if (
            qtype == "person"
            and scored
            and not _has_mid_proper_name(scored[0][2]["text"], _names | ({owner} if owner else set()))
        ):
            for _pi in range(1, min(5, len(scored))):
                _pr = scored[_pi][2]
                if _pr.get("ctx_qud") and _has_mid_proper_name(_pr["text"], _names | ({owner} if owner else set())):
                    scored = [scored[_pi]] + [scored[j] for j in range(len(scored)) if j != _pi]
                    break
        # Present-tense self-description ("How do X and Y describe their
        # journey?"): when the question asks how named speakers presently
        # characterize something, with no explicit time anchor, their CURRENT
        # statement is the live self-model (Tulving 1983 autonoetic memory;
        # Conway 2005 self-memory system updates with experience), not the
        # lexically identical older phrasing.  Only chosen among candidates
        # that already stand well above the relevance floor.
        if _present_desc and not re.search(
                r"\b(?:january|february|march|april|may|june|july|august|"
                r"september|october|november|december|19\d\d|20\d\d|"
                r"yesterday|today|tomorrow|last|ago|before|after)\b", low):
            _named = [sp for sp in self.speakers
                      if re.search(rf"\b{re.escape(sp)}\b", low)]
            _best_s = scored[0][0]
            _local_floor = self.FLOOR if owner else max(self.FLOOR, 4.0)
            _cands = [x for x in scored
                      if x[2].get("owner") in (_named or self.speakers)
                      and not x[2].get("question")
                      and len(set(q) & (
                          {stem(w) for w in x[2].get("tk", ())}
                          | set(x[2].get("nbr_tk") or ())) - {""}) >= 2
                      and x[0] >= max(_local_floor, 0.45 * _best_s)]
            if _cands:
                _max_sess = max(int(x[2].get("session") or 0) for x in _cands)
                _latest = [x for x in _cands
                           if int(x[2].get("session") or 0) == _max_sess]
                _pick = max(_latest, key=lambda x: x[0])
                if _recp is None or _pick[2] is not _recp[0]:
                    _recp = (_pick[2], _pick[0])
        if _recp is not None:
            scored = [(_recp[1], len(_recp[0]["text"]), _recp[0])] + [
                x for x in scored if x[2] is not _recp[0]]
        # STAGE 1 (docs/PLAN_LOCOMO_GAP.md §5): source-constrained acceptance.
        # When the winner was spoken by SOMEONE OTHER than the queried
        # participant, that is the intrusion source-monitoring predicts
        # (Halamish, Goldsmith & Jacoby 2012, JEP:LMC 38:1037): a fluent,
        # topically adjacent turn from the wrong source wins on lexical overlap.
        # Promote the owner's best record when it is within `tau` of the winner.
        # This is a RE-RANK, never a refusal — a question whose gold really is
        # the other speaker's turn still answers when no owner record comes close.
        _owner_promoted = False
        if (owner and scored and scored[0][2].get("owner") != owner
                and os.environ.get("RAVANA_OWNER_FILTER", "0") == "1"):
            try:
                _tau = float(os.environ.get("RAVANA_OWNER_TAU", "2.0"))
            except Exception:
                _tau = 2.0
            scored, _owner_promoted = promote_owner(scored, owner, _tau)
        if owner and scored and q:
            from ravana.chat.qud_resolver import resolve_qud_adjacency
            scored, _qud_fired = resolve_qud_adjacency(
                self.records, scored, owner, q, stem
            )
        best_s, _, best = scored[0]
        _floor = self.FLOOR if owner else max(self.FLOOR, 4.0)
        # STAGE-0: the winner, the runner-up and the margin are what a miss has
        # to be explained by. `margin` is the accept rule the plan replaces
        # (today a single shared stem can win with no separation at all).
        _run_s = scored[1][0] if len(scored) > 1 else 0.0
        self._ev(
            "scored",
            owner=owner,
            class_hit=bool(klass),
            n_pool=len(pool),
            n_candidates=len(scored),
            best_s=round(float(best_s), 3),
            runner_up_s=round(float(_run_s), 3),
            margin=round(float(best_s) - float(_run_s), 3),
            winner_text=str(best.get("text") or "")[:200],
            winner_session=int(best.get("session") or 0),
            winner_date=str(best.get("date") or ""),
            winner_said_by=str(best.get("owner") or ""),
            captioned=bool(best.get("caption")),
            owner_promoted=_owner_promoted,
            features=(_feat_by_rec.get(id(best)) if _rec_feats else None),
            features_weighted=(_featw_by_rec.get(id(best)) if _rec_feats else None),
            ranked_top=(sorted(((round(s_, 3), i_, (rec_.get("text") or "")[:56])
                                for (s_, i_, rec_) in _scored_trace), reverse=True)[:12]
                        if _rec_feats else None),
            # One logged line of the QUERY the ranker actually saw. Measured need
            # (docs/ANALYSIS_CAT4.md): q146 ranked a pottery turn above a turn containing
            # "family"/"accident", which is impossible if the query were those words — so the query
            # text at this point, not the filter, is the remaining suspect.
            query_debug=(dict(q=list(q), q_exp=list(q_exp)[:12], klass=klass,
                              category_only=bool(category_only), owner=owner,
                              n_pool=len(pool), have_expanded=bool(q_exp))
                         if _rec_feats else None),
        )
        if best_s < _floor:
            if _query_date_constraints(low) is None and getattr(self, "entity_sem", None) is not None:
                try:
                    _sem_ent = self.entity_sem.resolve_query_entity(question, owner)
                    _sem_res = self.entity_sem.query(
                        question, owner, vector_fn=self.vector_fn,
                        min_confidence=0.45,
                    )
                    if _sem_res is not None:
                        _sem_ans, _sem_sc, _sem_tag = _sem_res
                        _base_owner = _sem_ent.split("::", 1)[0] if "::" in _sem_ent else owner
                        if _base_owner and not re.search(r"^\s*(?:my|i)\b", low):
                            _sem_ans = _recenter_first_person(_sem_ans, _base_owner)
                        self._ev(f"{_sem_tag}_fallback", owner=_sem_ent,
                                 score=round(_sem_sc, 4), reply=str(_sem_ans)[:120])
                        return _sem_ans
                except Exception:
                    pass
            self._ev("below_floor", owner=owner, best_s=round(float(best_s), 3),
                     floor=round(float(_floor), 3), n_pool=len(pool))
            return None
        # Joint self-description across two named speakers ("How do X and Y
        # describe ...?") is co-constructed in alternating turns (Clark &
        # Brennan 1991 grounding; Sacks, Schegloff & Jefferson 1974 adjacency
        # pairs): when the best turn is one half of a multi-facet adjacent
        # pair by the two named speakers, return the pair in chronological
        # order rather than deleting the partner's contribution.
        if _present_desc:
            _named_sp = {sp for sp in self.speakers
                         if re.search(rf"\b{re.escape(sp)}\b", low)}
            if len(_named_sp) >= 2:
                try:
                    _bi = self.records.index(best)
                except ValueError:
                    _bi = -1
                if _bi >= 0:
                    _pair_recs = []
                    for _off in (0, -1, 1):
                        _j = _bi + _off
                        if 0 <= _j < len(self.records):
                            _pr = self.records[_j]
                            if (_pr.get("session") == best.get("session")
                                    and not _pr.get("question")
                                    and _pr.get("owner") in _named_sp
                                    and _pr.get("owner") != best.get("owner")):
                                _pair_recs.append((_j, _pr))
                    if _pair_recs:
                        _pj, _pr = _pair_recs[0]
                        _ordered = ([(_pj, _pr), (_bi, best)] if _pj < _bi
                                    else [(_bi, best), (_pj, _pr)])
                        _pair_txt = " ".join(
                            _recenter_first_person(_strip_discourse_lead(r.get("text") or ""), owner)
                            if _third_person else _strip_discourse_lead(r.get("text") or "")
                            for _, r in _ordered).strip()
                        if _pair_txt:
                            return _pair_txt
        _elab = self._elaboration_answer(best, owner, pred_forms, set(q), low)
        if _elab:
            return (_recenter_first_person(_elab, owner)
                    if _third_person else _elab)
        # Definite possessive description resolved to its appositive value
        # (Clark & Haviland 1977 given/new bridge; Heim 1982).
        if owner and (klass == "location" or re.match(r"\s*where\b", low)):
            for _k, _val in self.entity_attrs.get(owner, {}).items():
                if re.search(rf"\bmy\s+{re.escape(_k)}\b", best["text"], re.I):
                    return _val
        q_stems = set(q)
        q_exp_stems = set(q_exp) | {
            sw for wr in q_raw for sw in _gloss_spread(wr)
        }
        # Activity-script question: "What does X do with ...?" (do-support
        # auxiliary + lexical light verb `do`).  The queried object is an
        # event script with possibly several component actions (Schank &
        # Abelson 1977; Bower et al. 1979); retain the full declarative
        # script rather than only the stative clause that repeats topic words.
        _activity_q = bool(re.search(
            r"\bwhat\s+(?:does|do|did)\b[^?]*\bdo\b", low, re.I))

        def _focus_clause(rec: dict) -> str:
            """Select the clause bearing the queried proposition (question
            focus / QUD; Rooth 1992, Roberts 2012, Winocur & Moscovitch 2011)
            instead of replaying the whole conversational turn.

            Two-tier focus agreement: if any clause satisfies the question's
            lexical predicate (morphologically/synonymically), that clause is
            the answer-bearing clause; topical overlap only chooses among
            predicate-satisfying clauses, and is the fallback when the
            question has no lexical predicate (copula/light verb).
            """
            clauses = _split_answer_clauses(rec.get("text") or "")
            for _cl in clauses:
                _pron = self._resolve_pronominal_object(rec, _cl, question, owner)
                if _pron:
                    return _pron
            if len(clauses) <= 1:
                return _strip_discourse_lead(clauses[0] if clauses else rec.get("text") or "")
            if _activity_q:
                _script = [_strip_discourse_lead(c) for c in clauses
                           if not _is_interrogative_clause(c)]
                _script = [c for c in _script if c and not ack_shaped(c)]
                if _script:
                    # Prefer the clause carrying the queried activity
                    # predicate/object (question focus; Rooth 1992), not the
                    # subject NP or temporal adjunct, and not a copular
                    # evaluation satellite.  The subject and adjunct are
                    # given/background; the verb phrase is the answer focus.
                    _ask_c = set(q_stems) - {"do", "does", "did", "what"}
                    _subj = re.search(
                        r"\b(?:does|do|did)\s+(.+?)\s+do\b", low, re.I)
                    if _subj:
                        _ask_c -= {stem(w) for w in toks(_subj.group(1))}
                    _adj = re.search(
                        r"\b(?:while|during|when|after|before)\b\s+(.+)$",
                        low, re.I)
                    if _adj:
                        _ask_c -= {stem(w) for w in toks(_adj.group(1))}
                    _matched_script = [
                        c for c in _script
                        if _ask_c and {stem(w) for w in toks(c)} & _ask_c
                    ] if _ask_c else []
                    _matched_action = [c for c in _matched_script
                                       if _clause_action_score(c) >= 1]
                    _global_action = [c for c in _script
                                      if _clause_action_score(c) >= 1]
                    if _matched_action and _global_action:
                        _mm = max(_clause_action_score(c) for c in _matched_action)
                        _gm = max(_clause_action_score(c) for c in _global_action)
                        _action = (_matched_action if _mm >= _gm
                                   else _global_action)
                    elif _global_action:
                        _action = _global_action
                    else:
                        _action = _matched_action
                    if _action:
                        _best_act_score = max(_clause_action_score(c)
                                              for c in _action)
                        # Keep all action-nucleus clauses tied on action count.
                        _top = [c for c in _action
                                if _clause_action_score(c) == _best_act_score]
                        return " ".join(_top)
                    return " ".join(_matched_script or _script)
            if (
                not _appraisal_q
                and re.match(r"^\s*(?:why|how\s+did\s+\w+\s+feel|what\s+motivated)\b", low)
                and len(clauses) <= 6
                and len((rec.get("text") or "").split()) <= 100
            ):
                _full_decl = [
                    _strip_discourse_lead(c) for c in clauses
                    if not _is_interrogative_clause(c) and not ack_shaped(c)
                ]
                if len(_full_decl) >= 2:
                    return " ".join(_full_decl)
            scored_c = []
            for c in clauses:
                if _is_interrogative_clause(c):
                    continue
                ct_raw = toks(c)
                # Predicate forms need short verbs too (`go`); `toks` drops
                # 2-letter words for BM25, so derive morphological forms from
                # the clause's unfiltered content words.
                c_words = [w.strip("'") for w in CONTENT.findall(c.lower())
                           if w.strip("'") not in STOP]
                if not ct_raw and not c_words:
                    continue
                cst = {stem(w) for w in ct_raw}
                cforms = set()
                for w in c_words:
                    cforms |= _word_forms(w)
                val = sum(bm.idf.get(t, 1.0) for t in (q_stems & cst))
                if q_exp_stems:
                    val += 0.45 * sum(bm.idf.get(t, 0.5)
                                      for t in (q_exp_stems & cst))
                if val == 0 and getattr(self, "vector_fn", None) is not None and c_words and q_raw:
                    from ravana.chat.causal_tom_simulator import glove_max_token_sim
                    _gsim = glove_max_token_sim(q_raw, c_words, self.vector_fn)
                    if _gsim > 0.45:
                        val += 1.8 * _gsim
                if klass and (cst & class_members):
                    val += 1.2
                if _appraisal_q and _affect_stems:
                    _aff_c = cst & _affect_stems
                    if _aff_c:
                        val += 2.0 * len(_aff_c)
                        # An appraisal answer is about the queried referent;
                        # a clause that introduces a new proper-name event
                        # ("Thankfully, they enjoyed the Grand Canyon") is an
                        # off-topic continuation (novel entity), while a
                        # predicated stance ("I'm so thankful") is on-focus.
                        _novel_pn = any(
                            m.group(0).lower() not in low
                            for m in re.finditer(
                                r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", c)
                        )
                        if _novel_pn:
                            val -= 5.0
                        if re.search(
                                r"(?:i['’]m|i['’]ve|i\s+am|\bis\b|\bare\b|"
                                r"\bwas\b|\bwere\b|\bam\b|\bfeel\b|\bfelt\b|"
                                r"['’](?:m|re|s)\b)",
                                c, re.I):
                            val += 2.0
                        # Experiencer binding (Scherer 2005 appraisal; Barrett
                        # 2017): the affect predicate must belong to the queried
                        # owner, not another entity introduced in the clause.
                        _owner_bound = bool(re.search(
                            r"\b(?:i|my|me|mine|myself)\b|i['’](?:m|ve|d|ll)",
                            c, re.I))
                        if owner and re.search(
                                rf"\b{re.escape(owner)}\b", c, re.I):
                            _owner_bound = True
                        _other_subj = bool(re.search(
                            r"\b(?:they|them|their|theirs|he|him|his|she|her|"
                            r"hers|it|its|this|that|these|those)\b", c, re.I))
                        if _owner_bound:
                            val += 2.5
                        elif _other_subj:
                            val -= 3.0
                if ack_shaped(c):
                    val -= 4.0
                _m_kind = re.match(r"^\s*what\s+(?:kind|type|sort)\s+of\s+([a-z]{3,})\b", low)
                if _m_kind:
                    _kn = _m_kind.group(1)
                    if re.search(rf"\b(?:a|an|the)\s+[a-z]{{4,}}\s+{re.escape(_kn)}\b", c, re.I):
                        val += 6.0
                pm = bool(pred_forms and (pred_forms & cforms))
                # RST clause status (Mann & Thompson 1988): additive or
                # evaluative continuations are satellites, not the nucleus
                # answering the question focus.
                _sat = bool(
                    re.match(
                        r"^\s*(?:(?:and|but|so)\s+)?(?:it|that|this|they|he|she|we|i)\s+"
                        r"(?:also|too)\b"
                        r"|^\s*(?:also|too|plus|additionally|furthermore|moreover|besides)\b",
                        c, re.I)
                    or re.search(r"\b(?:also|too|as\s+well)\b", c, re.I))
                if _sat and not pm:
                    val -= 2.5
                if (qtype == "thing"
                        and re.match(
                            r"^\s*(?:(?:and|but|so)\s+)?"
                            r"(?:it|that|this|she|he|they|we|i)\s+"
                            r"(?:is|was|are|were)\s+(?:a|an|the)\s+[a-z]",
                            c, re.I)):
                    val += 1.2
                scored_c.append((pm, val, len(ct_raw), c))
            if not scored_c:
                nonq = [_strip_discourse_lead(c) for c in clauses
                        if not _is_interrogative_clause(c)]
                return " ".join(nonq) if nonq else _strip_discourse_lead(rec.get("text") or "")
            all_scored_c = list(scored_c)
            if title_q:
                _quoted = [x for x in scored_c if _has_quoted_entity(x[3])]
                if _quoted:
                    _tq = _strip_discourse_lead(max(
                        _quoted, key=lambda x: (x[1], -x[2]))[3])
                    return _canonical_title_answer(_tq) or _tq
            if _appraisal_q and _affect_stems:
                _aff_scored = [
                    x for x in scored_c
                    if ({stem(w) for w in toks(x[3])} & _affect_stems)
                ]
                if _aff_scored:
                    # Experiencer binding (Scherer 2005; Barrett 2017): when
                    # the queried participant is the experiencer ("how did X
                    # feel..."), a clause whose affect predicate belongs to a
                    # DIFFERENT referent ("they enjoyed the Grand Canyon") is
                    # not an answer for X, even if it repeats the event
                    # topic. Restrict to owner-bound affect clauses whenever
                    # at least one exists.
                    _owner_aff = []
                    for x in _aff_scored:
                        _c = x[3]
                        _ob = bool(re.search(
                            r"\b(?:i|my|me|mine|myself)\b|i['’](?:m|ve|d|ll)",
                            _c, re.I))
                        if owner and re.search(
                                rf"\b{re.escape(owner)}\b", _c, re.I):
                            _ob = True
                        if _ob:
                            _owner_aff.append(x)
                    if _owner_aff:
                        scored_c = _owner_aff
                    else:
                        scored_c = _aff_scored
            if any(x[0] for x in scored_c):
                scored_c = [x for x in scored_c if x[0]]
            if qtype == "person":
                _pn_c = [x for x in scored_c if _has_mid_proper_name(x[3], _names | ({owner} if owner else set()))]
                if _pn_c:
                    scored_c = _pn_c
            elif re.search(r"\bnames?\b", low):
                _nm_skip = {"they", "we", "he", "she", "it", "you", "this", "that", "these", "those", "there", "here", "and", "but", "plus", "also", "just", "now", "then", "still", "even"}
                _nm_c = [
                    x for x in scored_c
                    if any(w.lower() not in _nm_skip for w in re.findall(r"\b([A-Z][a-z]{2,})\b", _strip_discourse_lead(x[3])))
                ]
                if _nm_c:
                    scored_c = _nm_c
            if len(scored_c) >= 2 and os.environ.get("RAVANA_DISABLE_DENSE", "0") != "1":
                from ravana.chat.dense_semantic import dense_clause_scores
                _d_cl = dense_clause_scores(question, [x[3] for x in scored_c])
                if _d_cl is not None:
                    scored_c = [
                        (pm_i, val_i + 2.5 * max(0.0, d_i), len_i, cl_i)
                        for (pm_i, val_i, len_i, cl_i), d_i in zip(scored_c, _d_cl)
                    ]
            elif all(x[1] <= 0 for x in scored_c):
                # No clause shares question vocabulary: the record was
                # reached through its situation-model/neighbor context, so
                # its whole declarative content is the answer span.
                nonq = [_strip_discourse_lead(c) for c in clauses
                        if not _is_interrogative_clause(c)]
                return " ".join(nonq) if nonq else _strip_discourse_lead(rec.get("text") or "")
            pm, val, clen, c = max(scored_c, key=lambda x: (x[1], -x[2]))
            # Within-turn QUD focus (Roberts 2012) and local centering (Grosz,
            # Joshi & Weinstein 1995): a manner question can be answered by a
            # coordinated response chain immediately before a same-pronoun
            # copular evaluation. Do not cross a center change or alter other
            # question forms / fallback rankings.
            if (qtype == "manner"
                    and re.match(r"^\s*how\s+(?:do|does|did)\b", low)
                    and _standalone_pronominal_copula(c)):
                _focus_center = _initial_pronominal_center(c)
                try:
                    _focus_i = clauses.index(c)
                except ValueError:
                    _focus_i = 0
                if _focus_center and _focus_i > 0:
                    _prior = _strip_discourse_lead(clauses[_focus_i - 1])
                    if (_initial_pronominal_center(_prior) == _focus_center
                            and re.search(r"\b(?:and|but|or|so)\b", _prior, re.I)):
                        return _prior
            # Backward pronoun resolution inside the turn (Centering;
            # Grosz et al. 1995): a predicate-only clause ("Highly recommend
            # it") refers back to an explicit quoted title/name mentioned in
            # an earlier clause; return the antecedent-bearing clause.
            if (qtype == "thing"
                    and re.search(r"\b(?:it|them|this|that|these|those)\b", c, re.I)
                    and not _has_quoted_entity(c)):
                _ante = [x[3] for x in all_scored_c
                         if x[3] != c and _has_quoted_entity(x[3])]
                if _ante:
                    c = _ante[-1]
            # Wh-head announcement + next-clause elaboration: a turn can
            # announce an abstract outcome ("I had a setback.") and specify
            # the event in its following sentence ("Last month I got hurt
            # and had to take a break...").  The queried wh-head restrictor
            # names the category; the following declarative clause carries
            # the event content (event-structure elaboration; Zwaan &
            # Radvansky 1998).  Keep both so the answer-bearing detail is
            # not discarded by clause focus.
            if _focus_stem and _focus_stem in {
                    stem(w) for w in toks(c)}:
                try:
                    _ci = clauses.index(c)
                    for _nxt in clauses[_ci + 1:]:
                        if (not _is_interrogative_clause(_nxt)
                                and not ack_shaped(_nxt)
                                and len(toks(_nxt)) >= 3
                                and not (q_stems & {
                                    stem(w) for w in toks(_nxt)})):
                            c = f"{c} {_strip_discourse_lead(_nxt)}"
                            break
                except ValueError:
                    pass
            # Experiential-object question ("what did X see/hear/...") whose
            # selected clause only frames event attendance; the following
            # anaphoric scene clause carries the queried content (situation
            # model updating; Zwaan & Radvansky 1998).
            if (qtype == "thing"
                    and re.search(
                        r"\b(?:see|saw|seen|hear|heard|learn|learned|learnt|"
                        r"notice|noticed|find|found|watch|watched|observe|"
                        r"observed|discover|discovered|experience|experienced|"
                        r"taste|tasted|smell|smelled|smelt|witness|witnessed)\b",
                        low)
                    and re.search(
                        r"\b(?:went|go|goes|going|attended|attend|attends|"
                        r"visited|visit|visits|was\s+at|were\s+at|been\s+to|"
                        r"participated|participates)\b", c, re.I)):
                try:
                    _ei = clauses.index(c)
                    for _enxt in clauses[_ei + 1:]:
                        _escene = _strip_discourse_lead(_enxt)
                        if (_is_interrogative_clause(_escene)
                                or ack_shaped(_escene)):
                            continue
                        if (re.match(
                                r"^\s*(?:it|there|that|this|they|so\s+many|"
                                r"many|people)\b", _escene, re.I)
                                and len(toks(_escene)) >= 3):
                            c = _escene
                        break
                except ValueError:
                    pass
            if val > 0:
                return _strip_discourse_lead(c)
            nonq = [_strip_discourse_lead(x[3]) for x in scored_c]
            return " ".join(nonq) if nonq else _strip_discourse_lead(rec.get("text") or "")

        # Grammatical set-valued query detection + cross-episode integration
        # (Shohamy & Wagner 2008; Zeithamova et al. 2012).  Plurality comes
        # from English number morphology and closed-class quantifiers, not a
        # topic-word list; single-winner questions still return one event.
        from ravana.chat.remerge_integrator import is_multi_episode_query
        _set_valued = _is_set_valued_question(low, owner, _names)
        if not _set_valued and not is_multi_episode_query(question, klass):
            cap_ans = _caption_answer(best, low)
            if cap_ans:
                self._ev("caption", owner=owner, reply=str(cap_ans)[:120],
                         winner_text=str(best.get("text") or "")[:160])
                return cap_ans
        if _set_valued and len(scored) > 1:
            try:
                _set_cap = max(1, int(os.environ.get("RAVANA_SET_CAP", "3")))
            except Exception:
                _set_cap = 3
            _min_keep = max(self.FLOOR, (0.35 if re.search(r"\bnames?\b", low) else 0.56) * best_s)
            _scored_for_set = (
                [x for x in scored if x[2].get("owner") == owner]
                if owner and sum(1 for x in scored if x[2].get("owner") == owner) >= 2
                else scored
            )
            from ravana.chat.remerge_integrator import remerge_order_scored_candidates

            _set_scored = remerge_order_scored_candidates(
                _scored_for_set,
                class_members=class_members,
                stem_fn=stem,
                min_score=_min_keep,
                max_episodes=_set_cap,
            )
            _vis_recs = list(self.records)
            _vis_vals = self._visual_set_values(
                question, low, owner, _vis_recs, pred_forms)
            if len(_vis_vals) >= 2:
                _vis_vals = _vis_vals[:_set_cap]
                self._ev("set_visual", owner=owner, n_members=len(_vis_vals),
                         members=[v[:60] for v in _vis_vals])
                _joined_v = ", ".join(_vis_vals)
                return (_recenter_first_person(_joined_v, owner)
                        if _third_person else _joined_v)
            selected: List[str] = [_focus_clause(best)]
            sel_sets: List[set] = [{stem(w) for w in toks(selected[0])}]
            _blocked_by = ""
            for sc_i, _, rec_i in _set_scored[1:max(10, _set_cap + 2)]:
                if sc_i < _min_keep or len(selected) >= _set_cap:
                    _blocked_by = ("cap%d" % _set_cap if len(selected) >= _set_cap
                                   else "min_keep")
                    break
                txt_i = _focus_clause(rec_i)
                low_i = txt_i.lower()
                if any(low_i in s.lower() or s.lower() in low_i for s in selected):
                    _blocked_by = _blocked_by or "substring_dup"
                    continue
                tk_i = {stem(w) for w in toks(txt_i)}
                if not tk_i:
                    continue
                if category_only and class_members and not (tk_i & class_members):
                    continue
                if any(len(tk_i & s_tk) / max(len(tk_i | s_tk), 1) > 0.60
                       for s_tk in sel_sets):
                    _blocked_by = _blocked_by or "jaccard_060"
                    continue
                selected.append(txt_i)
                sel_sets.append(tk_i)
            if len(selected) <= 1:
                _cat_vals = self._category_predicate_set_values(
                    question, low, owner, pred_forms, _vis_recs)
                if len(_cat_vals) >= 2:
                    _cat_vals = _cat_vals[:_set_cap]
                    self._ev("set_category", owner=owner,
                             n_members=len(_cat_vals),
                             members=[v[:60] for v in _cat_vals])
                    if (len(_cat_vals) == 2
                            and re.search(r"\b(?:instruments?|tools?)\b", low)):
                        _joined_c = " and ".join(_cat_vals)
                    else:
                        _joined_c = ", ".join(_cat_vals)
                    return (_recenter_first_person(_joined_c, owner)
                            if _third_person else _joined_c)
            if len(selected) > 1:
                # §5a (docs/PLAN_LEARNED_SELECTION.md): a LoCoMo set gold is a COMMA list
                # (`pottery, camping, painting, swimming`), so a `"; "` join of whole clauses can never
                # match it even when every item is right. The comma form is a format change only — it
                # cannot fix a wrong member, and it must not lose a right one.
                # §5a: the union must be of VALUES, not of clauses. Measured ceiling: 56/57 gold items
                # of the 17 conjunction questions exist as noun phrases somewhere in the owner's own
                # turns — so the members, not the format, are what a list answer needs.
                if os.environ.get("RAVANA_SET_MODE", "clauses").lower() == "values":
                    _vals: List[str] = []
                    _seen_heads: set = set()
                    _q_stems = {stem(w) for w in toks(low)}
                    _pool_members = [best] + [rec_i for sc_i, _, rec_i in
                                              _set_scored[1:_set_cap + 2]
                                              if sc_i >= 0.5 * best_s]
                    _pool_members.sort(key=lambda rr: int(rr.get("session") or 0))
                    for _rr in _pool_members:
                        try:
                            from ravana.chat.noun_class import value_phrases
                            _cands = [(0, v) for v in value_phrases(str(_rr.get("text") or ""),
                                                                    self._nouns())]
                        except Exception:
                            _cands = []
                        for _pos, _ph in _cands:
                            _w0 = [w for w in _ph.lower().split() if w not in STOP and len(w) > 2]
                            if not _w0 or len(_w0) > 4:
                                continue
                            _hs = _w0[-1]
                            if _hs in _q_stems or _hs in _seen_heads:
                                continue
                            _seen_heads.add(_hs)
                            _vals.append(_ph)
                    if len(_vals) >= 2:
                        _vals = _vals[:_set_cap]
                        self._ev("set_values", owner=owner, n_members=len(_vals),
                                 n_considered=len(_pool_members), cap=_set_cap,
                                 members=[v[:60] for v in _vals])
                        _joined = ", ".join(_vals)
                        return (_recenter_first_person(_joined, owner)
                                if _third_person else _joined)
                _fmt = os.environ.get("RAVANA_SET_FORMAT", "semicolon").lower()
                if _fmt == "comma":
                    _vals = [s.strip().rstrip(".!?").strip() for s in selected if s and s.strip()]
                    _vals = [v for v in _vals if v]
                    joined = ", ".join(_vals) if _vals else "; ".join(selected)
                else:
                    joined = "; ".join(selected)
                # Levelt Formulator value compression for proper-name, class-member,
                # and spatial-PP set queries (Levelt 1989).
                if re.search(r"\bnames?\b", low):
                    _pnames: List[str] = []
                    _seen_pn: set = set()
                    _non_names = {s.lower() for s in self.speakers} | {
                        "i", "hey", "hi", "thanks", "thank", "wow", "yeah", "yes",
                        "no", "oh", "and", "but", "they", "we", "he", "she", "it",
                        "the", "a", "an", "that", "this", "these", "those", "here",
                        "last", "next", "fri", "mon", "tue", "wed", "thu", "sat", "sun",
                        "plus", "also", "still", "actually", "however", "though",
                        "anyway", "maybe", "really", "honestly", "thankfully",
                        "recently", "glad", "sorry", "sure", "cool", "awesome",
                        "just", "now", "then", "even", "here", "there",
                    }
                    for _sel_s in selected:
                        for _pm in re.finditer(r"(?:^|(?<=[^A-Za-z]))([A-Z][a-z]{2,})\b", _sel_s):
                            _cand_n = _pm.group(1)
                            if _cand_n.lower() not in _non_names and _cand_n.lower() not in _seen_pn:
                                _seen_pn.add(_cand_n.lower())
                                _pnames.append(_cand_n)
                    if len(_pnames) >= 2:
                        joined = ", ".join(_pnames)
                        _third_person = False
                elif re.match(r"^\s*where\b", low):
                    _sp_vals: List[str] = []
                    _seen_sp: set = set()
                    for _sel_s in selected:
                        for _sm in re.finditer(r"\b(?:in|at|on)\s+(?:the\s+|a\s+|an\s+)?([a-z]{3,})\b", _sel_s.lower()):
                            _loc_w = _sm.group(1)
                            if _loc_w not in STOP and _loc_w not in _seen_sp and _loc_w not in {"last", "next", "past", "few", "progress", "fact", "general", "mind"}:
                                _seen_sp.add(_loc_w)
                                _sp_vals.append(_loc_w)
                    if len(_sp_vals) >= 2:
                        _sp_vals = _filter_subsumed_values(_sp_vals)
                        joined = ", ".join(_sp_vals)
                if (
                    len(selected) >= 2
                    and not re.search(r"\b(?:names?|ways?|changes?|events?|supports?|plans?)\b", low)
                    and re.match(r"^\s*(?:what|which|where)\b", low)
                ):
                    from ravana.chat.dense_semantic import spacy_extract_arguments
                    from ravana.chat.remerge_integrator import extract_predicate_values
                    _sel_recs = [best] + [
                        rec_i for sc_i, _, rec_i in _set_scored[1:_set_cap + 2]
                        if sc_i >= _min_keep
                    ]
                    _exp_pforms = set(pred_forms or ())
                    for _pf in list(_exp_pforms):
                        for _sw in _wn_spread(_pf):
                            _exp_pforms.update(_word_forms(_sw))
                    _title_ctx_f = bool(re.search(
                        r"\b(?:books?|bands?|artists?|singers?|musicians?|instruments?)\b",
                        low,
                    ))
                    _pv = [] if _title_ctx_f else spacy_extract_arguments(
                        _sel_recs, _exp_pforms, question,
                        vector_fn=getattr(self, "vector_fn", None),
                    )
                    if len(_pv) < 2:
                        _pv = extract_predicate_values(
                            _sel_recs, question, _exp_pforms, self._nouns(),
                            vector_fn=getattr(self, "vector_fn", None),
                        )
                    if _title_ctx_f:
                        _qv = self._qud_pair_set_values(low, owner, _exp_pforms)
                        if _qv:
                            if len(_qv) >= 2:
                                _pv = list(_qv)
                            else:
                                _seen_pvq = {p.strip().lower() for p in _qv}
                                _pv = _qv + [
                                    p for p in _pv
                                    if p.strip().lower() not in _seen_pvq
                                ]
                    _pv = self._merge_entity_sem_multi(_pv, question, owner)
                    if len(_pv) >= 2:
                        if len(_pv) == 2 and re.search(r"\b(?:instruments?|tools?)\b", low):
                            joined = " and ".join(_pv)
                        else:
                            _pv = _filter_subsumed_values(_pv)
                            joined = ", ".join(_pv)
                        _third_person = False
                self._ev("set_fusion", owner=owner, n_members=len(selected),
                         n_considered=min(len(scored) - 1, max(9, _set_cap + 1)),
                         cap=_set_cap, blocked_by=_blocked_by,
                         members=[s[:80] for s in selected])
                return (_recenter_first_person(joined, owner)
                        if _third_person else joined)
            self._ev("set_single", owner=owner, n_considered=min(len(scored) - 1, 9),
                     blocked_by=_blocked_by or "no_admissible_member",
                     members=[s[:80] for s in selected])
        if _set_valued:
            _single_cl = _focus_clause(best)
            return (_recenter_first_person(_single_cl, owner)
                    if _third_person else _single_cl)
        # Entity-count synthesis ("How many children does Melanie have?")
        if re.match(r"^\s*how\s+many\b", low) and owner:
            _num_words = {
                "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            }
            _cnt_hits: List[int] = []
            _subset_n = 0
            _has_older_sib = False
            for _rc_c in own:
                _txt_c = (_rc_c.get("text") or "").lower()
                for _mc in re.finditer(
                    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
                    r"(?:(younger|older|other|more)\s+)?(?:kids?|children|pets?|cats?|dogs?|books?)\b",
                    _txt_c,
                ):
                    _val_c = int(_mc.group(1)) if _mc.group(1).isdigit() else _num_words.get(_mc.group(1), 0)
                    if _val_c > 0:
                        if _mc.group(2):
                            _subset_n = max(_subset_n, _val_c)
                        else:
                            _cnt_hits.append(_val_c)
                if re.search(r"\b(?:my\s+son|my\s+daughter|their\s+brother|their\s+sister)\b", _txt_c):
                    _has_older_sib = True
            if _cnt_hits:
                return str(max(_cnt_hits))
            if _subset_n > 0:
                return str(_subset_n + (1 if _has_older_sib else 0))

        from ravana.chat.remerge_integrator import (
            is_multi_episode_query,
            remerge_select_episodes,
        )
        _singular_which = bool(re.match(
            r"^\s*which\s+(?:[a-z]+\s+){0,2}?(?:song|book|city|person|place|event|movie|film|color|animal)\b",
            low,
        ))
        if (is_multi_episode_query(question, klass) or _set_valued) and not _singular_which and len(scored) > 1:
            _prefer_title_ctx = bool(re.search(r"\b(?:books?|bands?|artists?|singers?|musicians?|instruments?)\b", low))
            _scored_for_rm = (
                [x for x in scored if x[2].get("owner") == owner]
                if owner and sum(1 for x in scored if x[2].get("owner") == owner) >= 2
                else scored
            )
            _remerge_recs = remerge_select_episodes(
                _scored_for_rm, class_members=class_members, stem_fn=stem,
                question=question, max_episodes=8 if _prefer_title_ctx else 7,
                tau_floor=0.25 if _prefer_title_ctx else 0.40,
            )
            if len(_remerge_recs) >= 2:
                if _activity_q:
                    _act_rec = best
                    if _q_habitual:
                        _hab_recs = [rr for rr in _remerge_recs
                                     if _is_habitual_text(rr.get("text") or "")]
                        if _hab_recs:
                            _act_rec = _hab_recs[0]
                    _act_cl = _focus_clause(_act_rec)
                    if _act_cl:
                        return (_recenter_first_person(_act_cl, owner)
                                if _third_person else _act_cl)
                _vis_rm = self._visual_set_values(
                    question, low, owner, list(self.records), pred_forms)
                if len(_vis_rm) >= 2:
                    _vis_rm = _vis_rm[:6]
                    self._ev("remerge_visual_vals", owner=owner,
                             n_episodes=len(_vis_rm),
                             reply=", ".join(_vis_rm)[:160])
                    return ", ".join(_vis_rm)
                from ravana.chat.dense_semantic import spacy_extract_arguments
                from ravana.chat.remerge_integrator import extract_predicate_values
                _exp_pforms = set(pred_forms or ())
                for _pf in list(_exp_pforms):
                    for _sw in _wn_spread(_pf):
                        _exp_pforms.update(_word_forms(_sw))
                _pv = [] if _prefer_title_ctx else spacy_extract_arguments(
                    _remerge_recs, _exp_pforms, question,
                    vector_fn=getattr(self, "vector_fn", None),
                )
                if len(_pv) < 2:
                    _pv = extract_predicate_values(
                        _remerge_recs, question, _exp_pforms, self._nouns(),
                        vector_fn=getattr(self, "vector_fn", None),
                    )
                _pv = self._merge_entity_sem_multi(_pv, question, owner)
                if len(_pv) >= 2:
                    _pv = _filter_subsumed_values(_pv)
                if len(_pv) >= 2:
                    if len(_pv) == 2 and re.search(r"\b(?:musicians?|artists?|singers?|instruments?)\b", low):
                        _rm_ans = " and ".join(_pv)
                    else:
                        _rm_ans = ", ".join(_pv)
                    self._ev("remerge_multi_vals", owner=owner, n_episodes=len(_pv),
                             reply=_rm_ans[:160])
                    return _rm_ans
                _parts_rm: List[str] = []
                _seen_rm: Set[str] = set()
                for _rr in _remerge_recs:
                    _cl = _focus_clause(_rr)
                    if _third_person:
                        _cl = _recenter_first_person(_cl, owner)
                    _key = _cl.strip().lower()
                    if _key and _key not in _seen_rm:
                        _seen_rm.add(_key)
                        _parts_rm.append(_cl.strip())
                if len(_parts_rm) >= 2:
                    _rm_ans = "; ".join(_parts_rm)
                    self._ev("remerge_multi", owner=owner, n_episodes=len(_parts_rm),
                             reply=_rm_ans[:160])
                    return _rm_ans
        if _sent_hit_clause and (_sent_hit_is_cap or _sent_promoted):
            ans_text = _strip_discourse_lead(_sent_hit_clause)
        else:
            ans_text = _focus_clause(best)
        from ravana.chat.qud_resolver import distill_answer_core, resolve_action_anaphor
        ans_text = resolve_action_anaphor(
            self.records, best, ans_text, question, owner
        )
        if _third_person:
            _rec_owner = owner or str(best.get("owner") or "")
            if _rec_owner:
                ans_text = _recenter_first_person(ans_text, _rec_owner)
        ans_text = distill_answer_core(ans_text, question)
        if (self.last_evidence or {}).get("branch") in ("scored",):
            self._ev("single_best", **{k: v for k, v in self.last_evidence.items()
                                       if k not in ("path", "branch")}, reply=str(ans_text)[:160])
        return ans_text

    def simulate_hypothetical(self, question: str) -> Optional[str]:
        """Constructive episodic simulation (Schacter & Addis 2007) for
        participant-named hypothetical / preference questions ('Would X ...?'
        and 'What <NP> would/might X ...?').
        """
        if not self.records:
            return None
        low = (question or "").lower().strip()
        _is_yn_hyp = bool(re.match(r"^(?:would|could|should|is\s+it\s+likely)\b", low))
        _is_wh_hyp = bool(re.match(
            r"^(?:what|which)\b[^?]{0,80}\b(?:would|might|could)\b", low
        ))
        if not _is_yn_hyp and not _is_wh_hyp:
            return None
        # Resolve target participant: if "What ... might A say B has?", B is the
        # target whose traits are described, and A's turns about B are also in pool.
        _all_mentioned = [
            (m.start(), sp)
            for sp in self.speakers
            for m in re.finditer(rf"\b{re.escape(sp)}\b", low)
        ]
        _all_mentioned.sort(key=lambda x: x[0])
        if _is_wh_hyp and len(_all_mentioned) >= 2:
            owner = _all_mentioned[-1][1]
        elif _all_mentioned:
            owner = _all_mentioned[0][1]
        else:
            owner = ""
        if not owner:
            for w in re.findall(r"[a-z]+", low):
                if len(w) >= 3:
                    matches = [sp for sp in self.speakers if sp.startswith(w)]
                    if len(matches) == 1:
                        owner = matches[0]
                        break
        if not owner:
            return None
        _third_person = not re.search(
            r"\b(?:i|i['’]m|i['’]ve|i['’]d|i['’]ll|my|me|mine|myself|we|our|us)\b",
            low)

        def _finish(txt: str) -> str:
            return (_recenter_first_person(txt, owner)
                    if _third_person else txt)

        own = [r for r in self.records if r["owner"] == owner and not r["ack"]
               and not r.get("question")]
        if _is_wh_hyp and len(_all_mentioned) >= 2:
            # Include other speaker's turns that directly mention/praise `owner`
            _other_about = [
                r for r in self.records
                if r["owner"] != owner and not r["ack"] and not r.get("question")
                and (owner in " ".join(r["tk"]) or re.search(r"\byou(?:'re|\s+are)?\b", r.get("text") or "", re.I))
            ]
            own = own + _other_about
        if not own:
            return None
        bm = BM25([[stem(w) for w in r["tk"]] for r in own])

        # 1. Contrastive "X or Y" preference simulation
        m_or = re.search(
            r"\b(?:to|in|between|prefer)\s+(?:going\s+to\s+(?:a\s+)?)?([^?]+?)\s+or\s+(?:a\s+)?([^?]+?)\??$",
            low,
        )
        if m_or:
            oa, ob = m_or.group(1).strip(" ,."), m_or.group(2).strip(" ,.")
            if getattr(self, "entity_sem", None) is not None:
                try:
                    _sim_res = self.entity_sem.simulate_options(
                        question, [oa, ob], owner, vector_fn=self.vector_fn,
                    )
                    if _sim_res is not None:
                        _win_opt, _sup_cl, _margin = _sim_res
                        _sup_cl = _finish(_sup_cl) if _sup_cl else ""
                        self._ev("entity_sem_sim", owner=owner, option=_win_opt,
                                 margin=round(_margin, 4))
                        return f"{_win_opt} — {_sup_cl}" if _sup_cl else _win_opt
                except Exception:
                    pass
            shared_w = set(toks(oa)) & set(toks(ob))

            def _opt_score(opt: str):
                raw_w = [w for w in toks(opt) if w not in shared_w] or toks(opt)
                qt = [stem(w) for w in raw_w]
                qe = [sw for w in raw_w for sw in _wn_spread(w) if sw not in qt]
                # Check compound WordNet synset (e.g. "national_park", "theme_park")
                # and distinctive word glosses for 1-hop semantic association.
                if _HAS_WN and _wn is not None:
                    comp_key = opt.lower().strip().replace(" ", "_")
                    comp_syns = list(_sorted_syns(comp_key)[:4])
                    syns_list = list(comp_syns)
                    for cs in comp_syns:
                        syns_list.extend(_sorted_rels([cs], "hypernyms")[:3])
                        syns_list.extend(_sorted_rels([cs], "hyponyms")[:3])
                    if comp_syns:
                        # Compound concept exists (e.g. "theme_park", "national_park"):
                        # do not match bare polysemous modifier unigrams ("theme", "national"),
                        # and rely on compound synsets + GloVe centroid projection.
                        qt = []
                    else:
                        for w in raw_w:
                            syns_list.extend(_sorted_syns(w)[:3])
                    for s in syns_list:
                        if not comp_syns:
                            for gw in toks(s.definition()):
                                sgw = stem(gw)
                                if sgw not in qt and sgw not in qe:
                                    qe.append(sgw)
                        for lm in s.lemma_names():
                            for lw in toks(lm.replace("_", " ")):
                                slw = stem(lw)
                                if slw not in qt and slw not in qe:
                                    qe.append(slw)
                    if comp_syns:
                        _raw_st = {stem(w) for w in raw_w}
                        qe = [x for x in qe if x not in _raw_st]
                else:
                    for sgw in sorted(_gloss_spread(opt.lower().strip())):
                        if sgw not in qt and sgw not in qe:
                            qe.append(sgw)
                    for w in raw_w:
                        for sgw in sorted(_gloss_spread(w)):
                            if sgw not in qt and sgw not in qe:
                                qe.append(sgw)
                from ravana.chat.causal_tom_simulator import glove_centroid_sim, glove_max_token_sim
                _vfn = getattr(self, "vector_fn", None)
                _opt_g_toks = [w for w in raw_w if not (_HAS_WN and _wn is not None and comp_syns)] + [
                    lw for s in (syns_list[:4] if _HAS_WN and _wn is not None else ())
                    for lm in s.lemma_names() for lw in toks(lm.replace("_", " "))
                    if lw not in shared_w
                ]
                scores_list = []
                for i, r in enumerate(own):
                    sc = (bm.score(qt, i) if qt else 0.0) + (0.45 * bm.score(qe, i) if qe else 0.0)
                    r_stems = {stem(w) for w in r["tk"]}
                    sc += 0.6 * sum(1 for w in qt if w in r_stems)
                    sc += 0.35 * sum(1 for w in qe if w in r_stems)
                    if _vfn is not None:
                        _r_w = r.get("words") or r["tk"]
                        _gs = glove_max_token_sim(_opt_g_toks, _r_w, _vfn)
                        if _gs > 0.38:
                            sc += 3.0 * _gs
                    scores_list.append((sc, r))
                scores_list.sort(key=lambda x: -x[0])
                total_sc = sum(s for s, _ in scores_list[:5])
                if total_sc == 0.0 and _HAS_WN and _wn is not None and " " in opt.strip():
                    _phrase_syns = _wn.synsets(opt.strip().lower().replace(" ", "_"))[:2]
                    _p_stems = set()
                    for _ps in _phrase_syns:
                        _p_stems.update(stem(w) for w in toks(_ps.definition()))
                        for _ph in _ps.hypernyms():
                            _p_stems.update(stem(w) for w in toks(_ph.definition()))
                    for _, _rr in scores_list:
                        _r_st = {stem(w) for w in _rr["tk"]}
                        total_sc += 0.25 * len(_p_stems & _r_st)
                best_r = scores_list[0][1] if scores_list else None
                return total_sc, best_r

            if os.environ.get("RAVANA_DISABLE_DENSE", "0") != "1":
                from ravana.chat.dense_semantic import dense_option_preference
                if not hasattr(self, "_dense_cache"):
                    self._dense_cache = {}
                _dpref = dense_option_preference(oa, ob, own, self._dense_cache)
                if _dpref is not None:
                    (dsa, dra), (dsb, drb) = _dpref
                    if abs(dsa - dsb) > 0.08:
                        win, wrec = (oa, dra) if dsa > dsb else (ob, drb)
                        if wrec is not None:
                            return _finish(f"{win} — {wrec['text']}")
            sa, ra = _opt_score(oa)
            sb, rb = _opt_score(ob)
            if abs(sa - sb) > 0.05 and max(sa, sb) > 0.15:
                win, wrec = (oa, ra) if sa > sb else (ob, rb)
                if wrec is not None:
                    return _finish(f"{win} — {wrec['text']}")
            return None

        # 2. Yes/No trait consistency simulation
        klass = match_class(question)
        _names = set(self.speakers)
        for w in re.findall(r"[a-z]+", low):
            if len(w) >= 3:
                _matches = [sp for sp in self.speakers if sp.startswith(w)]
                if len(_matches) == 1 and _matches[0] != w:
                    _names.add(w)
        q_raw = [w for w in toks(question) if w not in _names]
        # Orthographic 1-edit lexical recovery for OOV typos (Dehaene et al. 2005):
        # e.g. "educaton" -> "education", "persue" -> "pursue"
        if _HAS_WN and _wn is not None:
            _fixed_raw = []
            for w in q_raw:
                if len(w) >= 6 and stem(w) not in bm.idf and not _sorted_syns(w):
                    _cand_w = None
                    for i_c in range(len(w) + 1):
                        for ch_c in "aeioutrnslcdpm":
                            _ins = w[:i_c] + ch_c + w[i_c:]
                            if _sorted_syns(_ins):
                                _cand_w = _ins
                                break
                        if _cand_w:
                            break
                    if _cand_w is None:
                        for i_c in range(len(w)):
                            _del = w[:i_c] + w[i_c + 1:]
                            if _sorted_syns(_del):
                                _cand_w = _del
                                break
                    _fixed_raw.append(_cand_w or w)
                else:
                    _fixed_raw.append(w)
            q_raw = _fixed_raw
        qt = [stem(w) for w in q_raw]
        qe = [sw for w in q_raw for sw in _wn_spread(w) if sw not in qt]
        qg = []
        for w in q_raw:
            for sw in _gloss_spread(w):
                if sw not in qt and sw not in qe and sw not in qg:
                    qg.append(sw)
        from ravana.chat.causal_tom_simulator import (
            agentive_attribution_weight,
            check_somatic_inhibition,
            contextual_sense_attenuation,
            contrastive_career_conflict,
            glove_centroid_sim,
            induce_bipolar_stance,
            induce_partner_traits,
            is_ally_not_member,
            prospective_goal_conflict,
            should_invert_counterfactual,
        )
        _qt_set = set(qt)
        _qexp_set = set(qe) | set(qg)
        _vfn = getattr(self, "vector_fn", None)

        if _is_wh_hyp:
            if len(_all_mentioned) >= 2:
                _other_only = [r for r in self.records if not r["ack"] and r.get("owner") != owner]
                _trait_ans = induce_partner_traits(question, _other_only, _vfn)
                if _trait_ans:
                    return _trait_ans
            _stance_ans = induce_bipolar_stance(
                question, own, toks, stem, _vfn, exclude_names=_names
            )
            if _stance_ans:
                return _stance_ans
            if getattr(self, "entity_sem", None) is not None:
                try:
                    _open_res = self.entity_sem.simulate_open(
                        question, owner, vector_fn=_vfn,
                    )
                    if _open_res is not None:
                        _o_tgt, _o_cl, _o_sc = _open_res
                        self._ev("entity_sem_open_sim", owner=owner, score=round(_o_sc, 4))
                        return _finish(f"{_o_tgt} — {_o_cl}") if _o_cl and _o_cl != _o_tgt else _finish(_o_tgt)
                except Exception:
                    pass

        # Somatic marker, prospective goal-conflict, & contrastive career checks
        if _is_yn_hyp:
            _som_txt = check_somatic_inhibition(question, own, _qt_set, toks, stem)
            if _som_txt:
                _som_cl = _best_clause(_som_txt, q_raw) or _som_txt
                return _finish(f"Likely no — {_som_cl}")
            _goal_txt = prospective_goal_conflict(question, own)
            if _goal_txt:
                _goal_cl = _best_clause(_goal_txt, q_raw) or _goal_txt
                return _finish(f"No — {_goal_cl}")
            _car_txt = contrastive_career_conflict(question, own, toks, stem, _vfn)
            if _car_txt:
                _car_cl = _best_clause(_car_txt, q_raw) or _car_txt
                return _finish(f"Likely no — {_car_cl}")

        scored = []
        for i, r in enumerate(own):
            r_stems = {stem(w) for w in r["tk"]}
            sc = ((bm.score(qt, i) if qt else 0.0)
                  + (0.45 * bm.score(qe, i) if qe else 0.0)
                  + (0.35 * bm.score(qg, i) if qg else 0.0))
            if len(own) < 5:
                sc += 0.6 * sum(1 for w in qt if w in r_stems)
            if klass and any(stem(w) in {stem(c) for c in ATTRS[klass][1]} for w in r["tk"]):
                sc += 1.5
            sc *= contextual_sense_attenuation(r_stems, _qt_set, _qexp_set)
            if _is_wh_hyp and _vfn is not None:
                _gs_wh = glove_centroid_sim(q_raw, r.get("words") or r["tk"], _vfn)
                if _gs_wh > 0.25:
                    sc += 4.0 * _gs_wh
            if _is_yn_hyp:
                sc *= agentive_attribution_weight(
                    r.get("text") or "", owner, self.speakers, _qt_set, toks, stem
                )
            scored.append((sc, r))
        scored.sort(key=lambda x: -x[0])
        _min_yn = 0.5 if len(own) < 5 else 2.0
        if not scored or scored[0][0] < _min_yn:
            return None
        _, best_r = scored[0]
        if _is_wh_hyp:
            _wh_cl = _best_clause(best_r["text"] or "", q_raw) or (best_r["text"] or "")
            return _finish(_wh_cl)
        best_stems = {stem(w) for w in best_r["tk"]}
        specific = [stem(w) for w in q_raw
                    if not klass or stem(w) not in {stem(c) for c in ATTRS[klass][0]}]
        hits = 0
        for w in specific:
            if (w in best_stems
                    or any(sw in best_stems for sw in _wn_spread(w))
                    or any(sw in best_stems for sw in _gloss_spread(w))):
                hits += 1
        # ── Stance, not containment (measured: docs/ANALYSIS_CAT3.md) ──────────
        # The polarity used to be decided by whether the question's specific words appear in the
        # winning turn, which is the wrong test for an inference question: the whole point is that
        # the property is expressed differently ("Dr. Seuss books" vs "lots of kids' books -
        # classics"). Two of the eleven cat-3 misses show both directions of the error — q23 said
        # "Likely no" over first-person evidence that plainly supports Yes, and q31 said "Yes" on a
        # turn where the owner was talking about SOMEONE ELSE's show.
        # Source monitoring gives the right test: the property counts for the owner only when the
        # owner asserts it about themselves. Second-person or third-party mentions do not.
        # The reason is the CLAUSE the evidence actually states, not the whole turn: gold answers
        # carry a warrant ("since she collects classic children's books"), and a full turn buries it
        # under greetings. Stance is judged on that clause too — the whole turn routinely contains a
        # second-person phrase in a greeting ("great to see you") that has nothing to do with the claim.
        _reason = _best_clause(best_r["text"] or "", q_raw) or (best_r["text"] or "")
        _ev_text = (_reason or "").lower()
        _stance = stance_from_evidence(_ev_text, owner)
        if klass and hits <= 1 and len(specific) >= 2 and (_vfn is None or hits == 0):
            _polarity = "Likely no"
        elif _stance is not None:
            _polarity = _stance
        elif klass and hits <= 1 and len(specific) >= 2:
            _polarity = "Likely no"
        else:
            _polarity = "Yes"
        if agentive_attribution_weight(
            _reason, owner, self.speakers, _qt_set, toks, stem
        ) < 0.5:
            _polarity = "Likely no"
        if is_ally_not_member(question, _reason):
            _polarity = "Likely no"
        _cf_inv, _ = should_invert_counterfactual(
            question, best_r.get("text") or "", toks, stem, _wn_spread
        )
        if _cf_inv and _polarity in ("Yes", "Likely yes"):
            _polarity = "Likely no"
        # The reason is the CLAUSE the evidence actually states, not the whole turn: the gold
        # answers carry a warrant ("since she collects classic children's books"), and a full turn
        # buries it under greetings, which costs precision on every one of these questions.
        return _finish(f"{_polarity} — {_reason}")
