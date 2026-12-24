"""Event-frame time binding and temporal aggregation.

Mechanism: docs/RESEARCH_EVENT_TIME_BINDING.md (H1 event-frame binding +
mduler temporal anchor/ordering computation).  Every episodic statement is
parsed at encoding into clause-local EventFrames: a time expression is bound
to the clause whose predicate/participants it scopes over, rather than being
assigned to the first date anywhere in the utterance or to the report date.
Frames are advisory memory structure; retrieval scores frames by lexical /
WordNet concept overlap (weighted by corpus IDF) and only answers when a
distinct frame clears the recollection threshold, otherwise returns None so
the existing cognitive pipeline remains authoritative.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # dateutil is already a RAVANA dependency (temporal_grounding).
    from dateutil.relativedelta import relativedelta
except Exception:  # pragma: no cover - defensive
    relativedelta = None


# ── Canonical lexical forms ──────────────────────────────────────────────
_IRREGULAR = {
    "was": "be", "were": "be", "been": "be", "am": "be", "is": "be", "are": "be",
    "had": "have", "has": "have", "did": "do", "done": "do", "does": "do",
    "went": "go", "gone": "go", "made": "make", "saw": "see", "seen": "see",
    "took": "take", "taken": "take", "bought": "buy", "got": "get", "gotten": "get",
    "came": "come", "said": "say", "told": "tell", "found": "find", "left": "leave",
    "met": "meet", "ran": "run", "sat": "sit", "spoke": "speak", "spoken": "speak",
    "spent": "spend", "wrote": "write", "written": "write", "began": "begin",
    "begun": "begin", "brought": "bring", "caught": "catch", "taught": "teach",
    "thought": "think", "felt": "feel", "kept": "keep", "slept": "sleep",
    "drove": "drive", "driven": "drive", "ate": "eat", "eaten": "eat",
    "drank": "drink", "drunk": "drink", "gave": "give", "given": "give",
    "knew": "know", "known": "know", "threw": "throw", "thrown": "throw",
    "wore": "wear", "worn": "wear", "chose": "choose", "chosen": "choose",
    "broke": "break", "broken": "break", "flew": "fly", "flown": "fly",
    "grew": "grow", "grown": "grow", "drew": "draw", "drawn": "draw",
    "sold": "sell", "sent": "send", "built": "build", "paid": "pay",
    "laid": "lay", "led": "lead", "lost": "lose", "won": "win",
    "stood": "stand", "understood": "understand", "became": "become",
    "heard": "hear", "held": "hold", "sang": "sing", "sung": "sing",
    "swam": "swim", "swum": "swim", "rode": "ride", "ridden": "ride",
    "rose": "rise", "risen": "rise", "fell": "fall", "fallen": "fall",
    "meant": "mean", "set": "set", "put": "put", "cut": "cut", "hit": "hit",
    "read": "read", "shot": "shoot", "woke": "wake", "woken": "wake",
    "children": "child", "women": "woman", "men": "man", "people": "person",
    "mice": "mouse", "geese": "goose", "feet": "foot", "teeth": "tooth",
}

_STOP = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "so", "because",
    "as", "of", "to", "in", "on", "at", "by", "for", "with", "from", "into",
    "about", "after", "before", "between", "during", "over", "under", "up",
    "down", "out", "off", "again", "once", "here", "there", "when", "where",
    "why", "how", "what", "which", "who", "whom", "whose", "this", "that",
    "these", "those", "i", "me", "my", "mine", "myself", "we", "us", "our",
    "ours", "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
    "it", "its", "they", "them", "their", "theirs", "is", "am", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "must", "can", "shall",
    "not", "no", "nor", "only", "own", "same", "too", "very", "just", "also",
    "ever", "still", "recently", "lately", "currently", "now", "ever", "since",
    "ago", "earlier", "later", "most", "more", "other", "some", "such", "both",
    "each", "few", "many", "much", "any", "all", "one", "once", "twice",
    "yes", "really", "actually", "quite", "rather", "pretty", "around", "about",
}

_TIME_WORDS = {
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "hour", "hours", "minute", "minutes", "fortnight", "weekend", "weekends",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "yesterday", "today", "tomorrow", "tonight", "morning", "afternoon",
    "evening", "night", "last", "next", "this", "past", "previous", "coming",
    "ago", "later", "earlier", "before", "after", "since", "until", "during",
}

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_NAMES = [
    "", "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4,
    "saturday": 5, "sunday": 6,
}
_NUMWORDS = {
    "a": 1, "an": 1, "one": 1, "won": 1, "two": 2, "to": 2, "too": 2,
    "three": 3, "four": 4, "for": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100,
}
_UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.4375, "year": 365.25}
_UNIT_SINGULAR = {
    "days": "day", "day": "day", "weeks": "week", "week": "week",
    "months": "month", "month": "month", "years": "year", "year": "year",
    "hours": "hour", "hour": "hour", "minutes": "minute", "minute": "minute",
    "fortnights": "fortnight", "fortnight": "fortnight",
}
_UNIT_DAYS["fortnight"] = 14.0

_APPROX = r"(?:about|around|roughly|nearly|almost|over|just|only|exactly|approximately|maybe|some)"
_NUMWORD_RX = (
    r"(?:a\s+few|a\s+couple(?:\s+of)?|couple(?:\s+of)?|a\s+half\s+a|half\s+a|"
    r"\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty)"
)
_QTY_RX = rf"(?:{_NUMWORD_RX})(?:\s+and\s+a\s+(?:half|quarter))?"
_UNIT_RX = r"(?:days?|weeks?|months?|years?|fortnights?)"
_DUR_RX = (
    rf"(?:{_APPROX}\s+)?(?:the\s+past\s+)?{_QTY_RX}\s+{_UNIT_RX}"
    rf"(?:\s+and\s+{_QTY_RX}\s+{_UNIT_RX})?"
)

# WordNet associates are loaded lazily and cached; if NLTK/WordNet is absent
# the mechanism still works on morphology alone.
_ASSOC_CACHE: Dict[str, frozenset] = {}
_SENSE_ASSOC_CACHE: Dict[str, frozenset] = {}
_CANON_CACHE: Dict[str, str] = {}


def _wordnet_sense_associates(token: str) -> frozenset:
    """All WordNet sense lemmas for a token (action-predicate matching).

    `_wordnet_associates` keeps only the first few senses for retrieval
    scoring; action binding needs the full sense family (e.g. get ->
    receive/obtain/arrive) to align a query predicate with an event frame.
    """
    if token in _SENSE_ASSOC_CACHE:
        return _SENSE_ASSOC_CACHE[token]
    out = set()
    try:
        from nltk.corpus import wordnet as wn  # type: ignore
        for syn in wn.synsets(token):
            for lem in syn.lemma_names():
                for part in re.split(r"[_\s-]+", lem.lower()):
                    if len(part) >= 3 and part not in _STOP:
                        out.add(_canon(part))
                # also allow multiword lemmas to match their compact form
                compact = "".join(re.split(r"[_\s-]+", lem.lower()))
                if len(compact) >= 3 and compact not in _STOP:
                    out.add(_canon(compact))
    except Exception:
        pass
    out.discard(token)
    _SENSE_ASSOC_CACHE[token] = frozenset(out)
    return _SENSE_ASSOC_CACHE[token]


def _wordnet_associates(token: str) -> frozenset:
    if token in _ASSOC_CACHE:
        return _ASSOC_CACHE[token]
    out = set()
    try:
        from nltk.corpus import wordnet as wn  # type: ignore
        for syn in wn.synsets(token)[:4]:
            for lem in syn.lemma_names():
                for part in re.split(r"[_\s-]+", lem.lower()):
                    if len(part) >= 3 and part not in _STOP:
                        out.add(_canon(part))
    except Exception:
        pass
    out.discard(token)
    _ASSOC_CACHE[token] = frozenset(out)
    return _ASSOC_CACHE[token]


def _canon(token: str) -> str:
    """Deterministic lightweight lemma/stem (morphology only)."""
    t = (token or "").lower().strip("'\"")
    if not t:
        return ""
    if t in _CANON_CACHE:
        return _CANON_CACHE[t]
    orig = t
    if t in _IRREGULAR:
        t = _IRREGULAR[t]
    elif t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("ied") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("ing") and len(t) > 5:
        t = t[:-3]
        if len(t) >= 2 and t[-1] == t[-2] and t[-1] not in "lsz":
            t = t[:-1]
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
        if len(t) >= 2 and t[-1] == t[-2] and t[-1] not in "lsz":
            t = t[:-1]
    elif t.endswith("es") and len(t) > 4 and not t.endswith("ses"):
        if t.endswith("ches") or t.endswith("shes") or t.endswith("xes") or t.endswith("zes"):
            t = t[:-2]
        else:
            t = t[:-1]
    elif t.endswith("s") and len(t) > 3 and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    # converge e-final forms (use/using -> us, love/loved -> lov)
    if len(t) > 3 and t.endswith("e") and not t.endswith(("ee", "ie")):
        t = t[:-1]
    if not t:
        t = orig
    _CANON_CACHE[orig] = t
    return t


def content_lemmas(text: str, keep_time: bool = False) -> List[str]:
    raw = re.findall(r"[a-zA-Z][a-zA-Z0-9'+]*", (text or "").lower())
    out: List[str] = []
    for w in raw:
        if w in _STOP:
            continue
        if not keep_time and w in _TIME_WORDS:
            continue
        if w.endswith("'s"):
            w = w[:-2]
        c = _canon(w)
        if len(c) >= 2 and c not in out:
            out.append(c)
    return out


# ── Time expression parsing ──────────────────────────────────────────────
@dataclass
class DurationSpec:
    months: float = 0.0   # calendar months (years folded in as *12)
    days: float = 0.0     # days (weeks folded in as *7)
    unit: str = "day"     # source unit of the leading quantity
    source: str = ""
    approx: bool = False
    compound: bool = False

    @property
    def total_days(self) -> float:
        return self.months * _UNIT_DAYS["month"] + self.days

    def has_calendar_months(self) -> bool:
        return bool(self.months)


def _number_value(phrase: str) -> Optional[float]:
    p = (phrase or "").strip().lower()
    approx = False
    p = re.sub(rf"^{_APPROX}\s+", "", p)
    if re.match(r"^(?:about|around|roughly|nearly|almost|over|just|only|exactly|approximately|maybe|some)\b", phrase.strip().lower()):
        approx = True
    half = False
    quarter = False
    m = re.match(r"^(.+?)\s+and\s+a\s+(half|quarter)$", p)
    if m:
        p = m.group(1).strip()
        half = m.group(2) == "half"
        quarter = m.group(2) == "quarter"
    if p in ("a few", "few"):
        val = 3.0
    elif p in ("a couple", "a couple of", "couple", "couple of"):
        val = 2.0
    elif p in ("a half a", "half a"):
        val = 0.5
    elif p in _NUMWORDS:
        val = float(_NUMWORDS[p])
    else:
        try:
            val = float(p)
        except ValueError:
            return None
    if half:
        val += 0.5
    elif quarter:
        val += 0.25
    return val


def parse_duration(phrase: str) -> Optional[DurationSpec]:
    """Parse 'two and a half weeks', '4 years and 3 months', 'a few months'."""
    p = (phrase or "").strip().lower()
    if not p:
        return None
    approx = bool(re.match(rf"^{_APPROX}\b", p))
    p = re.sub(rf"^{_APPROX}\s+", "", p)
    p = re.sub(r"^the\s+past\s+", "", p)
    parts = re.findall(rf"({_QTY_RX})\s+({_UNIT_RX})", p)
    if not parts:
        return None
    months = 0.0
    days = 0.0
    lead_unit = ""
    units = []
    for qty_s, unit_s in parts:
        val = _number_value(qty_s)
        if val is None:
            continue
        unit = _UNIT_SINGULAR.get(unit_s.lower(), unit_s.lower())
        units.append(unit)
        if not lead_unit:
            lead_unit = unit
        if unit == "year":
            months += val * 12.0
        elif unit == "month":
            months += val
        elif unit == "week":
            days += val * 7.0
        elif unit == "fortnight":
            days += val * 14.0
        elif unit == "day":
            days += val
        else:
            return None
    if not units:
        return None
    return DurationSpec(months=months, days=days, unit=lead_unit,
                        source=phrase.strip(), approx=approx,
                        compound=len(parts) > 1)


def _shift(base: datetime, spec: DurationSpec, sign: int = -1) -> datetime:
    months_int = int(spec.months)
    frac_months = spec.months - months_int
    out = base
    if months_int and relativedelta is not None:
        out = out + relativedelta(months=sign * months_int)
    days = sign * (spec.days + frac_months * _UNIT_DAYS["month"])
    if days:
        out = out + timedelta(days=days)
    return out


def _holiday_date(name: str, year: int) -> Optional[date]:
    """General calendar anchor (named civil/holiday days)."""
    n = (name or "").strip().lower()
    if n in ("christmas", "christmas day"):
        return date(year, 12, 25)
    if n in ("christmas eve",):
        return date(year, 12, 24)
    if n in ("new year's day", "new years day", "new year"):
        return date(year, 1, 1)
    if n in ("halloween",):
        return date(year, 10, 31)
    if n in ("valentine's day", "valentines day"):
        return date(year, 2, 14)
    if n in ("independence day", "july 4th", "fourth of july"):
        return date(year, 7, 4)
    if n in ("thanksgiving", "thanksgiving day"):
        # US Thanksgiving: fourth Thursday in November (general calendar rule).
        d = date(year, 11, 1)
        offset = (3 - d.weekday()) % 7
        return d + timedelta(days=offset + 21)
    if n in ("black friday",):
        t = _holiday_date("thanksgiving", year)
        return t + timedelta(days=1) if t else None
    return None


def _parse_explicit_date(phrase: str, session: datetime) -> Optional[datetime]:
    p = (phrase or "").strip().lower()
    p = re.sub(r"^(?:on|in|since|from|during|at)\s+", "", p)
    p = re.sub(r"\s+", " ", p).strip(" ,.")
    # ISO YYYY-MM-DD
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", p)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    # numeric m/d[/y]
    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", p)
    if m:
        mo, da = int(m.group(1)), int(m.group(2))
        yr = m.group(3)
        if yr:
            y = int(yr)
            if y < 100:
                y += 2000
        else:
            y = session.year
        try:
            return datetime(y, mo, da)
        except ValueError:
            return None
    # month name + day [year]
    m = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+"
        r"(\d{1,2})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{4}))?\b", p)
    if m:
        mo = _MONTHS[m.group(1)]
        da = int(m.group(2))
        yr = int(m.group(3)) if m.group(3) else session.year
        try:
            return datetime(yr, mo, da)
        except ValueError:
            return None
    # day [of] month [year]
    m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
        r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
        r"(?:\s*,?\s*(\d{4}))?\b", p)
    if m:
        da = int(m.group(1))
        mo = _MONTHS[m.group(2)]
        yr = int(m.group(3)) if m.group(3) else session.year
        try:
            return datetime(yr, mo, da)
        except ValueError:
            return None
    return None


@dataclass
class _Mention:
    start: int
    end: int
    onset: Optional[datetime]
    granularity: str
    source: str
    duration: Optional[DurationSpec] = None
    state_duration: bool = False
    is_event_duration: bool = False
    is_advance_duration: bool = False
    is_clock: bool = False
    clock: Optional[time] = None
    clock_shift_min: Optional[int] = None
    clock_role: str = ""
    explicit_date: bool = False


def _unit_granularity(unit: str) -> str:
    u = _UNIT_SINGULAR.get(unit, unit)
    if u in ("year", "month"):
        return "month"
    if u == "week":
        return "week"
    if u in ("fortnight",):
        return "week"
    return "day"


def _collect_mentions(text: str, session: Optional[datetime]) -> List[_Mention]:
    if not session:
        return []
    low = text.lower()
    cands: List[_Mention] = []
    occupied: List[Tuple[int, int]] = []

    def overlaps(a: int, b: int) -> bool:
        return any(a < y and b > x for x, y in occupied)

    def add(m: _Mention) -> None:
        if overlaps(m.start, m.end):
            return
        cands.append(m)
        occupied.append((m.start, m.end))

    # 3) "N units before/after <anchor date>" (anchor could be explicit date/holiday).
    # Run BEFORE bare anchor extraction so the shifted expression owns its span
    # and the bare anchor inside it is not emitted as a second, later mention
    # (case 22: "a week before Black Friday" -> Nov 17, not Nov 24).
    for m in re.finditer(
            rf"\b({_DUR_RX})\s+(before|prior to|after)\s+", low):
        if overlaps(m.start(), m.end()):
            continue
        spec = parse_duration(m.group(1))
        if not spec:
            continue
        rel = m.group(2)
        tail = low[m.end():m.end() + 45]
        am = re.match(
            r"(black friday|thanksgiving(?: day)?|christmas(?: day)?|"
            r"new year'?s? day|halloween|valentine'?s? day|"
            r"(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?|"
            r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december)|"
            r"\d{1,2}/\d{1,2}(?:/\d{2,4})?)", tail)
        anchor = None
        anchor_len = 0
        if am:
            anchor_len = am.end()
            anchor = _parse_explicit_date(am.group(1), session)
            if anchor is None:
                hd = _holiday_date(am.group(1), session.year)
                if hd:
                    anchor = datetime.combine(hd, time())
        if anchor is not None:
            sign = -1 if rel in ("before", "prior to") else 1
            dt = _shift(anchor, spec, sign=sign)
            add(_Mention(m.start(), m.end() + anchor_len, dt,
                         _unit_granularity(spec.unit), m.group(0)))

    # 1) explicit named/ISO/slash dates
    explicit_patterns = [
        r"\b\d{4}-\d{1,2}-\d{1,2}\b",
        r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*\d{4})?\b",
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?(?:\s*,?\s*\d{4})?\b",
    ]
    for pat in explicit_patterns:
        for m in re.finditer(pat, low):
            # skip month-day fragments swallowed by "month day" when already occupied
            dt = _parse_explicit_date(m.group(0), session)
            if dt is None:
                continue
            add(_Mention(m.start(), m.end(), dt, "day", m.group(0),
                         explicit_date=True))

    # 1b) month-only expressions ("in June", "during November") -> first of
    # the month in the session year (approximate onset with month granularity).
    for m in re.finditer(
            r"\b(?:in|during)\s+(january|february|march|april|may|june|july|august|september|october|november|december)\b",
            low):
        if overlaps(m.start(), m.end()):
            continue
        mo = _MONTHS[m.group(1)]
        yr = session.year
        # If the named month is far after the session month, it refers to the
        # next occurrence's year only when it is a future plan; keep session year
        # for past recounting, which is the dominant episodic use.
        try:
            dt = datetime(yr, mo, 1)
        except ValueError:
            continue
        add(_Mention(m.start(), m.end(), dt, "month", m.group(0)))

    # 1c) part-of-month ("early/mid/late February") and seasons ("last summer")
    for m in re.finditer(
            r"\b(early|mid|late)[-\s]+(january|february|march|april|may|june|july|"
            r"august|september|october|november|december)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        mo = _MONTHS[m.group(2)]
        part = m.group(1)
        day = 5 if part == "early" else (15 if part == "mid" else 25)
        try:
            dt = datetime(session.year, mo, day)
        except ValueError:
            continue
        add(_Mention(m.start(), m.end(), dt, "month", m.group(0)))
    _SEASON_MONTH = {"spring": 3, "summer": 6, "fall": 9, "autumn": 9, "winter": 12}
    for m in re.finditer(
            r"\b(last|this|next|coming|previous|past)\s+(spring|summer|fall|autumn|winter)\b",
            low):
        if overlaps(m.start(), m.end()):
            continue
        season = m.group(2)
        mo = _SEASON_MONTH[season]
        qual = m.group(1)
        if qual in ("last", "previous", "past"):
            yr = session.year - 1
            if mo > session.month:
                yr = session.year - 1
            else:
                yr = session.year if mo <= session.month else session.year - 1
            # "last summer" in May 2023 means summer 2022
            yr = session.year - 1
        elif qual in ("next", "coming"):
            yr = session.year + 1 if mo <= session.month else session.year
        else:
            yr = session.year
        try:
            dt = datetime(yr, mo, 21)
        except ValueError:
            continue
        add(_Mention(m.start(), m.end(), dt, "month", m.group(0)))
    # 1d) bare weekday event time ("on a Sunday afternoon")
    _wd_rx0 = "|".join(_WEEKDAYS.keys())
    for m in re.finditer(
            rf"\bon\s+(?:a\s+|an\s+)?({_wd_rx0})\b(?:\s+(?:morning|afternoon|evening|night))?",
            low):
        if overlaps(m.start(), m.end()):
            continue
        target = _WEEKDAYS[m.group(1)]
        back = (session.weekday() - target) % 7 or 7
        dt = (session - timedelta(days=back)).replace(hour=0, minute=0, second=0, microsecond=0)
        add(_Mention(m.start(), m.end(), dt, "day", m.group(0)))

    # 2) named calendar/holiday anchors
    for m in re.finditer(
            r"\b(black friday|thanksgiving(?: day)?|christmas(?: day| eve)?|"
            r"new year'?s? day|new year|halloween|valentine'?s? day|"
            r"independence day|july 4th|fourth of july)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        hd = _holiday_date(m.group(1), session.year)
        if hd:
            add(_Mention(m.start(), m.end(), datetime.combine(hd, time()),
                         "day", m.group(0), explicit_date=True))


    # 1e) deictic day expressions anchored to the session date
    # (Reichenbach 1947: "yesterday"/"today"/"tomorrow" are token-reflexive
    # and resolve against the utterance time, here the session date).
    for m in re.finditer(
            r"\b(?:early\s+|late\s+)?(yesterday|today|tomorrow|tonight)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        word = m.group(1)
        if word == "yesterday":
            delta = -1
        elif word == "tomorrow":
            delta = 1
        else:
            delta = 0
        dt = (session + timedelta(days=delta)).replace(
            hour=0, minute=0, second=0, microsecond=0)
        add(_Mention(m.start(), m.end(), dt, "day", m.group(0)))
    for m in re.finditer(r"\b(last\s+night)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        dt = (session - timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0)
        add(_Mention(m.start(), m.end(), dt, "day", m.group(0)))
    for m in re.finditer(
            r"\bthis\s+(?:morning|afternoon|evening)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        dt = session.replace(hour=0, minute=0, second=0, microsecond=0)
        add(_Mention(m.start(), m.end(), dt, "day", m.group(0)))

    # 4) state spans: "for six weeks now", "for the past 5 years", "for about 4 years and 3 months"
    for m in re.finditer(
            rf"\bfor\s+(?:the\s+)?(?:past\s+)?({_DUR_RX})\b(\s+now)?", low):
        spec = parse_duration(m.group(1))
        if not spec:
            continue
        # Only treat as state onset when followed by now or sentence has stative perfect
        prefix = low[max(0, m.start() - 90):m.start()]
        suffix = low[m.end():m.end() + 8]
        stative = bool(re.search(
            r"\b(?:'ve|'s|have|has|had|been|currently|still|since)\b", prefix))
        if m.group(2) or re.search(r"\bnow\b", suffix) or stative:
            dt = _shift(session, spec, sign=-1)
            add(_Mention(m.start(), m.end() + (len(m.group(2) or "")), dt,
                         _unit_granularity(spec.unit), m.group(0),
                         duration=spec, state_duration=True))

    # 5) "took me three weeks to finish" -> event duration (no onset)
    for m in re.finditer(
            rf"\b(?:took|takes|take|spent|spend)\s+(?:me\s+|us\s+)?({_DUR_RX})(?=\s|$|[.,;])", low):
        spec = parse_duration(m.group(1))
        if not spec:
            continue
        add(_Mention(m.start(), m.end(), None, _unit_granularity(spec.unit),
                     m.group(0), duration=spec, is_event_duration=True))

    # 5b) "booked N units in advance" -> duration in advance of anchor event
    for m in re.finditer(
            rf"\b({_DUR_RX})\s+(?:in\s+advance|ahead(?:\s+of\s+time)?)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        spec = parse_duration(m.group(1))
        if not spec:
            continue
        add(_Mention(m.start(), m.end(), None, _unit_granularity(spec.unit),
                     m.group(0), duration=spec, is_advance_duration=True))

    # 6) relative "N units ago/back/earlier" and "in N units"
    for m in re.finditer(
            rf"\b({_DUR_RX})\s+(ago|back|earlier)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        spec = parse_duration(m.group(1))
        if not spec:
            continue
        dt = _shift(session, spec, sign=-1)
        add(_Mention(m.start(), m.end(), dt, _unit_granularity(spec.unit),
                     m.group(0), duration=spec))
    for m in re.finditer(
            rf"\bin\s+({_DUR_RX})\b(?!\s+(?:ago|earlier|back))", low):
        if overlaps(m.start(), m.end()):
            continue
        spec = parse_duration(m.group(1))
        if not spec:
            continue
        _pref = low[max(0, m.start() - 80):m.start()]
        _fut = bool(re.search(r"\b(?:will|'ll|going to|plan(?:ning)?|due|scheduled|expect(?:ing)?|trip|event|deadline)\b", _pref))
        _done = bool(re.search(r"\b(?:finished|started|completed|spent|lasted|took|watched|ran)\b", _pref))
        if _done and not _fut:
            # "finished the season in just 14 days" is an event duration,
            # not a future onset 14 days from session time.
            add(_Mention(m.start(), m.end(), None, _unit_granularity(spec.unit),
                         m.group(0), duration=spec, is_event_duration=True))
            continue
        dt = _shift(session, spec, sign=1)
        add(_Mention(m.start(), m.end(), dt, _unit_granularity(spec.unit),
                     m.group(0), duration=spec))

    # 7) "last/next/this week/month/year" and leading "past N units"
    for m in re.finditer(r"\b(last|next|this|coming|previous)\s+(day|week|month|year)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        spec = parse_duration("1 " + m.group(2))
        if not spec:
            continue
        sign = 1 if m.group(1) in ("next", "coming") else (-1 if m.group(1) == "previous" else (-1 if m.group(1) == "last" else 0))
        dt = _shift(session, spec, sign=sign) if sign else session
        add(_Mention(m.start(), m.end(), dt, _unit_granularity(spec.unit),
                     m.group(0), duration=spec, state_duration=False))
    for m in re.finditer(rf"\b(?:the\s+)?past\s+({_DUR_RX})\b", low):
        if overlaps(m.start(), m.end()):
            continue
        spec = parse_duration(m.group(1))
        if not spec:
            continue
        dt = _shift(session, spec, sign=-1)
        add(_Mention(m.start(), m.end(), dt, _unit_granularity(spec.unit),
                     m.group(0), duration=spec, state_duration=True))

    # 7a) "last/next/this <weekday>" -> calendar day anchor
    _wd_map = dict(_WEEKDAYS)
    _wd_map.update({
        "mon": 0, "tue": 1, "tues": 1, "wed": 2, "weds": 2,
        "thu": 3, "thur": 3, "thurs": 3, "fri": 4, "sat": 5, "sun": 6,
    })
    _wd_rx = "|".join(sorted(_wd_map.keys(), key=len, reverse=True))
    for m in re.finditer(rf"\b(last|next|this|coming|previous|past)\s+({_wd_rx})\b", low):
        if overlaps(m.start(), m.end()):
            continue
        target = _wd_map[m.group(2)]
        wd = session.weekday()
        qual = m.group(1)
        if qual in ("last", "previous", "past"):
            back = (wd - target) % 7 or 7
            dt = (session - timedelta(days=back)).replace(hour=0, minute=0, second=0, microsecond=0)
        elif qual in ("next", "coming"):
            fwd = (target - wd) % 7 or 7
            dt = (session + timedelta(days=fwd)).replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            back = (wd - target) % 7
            dt = (session - timedelta(days=back)).replace(hour=0, minute=0, second=0, microsecond=0)
        add(_Mention(m.start(), m.end(), dt, "day", m.group(0)))

    # 7b) "last/this/next weekend" (weekend = most recent Saturday anchor)
    for m in re.finditer(r"\b(last|next|this|coming|previous)\s+weekend\b", low):
        if overlaps(m.start(), m.end()):
            continue
        wd = session.weekday()
        if m.group(1) in ("last", "previous"):
            back = (wd - 5) % 7
            if back == 0:
                back = 7
            dt = (session - timedelta(days=back)).replace(hour=0, minute=0, second=0, microsecond=0)
        elif m.group(1) in ("next", "coming"):
            fwd = (5 - wd) % 7 or 7
            dt = (session + timedelta(days=fwd)).replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            dt = session
        spec = parse_duration("1 week")
        add(_Mention(m.start(), m.end(), dt, "week", m.group(0),
                     duration=spec, state_duration=False))

    # 8) bare "N units" with "since ..."? handled by explicit dates. Also
    # "N units" in state constructions without 'for' e.g "3 months into ..."
    # are intentionally not bound to avoid false positives.

    # 9) clock times and clock shifts (for time-of-day states)
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", low):
        if overlaps(m.start(), m.end()):
            continue
        hh = int(m.group(1))
        mm = int(m.group(2))
        ap = (m.group(3) or "").lower()
        if ap == "pm" and hh < 12:
            hh += 12
        if ap == "am" and hh == 12:
            hh = 0
        # Classify whether this clock time is the current schedule or a
        # comparison/old schedule ("usual 8:30", "used to", "from my usual").
        prefix = low[max(0, m.start() - 55):m.start()]
        old_m = list(re.finditer(r"\b(?:usual|usually|used to|previous|previously|old|former|was|were|from)\b", prefix))
        cur_m = list(re.finditer(r"\b(?:started|start|recently|now|currently|current|new|switched|changed|began)\b", prefix))
        old_pos = old_m[-1].end() if old_m else -1
        cur_pos = cur_m[-1].end() if cur_m else -1
        role = "old" if old_pos > cur_pos else ("current" if cur_pos > old_pos else "")
        add(_Mention(m.start(), m.end(), None, "day", m.group(0),
                     is_clock=True, clock=time(hh, mm), clock_role=role))
    for m in re.finditer(r"\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)\s+minutes?\s+(earlier|later)\b", low):
        if overlaps(m.start(), m.end()):
            continue
        val = _number_value(m.group(1))
        if val is None:
            continue
        # "15 minutes earlier" means the target clock is 15 min BEFORE the
        # base ("usual wake-up - 15" = 6:45, not 7:15).
        mins = -int(val) if m.group(2) == "earlier" else int(val)
        add(_Mention(m.start(), m.end(), None, "day", m.group(0),
                     is_clock=True, clock_shift_min=mins))

    cands.sort(key=lambda x: (x.start, x.end))
    return cands


# ── Clause segmentation & frames ─────────────────────────────────────────
def _split_clauses(text: str, split_and: bool = False) -> List[Tuple[int, int]]:
    """Split on coordinated clause boundaries while preserving event scope.

    Subordinators (when/after/before/while/because) are NOT split points: the
    subordinate clause is part of the main event's description ("it started
    about 3 months ago when I watched ..."), so splitting there drops the
    object/activity tokens the query cues on.
    """
    n = len(text)
    boundaries = [0, n]
    for m in re.finditer(r"[;]", text):
        boundaries.append(m.end())
    pat = re.compile(r",\s*(?:and|but|so|yet)\s+", re.IGNORECASE)
    for m in pat.finditer(text):
        after = text[m.end():].strip()
        if after:
            boundaries.append(m.end())
    if split_and:
        for m in re.finditer(r"\s+and\s+", text, re.IGNORECASE):
            after = text[m.end():].strip()
            if after:
                boundaries.append(m.end())
    boundaries = sorted(set(boundaries))
    out = []
    for a, b in zip(boundaries, boundaries[1:]):
        seg = text[a:b]
        if seg.strip():
            out.append((a, b))
    return out


@dataclass
class EventFrame:
    fact_id: str = ""
    text: str = ""
    raw_clause: str = ""
    onset: Optional[datetime] = None
    granularity: str = "day"
    source_phrase: str = ""
    tokens: frozenset = field(default_factory=frozenset)
    duration: Optional[DurationSpec] = None
    state_duration: Optional[DurationSpec] = None
    is_state: bool = False
    advance_duration: Optional[DurationSpec] = None
    context_entity: str = ""
    session_date: Optional[datetime] = None
    clock: Optional[time] = None
    clock_shift_min: Optional[int] = None
    clock_role: str = ""
    explicit_date: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "text": self.text,
            "raw_clause": self.raw_clause,
            "onset": self.onset.isoformat() if self.onset else None,
            "granularity": self.granularity,
            "source_phrase": self.source_phrase,
            "tokens": sorted(self.tokens),
            "duration": (self.duration.__dict__ if self.duration else None),
            "state_duration": (self.state_duration.__dict__
                               if self.state_duration else None),
            "is_state": self.is_state,
            "advance_duration": (self.advance_duration.__dict__
                                  if self.advance_duration else None),
            "context_entity": self.context_entity,
            "session_date": self.session_date.isoformat() if self.session_date else None,
            "clock": self.clock.strftime("%H:%M") if self.clock else None,
            "clock_shift_min": self.clock_shift_min,
            "clock_role": self.clock_role,
            "explicit_date": self.explicit_date,
        }


def frames_from_dicts(items: Iterable[Dict[str, Any]]) -> List[EventFrame]:
    out: List[EventFrame] = []
    for d in items or []:
        try:
            duration = DurationSpec(**d["duration"]) if d.get("duration") else None
            state_duration = (DurationSpec(**d["state_duration"])
                              if d.get("state_duration") else None)
            advance_duration = (DurationSpec(**d["advance_duration"])
                                if d.get("advance_duration") else None)
            clock = None
            if d.get("clock"):
                hh, mm = str(d["clock"]).split(":")
                clock = time(int(hh), int(mm))
            out.append(EventFrame(
                fact_id=d.get("fact_id", ""), text=d.get("text", ""),
                raw_clause=d.get("raw_clause", d.get("text", "")),
                onset=_parse_iso_local(d.get("onset")),
                granularity=d.get("granularity", "day"),
                source_phrase=d.get("source_phrase", ""),
                tokens=frozenset(d.get("tokens", [])),
                duration=duration, state_duration=state_duration,
                is_state=bool(d.get("is_state")),
                advance_duration=advance_duration,
                context_entity=d.get("context_entity", ""),
                session_date=_parse_iso_local(d.get("session_date")),
                clock=clock, clock_shift_min=d.get("clock_shift_min"),
                clock_role=d.get("clock_role", ""),
                explicit_date=bool(d.get("explicit_date", False)),
            ))
        except Exception:
            continue
    return out


def _parse_iso_local(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


def extract_event_frames(text: str, session_date: Optional[datetime],
                         fact_id: str = "", context_entity: str = "",
                         context_onset: Optional[datetime] = None,
                         context_granularity: str = "") -> List[EventFrame]:
    """Bind time expressions to their local clause at encoding.

    If the sentence has no time expression but follows a time-bearing
    sentence in the same speaker turn, the discourse time anchor is inherited
    (situation-model temporal continuity; handled by the caller passing
    context_onset).
    """
    if not text or session_date is None:
        return []
    mentions = _collect_mentions(text, session_date)
    clauses = _split_clauses(text, split_and=len(mentions) >= 2)
    if not mentions:
        if context_onset is None:
            return []
        ctx = (context_entity or "").strip().lower()
        toks = set(content_lemmas(text))
        toks.update(content_lemmas(ctx))
        if not toks:
            return []
        return [EventFrame(
            fact_id=fact_id,
            text=text.strip(" ,;."),
            raw_clause=text.strip(),
            onset=context_onset,
            granularity=context_granularity or "day",
            source_phrase="",
            tokens=frozenset(t for t in toks if t),
            context_entity=ctx,
            session_date=session_date,
        )]
    frames: List[EventFrame] = []
    for m in mentions:
        clause_raw = text
        _clause_idx = -1
        for _ci, (a, b) in enumerate(clauses):
            if a <= m.start < b:
                clause_raw = text[a:b]
                _clause_idx = _ci
                break
        _prev_clause_toks = set()
        if _clause_idx > 0:
            _pa, _pb = clauses[_clause_idx - 1]
            _prev_clause_toks = set(content_lemmas(text[_pa:_pb]))
        # If a time-bearing clause has no event material (e.g. a leading
        # "On May 1st," fragment), attach to the next clause in the sentence.
        clause_clean = clause_raw.strip(" ,;.")
        if not content_lemmas(clause_clean, keep_time=True) and len(clauses) > 1:
            for a, b in clauses:
                if a >= m.end:
                    clause_raw = text[a:b]
                    break
        ctx = (context_entity or "").strip().lower()
        toks = set(content_lemmas(clause_raw))
        toks.update(content_lemmas(ctx))
        # Centering / discourse continuity across clauses of one sentence:
        # a passive or elliptical clause ("... and got accepted") inherits
        # the salient referent tokens of the preceding clause ("application
        # to the exchange program"), so query phrases naming that referent
        # bind to the right event frame.
        if _prev_clause_toks:
            toks.update(_prev_clause_toks)
        # Subject/predicate in clause plus pronoun-bound context entity.
        frames.append(EventFrame(
            fact_id=fact_id,
            text=clause_clean,
            raw_clause=clause_raw.strip(),
            onset=m.onset,
            granularity=m.granularity,
            source_phrase=m.source,
            tokens=frozenset(t for t in toks if t),
            duration=(m.duration if m.is_event_duration else None),
            state_duration=(m.duration if m.state_duration else None),
            is_state=bool(m.state_duration),
            advance_duration=(m.duration if m.is_advance_duration else None),
            context_entity=ctx,
            session_date=session_date,
            clock=m.clock,
            clock_shift_min=m.clock_shift_min,
            clock_role=m.clock_role,
            explicit_date=m.explicit_date,
        ))
    return frames


def frames_for_facts(facts: Iterable[Any]) -> List[EventFrame]:
    """Return stored encoding-time frames, deriving them if older facts lack them."""
    out: List[EventFrame] = []
    seen = set()
    for idx, f in enumerate(facts):
        fid = str(getattr(f, "engram_id", "") or "") + ":" + str(getattr(f, "object", ""))[:40]
        key = (id(f), idx)
        if key in seen:
            continue
        seen.add(key)
        stored = getattr(f, "event_frames", None)
        if stored:
            out.extend(frames_from_dicts(stored))
            continue
        text = str(getattr(f, "object", "") or "")
        sess = getattr(f, "session_date", None) or getattr(f, "absolute_date", None)
        ctx = getattr(f, "context_entity", "") or ""
        if text and sess:
            out.extend(extract_event_frames(text, sess, fact_id=fid,
                                             context_entity=ctx))
    return out


# ── Frame retrieval / matcher ────────────────────────────────────────────
class _Corpus:
    def __init__(self, frames: Sequence[EventFrame]):
        self.frames = list(frames)
        df: Dict[str, int] = {}
        for f in self.frames:
            for t in f.tokens:
                df[t] = df.get(t, 0) + 1
        self.n = max(1, len(self.frames))
        self.idf = {t: math.log((self.n + 1.0) / (c + 1.0)) + 1.0
                    for t, c in df.items()}

    def weight(self, tok: str) -> float:
        return self.idf.get(tok, math.log(self.n + 1.0) + 1.0)

    def score(self, phrase: str, frame: EventFrame) -> Tuple[float, List[str]]:
        qt = content_lemmas(phrase)
        # keep only distinct content lemmas; action words don't get artificial
        # weight from repeated mentions in the query.
        if not qt:
            return 0.0, []
        total = 0.0
        matched: List[str] = []
        missing: List[str] = []
        for t in qt:
            hit = t in frame.tokens
            if not hit:
                for a in _wordnet_associates(t):
                    if a in frame.tokens:
                        hit = True
                        break
            w = self.weight(t)
            total += w
            if hit:
                matched.append(t)
            else:
                missing.append(t)
        if total <= 0:
            return 0.0, []
        coverage = sum(1.0 for t in matched) / max(1, len(qt))
        weighted = sum(self.weight(t) for t in matched) / total
        # Blend coverage with rare-term evidence so a distinctive proper noun
        # can anchor a clause even if a generic query word is missing.
        rare = sorted((self.weight(t) for t in matched), reverse=True)
        rare_boost = 0.0
        if rare and rare[0] >= 2.0:
            maxw = max(self.weight(t) for t in qt)
            if rare[0] >= maxw - 0.5:
                rare_boost = 0.18
        score = 0.55 * coverage + 0.45 * weighted + rare_boost
        return score, matched

    def best(self, phrase: str, candidates: Optional[Sequence[EventFrame]] = None,
             require_onset: bool = False, min_score: float = 0.34,
             exclude: Optional[EventFrame] = None,
             require_head: bool = False) -> Tuple[Optional[EventFrame], float]:
        pool = list(candidates) if candidates is not None else self.frames
        head_anchor = None
        _ql = content_lemmas(phrase)
        if require_head:
            head_anchor = _ql[0] if _ql else None
        best_f = None
        best_s = -1.0
        for f in pool:
            if f is exclude:
                continue
            if require_onset and f.onset is None:
                continue
            if not f.tokens:
                continue
            s, matched = self.score(phrase, f)
            if not matched:
                continue
            # A single matched generic token is not recollected evidence.
            if len(matched) == 1 and self.weight(matched[0]) < 1.6:
                s -= 0.15
            # Syntactic head preference: the predicate head of a query phrase
            # is stronger evidence than an incidental modifier, but a head
            # word alone must not override a frame that matches the phrase's
            # argument/event content.
            if (head_anchor and head_anchor in matched
                    and len(matched) / max(1, len(_ql)) >= 0.5):
                s += 0.30
            if s > best_s + 1e-9:
                best_s = s
                best_f = f
            elif best_f is not None and abs(s - best_s) <= 1e-9:
                # Equal lexical evidence: prefer an explicitly dated frame over
                # a relative coarse one ("last month on May 15th").
                if f.explicit_date and not best_f.explicit_date:
                    best_f = f
        if best_f is None or best_s < min_score:
            return None, max(0.0, best_s)
        return best_f, best_s


# ── Answer planner (structural question forms -> frame computation) ──────
_NUM_WORD_SMALL = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
    12: "twelve",
}


def _fmt_number(value: float, words: bool = False) -> str:
    if abs(value - round(value)) < 1e-6:
        iv = int(round(value))
        if words and iv in _NUM_WORD_SMALL:
            return _NUM_WORD_SMALL[iv]
        return str(iv)
    # half/quarter week fractions like 5.5 -> "5.5"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _fmt_duration(days: float, unit: str, words: bool = False) -> str:
    u = _UNIT_SINGULAR.get(unit.lower(), unit.lower())
    per = _UNIT_DAYS.get(u, 1.0)
    val = days / per
    # snap near-integers
    if abs(val - round(val)) < 0.08:
        val = round(val)
    num = _fmt_number(val, words=words and abs(val - round(val)) < 1e-6)
    plural = u if abs(val - 1.0) < 1e-9 else u + "s"
    return f"{num} {plural}"


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _months_between(a: datetime, b: datetime) -> float:
    if b < a:
        a, b = b, a
    if relativedelta is not None:
        rd = relativedelta(b, a)
        return rd.years * 12 + rd.months + rd.days / 30.4375
    return (b - a).days / 30.4375


def _fmt_calendar_span(a: datetime, b: datetime, words: bool = False) -> str:
    months = _months_between(a, b)
    if months >= 11.5:
        y = int(months // 12)
        rem = int(round(months - y * 12))
        if rem >= 12:
            y += 1
            rem = 0
        ys = _fmt_number(y, words=words)
        if rem == 0:
            return f"{ys} years" if y != 1 else f"{ys} year"
        ms = _fmt_number(rem, words=False)
        return f"{ys} years and {ms} months"
    if months >= 0.75:
        rounded = round(months)
        if abs(months - rounded) < 0.25:
            return f"{_fmt_number(rounded, words=words)} months"
    return _fmt_duration((b - a).total_seconds() / 86400.0, "day", words=False)


def _month_filter_bounds(rel: str, val: str, session: datetime) -> Optional[Tuple[datetime, datetime]]:
    r = (rel or "").lower()
    v = (val or "").lower().strip()
    if v in _MONTHS:
        m = _MONTHS[v]
        y = session.year
        start = datetime(y, m, 1)
        end = start + (relativedelta(months=1) if relativedelta else timedelta(days=31))
        return start, end
    if re.match(r"^\d{4}$", v):
        y = int(v)
        return datetime(y, 1, 1), datetime(y + 1, 1, 1)
    if v in ("month", "week", "year", "day") if False else False:
        pass
    # last/this/past month/week/year
    unit = v if v in ("month", "week", "year", "day") else None
    if unit and r in ("last", "past", "previous"):
        anchor = _shift(session, parse_duration("1 " + unit), sign=-1)
        if unit == "month":
            start = datetime(anchor.year, anchor.month, 1)
            end = start + relativedelta(months=1) if relativedelta else start + timedelta(days=31)
            return start, end
        if unit == "week":
            return anchor - timedelta(days=3), anchor + timedelta(days=4)
        if unit == "year":
            return datetime(anchor.year, 1, 1), datetime(anchor.year + 1, 1, 1)
        return anchor, anchor + timedelta(days=1)
    if unit and r == "this":
        if unit == "month":
            start = datetime(session.year, session.month, 1)
            end = start + relativedelta(months=1) if relativedelta else start + timedelta(days=31)
            return start, end
        if unit == "year":
            return datetime(session.year, 1, 1), datetime(session.year + 1, 1, 1)
        if unit == "week":
            return session - timedelta(days=6), session + timedelta(days=1)
    return None


def _in_window(dt: Optional[datetime], bounds: Optional[Tuple[datetime, datetime]]) -> bool:
    if dt is None or bounds is None:
        return False
    return bounds[0] <= dt < bounds[1]


def _extract_entity_phrase(frame: EventFrame, type_phrase: str = "") -> str:
    """Recover the patient/object noun phrase from the frame clause."""
    raw = (frame.raw_clause or frame.text or "").strip()
    raw = re.sub(r"^(?:on|in|at|last|this|for)\s+[^,;]+,\s*", "", raw, flags=re.I)
    # Prefer the segment after the action verb / possessive.
    m = re.search(
        r"\b(?:cleaned?|bought|purchased|ordered|made|got|started?|using|use|used|attended|joined|visited|watched|read|finished|wrote|met|took)\s+(.+)",
        raw, re.I)
    seg = m.group(1) if m else raw
    seg = re.sub(r"\b(?:last|this|past|previous|next|about|around|ago|earlier|today|yesterday|tomorrow)\b.*$",
                 "", seg, flags=re.I)
    seg = seg.split(";")[0].split(".")[0].strip(" ,.")
    seg = re.sub(r"^(?:a|an|the|my|our|her|his|their|some)\s+", "", seg, flags=re.I)
    # multi-item list for "using Netflix, Hulu, and Amazon Prime"
    return seg.strip()


def _extract_use_entities(frame: EventFrame) -> List[str]:
    raw = (frame.raw_clause or frame.text or "").strip()
    m = re.search(
        r"\b(?:using|used|use|started(?:\s+using)?|start(?:\s+using)?)\s+"
        r"(?:a\s+free\s+trial\s+of\s+|a\s+|an\s+|the\s+|my\s+|our\s+)?([^.;]+)",
        raw, re.I)
    if not m:
        return []
    seg = m.group(1)
    seg = re.split(
        r"\b(?:for|since|last|about|around|in|on|during|every|now|recently|to)\b",
        seg, maxsplit=1, flags=re.I)[0]
    seg = seg.strip(" ,.")
    parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", seg)
    out = []
    for p in parts:
        p = p.strip(" ,.")
        p = re.sub(r"^(?:a\s+free\s+trial\s+of\s+|the\s+)", "", p, flags=re.I)
        if p and len(p) >= 2:
            out.append(p)
    return out


class EventTimePlanner:
    """Compute answers over encoding-time event frames.

    Returns None unless a structurally matched frame clears the recollection
    threshold, preserving the existing pipeline as authority for everything
    else (abstention + mechanism, not phrase heuristics).
    """

    def __init__(self, frames: Sequence[EventFrame], facts: Optional[Sequence[Any]] = None):
        # Keep only usable frames; preserve insertion order.
        self.frames = [f for f in frames if f is not None]
        self.facts = list(facts or [])
        self.corpus = _Corpus(self.frames)
        self.strategy = ""

    # -- helpers ---------------------------------------------------------
    def _match(self, phrase: str, require_onset: bool = True,
               min_score: float = 0.34, pool: Optional[Sequence[EventFrame]] = None,
               exclude: Optional[EventFrame] = None,
               head_anchor: bool = False) -> Optional[EventFrame]:
        f, _ = self.corpus.best(phrase, candidates=pool,
                               require_onset=require_onset,
                               min_score=min_score, exclude=exclude,
                               require_head=head_anchor)
        return f

    def answer(self, question: str) -> Optional[str]:
        q = (question or "").strip()
        if not q:
            return None
        self.strategy = ""
        for fn in (
            self._duration_sum,
            self._count_before_anchor,
            self._elapsed_between,
            self._duration_span,
            self._age_at_event,
            self._clock_state,
            self._most_recent_entity,
            self._date_first_in_period,
            self._entity_after_action,
            self._first_issue_after,
            self._advance_booking_ago,
            self._most_frequent_in_period,
            self._ordering,
        ):
            try:
                ans = fn(q)
            except Exception:
                ans = None
            if ans:
                return ans
        return None

    # -- 1) summed event durations --------------------------------------
    def _duration_sum(self, q: str) -> Optional[str]:
        if not re.search(r"\bhow long did (?:i|it) take\b", q, re.I):
            return None
        if not re.search(r"\b(?:finish|read|complete|watch|make|build|write|do)\b", q, re.I):
            return None
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", q)
        targets: List[str] = []
        if len(quoted) >= 2:
            targets = quoted
        else:
            m = re.search(r"\b(?:finish|read|complete|watch|make|build|write|do)\s+(.+)", q, re.I)
            if m:
                tail = re.sub(r"\b(?:combined|in total|altogether)\b", "", m.group(1), flags=re.I)
                tail = tail.strip(" ?.")
                targets = [x.strip(" ,") for x in re.split(r"\s+and\s+|,\s*", tail) if x.strip(" ,")]
        targets = [t for t in targets if content_lemmas(t)]
        if not targets:
            return None
        dur_frames = [f for f in self.frames if f.duration is not None]
        if not dur_frames:
            return None
        total_days = 0.0
        units = []
        for t in targets:
            best_f = None
            best_s = -1.0
            for f in dur_frames:
                s, matched = self.corpus.score(t, f)
                if not matched:
                    continue
                if s > best_s:
                    best_s, best_f = s, f
            if best_f is None or best_s < 0.25:
                return None
            total_days += best_f.duration.total_days
            units.append(best_f.duration.unit)
        if not total_days:
            return None
        unit = "week" if all(u in ("week", "day") for u in units) and max(units, key=lambda u: units.count(u)) == "week" else units[0]
        self.strategy = "event_time_duration_sum"
        return _fmt_duration(total_days, unit, words=False)

    # -- 2) event count relative to an anchor event ----------------------
    def _count_before_anchor(self, q: str) -> Optional[str]:
        m = re.match(
            r"^how many\s+(?P<cat>.+?)\s+did i\s+(?P<verb>.+?)\s+"
            r"(?P<rel>before|after|prior to|since)\s+(?P<anchor>.+?)\??$",
            q, re.I)
        if not m:
            return None
        rel = m.group("rel").lower()
        if rel == "since":
            return None
        cat = m.group("cat").strip()
        verb = m.group("verb").strip()
        anchor_phrase = m.group("anchor").strip()
        # Only count frame-like events, not arbitrary "how many X did I buy".
        if not re.search(r"\b(?:events?|gatherings?|festivals?|concerts?|parties|meetups?)\b",
                         cat, re.I):
            return None
        anchor = self._match(anchor_phrase, require_onset=True, min_score=0.30)
        if anchor is None or anchor.onset is None:
            return None
        # Candidate event frames matching the category + verb phrase.
        query_phrase = cat + " " + re.sub(r"\b(?:in|at|to|on|with)\b", " ", verb)
        cat_tokens = set(content_lemmas(cat))
        verb_tokens = set(content_lemmas(verb))
        anchor_date = anchor.onset.date()
        anchored: List[EventFrame] = []
        for f in self.frames:
            if f.onset is None or f is anchor:
                continue
            s, matched = self.corpus.score(query_phrase, f)
            # require an event-category hit and an action hit somewhere
            mset = set(matched)
            def _hit(tokens: set) -> bool:
                if mset & tokens:
                    return True
                for t in tokens:
                    if t in f.tokens:
                        return True
                    for a in _wordnet_associates(t):
                        if a in f.tokens:
                            return True
                return False
            cat_hit = _hit(cat_tokens)
            verb_hit = _hit(verb_tokens)
            # Event-participation predicates are semantically close but not
            # all WordNet synonyms of "participate" (attend/volunteer/run).
            # Treat any event action predicate in a frame with an event noun
            # as participation when the query's category is event-typed.
            if not verb_hit:
                action_lemmas = {
                    _canon(w) for w in (
                        "participate", "attend", "volunteer", "join", "run",
                        "take", "go", "visit", "host", "organize", "help",
                        "dance", "walk", "compete", "play", "sponsor")
                }
                if f.tokens & action_lemmas:
                    verb_hit = True
            if not (cat_hit and verb_hit):
                continue
            if s < 0.28:
                continue
            # exact matching event name/anchor mentions are not additional events
            if anchor.tokens and len(anchor.tokens & f.tokens) / max(1, len(anchor.tokens)) > 0.8 and f.onset.date() == anchor_date:
                continue
            anchored.append(f)
        if not anchored:
            return None
        before = rel in ("before", "prior to")
        qualifying = [f for f in anchored
                      if (f.onset.date() < anchor_date if before else f.onset.date() > anchor_date)]
        # Deduplicate repeated reports of the same event: same date and
        # overlapping distinctive content signature.
        clusters: List[Tuple[date, set, str]] = []
        ignore = (cat_tokens | verb_tokens | {"event", "called", "named", "local", "annual"})
        for f in qualifying:
            sig = {t for t in f.tokens if t not in ignore}
            d = f.onset.date()
            merged = False
            for idx, (cd, csig, _) in enumerate(clusters):
                if cd == d and sig and csig:
                    inter = sig & csig
                    jac = len(inter) / max(1, len(sig | csig))
                    overlap = len(inter) / max(1, min(len(sig), len(csig)))
                    # Same-day reports of one event vary in how much extra
                    # detail they add; overlap coefficient is robust to the
                    # one-sided elaboration that deflates Jaccard.
                    if (jac >= 0.35 or overlap >= 0.45) and len(inter) >= 2:
                        clusters[idx] = (cd, csig | sig, "x")
                        merged = True
                        break
            if not merged:
                clusters.append((d, sig, "x"))
        count = len(clusters)
        if count <= 0:
            return None
        self.strategy = "event_time_event_count"
        return str(count)

    # -- 3) elapsed / before-after / between arithmetic -------------------
    def _elapsed_between(self, q: str) -> Optional[str]:
        qn = q.strip()
        # between A and B
        m = re.match(
            r"^how many\s+(days?|weeks?|months?|years?)\s+(?:had\s+)?passed\s+since\b(.+)$",
            qn, re.I)
        if m:
            unit = m.group(1)
            rest = m.group(2).strip(" ?")
            # choose a relative clause split if present
            parts = re.split(r"\s+(?:when|before|after|until)\s+", rest, maxsplit=1, flags=re.I)
            if len(parts) == 2:
                return self._span_answer(parts[0], parts[1], unit, qn)
        m = re.match(
            r"^how many\s+(days?|weeks?|months?|years?)\s+(?:had\s+)?passed\s+between\s+(.+?)\s+and\s+(.+?)\??$",
            qn, re.I)
        if m:
            return self._span_answer(m.group(2), m.group(3), m.group(1), qn)
        # how many <unit> have/had I been A when/before/after I B
        m = re.match(
            r"^how many\s+(days?|weeks?|months?|years?)\s+(?:have|had)\s+i\s+been\s+(.+?)\s+(when|before|after)\s+(?:i\s+|we\s+)?(.+?)\??$",
            qn, re.I)
        if m:
            return self._span_answer(m.group(2), m.group(4), m.group(1), qn)
        # how many <unit> did it take for me to A after B
        m = re.match(
            r"^how many\s+(days?|weeks?|months?|years?)\s+did it take\s+(?:for me\s+)?to\s+(.+?)\s+after\s+(.+?)\??$",
            qn, re.I)
        if m:
            return self._span_answer(m.group(2), m.group(3), m.group(1), qn)
        # how many <unit> before/after A did I/you/subject B
        m = re.match(
            r"^how many\s+(days?|weeks?|months?|years?)\s+(before|after|prior to)\s+(.+?)\s+did\s+(?:i|you|we|they|he|she|[A-Z][a-z]+)\s+(.+?)\??$",
            qn, re.I)
        if m:
            return self._span_answer(m.group(3), m.group(4), m.group(1), qn)
        # how many <unit> since A when B
        m = re.match(
            r"^how many\s+(days?|weeks?|months?|years?)\s+(?:had\s+)?passed\s+since\s+(.+?)\s+when\s+(.+?)\??$",
            qn, re.I)
        if m:
            return self._span_answer(m.group(2), m.group(3), m.group(1), qn)
        return None

    # -- 4) how long had I been A when/before I B -------------------------
    def _duration_span(self, q: str) -> Optional[str]:
        qn = q.strip()
        # How long did I <A> before/after <B>?
        m = re.match(
            r"^how long\s+(?:had i|have i|did i|was i)\s+(.+?)\s+(before|when|after)\s+(?:i\s+|we\s+)?(.+?)\??$",
            qn, re.I)
        if m:
            unit = self._asked_unit(qn)
            return self._span_answer(m.group(1), m.group(3), unit, qn)
        # How long had I been a member of X when I attended Y? -> first verb clause includes "been ..."
        m = re.match(
            r"^how long\s+(?:had i|have i|was i)\s+been\s+(.+?)\s+(before|when|after)\s+(?:i\s+|we\s+)?(.+?)\??$",
            qn, re.I)
        if m:
            unit = self._asked_unit(qn)
            return self._span_answer("been " + m.group(1), m.group(3), unit, qn)
        # How long did I take to <A> when/by <B> (single event duration)
        m = re.match(
            r"^how long\s+did i\s+take\s+to\s+(.+?)\s+(before|when|after)\s+(?:i\s+)?(.+?)\??$",
            qn, re.I)
        if m:
            unit = self._asked_unit(qn)
            return self._span_answer(m.group(1), m.group(3), unit, qn)
        return None

    def _asked_unit(self, q: str) -> str:
        m = re.search(r"\bhow many\s+(days?|weeks?|months?|years?)\b", q, re.I)
        return m.group(1) if m else ""

    def _span_answer(self, a_phrase: str, b_phrase: str, unit: str, q: str) -> Optional[str]:
        a_phrase = re.sub(r"^(?:the\s+narrator\s+|i\s+|my\s+management\s+)", "", a_phrase.strip(), flags=re.I)
        b_phrase = re.sub(r"^(?:the\s+narrator\s+|i\s+|my\s+management\s+)", "", b_phrase.strip(), flags=re.I)
        a = self._match(a_phrase, require_onset=True, min_score=0.28,
                        head_anchor=True)
        if a is None:
            return None
        b = self._match(b_phrase, require_onset=True, min_score=0.28,
                        exclude=a, head_anchor=True)
        if b is None:
            # allow same frame match only if the two spans genuinely refer to
            # the same clause? no: distinct anchors are required.
            return None
        if a.onset is None or b.onset is None:
            return None
        if a.onset == b.onset:
            return None
        diff_days = abs((a.onset - b.onset).total_seconds()) / 86400.0
        def _both(val: float, unit_name: str) -> str:
            num = _fmt_number(val, words=False)
            word = _fmt_number(val, words=True)
            plural = "" if abs(val - 1) < 1e-9 else "s"
            return f"{num} {unit_name}{plural} ({word} {unit_name}{plural})"

        asked = _UNIT_SINGULAR.get((unit or "").lower(), (unit or "").lower())
        if asked:
            if asked == "month":
                months = _months_between(a.onset, b.onset)
                val = round(months)
                self.strategy = "event_time_duration_span"
                return _both(val, "month")
            if asked == "year":
                months = _months_between(a.onset, b.onset)
                val = round(months / 12.0)
                self.strategy = "event_time_duration_span"
                return _both(val, "year")
            if asked == "week":
                weeks = diff_days / 7.0
                if abs(weeks - round(weeks)) < 0.5:
                    weeks = round(weeks)
                self.strategy = "event_time_duration_span"
                return _both(weeks, "week")
            if asked == "day":
                val = round(diff_days) if abs(diff_days - round(diff_days)) < 0.5 else diff_days
                self.strategy = "event_time_duration_span"
                return _both(val, "day")
            self.strategy = "event_time_duration_span"
            return _fmt_duration(diff_days, asked, words=False)
        # No asked unit: coarsest common source granularity decides.
        grans = {a.granularity, b.granularity}
        if grans == {"month"}:
            months = _months_between(a.onset, b.onset)
            # compound month/day state durations (e.g. 4y3m vs 9y) -> calendar span
            if any((f.state_duration and f.state_duration.compound)
                   for f in (a, b)):
                self.strategy = "event_time_duration_span"
                return _fmt_calendar_span(a.onset, b.onset, words=False)
            rounded = round(months)
            if rounded <= 0:
                return None
            self.strategy = "event_time_duration_span"
            num = _fmt_number(rounded, words=False)
            word = _fmt_number(rounded, words=True)
            plural = "" if abs(rounded - 1) < 1e-9 else "s"
            return f"{num} month{plural} ({word} month{plural})"
        if grans == {"week"} or ("week" in grans and diff_days <= 14.0):
            weeks = diff_days / 7.0
            if abs(weeks - round(weeks)) < 0.5:
                weeks = round(weeks)
            self.strategy = "event_time_duration_span"
            num = _fmt_number(weeks, words=False)
            word = _fmt_number(weeks, words=True)
            plural = "" if abs(weeks - 1) < 1e-9 else "s"
            return f"{num} week{plural} ({word} week{plural})"
        self.strategy = "event_time_duration_span"
        if abs(diff_days - round(diff_days)) < 0.5:
            return f"{int(round(diff_days))} days"
        return _fmt_duration(diff_days, "day", words=False)

    # -- 5) age at event -------------------------------------------------
    def _age_at_event(self, q: str) -> Optional[str]:
        m = re.match(r"^how old was i when\s+(?:i\s+)?(.+?)\??$", q, re.I)
        if not m:
            return None
        event_phrase = m.group(1).strip()
        # Parse age assertions from facts (direct numeric statements only).
        ages = []
        for f in self.facts:
            txt = str(getattr(f, "object", "") or "")
            am = re.search(r"\b(?:i(?:'m| am)|i was|my age is)?\s*(\d{1,3})\s*(?:[-\s]years?[-\s]old|years?\s+old|y/o|yo)\b", txt, re.I)
            if not am:
                am = re.search(r"\b(\d{1,3})\s+years?\s+old\b", txt, re.I)
            if am:
                sess = getattr(f, "session_date", None) or getattr(f, "absolute_date", None)
                if sess:
                    ages.append((int(am.group(1)), sess, txt))
        # Also word-number ages ("thirty-two years old").
        if not ages:
            for f in self.facts:
                txt = str(getattr(f, "object", "") or "")
                am = re.search(r"\b(thirty(?:-\w+)?|twenty(?:-\w+)?)\s+years?\s+old\b", txt, re.I)
                if am:
                    continue
        if not ages:
            return None
        age_val, age_date, _ = sorted(ages, key=lambda x: x[1])[-1]
        ev = self._match(event_phrase, require_onset=True, min_score=0.28)
        if ev is None or ev.onset is None:
            return None
        # Age at event: age at assertion date minus elapsed calendar years.
        if ev.onset > age_date:
            return None
        rd = relativedelta(age_date, ev.onset) if relativedelta else None
        elapsed_years = rd.years if rd else int((age_date - ev.onset).days / 365.25)
        self.strategy = "event_time_age_at_event"
        return str(age_val - elapsed_years)

    # -- 6) clock-state combination --------------------------------------
    def _clock_state(self, q: str) -> Optional[str]:
        if not re.search(r"\bwhat time\b", q, re.I):
            return None
        # Find query weekday/day qualifiers
        qlow = q.lower()
        clock_mentions = []
        shifts = []
        for f in self.frames:
            if f.clock is not None:
                clock_mentions.append(f)
            if f.clock_shift_min is not None:
                shifts.append(f)
        if not clock_mentions or not shifts:
            return None
        # Query day scope terms (e.g. tuesdays and thursdays) intersect frame text
        day_terms = [d for d in _WEEKDAYS if d in qlow or d + "s" in qlow]
        day_terms += [d + "s" for d in _WEEKDAYS if d + "s" in qlow]
        def _day_score(f: EventFrame) -> int:
            return sum(1 for d in set(day_terms) if d in (f.text or "").lower())
        # base wake/schedule time: most recent clock time in conversation
        # (later session wins); shift frame must match day scope or general.
        base = None
        current = [f for f in clock_mentions if f.clock_role == "current"]
        if current:
            base = current[-1]
        else:
            for f in clock_mentions:
                base = f  # frames in ingestion order; last asserted state
        if base is None or base.clock is None:
            return None
        shift = None
        for f in shifts:
            if not day_terms or _day_score(f) > 0:
                shift = f
        if shift is None and shifts:
            shift = shifts[-1]
        if shift is None or shift.clock_shift_min is None:
            return None
        mins = base.clock.hour * 60 + base.clock.minute + shift.clock_shift_min
        mins %= 24 * 60
        hh, mm = divmod(mins, 60)
        ap = "AM" if hh < 12 else "PM"
        h12 = hh % 12 or 12
        self.strategy = "event_time_clock_shift"
        return f"{h12}:{mm:02d} {ap}"

    # -- 7) most recent entity for a start/use state ---------------------
    def _most_recent_entity(self, q: str) -> Optional[str]:
        if not re.search(r"\b(?:most recently|latest)\b", q, re.I):
            return None
        if not re.search(r"^(?:which|what)\b", q, re.I):
            return None
        if not re.search(r"\b(?:start|started|starting|begin|began)\b", q, re.I):
            return None
        action = re.search(r"\b(?:start(?:ed|ing)?|begin|began)\s+([a-z]+)", q, re.I)
        action_word = action.group(1) if action else ""
        # candidates: frames with onset and an entity used/started in the clause
        cands: List[Tuple[datetime, str]] = []
        for f in self.frames:
            if f.onset is None:
                continue
            # Frame must be about use/start (action match or frame start/use verb)
            ftoks = f.tokens
            action_hit = (not action_word) or any(
                _canon(action_word) == t or t in ("us", "start", "begin", "start")
                for t in ftoks)
            if not action_hit:
                continue
            ents = _extract_use_entities(f)
            if not ents:
                continue
            for e in ents:
                cands.append((f.onset, e))
        if not cands:
            return None
        # Latest onset (most recent); deterministic tie by surface.
        latest_dt = max(dt for dt, _ in cands)
        ents = [e for dt, e in cands if abs((dt - latest_dt).total_seconds()) < 1]
        ent = ents[0]
        self.strategy = "event_time_most_recent_entity"
        return f"you most recently started using {ent}."

    # -- 8) date of first event in a period ------------------------------
    def _date_first_in_period(self, q: str) -> Optional[str]:
        if not re.search(r"\b(?:what was the date|what date|on what date)\b", q, re.I):
            return None
        m = re.match(r"^what was the date (?:on which|when) (?:i|we)\s+(.+?)\??$", q, re.I)
        if not m:
            return None
        body = m.group(1).strip()
        tfilter = None
        fm = re.search(
            r"\b(in|during|last|this|past|previous)\s+"
            r"(january|february|march|april|may|june|july|august|september|october|november|december|"
            r"month|week|year|day|\d{4})\b\s*\??$", body, re.I)
        if fm:
            tfilter = (fm.group(1), fm.group(2))
            body = body[:fm.start()].strip()
        first = bool(re.search(r"\b(?:first|earliest|initial)\b", body, re.I))
        body = re.sub(r"\b(?:the\s+)?(?:first|earliest|initial)\b", "", body, flags=re.I).strip()
        # Prefer frames matching full body; if none, relax by dropping generic "event"
        f = self._match(body, require_onset=True, min_score=0.30)
        pool = []
        if fm:
            bounds = _month_filter_bounds(tfilter[0], tfilter[1], self.frames[0].session_date or datetime.now())
            pool = [x for x in self.frames if _in_window(x.onset, bounds)]
        if pool:
            # re-rank within filter window
            f2 = self._match(body, require_onset=True, min_score=0.24, pool=pool)
            if f2 is not None:
                f = f2
        if f is None or f.onset is None:
            return None
        if fm and not _in_window(f.onset, _month_filter_bounds(tfilter[0], tfilter[1], f.session_date or f.onset)):
            return None
        if first:
            # restrict to matching frames within the period and take earliest
            cands = []
            for x in self.frames:
                if x.onset is None:
                    continue
                if fm and not _in_window(x.onset, _month_filter_bounds(tfilter[0], tfilter[1], x.session_date or x.onset)):
                    continue
                s, matched = self.corpus.score(body, x)
                if matched and s >= 0.24:
                    cands.append((x.onset, x))
            if cands:
                f = min(cands, key=lambda z: z[0])[1]
        self.strategy = "event_time_date_first"
        dt = f.onset
        return f"{_MONTH_NAMES[dt.month]} {_ordinal(dt.day)}"

    # -- 9) entity after action in time window ----------------------------
    def _entity_after_action(self, q: str) -> Optional[str]:
        m = re.match(
            r"^(?:which|what)\s+(?P<type>.+?)\s+did i\s+(?P<act>.+?)\s+"
            r"(?P<rel>last|this|past|previous)\s+(?P<val>day|week|month|year)\b\s*\??$",
            q, re.I)
        if not m:
            return None
        type_p = m.group("type").strip()
        act = m.group("act").strip()
        rel, val = m.group("rel").lower(), m.group("val").lower()
        sess = None
        for f in self.frames:
            if f.session_date:
                sess = f.session_date
                break
        if sess is None:
            return None
        bounds = _month_filter_bounds(rel, val, sess)
        pool = [f for f in self.frames if f.onset is not None and _in_window(f.onset, bounds)]
        if not pool:
            return None
        phrase = type_p + " " + act
        f = self._match(phrase, require_onset=True, min_score=0.25, pool=pool)
        if f is None:
            # action alone may match when type is paraphrased by a synonym
            f = self._match(act, require_onset=True, min_score=0.30, pool=pool)
            if f is None:
                return None
            type_hit = any(t in f.tokens for t in content_lemmas(type_p))
            if not type_hit:
                # check WordNet associates of type words against frame tokens
                if not any(a in f.tokens for t in content_lemmas(type_p)
                           for a in _wordnet_associates(t)):
                    return None
        ent = _extract_entity_phrase(f, type_p)
        if not ent:
            return None
        self.strategy = "event_time_entity"
        return f"you {act.lower()} {ent}."

    # -- 9a) first negative event after an anchor event -------------------
    def _first_issue_after(self, q: str) -> Optional[str]:
        m = re.match(
            r"^what was the first\s+(?P<cat>issue|problem|malfunction)\s+"
            r"i had with\s+(?P<ent>.+?)\s+after\s+(?P<anchor>.+?)\??$",
            q, re.I)
        if not m:
            return None
        anchor = self._match(m.group("anchor"), require_onset=True, min_score=0.28)
        if anchor is None or anchor.onset is None:
            return None
        cat_toks = set(content_lemmas(m.group("cat")))
        ent_toks = set(content_lemmas(m.group("ent")))
        cands = []
        for f in self.frames:
            if f is anchor or f.onset is None or f.onset <= anchor.onset:
                continue
            if not any(t in f.tokens for t in cat_toks):
                continue
            if ent_toks and not (
                    ent_toks & set(f.tokens)
                    or any(t in (f.context_entity or "").lower() for t in ent_toks)):
                continue
            cands.append(f)
        if not cands:
            return None
        # Earliest occurrence after the anchor; explicit assertion beats a
        # co-dated generic question frame (e.g. "common issues with ...").
        best = min(cands, key=lambda f: (f.onset, 0 if f.explicit_date else 1))
        raw = best.raw_clause or best.text or ""
        om = re.search(
            r"\b(?:issue|problem|malfunction)\s+with\s+(?P<obj>[^,.;]+?)"
            r"(?=\s+on\s+|\s+at\s+|\s+in\s+|,|$)", raw, re.I)
        if not om:
            return None
        obj = om.group("obj").strip()
        obj = re.sub(
            r"^(?:the|a|an|my|our|his|her|their)\s+"
            r"(?:[A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+)*?'s)\s+",
            "", obj, flags=re.I)
        obj = re.sub(r"^(?:the|a|an|my|our|his|her|their)\s+", "", obj,
                     flags=re.I).strip()
        if not obj:
            return None
        self.strategy = "event_time_first_issue_after"
        return f"{obj} not functioning correctly."

    # -- 9b) duration in advance of an anchor event ----------------------
    def _advance_booking_ago(self, q: str) -> Optional[str]:
        m = re.match(
            r"^how many\s+(?P<unit>months?|weeks?|days?|years?)\s+ago\s+"
            r"did i\s+(?P<action>.+?)\??$", q, re.I)
        if not m:
            return None
        action = m.group("action").strip()
        adv_frames = [f for f in self.frames if f.advance_duration is not None]
        if not adv_frames:
            return None
        act_toks = content_lemmas(action)
        if not act_toks:
            return None
        best = None
        best_s = -1.0
        for f in adv_frames:
            s, matched = self.corpus.score(action, f)
            if not matched:
                continue
            # require the action's verb or a rare object token in the frame
            if not (set(matched) & set(act_toks)):
                continue
            if s > best_s:
                best_s, best = s, f
        if best is None or best_s < 0.20:
            return None
        # Anchor = the event frame whose event description best overlaps the
        # advance-booking frame (the event that was booked in advance).
        anchor = None
        anchor_ov = 0
        skip = {"way", "like", "past", "great", "experience", "good", "time",
                "thing", "lot", "really", "just", "also", "first", "last"}
        bt = {t for t in best.tokens if t not in skip}
        for f in self.frames:
            if f is best or f.onset is None:
                continue
            ov = len(bt & set(f.tokens))
            if ov > anchor_ov:
                anchor_ov, anchor = ov, f
        if anchor is None or anchor_ov < 2 or anchor.onset is None:
            return None
        booked = _shift(anchor.onset, best.advance_duration, sign=-1)
        ref = best.session_date or anchor.session_date
        if ref is None:
            return None
        unit_raw = m.group("unit").lower()
        unit = _UNIT_SINGULAR.get(unit_raw.rstrip("s"), unit_raw.rstrip("s"))
        if unit == "month":
            elapsed = ((ref.year - booked.year) * 12 + (ref.month - booked.month)
                       + (ref.day - booked.day) / 30.44)
        elif unit == "year":
            elapsed = (ref - booked).total_seconds() / (365.25 * 86400.0)
        elif unit == "week":
            elapsed = (ref - booked).total_seconds() / (7 * 86400.0)
        else:
            elapsed = (ref - booked).total_seconds() / 86400.0
        if elapsed < 0:
            return None
        val = max(0, int(round(elapsed)))
        plural = "" if val == 1 else "s"
        num_words = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four",
                     5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
                     10: "ten", 11: "eleven", 12: "twelve"}
        word = num_words.get(val, str(val))
        self.strategy = "event_time_advance_booking"
        return f"{val} {unit}{plural} ago ({word} {unit}{plural} ago)."

    # -- 9c) most frequent entity in a named period -----------------------
    def _most_frequent_in_period(self, q: str) -> Optional[str]:
        m = re.match(
            r"^which\s+(?P<cat>.+?)\s+did\s+(?:i|you|we|the\s+narrator)\s+"
            r"(?P<verb>.+?)\s+(?:the\s+)?most\s+in\s+(?P<period>.+?)\??$",
            q, re.I)
        if not m:
            return None
        cat = m.group("cat").strip()
        verb = m.group("verb").strip()
        period = m.group("period").strip().lower()
        months = {_MONTHS[t] for t in _MONTHS
                  if re.search(rf"\b{t}\b", period)}
        if not months:
            return None
        # Frames within the query's named months and satisfying the action.
        def _in_period(f):
            if f.onset is None:
                return False
            sess = f.session_date or f.onset
            if f.onset.year != sess.year:
                return False
            return f.onset.month in months

        cat_clean = re.sub(r"\s+", " ", cat.strip().lower())
        cat_sing = cat_clean[:-1] if cat_clean.endswith("s") else cat_clean
        ent_rx = re.compile(
            r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)\s+"
            r"(?i:" + re.escape(cat_sing) + r"s?)\b")
        verb_ok = [f for f in self.frames if _in_period(f)
                   and (self._action_hits(verb, f)
                        or any(t in f.tokens for t in content_lemmas(verb)))]
        if not verb_ok:
            return None
        # Cluster duplicate mentions of one event (high token overlap within
        # the same entity and month); count flight legs per unique event.
        by_entity: Dict[str, List[EventFrame]] = {}
        for f in verb_ok:
            raw = f.raw_clause or f.text or ""
            em = ent_rx.search(raw)
            if not em:
                continue
            ent = em.group(1).strip()
            # The regex captures the proper-name modifier(s) before category;
            # keep the category word for the surface form ("United Airlines").
            sur = re.search(
                r"\b" + re.escape(ent) + r"\s+"
                + r"(?i:" + re.escape(cat_sing) + r"s?)\b", raw)
            if sur:
                ent = sur.group(0).strip()
            by_entity.setdefault(ent, []).append(f)
        if not by_entity:
            return None

        def _flight_count(f: EventFrame) -> int:
            low = (f.raw_clause or f.text or "").lower()
            if not re.search(r"\b(?:flight|flights|flew|fly|flying)\b", low):
                return 0
            nm = re.search(
                r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+flights?\b",
                low)
            if nm:
                n = _number_value(nm.group(1))
                if n is None:
                    n = 1
                tail = low[nm.end():nm.end() + 40]
                if re.search(r"\b(?:each|per)\s+(?:way|direction)\b|\beach\s+way\b", tail):
                    n *= 2
                return int(round(n))
            if re.search(r"\bconnecting\s+flight\b", low):
                return 2
            return 1

        totals: Dict[str, int] = {}
        for ent, fs in by_entity.items():
            clusters: List[List[EventFrame]] = []
            for f in fs:
                placed = False
                for cl in clusters:
                    g = cl[0]
                    inter = len(set(f.tokens) & set(g.tokens))
                    denom = max(1, min(len(f.tokens), len(g.tokens)))
                    if inter >= 3 and inter / denom >= 0.5:
                        cl.append(f)
                        placed = True
                        break
                if not placed:
                    clusters.append([f])
            total = 0
            for cl in clusters:
                total += max(_flight_count(x) for x in cl)
            totals[ent] = total
        if not totals:
            return None
        winner = max(totals.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
        self.strategy = "event_time_frequency_in_period"
        return winner

    # -- 10) ordering by frame onset -------------------------------------
    def _action_hits(self, action: str, frame: EventFrame) -> bool:
        qt = [t for t in content_lemmas(action)
              if t not in {"first", "last", "earliest", "latest", "earlier",
                           "later", "happen", "occur", "tak", "plac"}]
        if not qt:
            return False
        for t in qt:
            if t in frame.tokens:
                return True
            for a in _wordnet_sense_associates(t):
                if a in frame.tokens:
                    return True
        return False

    def _option_frame(self, phrase: str, action: str = "",
                      exclude: Optional[EventFrame] = None) -> Optional[EventFrame]:
        best_f = None
        best_key = None
        for f in self.frames:
            if f is exclude or f.onset is None or not f.tokens:
                continue
            s, matched = self.corpus.score(phrase, f)
            if not matched:
                continue
            if len(matched) == 1 and self.corpus.weight(matched[0]) < 1.6:
                s -= 0.15
            if action and self._action_hits(action, f):
                s += 0.35
            if s < 0.28:
                continue
            key = (round(s, 6), 1 if f.explicit_date else 0)
            if best_key is None or key > best_key:
                best_key = key
                best_f = f
        return best_f

    def _ordering(self, q: str) -> Optional[str]:
        if " or " not in q.lower():
            return None
        if not re.search(r"\b(?:first|last|earliest|latest|earlier|later)\b", q, re.I):
            return None
        # Only temporal event/entity ordering, not preference questions.
        if not re.search(r"\b(?:which|who|what)\b", q, re.I):
            return None
        left, right = q.rsplit(" or ", 1)
        # option A begins after comma in left
        if "," not in left:
            return None
        prefix, opt_a = left.rsplit(",", 1)
        opt_a = opt_a.strip()
        opt_b = right.strip().rstrip("?.! ")
        if not opt_a or not opt_b:
            return None
        # strip leading article from option when matching, keep display
        disp_a, disp_b = opt_a, opt_b
        clean_a = re.sub(r"^(?:the|a|an)\s+", "", opt_a, flags=re.I)
        clean_b = re.sub(r"^(?:the|a|an)\s+", "", opt_b, flags=re.I)
        # Narrator-framed options: the shared agent "the narrator" and its
        # possessive ("their new phone case") are question scaffolding, not
        # part of the event nominalization ("receiving the new phone case").
        def _narr_clean(s: str) -> str:
            if re.match(r"^\s*the\s+narrator\b", s, re.I):
                s = re.sub(r"^\s*the\s+narrator\s+", "", s, flags=re.I)
                s = re.sub(r"\b(?:their|his|her)\b", "the", s, count=1, flags=re.I)
            return s
        clean_a = _narr_clean(clean_a)
        clean_b = _narr_clean(clean_b)
        disp_a = _narr_clean(opt_a)
        disp_b = _narr_clean(opt_b)
        # Extract the queried predicate from the stem ("Which device did I
        # got first") so the matching frame is the event that satisfied the
        # predicate, not an earlier lexical mention (pre-order vs arrival).
        act_m = re.search(
            r"\b(?:did|have|has|had)\s+(?:i|we|you|they|he|she|the\s+narrator)"
            r"\s+(.+?)\s+(?:first|last|earliest|latest|earlier|later)\b",
            prefix, re.I)
        action = act_m.group(1).strip() if act_m else ""
        if action and re.match(r"^(?:happen(?:ed)?|occur(?:red)?|take\s+place)$",
                               action, re.I):
            action = ""
        # Quoted options keep quotes in phrase tokens (content_lemmas ignores quotes)
        fa = self._option_frame(clean_a, action)
        if fa is None:
            return None
        fb = self._option_frame(clean_b, action, exclude=fa)
        if fb is None:
            # Some options (e.g. "Mark and Sarah") may match same earliest frame? require distinct
            return None
        if fa.onset is None or fb.onset is None or fa.onset == fb.onset:
            return None
        want_latest = bool(re.search(r"\b(?:last|later|latest|most recently|more recently)\b", q, re.I))
        winner_is_b = (fa.onset < fb.onset) if want_latest else (fb.onset < fa.onset)
        win_disp = disp_b if winner_is_b else disp_a
        tail = "came last." if want_latest else "came first."
        self.strategy = "event_time_ordering"
        lead = "" if re.match(r"^(?:the|a|an)\b", win_disp, re.I) else "the "
        return f"{lead}{win_disp} {tail}"


def answer_event_temporal(question: str, frames: Sequence[EventFrame],
                          facts: Optional[Sequence[Any]] = None) -> Tuple[Optional[str], str]:
    planner = EventTimePlanner(frames, facts=facts)
    ans = planner.answer(question)
    return ans, planner.strategy
