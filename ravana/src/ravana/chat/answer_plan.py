"""Typed answers: compute a value, then say it — instead of quoting a sentence.

Design and citations: `docs/IMPLEMENTATION_PLAN_MEMORY.md` barrier 1, which rests
on Levelt 1989 (conceptualizer → formulator, so a *message* precedes words),
Jackendoff 1990/2002 (Thing / Event / Amount / Place are distinct primitives, so
"three" and "before" cannot be the same kind of object), Graesser & Franklin 1990
(a question type fixes the value type AND the search restrictor), Dehaene 1992 and
Gordon 2004 (exact cardinality comes from the symbolic/verbal code, not from a
number sense), Gibbon 1977 (durations are scalar and properly hedged), Allen 1983
(interval relations are qualitative, not metric), Barwise & Cooper 1981 (a
determiner relates two sets).

The rule this module exists to enforce: **a value must be computed or absent.**
`UNBOUND` is a first-class result, distinct from False and from an empty string.
There are no per-question branches here: dispatch is on closed-class interrogative
features, and every evaluator is a pure function of (plan, evidence).

Nothing in this module is a template. Realization is closed-class morphology
("times", "days", weekday names) plus the computed value; the open-class words are
whatever the evidence already contains.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ── answer types (Jackendoff-shaped primitives) ────────────────────────────
CARDINALITY = "CARDINALITY"   # an Amount
INTERVAL = "INTERVAL"         # a Place/Path in time
DURATION = "DURATION"         # a scalar span, properly hedged
ENTITY = "ENTITY"             # a Thing, bound by an index
SET = "SET"                   # a plurality of Things
TRUTH = "TRUTH"               # a Truth value with a witness

UNBOUND = object()            # not False, not "", not None: NO VALUE EXISTS


@dataclass(frozen=True)
class Interval:
    """A time interval with granularity; a label coarser than its support is illegal.

    Allen 1983's relations are qualitative — "the Sunday before X" is a relation
    between intervals, not a subtraction. Granularity is part of the value because
    a label like "Sunday" asserts a day-precision claim: emitting it when the
    anchor's weekday is unknown is the measured near-miss ("around 20 May 2023, the
    weekend before 25 May 2023" against gold "The sunday before 25 May 2023").
    """

    start: date
    granularity: str = "day"          # day | week | month | year
    end: Optional[date] = None
    label: str = ""                   # relation phrase, when one is derivable
    approximate: bool = False

    def day_count(self) -> Optional[int]:
        if self.end is None:
            return None
        return (self.end - self.start).days


@dataclass(frozen=True)
class Cardinality:
    """An exact count carried WITH its members.

    `n` must equal the number of distinct member identities; a Cardinality with no
    members is a construction error, not a wrong answer — that invariant is what
    separates counting from guessing (the fabrication mode the doctrine forbids).
    """

    n: int
    members: Tuple[Any, ...] = ()
    approximate: bool = False

    def __post_init__(self) -> None:
        if self.n < 0:
            raise ValueError("cardinality cannot be negative")
        if not self.approximate and self.members and self.n != len(set(self.members)):
            raise ValueError("n must equal the number of distinct members")
        if not self.approximate and self.n > 0 and not self.members:
            raise ValueError("an exact count must carry its members")


@dataclass(frozen=True)
class Measure:
    """A scalar magnitude with a unit — a DURATION is not a cardinality.

    Keeping them distinct is the mechanism, not tidiness: a span of 8 days and a
    count of 8 occurrences are different primitives (Jackendoff: Amount vs Path),
    and collapsing them is how "how long" answers start coming back as "8 times".
    """

    value: float
    unit: str = "day"
    approximate: bool = False


@dataclass(frozen=True)
class EntityRef:
    node: str
    binding: str = ""                 # what bound it (speaker, engram, speaker+pred)
    path: Tuple[str, ...] = ()        # derivation path, for checking


@dataclass(frozen=True)
class TruthValue:
    value: Optional[bool]             # None == unbound (closed-evidence, not false)
    witness: Any = None


@dataclass
class AnswerPlan:
    """The preverbal message: a typed goal plus (optionally) the computed value."""

    target_type: str
    restrictor: Dict[str, Any] = field(default_factory=dict)
    value: Any = UNBOUND
    certainty: float = 0.0
    provenance: List[str] = field(default_factory=list)

    @property
    def bound(self) -> bool:
        return self.value is not UNBOUND

    def with_value(self, value: Any, certainty: float = 0.5,
                   provenance: Optional[Sequence[str]] = None) -> "AnswerPlan":
        return AnswerPlan(self.target_type, dict(self.restrictor), value,
                          float(certainty), list(provenance or []))


# ── dispatch: closed-class interrogative features, never question wording ──
# Wh-operators and determiners are closed-class vocabulary (AGENTS.md § 1 allows
# them). This table maps FEATURES to a value type; it does not map phrasings to
# answers, and an unseen phrasing that carries the same features dispatches
# identically.
_HOW_MANY = re.compile(r"\bhow\s+(?:many|much)\b")
_HOW_LONG = re.compile(r"\bhow\s+(?:long|often)\b")
_WH_TIME = re.compile(r"\b(?:when|what\s+(?:date|day|year|month|time))\b")
_WH_PERSON = re.compile(r"\b(?:who|whom|whose)\b")
_WH_OTHER = re.compile(r"\b(?:where|which|what)\b")
_YESNO = re.compile(r"^\s*(?:is|are|was|were|do|does|did|have|has|had|can|"
                    r"could|will|would|should)\b")


def dispatch(question: str, *, head_class: str = "") -> AnswerPlan:
    """Decide the VALUE TYPE the question asks for, and its restrictor.

    Order matters and is grammatical, not statistical: a count question can also
    contain "how long", so quantity is tested before duration; a yes/no form is
    tested last because an auxiliary at the start cannot co-occur with a wh-word.

    `head_class` is the ontology class of the question's head noun when the caller
    has one (e.g. "date" -> temporal). It disambiguates "how long is the fence"
    (DURATION, a length) from "how long did it take" (DURATION, a span) without
    looking at any other word.
    """
    q = (question or "").strip()
    ql = q.lower()
    # A quantity of a MEASURE noun ("how many weeks/months/days") is a span, not a
    # count of events. Without this rule "how many weeks did it take between A and
    # B" dispatched as CARDINALITY and answered with a number of occurrences.
    if _HOW_MANY.search(ql) and re.search(
            r"\bhow\s+many\s+(?:day|week|month|year|hour|minute|second)s?\b", ql):
        return AnswerPlan(DURATION, {"head_class": head_class, "unit": "time"})
    if _HOW_MANY.search(ql):
        return AnswerPlan(CARDINALITY, {"head_class": head_class})
    if _HOW_LONG.search(ql):
        return AnswerPlan(DURATION, {"head_class": head_class})
    if _WH_TIME.search(ql):
        return AnswerPlan(INTERVAL, {"head_class": head_class})
    if _WH_PERSON.search(ql):
        return AnswerPlan(ENTITY, {"head_class": head_class, "kind": "person"})
    if _WH_OTHER.search(ql):
        return AnswerPlan(ENTITY, {"head_class": head_class})
    if _YESNO.match(ql):
        return AnswerPlan(TRUTH, {"head_class": head_class})
    return AnswerPlan(ENTITY, {"head_class": head_class})


# ── calendar invariants (public facts about the world, not answers) ────────
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday"]


def weekday_index(name: str) -> Optional[int]:
    n = (name or "").strip().lower()
    return _WEEKDAYS.index(n) if n in _WEEKDAYS else None


def weekday_before(anchor: date, weekday: str) -> Optional[date]:
    """The most recent occurrence of `weekday` STRICTLY before `anchor`.

    Calendar arithmetic, no lookup: step back (anchor.weekday() - target) mod 7,
    and if that lands on the anchor itself, step a full week.
    """
    w = weekday_index(weekday)
    if w is None:
        return None
    delta = (anchor.weekday() - w) % 7
    if delta == 0:
        delta = 7
    return anchor - timedelta(days=delta)


def weekday_after(anchor: date, weekday: str) -> Optional[date]:
    w = weekday_index(weekday)
    if w is None:
        return None
    delta = (w - anchor.weekday()) % 7
    if delta == 0:
        delta = 7
    return anchor + timedelta(days=delta)


def as_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


# ── evaluators: pure functions of (plan, evidence) ────────────────────────
def evaluate_cardinality(plan: AnswerPlan, occurrences: Iterable[Tuple[Any, str]],
                         *, match: Optional[str] = None,
                         since: Optional[date] = None,
                         until: Optional[date] = None,
                         dates: Optional[Dict[Any, Any]] = None
                         ) -> AnswerPlan:
    """Count DISTINCT occurrences, filtered by the restrictor.

    `occurrences` are (identity, text) pairs — identity is the event identity
    (engram, content) from `HippocampalBuffer.occurrence_set`, so a paraphrase
    repeated inside one episode counts once and the same words in a new episode
    count again. `match` narrows by a predicate substring the question names;
    `dates` optionally maps identity -> date for scope filtering.
    """
    rows = list(occurrences)
    if match:
        m = match.lower()
        rows = [r for r in rows if m in str(r[1]).lower()]
    if since or until:
        d = dates or {}
        kept = []
        for r in rows:
            dt = as_date(d.get(r[0]))
            if dt is None:
                continue
            if since and dt < since:
                continue
            if until and dt > until:
                continue
            kept.append(r)
        rows = kept
    ids = {r[0] for r in rows}
    if not ids:
        return plan          # UNBOUND: no members means NO value
    return plan.with_value(
        Cardinality(n=len(ids), members=tuple(sorted(map(str, ids)))),
        certainty=0.9, provenance=[str(r[1])[:80] for r in rows[:5]])


def evaluate_interval_relation(plan: AnswerPlan, *, anchor: Any,
                               weekday: Optional[str] = None,
                               relation: str = "before",
                               span_days: Optional[int] = None) -> AnswerPlan:
    """'the <weekday> before/after <anchor>' or 'N days before/after'."""
    a = as_date(anchor)
    if a is None:
        return plan
    if weekday:
        target = (weekday_before(a, weekday) if relation == "before"
                  else weekday_after(a, weekday))
        if target is None:
            return plan          # unknown weekday name -> stay unbound
        return plan.with_value(
            Interval(start=target, granularity="day",
                     label=f"the {weekday.lower()} {relation} {a.isoformat()}"),
            certainty=0.85, provenance=[f"anchor={a.isoformat()}"])
    if span_days is not None:
        target = a - timedelta(days=span_days) if relation == "before" \
            else a + timedelta(days=span_days)
        return plan.with_value(
            Interval(start=target, granularity="day",
                     label=f"{span_days} days {relation} {a.isoformat()}"),
            certainty=0.8, provenance=[f"anchor={a.isoformat()}"])
    return plan


def evaluate_duration(plan: AnswerPlan, *, start: Any, end: Any) -> AnswerPlan:
    """A scalar span, with day granularity.

    Gibbon's scalar timing has multiplicative noise, which is why verbal duration
    reports are hedged; a machine that computes the span exactly should NOT hedge,
    and that asymmetry is deliberate (the plan's hedged clause is for approximate
    magnitudes only).
    """
    a, b = as_date(start), as_date(end)
    if a is None or b is None:
        return plan
    days = abs((b - a).days)
    return plan.with_value(
        Measure(value=days, unit="day"),
        certainty=0.85, provenance=[f"{a.isoformat()} -> {b.isoformat()}"])


def evaluate_truth(plan: AnswerPlan, *, predicate_holds: Optional[bool],
                   witness: Any = None) -> AnswerPlan:
    """Three-valued: True / False / UNBOUND.

    Absence of a witness is NOT falsity — closed-world and closed-evidence are
    different claims, and conflating them is what produced confident negatives.
    """
    if predicate_holds is None:
        return plan
    return plan.with_value(TruthValue(bool(predicate_holds), witness),
                           certainty=0.8, provenance=[str(witness)[:80]])


# ── realization: terse and factual (owner's chosen contract) ──────────────
def realize(plan: AnswerPlan) -> str:
    """Say the computed value. No authored sentences: value + closed-class morphology.

    The reply style is deliberately TERSE and FACTUAL (explicit owner decision):
    "you asked me about the fence 3 times" rather than a hedged conversational
    wrapper. Hedging is reserved for genuinely approximate magnitudes, because a
    computed value stated vaguely is a defect, not politeness.
    """
    if not plan.bound:
        head = plan.restrictor.get("head") or ""
        return f"i have no record of {head}".strip() if head \
            else "i have no record of that"
    v = plan.value
    if isinstance(v, Cardinality):
        unit = "day" if plan.target_type == DURATION else "time"
        n = v.n
        if n == 1:
            unit = "day" if unit == "day" else "time"
        return f"{n} {unit}{'' if n == 1 else 's'}"
    if isinstance(v, Measure):
        n = int(v.value) if float(v.value).is_integer() else v.value
        unit = v.unit
        plural = "" if n == 1 else "s"
        prefix = "about " if v.approximate else ""
        return f"{prefix}{n} {unit}{plural}"
    if isinstance(v, Interval):
        if v.label:
            return v.label
        return v.start.isoformat()
    if isinstance(v, TruthValue):
        if v.value is None:
            return "i can't tell from what i have"
        return "yes" if v.value else "no"
    if isinstance(v, EntityRef):
        return v.node
    return str(v)
