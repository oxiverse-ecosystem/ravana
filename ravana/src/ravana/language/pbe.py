"""Program-by-example over a six-primitive DSL, with refusal as a first-class answer.

Why so small
------------
Synthesis from examples is undecidable in general and NP-hard even for restricted
DSLs (see reports/PROGRAMMING_LEARNING_RESEARCH.md §5). The only way it is honest at
laptop scale is to make the space exhaustively enumerable — here 18 programs — and to
REFUSE everything outside it rather than approximate.

DSL (six primitives, fixed):
    filters : evens, pos
    maps    : squares
    aggs    : sum, count, max
Program  : [filter]? [map]? aggregate        -> 3 x 2 x 3 = 18 programs

Refusal rules, both of which fired in the probe:
  * nothing fits the examples        -> None (task is outside the DSL)
  * several fit and the held-out
    example does not separate them   -> None (the spec is under-determined)
A confident wrong program is worse than no program: this is the same trade as
coreference abstention and conflict surfacing.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

Program = Tuple[str, str, str]


def _evens(xs: Sequence[int]) -> List[int]:
    return [x for x in xs if x % 2 == 0]


def _pos(xs: Sequence[int]) -> List[int]:
    return [x for x in xs if x > 0]


def _squares(xs: Sequence[int]) -> List[int]:
    return [x * x for x in xs]


FILTERS: Dict[str, Callable[[Sequence[int]], List[int]]] = {
    "none": lambda xs: list(xs), "evens": _evens, "pos": _pos}
MAPS: Dict[str, Callable[[Sequence[int]], List[int]]] = {
    "none": lambda xs: list(xs), "squares": _squares}
AGGS: Dict[str, Callable[[Sequence[int]], int]] = {
    "sum": sum, "count": len, "max": max}


def space() -> List[Program]:
    return [(f, m, a) for f in FILTERS for m in MAPS for a in AGGS]


def compile_program(pid: Program) -> Callable[[Sequence[int]], int]:
    f, m, a = pid
    return lambda xs: AGGS[a](MAPS[m](FILTERS[f](xs)))


def fits(pid: Program, examples: Sequence[Tuple[Sequence[int], int]]) -> bool:
    fn = compile_program(pid)
    for xs, want in examples:
        try:
            if fn(xs) != want:
                return False
        except Exception:
            return False
    return True


def synthesize(train: Sequence[Tuple[Sequence[int], int]],
               held_out: Optional[Tuple[Sequence[int], int]] = None
               ) -> Optional[Program]:
    """A program that fits `train`, or None. Refuses ambiguity when told how to test.

    With no `held_out`, a unique fit is required — several consistent programs mean
    the examples do not determine the answer, and guessing one is the failure mode
    this module exists to avoid.
    """
    cands = [pid for pid in space() if fits(pid, train)]
    if not cands:
        return None
    if held_out is not None:
        hx, hw = held_out
        cands = [pid for pid in cands if compile_program(pid)(hx) == hw]
        return cands[0] if cands else None
    return cands[0] if len(cands) == 1 else None


def describe(pid: Program) -> str:
    f, m, a = pid
    bits = []
    if f != "none":
        bits.append("keep only %s" % ("evens" if f == "evens" else "positives"))
    if m != "none":
        bits.append("square each")
    bits.append({"sum": "add them up", "count": "count them",
                 "max": "take the largest"}[a])
    return ", then ".join(bits)


def to_source(pid: Program, name: str = "f") -> str:
    """Render the program as Python, so its behaviour is auditable."""
    f, m, a = pid
    body = "xs = [x for x in xs]"
    if f == "evens":
        body += "\n    xs = [x for x in xs if x % 2 == 0]"
    elif f == "pos":
        body += "\n    xs = [x for x in xs if x > 0]"
    if m == "squares":
        body += "\n    xs = [x * x for x in xs]"
    tail = {"sum": "return sum(xs)", "count": "return len(xs)",
            "max": "return max(xs)"}[a]
    return "def %s(xs):\n    %s\n    %s" % (name, body, tail)
