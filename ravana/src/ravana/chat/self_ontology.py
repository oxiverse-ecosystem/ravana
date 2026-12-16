"""Seed self-model ontology: what this system IS, as data.

Design: docs/research/SELF_MODEL_ONTOLOGY.md. Phase 26.

Why a module instead of more `if` branches: an experience question ("do you
dream?") presupposes a mechanism. The honest answer depends on whether that
mechanism EXISTS in this build (probed, never asserted) and, when it does not,
on which mechanism the system actually has instead. That is a data relationship,
so it belongs in a table.

SEED KNOWLEDGE, in the doctrine's allowed sense: these rows state facts about the
system's own construction (no sleep cycle, a replay buffer, a curiosity queue) and
which live counters describe them. They are not reply prose and not claims about
the world, and the composer has one frame per SHAPE, selected by the row.

Nothing here claims experience. Every row is construction or a live counter; the
composer leaves the experiential question open in the frame because the system
cannot verify it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import re


@dataclass(frozen=True)
class Mechanism:
    """A component of this build, and how to READ it.

    `attrs` are probed on the live engine; presence is `any(attr is not None)`.
    A mechanism with no attrs can never be present -- that is how a faculty this
    build does not have (a sleep cycle) is represented, rather than by a flag
    somebody has to remember to set.
    """
    name: str
    label: str                      # short noun phrase naming it, for the frame
    attrs: Tuple[str, ...] = ()
    counters: Tuple[str, ...] = ()  # counter attribute names on the component


MECHANISMS: Dict[str, Mechanism] = {
    "sleep_cycle": Mechanism(
        name="sleep_cycle",
        label="a sleep cycle",
        attrs=(),                   # this build has none, by construction
    ),
    "hippocampal_replay": Mechanism(
        name="hippocampal_replay",
        label="a replay of what i learned",
        attrs=("hippocampal_replay",),
        counters=("total_replays",),
    ),
    "curiosity_drive": Mechanism(
        name="curiosity_drive",
        label="a queue of things i want to learn",
        attrs=("_curiosity", "_curiosity_tracker", "curiosity"),
        counters=(),
    ),
    "correction_log": Mechanism(
        name="correction_log",
        label="a record of corrections",
        attrs=("_correction_log",),
        counters=(),
    ),
    "error_undo": Mechanism(
        name="error_undo",
        label="a record of things i'd take back",
        attrs=(),                   # nothing stored is flagged as undoable
    ),
    "satiation": Mechanism(
        name="satiation",
        label="a feeling of having had enough",
        attrs=(),                   # habituation exists; satiation does not
    ),
    "goal_planning": Mechanism(
        name="goal_planning",
        label="a plan for what comes next",
        attrs=("_goal_stack", "goal_stack"),
        counters=(),
    ),
}


@dataclass(frozen=True)
class Faculty:
    """An experience word the user can ask about, and what it presupposes."""
    name: str
    words: Tuple[str, ...]          # surface forms that name it in a question
    requires: Tuple[str, ...]       # mechanisms the faculty presupposes
    shows: Tuple[str, ...]          # mechanisms to report when one is missing
    verb: str                       # "i don't <verb>"
    noun: str = ""                  # "whether that counts as <noun>"
    frame: str = "state_live"       # one of FRAMES


FACULTIES: Dict[str, Faculty] = {
    "dream": Faculty(
        name="dream",
        words=("dream", "dreams", "dreaming"),
        requires=("sleep_cycle",),
        shows=("hippocampal_replay",),
        verb="sleep",
        noun="dreaming",
        frame="state_live",
    ),
    "hope": Faculty(
        name="hope",
        words=("hope", "hopes", "hoping", "wish", "wishes"),
        requires=("goal_planning",),
        shows=("curiosity_drive",),
        verb="hope",
        noun="hope",
        frame="queue",
    ),
    "boredom": Faculty(
        name="boredom",
        words=("bored", "boring", "boredom"),
        requires=("satiation",),
        shows=("curiosity_drive",),
        verb="get bored",
        noun="boredom",
        frame="queue",
    ),
    "regret": Faculty(
        name="regret",
        words=("regret", "regrets"),
        # A correction log is not regret: regret presupposes a record of things
        # one would UNDO, which this build does not keep. (Measured: requiring the
        # correction log made the composer report "a record of corrections is
        # running" as the answer to "do you have regrets?")
        requires=("error_undo",),
        shows=("correction_log",),
        verb="keep a record of things i'd take back",
        noun="regret",
        frame="absence_only",
    ),
}


# ── frames: one per SHAPE, slots filled from the row + live state ────────────
FRAMES = {
    # a mechanism is live and countable
    "state_live": ("i don't {verb} — but {label} is live: {state}. "
                   "whether that counts as {noun} is open. what do you think?"),
    # a queue-shaped mechanism, where the faculty would be the human analogue
    "queue": ("i don't {verb} the way you do; what i have is {label}"
              "{state_tail}. whether that counts as {noun} is open. "
              "what do you think?"),
    # nothing to report: the requirement is absent and no substitute exists.
    # Neutral wording, because this frame serves every faculty that has no
    # mechanism to show (a dream with no replay buffer, regret with no undo
    # record) -- an earlier regret-specific sentence read wrong for dreaming.
    "absence_only": ("i don't {verb} — nothing in me is set up for it. "
                     "whether that counts as {noun} is open. what do you think?"),
}


def _get(engine: Any, attr: str) -> Any:
    try:
        return getattr(engine, attr, None)
    except Exception:
        return None


def present(engine: Any, mech_name: str) -> bool:
    """Is this mechanism in the build? PROBED, never asserted."""
    mech = MECHANISMS.get(mech_name)
    if mech is None or not mech.attrs:
        return False
    return any(_get(engine, a) is not None for a in mech.attrs)


def state_of(engine: Any, mech_name: str) -> Dict[str, int]:
    """Live counters for a mechanism, read defensively."""
    out: Dict[str, int] = {}
    mech = MECHANISMS.get(mech_name)
    if mech is None:
        return out
    for attr in mech.attrs:
        comp = _get(engine, attr)
        if comp is None:
            continue
        for counter in mech.counters:
            val = _get(comp, counter)
            if isinstance(val, (int, float)):
                out[counter] = int(val)
        # buffer-style components: replay queue length
        buf = _get(comp, "buffer")
        if isinstance(buf, (list, tuple)):
            out["buffer"] = len(buf)
        break
    return out


def match(text: str) -> Optional[Faculty]:
    """Which faculty does this question name? Whole-word match on its own lexicon."""
    t = (text or "").lower()
    best: Optional[Faculty] = None
    for fac in FACULTIES.values():
        for w in fac.words:
            if re.search(r"\b" + re.escape(w) + r"\b", t):
                # longest surface form wins (dreaming over dream)
                if best is None or len(w) > max(len(x) for x in best.words):
                    best = fac
    return best


def state_phrase(mech_name: str, state: Dict[str, int]) -> str:
    """How this mechanism's counters read in a sentence.

    Kept beside the mechanism rows: a new mechanism adds its phrasing here once,
    not in every composer that might report it.
    """
    if mech_name == "hippocampal_replay":
        q = int(state.get("buffer", 0) or 0)
        r = int(state.get("total_replays", 0) or 0)
        if q or r:
            return f"{q} waiting to be replayed, {r} run so far"
        return "nothing is waiting to be replayed yet"
    if mech_name == "curiosity_drive":
        n = int(state.get("items", 0) or 0)
        return f" ({n} things in it right now)" if n else ""
    return ""


def faculty_words_pattern() -> str:
    """Alternation of every faculty surface form, for the router's intro gate.

    The gate must come from the ontology or adding a row would not change what the
    router admits -- the design's first falsifier.
    """
    words: List[str] = []
    for fac in FACULTIES.values():
        words.extend(fac.words)
    words = sorted(set(words), key=len, reverse=True)
    return "|".join(re.escape(w) for w in words)


def describe(engine: Any, fac: Faculty) -> Dict[str, Any]:
    """Resolve a faculty against the live build."""
    missing = [m for m in fac.requires if not present(engine, m)]
    live_shows = [m for m in fac.shows if present(engine, m)]
    # When the requirement IS met, the faculty's own mechanism is the one to
    # report; the `shows` list is the SUBSTITUTE for when it is missing.
    # (Measured: reporting the substitute made "do you have hopes?" answer "a
    # queue of things i want to learn is running" even with a goal stack wired.)
    if not missing:
        mech_name = fac.requires[0] if fac.requires else ""
    else:
        mech_name = live_shows[0] if live_shows else ""
    return {
        "faculty": fac.name,
        "present": not missing,
        "missing": missing,
        "mechanism": mech_name,
        "state": state_of(engine, mech_name) if mech_name else {},
    }
