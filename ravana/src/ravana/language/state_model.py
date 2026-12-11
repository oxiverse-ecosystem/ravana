"""Program steps as state transitions, so a store of facts can hold code behaviour.

Why a transition and not a triple
---------------------------------
A proposition says what is true. A program step says what BECAME true and what
stopped being true: `x` was 1 and is now 2. A triple can name that only by inventing
a new subject per step, which makes the knowledge unusable.

The form is a Hoare triple (Hoare 1969, CACM 12(10):576–580) in STRIPS clothing
(Fikes & Nilsson 1971, Artificial Intelligence 2:189–208):

    transition(pre_state, action, post_state)
      with adds    = what the post-state gained
      and  deletes = what it lost (everything else persists)

Persistence is the default, which is the whole reason for the delete list: a step
must say what STOPS being true, or every step would have to restate the world.

Consistency is checkable, and checked: pre + adds - deletes must equal post. A
transition that fails that test is not a fact about a program, it is a bug, and it is
rejected at construction rather than stored.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

UNSET = "<unset>"


@dataclass
class Transition:
    action: str                       # e.g. "total = total + x" (the step's text)
    pre: Dict[str, str] = field(default_factory=dict)
    post: Dict[str, str] = field(default_factory=dict)
    adds: Dict[str, str] = field(default_factory=dict)
    deletes: List[str] = field(default_factory=list)
    line: int = 0                     # where in the source it happened

    def __post_init__(self) -> None:
        # Derive adds/deletes from pre/post when the caller did not supply them.
        if not self.adds and not self.deletes:
            for k, v in self.post.items():
                if self.pre.get(k) != v:
                    self.adds[k] = v
            self.deletes = [k for k in self.pre if k not in self.post]

    # ---- validity -----------------------------------------------------
    def is_consistent(self) -> bool:
        """pre + adds - deletes == post. Rejects impossible transitions."""
        derived = {k: v for k, v in self.pre.items() if k not in self.deletes}
        derived.update(self.adds)
        return derived == self.post

    # ---- serialisation ------------------------------------------------
    def to_row(self, subject: str = "", source: str = "") -> Dict[str, Any]:
        return {
            "kind": "transition",
            "subject": subject or self.action,
            "relation": "transition",
            "target": json.dumps(self.post, sort_keys=True),
            "action": self.action,
            "pre": self.pre,
            "post": self.post,
            "adds": self.adds,
            "deletes": self.deletes,
            "line": self.line,
            "source": source,
        }

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "Transition":
        return cls(action=row.get("action", ""), pre=dict(row.get("pre") or {}),
                   post=dict(row.get("post") or {}),
                   adds=dict(row.get("adds") or {}),
                   deletes=list(row.get("deletes") or []),
                   line=int(row.get("line") or 0))

    def describe(self) -> str:
        """What this step does, in words built from the states."""
        if not self.adds and not self.deletes:
            return "%s changes nothing that matters." % self.action.strip()
        bits = []
        for k, v in self.adds.items():
            bits.append("%s becomes %s" % (k, v))
        for k in self.deletes:
            bits.append("%s is no longer set" % k)
        return "%s: %s." % (self.action.strip(), ", ".join(bits))


def transitions_from_trace(steps: List[Any], var: str,
                           line_text: Optional[Dict[int, str]] = None) -> List[Transition]:
    """Build transitions from an execution trace.

    `steps` is the (line, repr-value) sequence produced by execution_trace.record
    for ONE target; the state is therefore one variable's history, which is the
    smallest honest transition we can build without a full interpreter frame.
    """
    line_text = line_text or {}
    out: List[Transition] = []
    prev: Dict[str, str] = {}
    for i, item in enumerate(steps):
        try:
            line, value = item
        except Exception:
            continue
        # The STATE is the variable's value. The action is the line's text. The
        # first version used the line text as the state KEY, so transitions read
        # {'total = total + x': '3'} — the action had overwritten the variable name
        # and path_to_goal could never match a goal on `total`.
        state = {var: value}
        action = line_text.get(int(line), "line %d" % int(line))
        tr = Transition(action=action, pre=dict(prev), post=state,
                        line=int(line))
        if tr.is_consistent():
            out.append(tr)
        prev = state
    return out


class TransitionStore:
    """Append-only store for transitions, kept SEPARATE from propositions.

    A transition row carries subject/relation/target too, so writing them into
    `props_learned.jsonl` would make the composer read `(subject=action,
    relation="transition")` as a fact about the world and corrupt answers. Two
    kinds of knowledge, two files.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._rows: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        import os
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if row.get("kind") != "transition":
                        continue
                    self._rows.append(row)
        except OSError:
            pass

    def add_chain(self, transitions: List[Transition], subject: str,
                  source: str = "") -> int:
        import os
        if not transitions:
            return 0
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            for t in transitions:
                fh.write(json.dumps(t.to_row(subject, source)) + "\n")
                self._rows.append(t.to_row(subject, source))
        return len(transitions)

    def chains(self) -> List[Transition]:
        return [Transition.from_row(r) for r in self._rows]

    def count(self) -> int:
        return len(self._rows)


def satisfies(transition: Transition, goal: Dict[str, str]) -> bool:
    """True when this step's post-state meets (or exceeds) a goal state."""
    return all(transition.post.get(k) == v for k, v in goal.items())


def path_to_goal(transitions: List[Transition],
                 goal: Dict[str, str]) -> Optional[List[Transition]]:
    """The prefix of transitions that first satisfies `goal`, else None."""
    acc: List[Transition] = []
    for tr in transitions:
        acc.append(tr)
        if satisfies(tr, goal):
            return acc
    return None
