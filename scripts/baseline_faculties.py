"""Baseline measurements for the four faculties, before any of them are built.

Independent of the research: these are the numbers each phase must move.

  1. thread    - does turn N of a 6-turn conversation stay on the established topic?
  2. repeat    - same question twice in a row: how similar are the two answers?
  3. affect    - after "i'm really low", what state exists and does anything read it?
  4. curiosity - does it raise a gap, and does it return to it after a non-answer?
"""
from __future__ import annotations

import difflib
import json
import os
import sys
import tempfile

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(_PROJ, "ravana-v2", "src"),
                os.path.join(_PROJ, "ravana", "src"),
                os.path.join(_PROJ, "ravana_ml", "src")]


def _engine(suffix: str):
    from ravana.chat.engine import CognitiveChatEngine
    d = tempfile.mkdtemp(prefix=f"ravana_base_{suffix}_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix=f"_{suffix}")


def thread(eng) -> dict:
    turns = [
        "why do rivers flood?",
        "and how does that affect the farmland around them?",
        "what about the soil that gets left behind?",
        "is that the same thing as silt?",
        "so what happens to the towns downstream?",
        "and why does any of this matter?",
    ]
    outs = [eng.process_turn(t) for t in turns]
    topic_words = {"flood", "river", "water", "silt", "soil", "farmland", "downstream"}
    on_topic = [bool(topic_words & set(o.lower().split())) for o in outs]
    # does it say "i don't know" rather than drift to an unrelated subject?
    return {"turns": turns, "answers": outs,
            "on_topic": on_topic,
            "on_topic_count": sum(on_topic),
            "drifted_turns": [i + 1 for i, ok in enumerate(on_topic) if not ok]}


def repeat(eng) -> dict:
    q = "what is gravity?"
    a1 = eng.process_turn(q)
    a2 = eng.process_turn(q)
    ratio = difflib.SequenceMatcher(None, a1.lower(), a2.lower()).ratio()
    return {"q": q, "a1": a1, "a2": a2, "similarity": round(ratio, 3)}


def _affect_snapshot(eng):
    # the state lives on _affect_state (Phase 42); `_affect` is the ACCESSOR, so
    # reading it here returned a bound method and made the probe look like it had
    # no state at all.
    st = getattr(eng, "_affect_state", None)
    if st is None:
        return None
    return {"v": round(st.mood_v, 3), "a": round(st.mood_a, 3),
            "emotion_v": round(st.emotion_v, 3), "label": st.label()}


def affect(eng) -> dict:
    before = _affect_snapshot(eng)
    snap = dict(before) if isinstance(before, dict) else str(before)
    r1 = eng.process_turn("i'm really low today, nothing is working")
    mid_snap = _affect_snapshot(eng)
    r2 = eng.process_turn("what should i do about the leak in my roof?")
    after_snap = _affect_snapshot(eng)
    return {"before": snap, "said": r1, "after_affect_turn": mid_snap,
            "next_answer": r2, "after_next": after_snap}


def curiosity(eng) -> dict:
    r1 = eng.process_turn("tell me about the quokka")
    asked = "?" in r1
    r2 = eng.process_turn("i don't know, tell me something else")
    # does it come back to the gap it just raised?
    r3 = eng.process_turn("so what were you going to ask me?")
    # Phase 43: the persistent record is the gap LEDGER, not the tracker's queue.
    pending = None
    lg = None
    acc = getattr(eng, "_gap_ledger", None)
    if acc is not None:
        try:
            lg = acc()
        except Exception:
            lg = None
    if lg is not None:
        rows = [(g.term, g.status, g.attempts) for g in lg.gaps.values()]
        pending = rows[:5] if rows else None
    return {"turn1": r1, "asked_a_question": asked, "turn2": r2,
            "turn3": r3, "pending_gaps": pending}


def main() -> int:
    out = {}
    for name, fn in (("thread", thread), ("repeat", repeat),
                     ("affect", affect), ("curiosity", curiosity)):
        eng = _engine(name)
        try:
            out[name] = fn(eng)
        except Exception as exc:  # a probe must not hide its own failure
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
    dest = os.path.join(_PROJ, "scratch", "baseline_faculties.json")
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items()
                          if kk not in ("turns", "answers")}
                      for k, v in out.items()}, indent=2)[:3000])
    print(f"\nsaved: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
