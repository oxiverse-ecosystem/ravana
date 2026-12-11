"""P31a: name every remaining recitation case, and the path that produced it.

Recitation sits at 0.24 (>=0.80 contiguous overlap with the stored definition).
Before fixing anything, this finds WHICH answers recite and WHICH code path emitted
them — the last time I patched emitters by guesswork, four patches changed nothing.

Output is deliberately verbose: every reciting answer printed with its strategy, so
the fix is aimed at real cases and not at a number.
"""
import contextlib
import io
import json
import os
import re
import sys
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("RAVANA_COMPOSE_ANSWERS", "1")

BANK = ["what is water", "what is gravity", "what is language", "what is carbon",
        "what is pollution", "what is frost", "what is psychology", "what is a book",
        "what is time", "what is a star", "what is memory", "what is light",
        "what is a process", "what is a computer", "what is sound", "what is a cat",
        "what is the sun", "what is soil", "what is energy", "what is a cell"]


def norm(s):
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s).split())


def contiguous(a, b):
    """Longest contiguous shared run, as a fraction of the shorter text."""
    a, b = norm(a).split(), norm(b).split()
    if not a or not b:
        return 0.0
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            if x == y:
                cur[j + 1] = prev[j] + 1
                best = max(best, cur[j + 1])
        prev = cur
    return best / min(len(a), len(b))


from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="recite_audit_" + uuid.uuid4().hex[:8])

rows = []
for q in BANK:
    with contextlib.redirect_stdout(io.StringIO()):
        a = (eng.process_turn(q) or "").strip()
    strat = getattr(eng, "_last_strategy", "")
    subject = q.replace("what is ", "").replace("a ", "").replace("the ", "").strip()
    defn = (getattr(eng, "_definitions", {}) or {}).get(subject, "")
    ratio = contiguous(a, defn) if defn else 0.0
    has_props = 0
    comp = getattr(eng, "_prop_composer", None)
    if comp is not None:
        has_props = len(comp.by_subject.get(subject, []))
    rows.append({"q": q, "subject": subject, "strategy": strat,
                 "props": has_props, "lcs": round(ratio, 2),
                 "recited": bool(defn) and ratio >= 0.80,
                 "answer": a[:100]})

recited = [r for r in rows if r["recited"]]
by_strategy = {}
for r in recited:
    by_strategy[r["strategy"]] = by_strategy.get(r["strategy"], 0) + 1

out = {
    "answers": len(rows),
    "recited": len(recited),
    "recited_rate": round(len(recited) / len(rows), 3),
    "by_strategy": by_strategy,
    "subjects_with_1_prop_or_less": sum(1 for r in rows if r["props"] < 2),
    "reciting_rows": recited,
}
print("RESULT", json.dumps(out, indent=1))
