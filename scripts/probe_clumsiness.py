"""Baseline for the three clumsiness defects the user named.

1. A reply began "It is used for sealing glass jars." — a pronoun with no
   antecedent inside the reply.
2. Answers are too short.
3. Too many replies end with a question.

Measured on a fixed bank so before/after is comparable. Bars are set after the
research report lands; this run establishes the baseline only.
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

BANK = [
    "what is water", "what is language", "what is carbon", "what is pollution",
    "what is gravity", "what is psychology", "what is a book", "what is time",
    "what is a star", "what is memory", "what is light", "what is a process",
]

PRONOUN_START = re.compile(r"^\s*(it|they|this|that|these|those)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="clumsy_" + uuid.uuid4().hex[:8])

rows = []
for q in BANK:
    with contextlib.redirect_stdout(io.StringIO()):
        a = (eng.process_turn(q) or "").strip()
    subject = q.split()[-1].lower()
    sents = [s for s in SENT_SPLIT.split(a) if s.strip()]
    violation = False
    for i, s in enumerate(sents):
        if i == 0:
            continue
        if PRONOUN_START.match(s):
            prev = " ".join(sents[:i]).lower()
            if subject not in prev:
                violation = True
                break
    if sents and PRONOUN_START.match(sents[0]):
        violation = True
    rows.append({
        "q": q,
        "words": len(a.split()),
        "ends_question": a.rstrip().endswith("?"),
        "pronoun_violation": violation,
        "answer": a[:110],
    })

n = len(rows)
out = {
    "answers": n,
    "mean_words": round(sum(r["words"] for r in rows) / n, 1),
    "min_words": min(r["words"] for r in rows),
    "question_rate": round(sum(r["ends_question"] for r in rows) / n, 3),
    "pronoun_violations": sum(r["pronoun_violation"] for r in rows),
    "rows": rows,
}
print("RESULT", json.dumps(out, indent=1))
