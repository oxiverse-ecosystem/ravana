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

# Two groups, because they behave differently and the first run only measured the
# first: KNOWN subjects compose, THIN ones are where short answers and
# "what do you think?" tails actually come from. A bank of known subjects reported
# a question rate of 0.0 and would have hidden the defect the user described.
KNOWN = [
    "what is water", "what is language", "what is carbon", "what is pollution",
    "what is gravity", "what is psychology", "what is a book", "what is time",
    "what is a star", "what is memory", "what is light", "what is a process",
]
THIN = [
    "what is obsidian", "what is basalt", "what is loess", "what is a harrow",
    "what is gneiss", "what is a coulter",
]
BANK = [(q, "known") for q in KNOWN] + [(q, "thin") for q in THIN]

PRONOUN_START = re.compile(r"^\s*(it|they|this|that|these|those)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Fragment detection uses the dependency parser, because the defect is a missing
# SUBJECT and no regex sees that reliably. "Gravity is a force. It is used for
# Earth." looks grammatical at the surface and is empty in the slot.
_NLP = None


def _nlp():
    global _NLP
    if _NLP is None:
        try:
            import spacy
            _NLP = spacy.load("en_core_web_sm", disable=["ner"])
        except Exception:
            _NLP = False
    return _NLP or None


def fragment_sentences(text):
    """Sentences carrying no subject and no imperative reading."""
    nlp = _nlp()
    if not nlp:
        return []
    bad = []
    # Strip citation/source lines before parsing: "[source: web search -- 1 result]"
    # has no subject and was counted as a fragment, which is a false positive — it
    # is a provenance tag, not prose the user has to read as a sentence.
    text = re.sub(r"\[source:[^\]]*\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    doc = nlp(text)
    for sent in doc.sents:
        has_subj = any(t.dep_ in ("nsubj", "nsubjpass", "csubj") for t in sent)
        first = sent[0] if len(sent) else None
        imperative = bool(first is not None and first.pos_ == "VERB"
                          and first.tag_ in ("VB", "VBZ"))
        if not has_subj and not imperative:
            bad.append(sent.text.strip())
    return bad

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="clumsy_" + uuid.uuid4().hex[:8])

rows = []
for q, group in BANK:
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
    frags = fragment_sentences(a)
    rows.append({
        "q": q,
        "group": group,
        "fragments": frags,
        "words": len(a.split()),
        "ends_question": a.rstrip().endswith("?"),
        "pronoun_violation": violation,
        "answer": a[:110],
    })

n = len(rows)
def rate(group, key):
    rs = [r for r in rows if r["group"] == group]
    return round(sum(1 for r in rs if r[key]) / len(rs), 3) if rs else 0.0


out = {
    "answers": n,
    "known_mean_words": round(sum(r["words"] for r in rows if r["group"] == "known")
                              / max(1, sum(1 for r in rows if r["group"] == "known")), 1),
    "thin_mean_words": round(sum(r["words"] for r in rows if r["group"] == "thin")
                             / max(1, sum(1 for r in rows if r["group"] == "thin")), 1),
    "known_question_rate": rate("known", "ends_question"),
    "thin_question_rate": rate("thin", "ends_question"),
    "mean_words": round(sum(r["words"] for r in rows) / n, 1),
    "min_words": min(r["words"] for r in rows),
    "question_rate": round(sum(r["ends_question"] for r in rows) / n, 3),
    "pronoun_violations": sum(r["pronoun_violation"] for r in rows),
    "fragment_answers": sum(1 for r in rows if r["fragments"]),
    "fragment_rate": round(sum(1 for r in rows if r["fragments"]) / n, 3),
    "fragment_examples": [f for r in rows for f in r["fragments"]][:6],
    "rows": rows,
}
print("RESULT", json.dumps(out, indent=1))
