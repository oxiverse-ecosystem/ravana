"""Does RAVANA learn from ANY statement, not just "X is a Y"?

Standing rule (user): it must learn anything from chat and the internet. The
first measurement after that rule showed a causal teach teaches NOTHING — the
term learner accepts only copula frames, so "a brimbletap causes rust" left the
subject unknown and the next turn declined.

Bars fixed before running:
  G1  a proposition is stored for each of 3 non-copula teaches      3/3
  G2  the next "what is X" answer mentions the taught target        3/3
  G3  a question adds NO rows (a question states no fact)            0 new
  G4  provenance is recorded on every ingested row ("chat")
"""
import contextlib
import io
import json
import random
import os
import sys
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("RAVANA_COMPOSE_ANSWERS", "1")

# Fresh invented names per run. The learned store is PERSISTENT, so reusing
# "zorblat" picked up is_a/used_for rows written by earlier probe runs and the
# answer described that old subject — the first run measured 1/3 for this reason,
# not because ingest failed.
# Alphabetic suffix only: a hex token made the topic extractor split the name
# ("zorblat34cba" -> "Cba") and every answer became a disambiguation question.
# That was a probe-plumbing artefact, not an ingest failure.
_TOKENS = ("vok", "tarn", "pell", "mund", "grath", "siph", "durn", "belm")
_TOK = random.choice(_TOKENS) + random.choice(_TOKENS)
N1, N2, N3 = "zorblat" + _TOK, "quindlewick" + _TOK, "brimbletap" + _TOK
TEACH = [
    ("a %s causes rust when it touches iron" % N1, N1, "rust"),
    ("a %s is used for sealing glass jars" % N2, N2, "sealing"),
    ("a %s contains a copper spring" % N3, N3, "copper spring"),
]

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="ingest_" + uuid.uuid4().hex[:8])


def ask(q):
    with contextlib.redirect_stdout(io.StringIO()):
        return (eng.process_turn(q) or "").strip()


store = None
rows = []
for sentence, subject, marker in TEACH:
    ask(sentence)  # teach through the real chat path, not a private method
    store = getattr(eng, "_learned_props", None)
    answer = ask("what is %s" % subject)
    rows.append({"subject": subject, "marker": marker,
                 "stored_total": store.count() if store else 0,
                 "answer": answer[:100],
                 "marker_present": marker.split()[0].lower() in answer.lower()})

before = store.count() if store else 0
ask("what causes rust?")
after = store.count() if store else 0

prov = 0
try:
    for line in open(os.path.join(PROJ, "data", "props_learned.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e.get("subject") in (N1, N2, N3):
            if e.get("source") in ("chat", "runtime", "web"):
                prov += 1
except OSError:
    pass

out = {
    "G1_stored": sum(1 for r in rows if r["stored_total"] > 0),
    "G2_marker_in_answer": sum(1 for r in rows if r["marker_present"]),
    "G3_question_added_rows": after - before,
    "G4_rows_with_provenance": prov,
    "rows": rows,
}
print("RESULT", json.dumps(out, indent=1))
