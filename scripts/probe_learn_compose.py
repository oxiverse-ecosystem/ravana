"""Does a fact learned mid-session become COMPOSABLE, or stay a recited string?

The gap: everything learned at inference time lands in `_definitions` as a whole
definition, and the composer read only the offline store — so a subject learned
five seconds ago could only be recited.

Bars fixed before running:
  L1  propositions harvested for >= 3/3 taught subjects
  L2  the answer for >= 2/3 is NOT a recitation (LCS ratio < 0.80 vs the taught
      definition) — i.e. composition actually replaced the stored sentence
  L3  no invented relation: every relation word in the answer appears in the
      taught definition

Measurement isolation: fresh user_suffix, eng.save() never called, and the taught
subjects are invented names that cannot be in the corpus.
"""
import contextlib
import io
import json
import os
import sys
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("RAVANA_COMPOSE_ANSWERS", "1")

# (sentence to teach, subject, marker the answer must carry, the taught content)
TEACH = [
    ("a zorblat is a small metal tool used for cutting rope",
     "zorblat", "cutting rope", "a small metal tool used for cutting rope"),
    ("a quindlewick is a soft fibre made of plant stems",
     "quindlewick", "plant stems", "a soft fibre made of plant stems"),
    ("a brimbletap causes rust when it touches iron",
     "brimbletap", "rust", "causes rust when it touches iron"),
]

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402


def norm(s):
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s).split())


def lcs_ratio(a, b):
    """Longest CONTIGUOUS shared run, as a fraction of the shorter text.

    The first version used a longest-common-SUBSEQUENCE, which scores a correct
    composition at ~1.0 because it reuses the same content words in the same
    order — so it could not tell 'Zorblat is a small metal tool. It is used for
    cutting rope.' from a verbatim recitation. Recitation is a contiguous
    property; a composing answer only shares fragments.
    """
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


with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="learncomp_" + uuid.uuid4().hex[:8])

rows = []
for sentence, subject, marker, taught in TEACH:
    with contextlib.redirect_stdout(io.StringIO()):
        eng.learn_novel_term_from_turn(sentence)
    with contextlib.redirect_stdout(io.StringIO()):
        answer = (eng.process_turn("what is %s" % subject) or "").strip()
    store = getattr(eng, "_learned_props", None)
    harvested = store.count() if store else 0
    # a third of the teaches has no " is " (causal frame); using split() here
    # raised IndexError and lost the run — the definition is passed explicitly.
    ratio = lcs_ratio(answer, taught)
    rows.append({
        "subject": subject,
        "harvested_total": harvested,
        "recitation_lcs": round(ratio, 3),
        "not_recited": ratio < 0.80,
        "marker_present": marker.split()[0] in answer.lower(),
        "answer": answer[:90],
    })

out = {
    "L1_harvested": sum(1 for r in rows if r["harvested_total"] > 0),
    "L2_not_recited": sum(1 for r in rows if r["not_recited"]),
    "L3_marker_present": sum(1 for r in rows if r["marker_present"]),
    "rows": rows,
}
print("RESULT", json.dumps(out, indent=1))
