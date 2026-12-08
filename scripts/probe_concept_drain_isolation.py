"""Scratch/committed probe: buffer-only drain transfer isolation.

Injects ONE triple directly into the hippocampal buffer (no
process_turn teach statements → no live intake edges can exist),
runs filler turns to trigger sleep, checkpoints buffer fact +
graph edges, then asks the how-question. Preregistered in
BRAIN_GAP_PLAN.md § P2 isolation probe.
"""
import contextlib
import io
import os
import sys

os.environ.setdefault("RAVANA_OFFLINE", "1")
os.environ.pop("RAVANA_CONCEPT_LEARNER", None)  # default ON
PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src",
          PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

FILLERS = [
    "the river flows past the old mill every spring",
    "children play football in the park after school",
    "the bakery on the corner sells warm bread each morning",
    "rain tapped softly against the window all night",
    "the train arrived late because of fog on the tracks",
    "she watered the tomato plants before breakfast",
    "the library opens its doors at nine each weekday",
    "a gentle breeze moved the curtains in the kitchen",
    "the farmer planted wheat in the northern field",
    "students revised their notes before the exam began",
    "the orchestra rehearsed the symphony all afternoon",
    "a sparrow built its nest under the roof eaves",
    "the ferry crossed the bay under a grey sky",
    "he sharpened the pencil before drawing the map",
    "the market stalls opened as the sun rose",
    "snow settled quietly on the pine branches overnight",
    "the carpenter measured the board twice before cutting",
    "music drifted from the street performer's violin",
    "the hikers rested beside the mountain stream at noon",
    "painters mixed blue and yellow to make green",
    "the postman delivered letters to every house on the street",
    "a kettle whistled on the stove in the quiet kitchen",
    "the tailor stitched the torn seam with red thread",
    "gardeners pruned the roses before the frost returned",
    "the lighthouse keeper lit the lamp at dusk each evening",
]


def checkpoint(eng, label):
    buf = getattr(eng, "hippocampal_buffer", None)
    facts = []
    if buf is not None:
        for f in getattr(buf, "_all_facts", []):
            if "zorblat" in str(getattr(f, "subject", "")).lower() \
                    or "zorblat" in str(getattr(f, "object", "")).lower():
                facts.append({
                    "subject": getattr(f, "subject", None),
                    "predicate": getattr(f, "predicate", None),
                    "object": getattr(f, "object", None),
                    "confidence": getattr(f, "confidence", None),
                    "rehearsal": getattr(f, "rehearsal_count", None),
                    "consolidated": getattr(f, "consolidated", None),
                })
    edges = []
    for n in eng.graph.nodes.values():
        if str(getattr(n, "label", "")).lower() == "zorblat portower":
            for (s, t), e in eng.graph.edges.items():
                if s == n.id or t == n.id:
                    other = eng.graph.nodes.get(t if s == n.id else s)
                    edges.append((getattr(e, "relation_type", None),
                                  str(getattr(other, "label", "?"))))
            break
    print("[%s] sleep=%s facts=%s edges=%s"
          % (label, getattr(eng, "sleep_cycles_completed", None),
             facts, edges), flush=True)


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                  user_suffix="drainiso1")
    eng.hippocampal_buffer.store(
        subject="zorblat portower", predicate="causes",
        object="kelvin depot", confidence=0.8)
    checkpoint(eng, "after-inject")

    grounds = []
    orig = eng._ground_query

    def wrapped(*a, **k):
        r = orig(*a, **k)
        grounds.append(r)
        return r
    eng._ground_query = wrapped

    for s in FILLERS:
        with contextlib.redirect_stdout(io.StringIO()):
            eng.process_turn(s)
    checkpoint(eng, "after-fillers")
    with contextlib.redirect_stdout(io.StringIO()):
        reply = eng.process_turn("what does the zorblat portower connect to?")
    print("ASK:", reply)
    print("grounded_subjects:", [str(r[0]) for r in grounds[-3:]])


if __name__ == "__main__":
    main()
