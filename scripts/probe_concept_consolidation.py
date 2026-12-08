"""Scratch P2 diagnostic: episodic buffer -> sleep drain -> graph transfer."""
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
]
ASK = "what does the zorblat portower connect to?"


def turn(eng, text):
    with contextlib.redirect_stdout(io.StringIO()):
        return eng.process_turn(text) or ""


def checkpoint(eng, label):
    buf = getattr(eng, "hippocampal_buffer", None)
    facts = []
    if buf is not None:
        for f in getattr(buf, "_all_facts", []):
            subj = str(getattr(f, "subject", "")).lower()
            obj = str(getattr(f, "object", "")).lower()
            if "zorblat" in subj or "zorblat" in obj \
                    or "kelvin" in subj or "kelvin" in obj:
                facts.append({
                    "subject": getattr(f, "subject", None),
                    "predicate": getattr(f, "predicate", None),
                    "object": getattr(f, "object", None),
                    "confidence": getattr(f, "confidence", None),
                    "rehearsal": getattr(f, "rehearsal_count", None),
                    "consolidated": getattr(f, "consolidated", None),
                    "user_fact": getattr(f, "user_fact", None),
                })
    znode = None
    for n in eng.graph.nodes.values():
        if "zorblat" in str(getattr(n, "label", "")).lower():
            znode = n
            break
    edges = []
    if znode is not None:
        nodes = eng.graph.nodes
        for e in getattr(eng.graph, "edges", {}).values():
            if getattr(e, "source", None) == znode.id \
                    or getattr(e, "target", None) == znode.id:
                other = getattr(e, "target", None) \
                    if getattr(e, "source", None) == znode.id \
                    else getattr(e, "source", None)
                onode = nodes.get(other)
                edges.append((getattr(e, "relation_type", None),
                              str(getattr(onode, "label", "?"))
                              if onode else other))
    print("[%s] sleep_cycles=%s buffer_facts=%s zorblat_edges=%s"
          % (label, getattr(eng, "sleep_cycles_completed", None),
             facts, edges), flush=True)


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                  user_suffix="p2consolidation1")
    turn(eng, "the zorblat portower connects to the kelvin depot.")
    turn(eng, "the kelvin depot stores amber crystals for the northern market.")
    checkpoint(eng, "after-teach")
    print("ASK1:", turn(eng, ASK))
    checkpoint(eng, "after-ask1")
    for s in FILLERS:
        turn(eng, s)
    checkpoint(eng, "after-fillers-1")
    print("ASK2:", turn(eng, ASK))
    checkpoint(eng, "after-ask2")
    for s in FILLERS:
        turn(eng, s)
    checkpoint(eng, "after-fillers-2")
    print("ASK3:", turn(eng, ASK))
    checkpoint(eng, "after-ask3")


if __name__ == "__main__":
    main()
