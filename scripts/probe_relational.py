"""P8: do predicate-extracted edges improve relational answers?

Run twice (separate processes, one engine each):
  RAVANA_EXTRACTED_EDGES=1 uv run python scripts/probe_relational.py --arm on
  uv run python scripts/probe_relational.py --arm off

Bar (fixed before running): arm-on must name an extracted edge target on at
least 3 more of the 10 questions than arm-off.
"""
import argparse, contextlib, io, json, os, sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["on", "off"], default="off")
args = ap.parse_args()
# The relational ROUTE needs the edges loaded; measure route+edges together.
# Both features are default-ON now, so the "off" arm must set "0" explicitly.
if args.arm == "on":
    os.environ.pop("RAVANA_EXTRACTED_EDGES", None)
    os.environ.pop("RAVANA_RELATION_ROUTE", None)
else:
    os.environ["RAVANA_EXTRACTED_EDGES"] = "0"
    os.environ["RAVANA_RELATION_ROUTE"] = "0"

QS = [
    ("what is pollution causing", "pollution"),
    ("what is carbon part of", "carbon"),
    ("what is language made of", "language"),
    ("what does a star produce", "star"),
    ("what is time located in", "time"),
    ("what does a process produce", "process"),
    ("what is a book made of", "book"),
    ("what do fish use fins for", "fish"),
    ("what does psychology include", "psychology"),
    ("what contains nutrients", "food"),
]

edges = {}
for line in open(PROJ + "/data/edges_dep.jsonl", encoding="utf-8"):
    e = json.loads(line)
    edges.setdefault(e["subject"], set()).add(e["target"])

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="rel_" + args.arm)

rows, hits = [], 0
for q, subj in QS:
    with contextlib.redirect_stdout(io.StringIO()):
        a = (eng.process_turn(q) or "").strip()
    low = a.lower()
    hit = any(t in low for t in edges.get(subj, ()))
    hits += hit
    rows.append([q, bool(hit), a[:80]])

print("RESULT", json.dumps({"arm": args.arm, "hits": hits, "n": len(QS),
                            "rows": rows}, indent=1))
