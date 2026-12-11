"""Does whole-page ingest actually yield usable facts, and at what precision?

Bars fixed before running:
  W1  >= 10 facts per 1000 words of main text (on at least 2 of 3 pages)
  W2  >= 8 distinct relation types across the pages (proves the open-relation
      approach, not a handful of frames)
  W3  precision >= 0.70 on a 20-fact sample, judged by reading them (printed)
  W4  zero facts whose subject is a pronoun (that would be an unattributed claim)

Store is a scratch file, NOT the live learned store — a probe must not seed the
system's knowledge.
"""
import json, os, sys
sys.path.insert(0, "ravana/src")
from ravana.language.page_ingest import ingest_url

URLS = [
    "https://en.wikipedia.org/wiki/Obsidian",
    "https://en.wikipedia.org/wiki/Basalt",
    "https://en.wikipedia.org/wiki/Soil",
]
STORE = "scratch/page_probe.jsonl"
if os.path.exists(STORE):
    os.remove(STORE)

rows = []
for u in URLS:
    r = ingest_url(u, store_path=STORE)
    rows.append(r)
    print("PAGE", u, "ok=%s facts=%s words=%s per1000=%s reltypes=%s"
          % (r.get("ok"), r.get("facts"), r.get("words"),
             r.get("per_1000_words"), r.get("relation_types")))

facts = []
if os.path.exists(STORE):
    facts = [json.loads(l) for l in open(STORE, encoding="utf-8")]

pronoun = {"he","she","it","they","we","you","i","this","that","these","those"}
bad = sum(1 for f in facts if f["subject"].lower() in pronoun)
rels = sorted({f["relation"] for f in facts})

sample = facts[:20]
print("\nSAMPLE (judge each: does subject really stand in this relation to target?)")
for i, f in enumerate(sample, 1):
    print(" %2d. %s --%s--> %s" % (i, f["subject"], f["relation"], f["target"]))

out = {"pages_ok": sum(1 for r in rows if r.get("ok")),
       "W1_pages_ge_10": sum(1 for r in rows if (r.get("per_1000_words") or 0) >= 10),
       "W2_relation_types": len(rels), "relations": rels,
       "W4_pronoun_subjects": bad, "total_facts": len(facts)}
print("\nRESULT", json.dumps(out, indent=1))
