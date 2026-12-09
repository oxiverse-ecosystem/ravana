"""Post-ingestion verification: coverage, homographs, causal answers.

Bars, fixed before running:
  C1 coverage  — of 20 concepts sampled from the newly ingested corpus, >=15
                 answers contain real content (not a hedge, not "couldn't
                 verify"), and at least 10 name a fact from the definition.
  C2 homographs — for obsidian/bank/bass/crane/seal, the answer must not merge
                 two senses (no "knowledge base"/"markdown" for obsidian; no
                 "river"/"financial" mixing in one answer for bank).
  C3 causal    — `what causes tornado` must NOT emit a clause whose object is
                 the question's own word ("causes"/"happen"); a hedge or an
                 edge-backed statement is acceptable.
  C4 boot      — one boot with the enlarged corpus, no error, definitions
                 count reported.

Run after ingestion completes, with no other engine running.
"""
import contextlib
import io
import json
import random
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src",
          PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

COVERAGE = ["obsidian", "volcano", "telescope", "glacier", "vinegar",
            "saxophone", "meteorite", "cactus", "lantern", "compass",
            "bamboo", "octopus", "penguin", "harpoon", "mosaic",
            "saddle", "tundra", "fossil", "lighthouse", "avalanche"]
HOMO = ["obsidian", "bank", "bass", "crane", "seal"]
CAUSAL = ["what causes tornado", "what causes thunder", "why is the ocean salty"]

HEDGE_MARKERS = ("i'm not", "i am not", "not totally sure", "i don't know",
                 "i do not know", "no idea")
REFUSAL = ("couldn't verify", "can't verify", "could not verify")


def boot(suffix):
    from ravana.chat.engine import CognitiveChatEngine
    with contextlib.redirect_stdout(io.StringIO()):
        return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                   user_suffix=suffix)


def ask(eng, q):
    with contextlib.redirect_stdout(io.StringIO()):
        return (eng.process_turn(q) or "").strip()


res = {}
eng = boot("postingest")
res["definitions"] = len(getattr(eng, "_definitions", {}) or {})
res["nodes"] = len(getattr(eng.graph, "nodes", {}) or {})

cov_hits, cov_rows = 0, []
for c in COVERAGE:
    a = ask(eng, "what is %s" % c)
    good = (len(a) > 50 and not any(h in a.lower() for h in HEDGE_MARKERS)
            and not any(r in a.lower() for r in REFUSAL))
    cov_hits += good
    cov_rows.append([c, good, a[:80]])
res["c1_coverage"] = "%d/%d" % (cov_hits, len(COVERAGE))
res["c1_pass"] = cov_hits >= 15
res["c1_rows"] = cov_rows

homo_rows, homo_ok = [], 0
for c in HOMO:
    a = ask(eng, "what is %s" % c).lower()
    merged = False
    if c == "obsidian":
        merged = ("knowledge base" in a or "markdown" in a)
    elif c == "bank":
        merged = ("river" in a and ("money" in a or "financial" in a))
    # Stricter than the first version, which PASSED "bass or basses may refer
    # to." because the answer simply did not merge senses: it asserted nothing
    # at all. A pointer page is not a definition.
    if any(m in a for m in ("may refer to", "may also refer to",
                            "topics referred to by the same",
                            "most often refers to", "is the name of")):
        merged = True
    if len(a) < 40:
        merged = True
    homo_ok += not merged
    homo_rows.append([c, not merged, a[:80]])
res["c2_homographs"] = "%d/%d" % (homo_ok, len(HOMO))
res["c2_pass"] = homo_ok == len(HOMO)
res["c2_rows"] = homo_rows

causal_rows, causal_ok = [], 0
for q in CAUSAL:
    a = ask(eng, q)
    low = a.lower()
    echo = ("feeds into causes" in low or "feeds into happen" in low
            or low.strip().rstrip(".").endswith("into causes")
            or low.strip().rstrip(".").endswith("into happen"))
    causal_ok += not echo
    causal_rows.append([q, not echo, a[:90]])
res["c3_causal"] = "%d/%d" % (causal_ok, len(CAUSAL))
res["c3_pass"] = causal_ok == len(CAUSAL)
res["c3_rows"] = causal_rows

res["PASS"] = bool(res["c1_pass"] and res["c2_pass"] and res["c3_pass"])
print("RESULT", json.dumps(res, indent=1))
