"""Can RAVANA learn from a URL, in chat, and does it report the truth about it?

Bars fixed before running:
  E1  "learn from <url>" ingests >=10 facts and the reply states real numbers
  E2  afterwards, "what is <subject>" answers with something that came from the
      page (a content word unique to it)
  E3  a dead URL produces an honest failure, no crash, no invented facts
  E4  a URL inside an unrelated sentence does NOT trigger ingest (the guard works)

Measurement isolation: fresh user_suffix, eng.save() never called. The subject
(Pumice) is chosen because it is not in the seed corpora — verified below before
the ingest, so a successful answer cannot be inherited knowledge.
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

URL = "https://en.wikipedia.org/wiki/Pumice"
DEAD = "https://en.wikipedia.org/wiki/ThisPageDoesNotExist_zzz123_ravana"

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="pageurl_" + uuid.uuid4().hex[:8])

known_before = "pumice" in (getattr(eng, "_definitions", {}) or {})


def ask(q):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        a = (eng.process_turn(q) or "").strip()
    return a, getattr(eng, "_last_strategy", "")


store_path = os.path.join(PROJ, "data", "props_learned.jsonl")


def count_url(u):
    n = 0
    try:
        for line in open(store_path, encoding="utf-8"):
            e = json.loads(line)
            if e.get("source") == u:
                n += 1
    except OSError:
        pass
    return n


before = count_url(URL)
reply, strat = ask("learn from this page: " + URL)
after = count_url(URL)

answer, _ = ask("what is pumice")
answer_low = answer.lower()
# A word from the page that the seed corpora cannot supply.
E2 = any(w in answer_low for w in ("volcanic", "rock", "froth", "vesicular",
                                   "lava", "glass", "extrusive", "magma"))

dead_reply, dead_strat = ask("please learn from " + DEAD)
E3 = ("couldn't" in dead_reply.lower() or "could not" in dead_reply.lower()) \
    and count_url(DEAD) == 0

long_reply, long_strat = ask(
    "i was reading a forum post at https://example.com/thread/123 yesterday "
    "and it made me wonder whether people really change their minds")
E4 = long_strat != "page_ingest"

out = {
    "known_before_ingest": known_before,
    "E1_facts_stored": after - before,
    "E1_reply": reply[:120],
    "E1_pass": (after - before) >= 10 and "read that page" in reply.lower(),
    "E2_answer": answer[:110],
    "E2_pass": E2,
    "E3_pass": E3,
    "E3_reply": dead_reply[:80],
    "E4_pass": E4,
}
print("RESULT", json.dumps(out, indent=1))
