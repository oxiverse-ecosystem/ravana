"""How much of each answer is a stored definition recited back?

Adds to the naturalness baseline:
  M1 recitation  : max word-level longest-common-substring ratio between the
                   answer and ANY stored definition >= 0.80 => recited
  M2 stance      : answer contains a stance/epistemic marker a person would use
                   (i think / actually / turns out / which is why / basically)
  M3 opener copy : answer repeats the question's first content words verbatim

Rationale: baseline naturalness showed templates at only 12% while the answers
read like encyclopedia entries, so the dominant tell may be RECITATION rather
than frame choice. Measure before building a construction inventory.
"""
import contextlib, io, json, os, re, sys
from difflib import SequenceMatcher

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

PROMPTS = [
    "what is water", "what is gravity", "what is a computer", "what causes pollution",
    "what is pollution causing", "what causes frost", "what is carbon part of",
    "what is language made of", "what does a star produce", "what does psychology include",
    "where is water found", "what do fish use fins for", "why is the sky blue",
    "why does ice float", "how does a fan cool the air", "how does a battery work",
    "how do plants grow", "what is memory", "explain time", "describe the ocean",
    "what is the moon", "tell me about the sun", "what is light", "what is sound",
    "how does rain form",
]

STANCE = re.compile(r"\b(i think|i'd say|actually|turns out|which is why|basically|"
                    r"in short|put simply|the key|what matters)\b", re.I)

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="recite")
defs = getattr(eng, "_definitions", {}) or {}
norm = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())

rows = []
for q in PROMPTS:
    with contextlib.redirect_stdout(io.StringIO()):
        a = (eng.process_turn(q) or "").strip()
    aw = norm(a)
    best, bestk = 0.0, None
    for k, d in defs.items():
        dw = norm(d)
        if not dw or not aw:
            continue
        m = SequenceMatcher(None, aw, dw, autojunk=False).find_longest_match(
            0, len(aw), 0, len(dw))
        r = m.size / max(1, len(aw))
        if r > best:
            best, bestk = r, k
    rows.append((q, a, round(best, 3), bestk, bool(STANCE.search(a))))

recited = sum(1 for r in rows if r[2] >= 0.80)
stance = sum(1 for r in rows if r[4])
# no-invention check: every content word in the answer must come from the
# source definition, the question, or the stance markers. If this drops, the
# rewrite invented content and the naturalness gain is not legitimate.
STOP = set("a an the is are was were of in on to for and or that which who it its this these those as with from by at be been being".split())
STANCE_WORDS = set("basically put simply in short the version quick answer key".split())
invented = 0
for q, a, r, k, st in rows:
    # Source = the definition for the QUESTION's subject when present (that is
    # what the engine actually looked up); the best-overlap key is only a
    # fallback, because it is chosen BY overlap and so biases this metric.
    _qw = [w for w in norm(q) if w not in STOP]
    _skey = _qw[0] if _qw and _qw[0] in defs else k
    src = set(norm(defs.get(_skey, ""))) | set(norm(q)) | STANCE_WORDS
    extra = [w for w in norm(a) if w not in src and w not in STOP]
    if extra:
        invented += 1
out = {"answers": len(rows), "definitions": len(defs),
       "M3_answers_with_unseen_words": invented,
       "M1_recited_rate(>=0.80)": round(recited / len(rows), 3),
       "M2_stance_rate": round(stance / len(rows), 3),
       "mean_lcs_ratio": round(sum(r[2] for r in rows) / len(rows), 3)}
print("RESULT", json.dumps(out, indent=1))
for q, a, r, k, st in rows[:8]:
    print(" %-28s lcs=%.2f def=%s | %s" % (q[:28], r, k, a[:60]))
