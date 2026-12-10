"""Naturalness baseline for RAVANA's answers (measurement before mechanism).

No judge, no LLM: these are properties that can be counted, and each one names
a specific thing a person does that a template does not.

  N1 template-match : answer matches one of the authored relation templates
                      ("X causes Y.", "X is part of Y.", ...) => mechanical
  N2 opening variety: distinct first-2-word openings / answers => same-shape
  N3 burstiness     : SD of words per sentence => uniform lengths read robotic
  N4 subject repeat : fraction of multi-sentence answers that repeat the subject
                      noun in EVERY sentence => no anaphora
  N5 connectives    : fraction of answers containing and/but/because/so/which/
                      that/while => no clause chaining

Baseline only. Bars are set once the mechanisms land, not now.
"""
import contextlib, io, json, os, re, statistics, sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

PROMPTS = [
    "what is water", "what is gravity", "what is a computer",
    "what causes pollution", "what is pollution causing", "what causes frost",
    "what is carbon part of", "what is language made of", "what does a star produce",
    "what does psychology include", "where is water found", "what do fish use fins for",
    "why is the sky blue", "why does ice float", "how does a fan cool the air",
    "how does a battery work", "how do plants grow", "what is memory",
    "explain time", "describe the ocean", "what is the moon",
    "tell me about the sun", "what is light", "what is sound", "how does rain form",
]

TEMPLATE = re.compile(
    r"^(?P<s>[A-Z][^.]{1,40})\s+(causes|is part of|is made of|contains|is found in|"
    r"is used for|is a kind of)\s+\S.*\.$")

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="natbase")

rows = []
for q in PROMPTS:
    with contextlib.redirect_stdout(io.StringIO()):
        a = (eng.process_turn(q) or "").strip()
    rows.append((q, a))

def sents(a):
    return [s for s in re.split(r"(?<=[.!?])\s+", a.strip()) if s]

tmpl = sum(1 for _, a in rows if TEMPLATE.match(a.strip()))
openings = {tuple(a.lower().split()[:2]) for _, a in rows if a}
burst = []
subject_repeat = 0
multi = 0
conn = 0
for q, a in rows:
    ss = sents(a)
    if len(ss) >= 2:
        multi += 1
        # crude subject = first 1-2 words of the answer's first sentence
        head = " ".join(ss[0].split()[:1]).lower().rstrip(",:")
        if head and all(head in s.lower() for s in ss[1:]):
            subject_repeat += 1
    if ss:
        burst.append(len(ss[0].split()))
    if re.search(r"\b(and|but|because|so|which|that|while|although)\b", a, re.I):
        conn += 1

out = {
    "answers": len(rows),
    "N1_template_match_rate": round(tmpl / len(rows), 3),
    "N2_distinct_openings": len(openings),
    "N3_len_sd_first_sent": round(statistics.pstdev(burst), 2) if len(burst) > 1 else 0.0,
    "N4_subject_repeat_rate": round(subject_repeat / multi, 3) if multi else 0.0,
    "N5_connective_rate": round(conn / len(rows), 3),
    "mean_words": round(statistics.mean([len(a.split()) for _, a in rows]), 1),
}
print("RESULT", json.dumps(out, indent=1))
for q, a in rows[:6]:
    print(" -", q, "=>", a[:90])
