"""Talk to it, then look at what came back.

The template instruments count authored strings. This records an actual
conversation -- multi-turn, so state carries -- and flags the things a person
would notice:

  TEMPLATE   the reply contains an authored sentence verbatim
  REPEAT     the same sentence form came back twice in the session
  NO-QUESTION  a disclosure or an emotional turn got no follow-up question
  ECHO       the reply repeats the user's words without adding anything
  EMPTY      below 15 characters
  LEAK       internal vocabulary in the reply (strategy names, "graph", "node",
             "proposition", "confidence" -- the machine talking about itself)

Run:  uv run python scripts/chat_probe.py [--out scratch/chat_probe.txt]
"""
from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

TURNS = [
    "hey",
    "i've had a long day, my exam got moved up a week",
    "what is a river?",
    "where do bees live?",
    "what do bees eat?",
    "that's wrong, bees eat honey not nectar",
    "sorry, i mean they make honey from nectar",
    "what is basalt used for?",
    "i keep a quail named pip",
    "do you remember what my bird is called?",
    "why do rivers flood?",
    "tell me a joke",
    "what is love?",
    "i think you are wrong about that",
    "what are you?",
    "do you dream?",
    "what should we learn next?",
    "i'm anxious about the exam",
    "thanks for talking with me",
    "goodbye",
]

_LEAK = re.compile(r"\b(strategy|proposition|node|graph|confidence|embedding|"
                   r"intent|parser|token|schema|pfc)\b", re.I)


def prose_literals():
    from template_audit import scan
    _c, _p, ex = scan(ROOT)
    out = []
    for e in ex.get("reply_prose", []) + ex.get("question_tpl", []):
        _, _, lit = e.partition(": ")
        lit = lit.strip().lower()
        if len(lit.split()) >= 6 and "{" not in lit:
            out.append(re.sub(r"\s+", " ", lit))
    return sorted(set(out), key=len, reverse=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scratch/chat_probe.txt")
    ap.add_argument("--isolated", action="store_true",
                    help="run in a temp data root (default: yes, see below)")
    args = ap.parse_args()
    # ISOLATION IS THE DEFAULT. Measured: probe runs shared the live store, so a
    # malformed fact captured by an EARLIER probe ("bees eat honey not nectar you
    # are wrong") was spoken back as an answer in a later run, and the transcript
    # blamed code that had not changed. A probe must not write into the store it
    # is measuring.
    if not getattr(args, "_keep_root", False):
        import tempfile
        _root = tempfile.mkdtemp(prefix="ravana_probe_")
        # RAVANA_DATA_DIR, not chdir: the stores anchor themselves to the source
        # tree by walking up from __file__, so a working-directory change isolates
        # nothing and the probe kept writing into the real store.
        os.environ["RAVANA_DATA_DIR"] = _root
        os.chdir(_root)
    lits = prose_literals()

    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_probe")
    eng.process_turn("hello")

    lines, flags = [], []
    seen_shapes = {}
    prev_was_disclosure = False
    for q in TURNS:
        a = re.sub(r"\s+", " ", (eng.process_turn(q) or "").strip())
        low = a.lower()
        soft = low.lstrip(" " + "." + "—")
        hits = []
        hit = next((l for l in lits if l in " " + re.sub(r"\s+", " ", low) + " "), "")
        if hit:
            hits.append("TEMPLATE: " + hit[:70])
        shape = re.sub(r"\b[a-z]{4,}\b", "X", soft)[:60]
        if shape in seen_shapes:
            hits.append(f"REPEAT of turn {seen_shapes[shape]}")
        seen_shapes[shape] = TURNS.index(q) + 1
        disclosure = bool(re.search(r"\b(i|my|me|i'm|i've)\b", q.lower())) and \
            not q.strip().endswith("?")
        if (prev_was_disclosure or disclosure) and "?" not in a:
            hits.append("NO-QUESTION")
        if len(a) < 15:
            hits.append("EMPTY")
        if not q.strip().endswith("?") and q.lower()[:12] in low:
            hits.append("ECHO")
        if _LEAK.search(a):
            hits.append("LEAK")
        prev_was_disclosure = disclosure
        lines.append(f"U: {q}\nA: {a}\n" + (f"   [{'; '.join(hits)}]\n" if hits else ""))
        flags.extend(hits)

    report = "\n".join(lines)
    summary = (f"\n--- {len(TURNS)} turns | template {sum(1 for f in flags if f.startswith('TEMPLATE'))}"
               f" | repeat {sum(1 for f in flags if f.startswith('REPEAT'))}"
               f" | no-question {flags.count('NO-QUESTION')}"
               f" | echo {flags.count('ECHO')} | empty {flags.count('EMPTY')}"
               f" | leak {flags.count('LEAK')}\n")
    out = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(report + summary)
    print(report)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
