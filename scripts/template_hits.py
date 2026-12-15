"""How much of what RAVANA SAYS is an authored string?

`template_audit.py` counts authored PROSE in the source. This counts the part that
matters: how often a reply contains an authored sentence verbatim.

Method: build the set of prose literals (>=6 words, no slots), run a probe
conversation, and for each reply slide a window over the literal set looking for a
verbatim match. A reply that contains one is TEMPLATED for that clause, however
good the rest of it is.

Run:  uv run python scripts/template_hits.py [--n 40] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

PROBES = [
    "hi", "hello there", "what is water?", "what is a river?", "what is basalt?",
    "where do bees live?", "what do bees eat?", "why do rivers flood?",
    "what is soil made of?", "tell me about moss", "what is a cat?",
    "how are you?", "who are you?", "what do you like?", "i'm sad today",
    "my dog ran away yesterday", "i got a new job", "what is love?",
    "what is the meaning of life?", "do you dream?", "are you alive?",
    "what is a lichen?", "where do penguins live?", "what is lichen used for?",
    "why is the sky blue?", "what is time?", "what is music?",
    "i think you are wrong", "you are stupid", "thank you",
    "what should we do tomorrow?", "explain gravity", "what is a gene?",
    "what is the krebs cycle?", "how do plants grow?", "what is consciousness?",
    "can you learn?", "what do you remember about me?", "tell me a joke",
]


def prose_literals():
    from template_audit import scan
    counts, per_file, examples = scan(ROOT)
    out = []
    for e in examples.get("reply_prose", []) + examples.get("question_tpl", []):
        # "path/to/file.py: the literal"
        _, _, lit = e.partition(": ")
        lit = lit.strip().lower()
        if len(lit.split()) >= 6 and "{" not in lit:
            out.append(re.sub(r"\s+", " ", lit))
    return sorted(set(out), key=len, reverse=True)


def find_hit(reply: str, lits) -> str:
    r = " " + re.sub(r"\s+", " ", reply.lower()) + " "
    for lit in lits:
        if lit and lit in r:
            return lit
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=len(PROBES))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    lits = prose_literals()
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_tpl")
    eng.process_turn("hello")
    rows, hits = [], 0
    for q in PROBES[: args.n]:
        try:
            a = eng.process_turn(q)
        except Exception as exc:  # a crash is a finding too
            a = f"<error: {exc}>"
        a = re.sub(r"\s+", " ", (a or "").strip())
        h = find_hit(a, lits)
        if h:
            hits += 1
        rows.append({"q": q, "a": a[:220], "template": h[:120]})
    pct = 100.0 * hits / max(1, len(rows))
    if args.json:
        print(json.dumps({"literals": len(lits), "hits": hits,
                          "n": len(rows), "pct": pct, "rows": rows}, indent=2))
        return 0
    print(f"prose literals on file: {len(lits)}")
    print(f"replies containing one verbatim: {hits}/{len(rows)} = {pct:.0f}%")
    for r in rows:
        if r["template"]:
            print(f"\n  Q {r['q']}\n    A {r['a'][:150]}\n    T {r['template']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
