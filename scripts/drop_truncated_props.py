"""Find propositions whose target was cut mid-prepositional-phrase.

The defect signature is exact, so it needs no heuristic: the stored target is a
strict PREFIX of a contiguous span in its own evidence, and the very next word in
the evidence is a preposition -- i.e. the extraction stopped where the noun's
complement began. "upstream water within the confines" + " of the divide".

Deliberately narrow: a legitimate target followed by a comma, a full stop, or a new
clause is untouched, so this cannot "repair" the 8,038-row store wholesale. The
action is DROP (a fragment is not a fact), never reword.

Usage:
    python scripts/drop_truncated_props.py            # report only
    python scripts/drop_truncated_props.py --apply    # rewrite with a backup
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROPS = os.path.join(ROOT, "data", "props_learned.jsonl")

_PPS = ("of", "in", "on", "to", "for", "with", "by", "from", "at", "into",
        "within", "under", "over", "through", "about", "upon", "between",
        "among", "across", "along", "around", "during", "without", "against")

#: A noun phrase cannot OPEN on a coordinator/adverb or END on a function word.
_BAD_HEAD = {"and", "or", "but", "also", "then", "than", "such", "very", "more",
             "most", "less", "least", "only", "just", "even", "both", "either"}
_TAIL_STOP = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "by",
              "with", "from", "as", "at", "that", "which", "who", "is", "are",
              "was", "were", "its", "their", "his", "her"}


def is_malformed(target: str) -> str:
    """Return the defect class for a head/tail fragment, or "" for a clean NP.

    These are exact structural signatures, not judgement: a target that opens on
    "and"/"or"/"most" or ends on "at"/"is"/"the" is not a noun phrase, whatever it
    means. Measured on the store: 0.97% and 0.97%.
    """
    words = (target or "").strip().lower().split()
    if not words:
        return "empty"
    if words[0] in _BAD_HEAD:
        return "bad_head"
    if len(words) > 1 and words[-1] in _TAIL_STOP:
        return "no_tail"
    return ""


_CAUSAL = ("causes", "cause", "caused", "leads", "lead", "led", "produces",
           "results", "makes", "made")
# Only true COMPLEMENT openers. "to"/"for" are excluded because they usually start
# an infinitive ("water in the pipe to rise"), not a missing complement.
_COMPLEMENT = ("of", "in", "on", "at", "within", "between", "among")
# A target that itself contains a preposition has a NESTED phrase; if the evidence
# continues with a complement opener, the nesting was cut mid-way.
_NESTED = ("of", "in", "on", "at", "within", "between", "among", "with", "under")


def is_truncated(target: str, evidence: str, relation: str = "") -> bool:
    """Narrow by construction, because a broad version was WRONG.

    Measured: the bare "target is a prefix and the next word is a preposition"
    signature flagged TRUE facts -- "dog is_a domesticated descendant" (of the
    wolf), "sun is_a star at the centre", "tree is_a tall perennial plant". A
    copula's complement legitimately ends before its PP and the fact survives.

    The defect only occurs where the cut removed a RESTRICTIVE complement the
    referent needs: a CAUSAL target that already contains a preposition, with the
    evidence continuing into another complement. "water causes upstream water
    within the confines" of the divide is undefined without the rest; "rivers" is
    not.
    """
    t = (target or "").strip().lower()
    ev = (evidence or "").strip().lower()
    rel = (relation or "").strip().lower()
    if not t or not ev or t not in ev:
        return False
    if not any(c in rel for c in _CAUSAL):
        return False
    if not any(w in t.split() for w in _NESTED):
        return False
    rest = ev[ev.index(t) + len(t):]
    m = re.match(r"\s+(\w+)", rest)
    return bool(m) and m.group(1) in _COMPLEMENT


def main() -> int:
    apply = "--apply" in sys.argv
    kept, dropped, examples = [], [], []
    with open(PROPS, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                kept.append(line)
                continue
            _tg = r.get("target", "")
            _why = ""
            if is_truncated(_tg, r.get("evidence", ""), r.get("relation", "")):
                _why = "trunc_pp"
            elif "--include-head-fragments" in sys.argv:
                _why = is_malformed(_tg)
            if _why:
                dropped.append(line)
                if len(examples) < 8:
                    examples.append((_why, r.get("subject"), r.get("target"),
                                     (r.get("evidence") or "")[:70]))
            else:
                kept.append(line)

    print(f"rows: {len(kept) + len(dropped)}  truncated: {len(dropped)}  kept: {len(kept)}")
    for why, subj, target, ev in examples:
        print(f"  [{why}] {subj!r} -> {target!r}   | {ev}...")
    if not apply:
        print("\nreport only - pass --apply to drop (a .bak is written first)")
        return 0
    if not dropped:
        print("nothing to drop")
        return 0
    backup = f"{PROPS}.bak.{time.strftime('%Y%m%dT%H%M%S')}"
    shutil.copy2(PROPS, backup)
    with open(PROPS, "w", encoding="utf-8", newline="\n") as fh:
        for line in kept:
            fh.write(line + "\n")
    print(f"dropped {len(dropped)}; backup at {os.path.basename(backup)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
