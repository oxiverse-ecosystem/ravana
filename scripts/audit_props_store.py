"""Audit data/props_learned.jsonl for the defect classes seen in this codebase.

Read-only: reports rates, changes nothing. The point is to decide whether a repair
pass is warranted before writing one -- two blind rewrites have already been
measured and rejected here, and the narrow truncation signature matched 1 row of
8,160.

Checks, each naming the defect it detects:
  no_evidence   the row has no evidence, so nothing can ever re-derive or verify it
  not_in_ev     the target does not occur in its own evidence (fabricated/mangled)
  bad_head      the target opens on a conjunction/determiner-only/adverb fragment
  trunc_pp      causal target containing a PP whose complement was cut (Phase 33)
  no_head       the target's last word is a function word
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROPS = os.path.join(ROOT, "data", "props_learned.jsonl")

_STOP = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "by",
         "with", "from", "as", "at", "that", "which", "who", "is", "are"}
_BAD_HEAD = {"and", "or", "but", "also", "then", "than", "such", "very", "more",
             "most", "less", "least", "only", "just", "even", "both", "either"}
_CAUSAL = ("causes", "cause", "caused", "leads", "lead", "led", "produces",
           "results", "makes", "made")
_NESTED = ("of", "in", "on", "at", "within", "between", "among", "with", "under")
_COMPLEMENT = ("of", "in", "on", "at", "within", "between", "among")


def main() -> int:
    counts = collections.Counter()
    total = 0
    examples = collections.defaultdict(list)
    with open(PROPS, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                counts["unparseable"] += 1
                continue
            total += 1
            t = (r.get("target") or "").strip()
            ev = (r.get("evidence") or "").strip().lower()
            rel = (r.get("relation") or "").strip().lower()
            tl = t.lower()
            words = tl.split()
            flag = None
            # Targets are CANONICALISED (singular, article-stripped), so the exact
            # string often is not in the evidence even when every word is: measure
            # by content words. First version of this check flagged 14.78% and was
            # wrong -- "psychology -> the behavior of humans and nonhumans" is a
            # canonicalisation, not a fabrication.
            _tcw = [w for w in re.findall(r"[a-z][a-z'-]+", tl) if w not in _STOP]
            if not ev:
                flag = "no_evidence"
            elif _tcw and not all(w in ev for w in _tcw):
                flag = "not_in_ev"
            elif words and words[0] in _BAD_HEAD:
                flag = "bad_head"
            elif not words or words[-1] in _STOP:
                flag = "no_head"
            elif (any(c in rel for c in _CAUSAL) and any(w in _NESTED for w in words)
                  and tl in ev):
                rest = ev[ev.index(tl) + len(tl):]
                m = re.match(r"\s+(\w+)", rest)
                if m and m.group(1) in _COMPLEMENT:
                    flag = "trunc_pp"
            if flag:
                counts[flag] += 1
                if len(examples[flag]) < 3:
                    examples[flag].append((r.get("subject"), t))
    print(f"rows: {total}")
    for k, v in counts.most_common():
        pct = 100.0 * v / max(1, total)
        print(f"  {k:12s} {v:5d}  {pct:5.2f}%   e.g. {examples[k]}")
    clean = total - sum(counts.values())
    print(f"  clean        {clean:5d}  {100.0 * clean / max(1, total):5.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
