"""Repair truncated relation targets in data/props_learned.jsonl.

Root cause (measured 2026-12-16): `_clean` cut an over-long target at the last
preposition instead of the first, so a phrase kept a preposition whose complement
had been severed:

    "Drainage divides keep rivers separated ... causes upstream water within the
     confines of the divide to fall ..."
        -> target "upstream water within the confines"   (dangling PP)

That fragment was then served as the CAUSE of "why do rivers flood?". The extractor
is fixed; this script re-derives the target from each row's OWN stored evidence, so
the repair is a re-extraction, not a guess. Only rows whose (subject, relation) still
match and whose target actually changes are rewritten.

Usage:
    python scripts/repair_truncated_targets.py            # dry run
    python scripts/repair_truncated_targets.py --apply    # rewrite, with a backup
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("ravana/src", "ravana-v2/src", "ravana_ml/src"):
    sys.path.insert(0, os.path.join(ROOT, _p))

from ravana.language.learned_props import extract_sentence  # noqa: E402

PROPS = os.path.join(ROOT, "data", "props_learned.jsonl")


def main() -> int:
    apply = "--apply" in sys.argv
    rows, changed, examples = [], 0, []
    with open(PROPS, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                rows.append(line)
                continue
            ev = (r.get("evidence") or "").strip()
            old_t = (r.get("target") or "").strip()
            subj = (r.get("subject") or "").strip().lower()
            rel = (r.get("relation") or "").strip().lower()
            if ev and old_t and subj:
                for s2, r2, t2 in extract_sentence(ev):
                    if s2.strip().lower() == subj and r2.strip().lower() == rel:
                        if t2.strip() and t2.strip().lower() != old_t.lower():
                            if len(examples) < 8:
                                examples.append((old_t, t2.strip()))
                            r["target"] = t2.strip()
                            changed += 1
                        break
            rows.append(json.dumps(r, ensure_ascii=False))

    print(f"rows: {len(rows)}  targets rewritten: {changed}")
    for a, b in examples:
        print(f"  {a!r}\n    -> {b!r}")
    if not apply:
        print("\ndry run - pass --apply to rewrite (a .bak is written first)")
        return 0
    if not changed:
        print("nothing to do")
        return 0
    backup = f"{PROPS}.bak.{time.strftime('%Y%m%dT%H%M%S')}"
    shutil.copy2(PROPS, backup)
    with open(PROPS, "w", encoding="utf-8", newline="\n") as fh:
        for line in rows:
            fh.write(line + "\n")
    print(f"written; backup at {os.path.basename(backup)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
