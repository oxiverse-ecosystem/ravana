"""Purge propositions whose stored evidence cannot justify their own target.

Provable, not heuristic: evidence is <= 100 characters (the old writer's cap) AND at
least one content word of the target is absent from it. Measured 2026-12-16: 573 rows
of 8,161. They can never be verified, re-derived, cited or repaired -- the sentence
that justified them no longer exists in the record.

Rows with NO evidence at all (608) are NOT touched: they were web-learned and may
still be true; a missing field is not proof of fabrication, and deleting them
wholesale would repeat the blind-rewrite mistake this codebase has already paid for
twice.

QUARANTINE, NOT DELETION. The rows are moved to data/props_quarantine.jsonl with the
reason attached, and the active store keeps only evidenced propositions. Deleting them
outright was the first plan and it was WRONG: several are probably true ("fish is all
vertebrates except tetrapods" is right; only its evidence is missing), so the store
should stop SERVING them without destroying them.

Usage:
    python scripts/purge_unverifiable_props.py           # dry run
    python scripts/purge_unverifiable_props.py --apply   # quarantine + rewrite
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

_STOP = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "by",
         "with", "from", "as", "at", "that", "which", "who", "is", "are"}


def unverifiable(ev: str, target: str) -> bool:
    ev = (ev or "").strip()
    if not ev or len(ev) > 100:
        return False
    words = [w for w in re.findall(r"[a-z][a-z'-]+", (target or "").lower())
             if w not in _STOP]
    if not words:
        return False
    low = ev.lower()
    return any(w not in low for w in words)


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
            if unverifiable(r.get("evidence", ""), r.get("target", "")):
                dropped.append(line)
                if len(examples) < 5:
                    examples.append((r.get("subject"), r.get("target"), r.get("evidence")))
            else:
                kept.append(line)
    total = len(kept) + len(dropped)
    print(f"rows: {total}  unverifiable: {len(dropped)}  kept: {len(kept)}")
    for s, t, e in examples:
        print(f"  {s!r} -> {t[:40]!r}\n    ev({len(e or '')}): {(e or '')[:70]!r}")
    if not apply:
        print("\ndry run - pass --apply to purge (a .bak is written first)")
        return 0
    if not dropped:
        print("nothing to purge")
        return 0
    backup = f"{PROPS}.bak.{time.strftime('%Y%m%dT%H%M%S')}"
    shutil.copy2(PROPS, backup)
    quarantine = os.path.join(ROOT, "data", "props_quarantine.jsonl")
    with open(quarantine, "a", encoding="utf-8", newline="\n") as qf:
        for line in dropped:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rec["quarantine_reason"] = "evidence_does_not_cover_target"
            rec["quarantined_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            qf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(PROPS, "w", encoding="utf-8", newline="\n") as fh:
        for line in kept:
            fh.write(line + "\n")
    print(f"quarantined {len(dropped)}; backup at {os.path.basename(backup)}")
    print(f"quarantine file: {os.path.basename(quarantine)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
