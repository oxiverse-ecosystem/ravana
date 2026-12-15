"""Withdraw definitions whose text never names their own concept.

Measured: "what is marl?" answered "a Jamaican reggae singer, songwriter, and
guitarist" because the fetched page was about Bob MARLEY -- the concept matched as
a PREFIX of a longer name. The write path now requires a whole-word occurrence,
but rows written before that gate exist, and a store that keeps serving them will
keep answering wrongly no matter what the writer learns.

Appends `retract` events; nothing is deleted.

    uv run python scripts/retract_unanchored_definitions.py           # dry run
    uv run python scripts/retract_unanchored_definitions.py --apply
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, "ravana/src")

STORE = "data/definitions.jsonl"


def prefix_collision(concept: str, text: str) -> bool:
    """Concept appears ONLY inside a longer word (marl <- "Marley").

    NOT "does not name the concept": a subject-stripped definition
    ("cat -> the only domesticated species of the family Felidae") is true and
    must be kept. Only a prefix collision proves the page was about another word.
    """
    c = (concept or "").strip().lower()
    if not c or not text or " " in c:
        return False
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    if c in words or (c + "s") in words or (c + "es") in words:
        return False
    return any(w.startswith(c) and len(w) > len(c) for w in words)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--file", default=STORE)
    ap.add_argument("--show", default="")
    ap.add_argument("--retract-concept", default="",
                    help="withdraw every candidate for ONE concept (an explicit, "
                         "documented decision -- bulk repair is unsafe here)")
    args = ap.parse_args()

    if not os.path.exists(args.file):
        print(f"no such file: {args.file}")
        return 1

    # concept -> latest candidate text per slug, honouring existing retractions
    cands: dict[str, dict[str, dict]] = {}
    with open(args.file, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            c = (rec.get("concept") or "").strip().lower()
            if not c:
                continue
            slug = rec.get("slug") or ""
            slot = cands.setdefault(c, {})
            if rec.get("event") == "retract":
                if slug in slot:
                    slot[slug]["retracted"] = True
                continue
            slot.setdefault(slug, {"text": rec.get("text") or "",
                                   "retracted": bool(rec.get("retracted"))})

    if args.retract_concept:
        c = args.retract_concept.strip().lower()
        targets = [(c, slug, v.get("text")) for slug, v in cands.get(c, {}).items()
                   if not v.get("retracted")]
        if not targets:
            print(f"no live candidates for {c!r}")
            return 0
        for _c, slug, text in targets:
            print(f"  withdraw {c} {slug[:12]}: {(text or '')[:60]}")
        if args.apply:
            with open(args.file, "a", encoding="utf-8") as fh:
                for _c, slug, _t in targets:
                    fh.write(json.dumps({"concept": c, "event": "retract",
                                         "slug": slug}) + "\n")
            print(f"appended {len(targets)} retract events for {c!r}")
        else:
            print("(dry run -- pass --apply)")
        return 0

    doomed = []
    for c, slots in cands.items():
        for slug, v in slots.items():
            if v.get("retracted"):
                continue
            if prefix_collision(c, v.get("text")):
                doomed.append((c, slug, v.get("text")))

    print(f"concepts: {len(cands)}")
    print(f"definitions whose concept appears only inside a longer word: {len(doomed)}")
    for c, slug, text in doomed[:15]:
        print(f"  {c:20} {slug[:12]:14} {(text or '')[:60]}")
    if args.show:
        for c, slug, text in doomed:
            if c == args.show.lower():
                print(f"  MATCH {c}: {text}")

    if args.apply and doomed:
        with open(args.file, "a", encoding="utf-8") as fh:
            for c, slug, _text in doomed:
                fh.write(json.dumps({"concept": c, "event": "retract",
                                     "slug": slug}) + "\n")
        print(f"appended {len(doomed)} retract events")
    elif doomed:
        print("(dry run -- pass --apply)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
