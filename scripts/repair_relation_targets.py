"""Repair stale relation targets (dry-run by default; --apply to write).

A row's `evidence` is the sentence it came from. Re-extracting with the CURRENT
extractor shows whether the stored target still matches what the extractor would
produce. Rows ingested before a fix (`is_a` direction inverted for clause
definitions; head-noun split changes) keep asserting the old, wrong target --
they do not self-heal, because `add()` only skips keys it has already seen.

Rows whose evidence is the reconstructed clause ("subject is_a target") carry no
original text and are skipped.

Writes a tombstone (`retracted: true`) for the stale row and appends the
corrected one, which is exactly the retraction path LearnedProps already
honours at load.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, "ravana/src")
from ravana.language.learned_props import clause_predicate, extract  # noqa: E402

FILES = ["data/props.jsonl", "data/props_learned.jsonl", "data/props_dep.jsonl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--inverted", action="store_true",
                    help="only rows whose is_a target is the clause PREDICATE "
                         "instead of its subject NP (the inversion class)")
    ap.add_argument("--clause-only", action="store_true",
                    help="only rows whose evidence is a clause about another "
                         "subject (the inverted is_a direction class)")
    args = ap.parse_args()

    stale = []
    checked = 0
    for path in FILES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("retracted"):
                    continue
                ev = (e.get("evidence") or "").strip()
                subj = (e.get("subject") or "").strip()
                rel = (e.get("relation") or "").strip()
                tgt = (e.get("target") or "").strip()
                if not ev or not subj or not rel or not tgt:
                    continue
                if ev.lower().startswith(f"{subj} {rel} ".lower()):
                    continue          # reconstructed evidence, no original text
                checked += 1
                _cp = clause_predicate(ev, subj)
                if args.clause_only and not _cp:
                    continue
                if args.inverted:
                    # Inverted rows look like: evidence "A X is a Y ..." stored
                    # as is_a "Y" -- i.e. the target is a prefix of the clause's
                    # PREDICATE, while the correct target is the clause's NP.
                    _m = re.search(r"\b(?:is|are|was|were)\s+(.+)$", ev, re.I)
                    _pred = _m.group(1).strip() if _m else ""
                    _is_inverted = bool(
                        _cp and _pred and _pred.lower().startswith(tgt.lower())
                        and not _cp.lower().endswith(tgt.lower()))
                    if not _is_inverted:
                        continue
                definition = _cp or ev
                pairs = extract(subj, definition)
                now = {t for (r, t) in pairs if r == rel}
                if now and tgt.lower() not in {t.lower() for t in now}:
                    stale.append((path, e, sorted(now)))

    print(f"checked={checked} stale={len(stale)} apply={args.apply}")
    for path, e, now in stale[:12]:
        print("  %-10s %-18s %-16s -> %s" % (
            e.get("subject", "")[:10], e.get("target", "")[:16],
            e.get("relation", "")[:12], now[:2]))
    if not args.apply or not stale:
        return

    by_file = {}
    for path, e, now in stale:
        by_file.setdefault(path, []).append((e, now))
    for path, items in by_file.items():
        with open(path, "a", encoding="utf-8") as fh:
            for e, now in items:
                tomb = dict(e)
                tomb["retracted"] = True
                fh.write(json.dumps(tomb) + "\n")
                for t in now:
                    row = {k: v for k, v in e.items() if k != "retracted"}
                    row["target"] = t
                    row["source"] = (e.get("source") or "repair") + "+repair"
                    fh.write(json.dumps(row) + "\n")
    print(f"applied: {len(stale)} rows retracted+rewritten")


main()
