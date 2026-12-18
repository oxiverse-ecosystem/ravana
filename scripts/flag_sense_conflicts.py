"""Flag existing is_a rows that look like a contaminating minority sense.

A subject with two or more established hypernyms that shares NO content word with
a newly stored one is usually contamination rather than polysemy (measured: rain
had "kind of precipitation" and then acquired "leading all-in-one financial
health platform" from a snippet about a fintech company called Rain).

Existing rows cannot heal on their own, so this pass flags them: the row is
tombstoned and re-added with `conflicts_with`, which the composer refuses to
speak while keeping the history.

    uv run python scripts/flag_sense_conflicts.py [--apply]
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, "ravana/src")

FILES = ["data/props.jsonl", "data/props_learned.jsonl", "data/props_dep.jsonl"]


def toks(t):
    return set(re.findall(r"[a-z]{3,}", (t or "").lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    by_subj = defaultdict(list)
    for path in FILES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("retracted") or e.get("relation") != "is_a":
                    continue
                s = (e.get("subject") or "").strip().lower()
                t = (e.get("target") or "").strip().lower()
                if s and t:
                    by_subj[s].append((path, e, t))

    flagged = []
    for s, rows in by_subj.items():
        if len(rows) < 3:
            continue
        # A target is a minority sense when it shares no token with the OTHER
        # targets and at least two others agree with each other.
        counts = defaultdict(int)
        for _p, _e, t in rows:
            for w in toks(t):
                counts[w] += 1
        for path, e, t in rows:
            support = max((counts[w] for w in toks(t)), default=0)
            if not toks(t) or support <= 1:
                flagged.append((path, e))

    uniq = {}
    for path, e in flagged:
        uniq[(path, e.get("subject"), e.get("target"))] = (path, e)
    print(f"is_a subjects={len(by_subj)} minority_rows={len(uniq)} apply={args.apply}")
    for (path, s, t), _ in list(uniq.items())[:10]:
        print(f"  {s[:20]:22} -> {(t or '')[:44]}")

    if not args.apply or not uniq:
        return
    by_file = defaultdict(list)
    for path, e in uniq.values():
        by_file[path].append(e)
    n = 0
    for path, items in by_file.items():
        with open(path, "a", encoding="utf-8") as fh:
            for e in items:
                tomb = dict(e)
                tomb["retracted"] = True
                tomb["retraction_reason"] = "flagged as minority sense"
                fh.write(json.dumps(tomb) + "\n")
                row = {k: v for k, v in e.items() if k != "retracted"}
                row["conflicts_with"] = ["minority-sense"]
                fh.write(json.dumps(row) + "\n")
                n += 1
    print(f"flagged {n} rows")


main()
