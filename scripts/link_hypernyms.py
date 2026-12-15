"""Link hypernym phrases to the concept nodes that already exist.

Measured structure of the store:
    16,843 is_a rows   |   2,121 concept nodes
    target IS a node          23.2%
    target's HEAD is a node   50.2%

So half the hypernym edges point at a PHRASE ("tall perennial plant") that owns
no rows of its own. Nothing can be inherited through such an edge, which is why
relation reasoning is vacuous in RAVANA: the hierarchy exists only as text.

This pass adds a `subclass_of` edge from the subject to the existing node named
by the hypernym's HEAD ("tall perennial plant" -> plant). It never rewrites the
original row: the phrasing stays for rendering, the edge exists for inference.
Facts are added, not replaced.

    uv run python scripts/link_hypernyms.py [--apply]
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, "ravana/src")

FILES = ["data/props.jsonl", "data/props_learned.jsonl", "data/props_dep.jsonl"]
FUNC = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for",
        "with", "that", "which", "is", "are", "as", "by", "from"}


def head_token(phrase: str) -> str:
    toks = [w for w in re.findall(r"[a-z][a-z'\-]+", (phrase or "").lower())
            if w not in FUNC and len(w) > 2]
    return toks[-1] if toks else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    subjects = set()
    rows = []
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
                s = (e.get("subject") or "").strip().lower()
                if s:
                    subjects.add(s)
                rows.append((path, e))

    # singular/plural tolerant node set
    def known(tok: str) -> bool:
        for cand in (tok, tok + "s", tok.rstrip("s")):
            if cand in subjects:
                return True
        return False

    add = defaultdict(list)
    already = 0
    for path, e in rows:
        if e.get("relation") != "is_a":
            continue
        s = (e.get("subject") or "").strip().lower()
        t = (e.get("target") or "").strip().lower()
        if not s or not t or t in subjects:
            continue
        h = head_token(t)
        if not h or h == s or not known(h):
            continue
        add[path].append({"subject": s, "relation": "subclass_of", "target": h,
                          "evidence": (e.get("evidence") or "")[:300],
                          "source": (e.get("source") or "") + "+linked"})

    flat = [r for path, items in add.items() for r in items]
    uniq = {(r["subject"], r["target"]) for r in flat}
    print(f"subjects={len(subjects)} rows={len(rows)} "
          f"link_edges={len(flat)} unique={len(uniq)} apply={args.apply}")
    for r in flat[:8]:
        print(f"  {r['subject'][:18]:20} subclass_of {r['target']}")

    if not args.apply or not flat:
        return
    import datetime
    import shutil
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    bdir = os.path.join("data", f"backup_{stamp}")
    os.makedirs(bdir, exist_ok=True)
    for path in FILES:
        if os.path.exists(path):
            shutil.copy2(path, os.path.join(bdir, os.path.basename(path)))
    print(f"backup -> {bdir}")

    seen = set()
    for path, items in add.items():
        with open(path, "a", encoding="utf-8") as fh:
            for r in items:
                k = (r["subject"], r["target"])
                if k in seen:
                    continue
                seen.add(k)
                fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(seen)} subclass_of edges")


main()
