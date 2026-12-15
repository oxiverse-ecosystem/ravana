"""Repair truncated evidence by finding the original sentence in the local corpus.

Rows written before the evidence length was raised to 300 chars keep a 120-char
prefix, which the read-time gates cannot judge (the target often sat past the
cut). The corpus the rows were extracted from is still on disk
(data/corpora/*.txt), so for each truncated row we look for a sentence that
contains BOTH the subject and the target and store that sentence as evidence.

Writes a REPAIRED COPY to data/props_evidence_repaired.jsonl — the originals are
never modified, so this can be measured and discarded.

Run: uv run python scripts/repair_evidence.py [--limit N]
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ("props.jsonl", "props_dep.jsonl", "props_learned.jsonl")
CORPORA = (
    "data/corpora/wikipedia_descriptions.txt",
    "data/corpora/grounded_descriptions.txt",
    "data/corpora/gutenberg_descriptions.txt",
)
OUT = "data/props_evidence_repaired.jsonl"


def norm(t):
    t = (t or "").strip().lower()
    t = re.sub(r"^(?:the|a|an)\s+", "", t)
    return re.sub(r"\s+", " ", t)


def build_index():
    """subject-head -> [sentences] from the local corpora."""
    idx = {}
    for rel in CORPORA:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8", errors="replace"):
            for sent in re.split(r"(?<=[.!?])\s+", line):
                s = sent.strip()
                if len(s) < 25 or len(s) > 400:
                    continue
                head = norm(s.split()[0] if s.split() else "")
                if not head:
                    continue
                idx.setdefault(head, []).append(s)
                # also index on the first two words ("green infrastructure")
                words = s.split()
                if len(words) > 1:
                    idx.setdefault(norm(" ".join(words[:2])), []).append(s)
    return idx


def main():
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    rows = []
    for f in FILES:
        p = os.path.join(ROOT, "data", f)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            try:
                e = json.loads(line)
            except Exception:
                continue
            e["_file"] = f
            rows.append(e)
    truncated = [r for r in rows if len((r.get("evidence") or "")) >= 118]
    print(f"rows {len(rows)}; truncated evidence {len(truncated)}")
    if limit:
        truncated = truncated[:limit]
    idx = build_index()
    print(f"corpus index keys {len(idx)}")
    repaired = 0
    out = []
    for e in truncated:
        subj = norm(e.get("subject"))
        tgt = norm(e.get("target"))
        head = subj.split()[0] if subj else ""
        cands = idx.get(subj) or idx.get(head) or []
        found = ""
        for s in cands:
            low = s.lower()
            if subj and subj not in low:
                continue
            if tgt and tgt not in low:
                continue
            found = s
            break
        if found:
            e = dict(e)
            e["evidence"] = found[:300]
            repaired += 1
        out.append(e)
    print(f"repaired {repaired}/{len(truncated)} "
          f"({repaired/max(len(truncated),1):.0%})")
    p = os.path.join(ROOT, OUT)
    with open(p, "w", encoding="utf-8") as fh:
        for e in out:
            fh.write(json.dumps({k: v for k, v in e.items() if k != "_file"}) + "\n")
    print("wrote", OUT, len(out), "rows")


if __name__ == "__main__":
    main()
