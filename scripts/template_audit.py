"""Inventory authored prose: which strings are TEMPLATES, and how big each class is.

Run from the repo root:  uv run python scripts/template_audit.py [--json]

The question this answers is the one the dehardcoding doctrine poses: *can the
system change this string by itself, through experience?* If no, it is authored
prose and belongs in the inventory.

Classes
-------
reply_prose    a sentence the system can SAY (>=4 words, contains a space, has a
               verb-like token or ends in sentence punctuation). This is the
               template class: if it appears in an answer, the answer is authored.
question_tpl   a sentence with '?' -- a generated question (curiosity prompts).
slot_tpl       authored prose containing {slots} -- a fill-in-the-blank sentence.
short_token    <=3 words: closed-class/structural vocabulary, allowed by doctrine
               (schema markers, relation names, connectives).
data_string    a literal that reads as data (identifiers, URLs, regexes).

Anything in reply_prose/question_tpl/slot_tpl must name the measured defect it
prevents, or be removed.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import sys

SRC_DIRS = ["ravana/src/ravana/chat", "ravana/src/ravana/language",
            "ravana-v2/src", "ravana_ml/src"]

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")
_DATAISH = re.compile(r"^(?:https?://|/|[a-z_]+\.py$|[A-Za-z0-9_]+$)")


def _looks_like_prose(s: str) -> bool:
    if len(s) < 16 or len(s) > 400:
        return False
    if s.count(" ") < 2:
        return False
    if "\\b" in s or "\\s" in s or s.startswith("("):  # regex / code fragment
        return False
    if "=" in s and " " not in s.replace("=", " "):
        return False
    words = _WORD.findall(s)
    return len(words) >= 4


def _classify(s: str) -> str:
    if "{" in s and "}" in s and _looks_like_prose(s.replace("{", "").replace("}", "")):
        return "slot_tpl"
    if s.rstrip().endswith("?") and _looks_like_prose(s):
        return "question_tpl"
    if _looks_like_prose(s):
        return "reply_prose"
    if len(_WORD.findall(s)) <= 3:
        return "short_token"
    return "data_string"


def scan(root: str):
    counts: collections.Counter = collections.Counter()
    per_file: dict[str, collections.Counter] = {}
    examples: dict[str, list[str]] = collections.defaultdict(list)
    for rel in SRC_DIRS:
        base = os.path.join(root, rel)
        for dirpath, _dirs, files in os.walk(base):
            if "__pycache__" in dirpath:
                continue
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                try:
                    tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
                except SyntaxError:
                    continue
                local: collections.Counter = collections.Counter()
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                        continue
                    s = node.value
                    if not s.strip():
                        continue
                    cls = _classify(s)
                    counts[cls] += 1
                    local[cls] += 1
                    if cls in ("reply_prose", "question_tpl", "slot_tpl"):
                        if len(examples[cls]) < 400:
                            examples[cls].append(f"{os.path.relpath(path, root)}: {s[:110]}")
                if local:
                    per_file[os.path.relpath(path, root)] = local
    return counts, per_file, examples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--show", default="", help="class to list examples for")
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    counts, per_file, examples = scan(root)
    if args.json:
        print(json.dumps({"counts": dict(counts), "examples": examples}, indent=2)[:60000])
        return 0
    print("CLASS TOTALS")
    for k, v in counts.most_common():
        print(f"  {k:12s} {v:6d}")
    prose = sum(counts[k] for k in ("reply_prose", "question_tpl", "slot_tpl"))
    total = sum(counts.values())
    print(f"\n  authored prose: {prose}/{total} literals = "
          f"{100.0 * prose / max(1, total):.1f}%")
    ranked = sorted(per_file.items(),
                    key=lambda kv: -sum(v for k, v in kv[1].items()
                                        if k in ("reply_prose", "question_tpl", "slot_tpl")))
    print(f"\nWORST FILES (authored prose literals)")
    for path, c in ranked[:args.top]:
        p = sum(v for k, v in c.items() if k in ("reply_prose", "question_tpl", "slot_tpl"))
        if not p:
            continue
        print(f"  {p:5d}  {path}  {dict(c)}")
    if args.show:
        print(f"\nEXAMPLES ({args.show})")
        for e in examples.get(args.show, [])[:40]:
            print("  -", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
