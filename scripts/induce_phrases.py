"""S4: mine enumeration and paraphrase templates from the corpus.

The measured loss this targets: list-shaped LoCoMo golds score **0.000 exact**
(`boardgames, volunteering at pet shelter, wine tasting, growing flowers`) because a
span extractor that takes the tokens after the first verb cannot emit a coordinate list.
Composition was blocked by production, not by selection.

So: learn, from 50M tokens of plain-register text, the surface patterns a writer uses to
enumerate a set and to introduce a name. Each hit teaches (a) the marker that introduces
a set, (b) the separator convention, (c) how many items a list typically has.

Output `weights/phrase_templates.json`:
    {"enumerators": {"such as": 1234, "including": 900, ...},
     "seps": {", and": 8000, ",": 50000, "; ": 400},
     "list_len": {"2": ..., "3": ...},
     "manifest": sha256}

Read at answer time as a PRODUCTION rule (not a ranking tweak): when a question asks for
a set and the evidence sentence carries an enumerator, emit the enumerated list rather
than one filler.

Usage:
    uv run python scripts/induce_phrases.py --corpus data/corpora/simplewiki.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ENUMERATORS = ["such as", "including", "includes", "consists of", "is made up of",
               "comprises", "for example", "e.g.", "among others", "ranging from",
               "everything from", "like", "namely", "in particular"]
SEPS = [", and ", ", or ", ", ", "; ", " and ", " or ", " / "]


def iter_texts(path: str, limit: int):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                return
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    yield (json.loads(line).get("text") or "")
                    continue
                except Exception:
                    continue
            yield line


_WN = None


def _is_verb(w: str) -> bool:
    global _WN
    if _WN is None:
        from nltk.corpus import wordnet
        _WN = wordnet
    try:
        return bool(_WN.synsets(w, pos="v"))
    except Exception:
        return False


def _np_ok(item: str) -> bool:
    """An enumerated ITEM is a short noun phrase.

    The first version split on any separator, so `including the Military Tattoo at
    Edinburgh Castle, takes place through most of August` produced an item that is
    half a clause. A list item is <= 6 words and carries no finite verb.
    """
    ws = item.split()
    if not (1 <= len(ws) <= 6):
        return False
    return not any(w.isalpha() and _is_verb(w) for w in ws[1:])


def split_list(seg: str):
    """Split a coordinate NP list into items, requiring >=2 well-formed items."""
    seg = seg.strip().rstrip(".")
    if len(seg.split()) > 40:
        seg = " ".join(seg.split()[:40])
    for sep in SEPS:
        if sep in seg:
            items = [x.strip(" .;") for x in seg.split(sep) if x.strip(" .;")]
            if 2 <= len(items) <= 8 and all(_np_ok(i) for i in items):
                return items, sep
    return [], ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "phrase_templates.json"))
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()

    enum = Counter()
    seps = Counter()
    lens = Counter()
    examples = []
    sentences = 0
    for path in args.corpus:
        for text in iter_texts(path, 0):
            for sent in re.split(r"(?<=[.!?])\s+", text):
                if len(sent.split()) < 6:
                    continue
                sentences += 1
                low = sent.lower()
                for marker in ENUMERATORS:
                    pos = low.find(marker + " ")
                    if pos < 0:
                        continue
                    seg = sent[pos + len(marker) + 1:]
                    items, sep = split_list(seg)
                    if items:
                        enum[marker] += 1
                        seps[sep] += 1
                        lens[str(len(items))] += 1
                        if len(examples) < args.samples:
                            examples.append({"marker": marker, "items": items,
                                             "sentence": sent[:160]})
                    break
                # bare coordinate lists: "A, B, and C" with no marker
                m = re.search(r"((?:[\w'’-]+ ){0,3}[\w'’-]+, [\w'’-]+, and [^.]{3,60})", sent)
                if m:
                    items, sep = split_list(m.group(1))
                    if items:
                        seps["bare,"] += 1
                        lens[str(len(items))] += 1

    inv = {"sentences": sentences,
           "enumerators": dict(enum.most_common()),
           "seps": dict(seps.most_common()),
           "list_len": dict(lens.most_common()),
           "examples": examples}
    blob = json.dumps({k: v for k, v in inv.items() if k != "examples"}, sort_keys=True)
    inv["manifest"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(inv, fh, sort_keys=True, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, args.out)
    print(f"sentences     : {sentences:,}")
    print(f"enumerators   : {len(enum)} kinds, {sum(enum.values()):,} hits")
    for k, v in enum.most_common(6):
        print(f"  {k:16s} {v:,}")
    print(f"separators    : {dict(seps.most_common(4))}")
    print(f"list lengths  : {dict(lens.most_common(4))}")
    print(f"manifest      : {inv['manifest']}")
    print(f"written       : {args.out}")
    for ex in examples[:3]:
        print("  [%s] %s" % (ex["marker"], ex["items"]))


if __name__ == "__main__":
    main()
