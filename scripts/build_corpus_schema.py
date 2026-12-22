"""Build data/corpus_schema.json from the corpora on disk. Offline; no network.

Usage:
  python scripts/build_corpus_schema.py --out data/corpus_schema.json [--max-sentences N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))

from ravana.chat.corpus_schema import CorpusSchema  # noqa: E402


def _iter_corpus(sent_cap: int, stride: int = 1):
    """Yield article texts, taking every `stride`-th article.

    The file is alphabetical, so reading the first N articles gives a geographic-biased sample
    (measured: `activity` paired with `province`, `municipality`, never `hiking`). Striding across the
    whole file is the cheap correction.
    """
    seen = 0
    wiki = os.path.join(ROOT, "data", "corpora", "simplewiki.jsonl")
    if os.path.exists(wiki):
        with open(wiki, encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if stride > 1 and i % stride:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                text = rec.get("text") or ""
                if not text:
                    continue
                yield text
                seen += 1
                if seen >= sent_cap:
                    return
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "corpora", "gutenberg", "*.txt"))):
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if len(line) > 40:
                    yield line
                    seen += 1
                    if seen >= sent_cap:
                        return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "corpus_schema.json"))
    ap.add_argument("--max-docs", type=int, default=60_000)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-sentences", type=int, default=400_000)
    args = ap.parse_args()

    sch = CorpusSchema()
    docs = 0
    for text in _iter_corpus(args.max_docs, args.stride):
        sch.observe(text)
        docs += 1
        if sch.sentences_seen >= args.max_sentences:
            break
        if docs % 10_000 == 0:
            print(f"[schema] docs={docs} sentences={sch.sentences_seen} frames={len(sch.pairs)}",
                  flush=True)
    sch.save(args.out)
    size = os.path.getsize(args.out) / 1e6
    print(f"[schema] sentences={sch.sentences_seen} frames={len(sch.pairs)} "
          f"values={len(sch.value_count)} pairs_written={size:.1f}MB -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
