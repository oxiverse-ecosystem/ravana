"""Collect a held-out PRECISION sample from live pages.

The 60-sentence gold set (`extraction_score.py`) measures coverage on clean
sentences; it says nothing about what the system stores from a real page. This
script runs the same admission path the learner uses over a fixed list of
articles and prints, per admitted sentence, the rows it would store. The output
is judged by hand once and frozen into
`tests/fixtures/extraction_precision.jsonl`, so precision becomes a number
instead of an impression.

    uv run python scripts/precision_sample.py            # print, for judging
    uv run python scripts/precision_sample.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "ravana-v2/src")
sys.path.insert(0, "ravana/src")
sys.path.insert(0, "ravana_ml/src")

#: Frozen list: the sample must not change when the web does.
ARTICLES = [
    ("osmium", "https://en.wikipedia.org/wiki/Osmium"),
    ("bee", "https://en.wikipedia.org/wiki/Bee"),
    ("estuary", "https://en.wikipedia.org/wiki/Estuary"),
    ("loess", "https://en.wikipedia.org/wiki/Loess"),
    ("glacier", "https://en.wikipedia.org/wiki/Glacier"),
    ("lichen", "https://en.wikipedia.org/wiki/Lichen"),
    ("basalt", "https://en.wikipedia.org/wiki/Basalt"),
    ("monsoon", "https://en.wikipedia.org/wiki/Monsoon"),
    ("savanna", "https://en.wikipedia.org/wiki/Savanna"),
    ("tundra", "https://en.wikipedia.org/wiki/Tundra"),
    ("coral reef", "https://en.wikipedia.org/wiki/Coral_reef"),
    ("soil", "https://en.wikipedia.org/wiki/Soil"),
    ("fog", "https://en.wikipedia.org/wiki/Fog"),
    ("volcano", "https://en.wikipedia.org/wiki/Volcano"),
    ("river", "https://en.wikipedia.org/wiki/River"),
    ("permafrost", "https://en.wikipedia.org/wiki/Permafrost"),
]


class _Recording:
    """Stand-in for the proposition store: records what WOULD be written."""

    def __init__(self):
        self.sentences = []

    def add_sentence(self, text, source="chat", pos_map=None):
        self.sentences.append(text)
        return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from ravana.chat.engine import CognitiveChatEngine
    from ravana.language.learned_props import extract_sentence

    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="_prec_sample")
    eng.process_turn("hello")

    out = []
    for topic, url in ARTICLES:
        rec = _Recording()
        eng._learned_props = rec
        text = eng._fetch_article_text(url, timeout=10) or ""
        if not text:
            print(f"# {topic}: fetch failed", file=sys.stderr)
            continue
        eng._learn_propositions_from_text(
            text, url, topic=f"{topic} definition meaning explained")
        for sent in rec.sentences:
            out.append({"topic": topic, "sentence": sent,
                        "rows": [list(r) for r in extract_sentence(sent)]})
        if args.limit and len(out) >= args.limit:
            break

    for item in out:
        print(f"[{item['topic']}] {item['sentence']}")
        for s, r, t in item["rows"]:
            print(f"    -> {s} | {r} | {t}")
    print(f"\n{len(out)} admitted sentences, "
          f"{sum(len(i['rows']) for i in out)} rows")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
