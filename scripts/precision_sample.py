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
#: NEVER used for tuning. The fixture in tests/fixtures/ is the tuned set; this
#: is the one that measures generalisation, and it must stay untouched.
HOLDOUT = [
    ("silt", "https://en.wikipedia.org/wiki/Silt"),
    ("sand", "https://en.wikipedia.org/wiki/Sand"),
    ("marsh", "https://en.wikipedia.org/wiki/Marsh"),
    ("swamp", "https://en.wikipedia.org/wiki/Swamp"),
    ("bog", "https://en.wikipedia.org/wiki/Bog"),
    ("fen", "https://en.wikipedia.org/wiki/Fen"),
    ("steppe", "https://en.wikipedia.org/wiki/Steppe"),
    ("taiga", "https://en.wikipedia.org/wiki/Taiga"),
    ("prairie", "https://en.wikipedia.org/wiki/Prairie"),
    ("rainforest", "https://en.wikipedia.org/wiki/Rainforest"),
    ("desert", "https://en.wikipedia.org/wiki/Desert"),
    ("oasis", "https://en.wikipedia.org/wiki/Oasis"),
    ("canyon", "https://en.wikipedia.org/wiki/Canyon"),
    ("mesa", "https://en.wikipedia.org/wiki/Mesa"),
    ("butte", "https://en.wikipedia.org/wiki/Butte"),
    ("aquifer", "https://en.wikipedia.org/wiki/Aquifer"),
    ("watershed", "https://en.wikipedia.org/wiki/Drainage_basin"),
    ("moraine", "https://en.wikipedia.org/wiki/Moraine"),
    ("cirque", "https://en.wikipedia.org/wiki/Cirque"),
    ("river delta", "https://en.wikipedia.org/wiki/River_delta"),
]

#: A SECOND untouched list. Used once, for a generalisation estimate, and NOT
#: tuned against -- if it is ever tuned on, a third list is needed.
HOLDOUT2 = [
    ("isthmus", "https://en.wikipedia.org/wiki/Isthmus"),
    ("peninsula", "https://en.wikipedia.org/wiki/Peninsula"),
    ("strait", "https://en.wikipedia.org/wiki/Strait"),
    ("gulf", "https://en.wikipedia.org/wiki/Gulf"),
    ("lagoon", "https://en.wikipedia.org/wiki/Lagoon"),
    ("seamount", "https://en.wikipedia.org/wiki/Seamount"),
    ("oceanic trench", "https://en.wikipedia.org/wiki/Oceanic_trench"),
    ("mid-ocean ridge", "https://en.wikipedia.org/wiki/Mid-ocean_ridge"),
    ("mudflat", "https://en.wikipedia.org/wiki/Mudflat"),
    ("playa", "https://en.wikipedia.org/wiki/Playa_(geography)"),
    ("caldera", "https://en.wikipedia.org/wiki/Caldera"),
    ("geyser", "https://en.wikipedia.org/wiki/Geyser"),
    ("floodplain", "https://en.wikipedia.org/wiki/Floodplain"),
    ("levee", "https://en.wikipedia.org/wiki/Levee"),
    ("meander", "https://en.wikipedia.org/wiki/Meander"),
]

#: A THIRD untouched list: the clean post-fix generalisation estimate.
HOLDOUT3 = [
    ("tributary", "https://en.wikipedia.org/wiki/Tributary"),
    ("gully", "https://en.wikipedia.org/wiki/Gully"),
    ("ravine", "https://en.wikipedia.org/wiki/Ravine"),
    ("bluff", "https://en.wikipedia.org/wiki/Bluff_(landform)"),
    ("escarpment", "https://en.wikipedia.org/wiki/Escarpment"),
    ("craton", "https://en.wikipedia.org/wiki/Craton"),
    ("orogeny", "https://en.wikipedia.org/wiki/Orogeny"),
    ("fault", "https://en.wikipedia.org/wiki/Fault_(geology)"),
    ("sinkhole", "https://en.wikipedia.org/wiki/Sinkhole"),
    ("waterfall", "https://en.wikipedia.org/wiki/Waterfall"),
    ("rapids", "https://en.wikipedia.org/wiki/Rapids"),
    ("shoal", "https://en.wikipedia.org/wiki/Shoal"),
]

#: A FOURTH untouched list: clean estimate AFTER the rules holdout3 exposed.
HOLDOUT4 = [
    ("cliff", "https://en.wikipedia.org/wiki/Cliff"),
    ("cove", "https://en.wikipedia.org/wiki/Cove"),
    ("inlet", "https://en.wikipedia.org/wiki/Inlet"),
    ("bayou", "https://en.wikipedia.org/wiki/Bayou"),
    ("billabong", "https://en.wikipedia.org/wiki/Billabong"),
    ("oxbow lake", "https://en.wikipedia.org/wiki/Oxbow_lake"),
    ("endorheic basin", "https://en.wikipedia.org/wiki/Endorheic_basin"),
    ("salt pan", "https://en.wikipedia.org/wiki/Salt_pan_(geology)"),
    ("tarn", "https://en.wikipedia.org/wiki/Tarn_(lake)"),
    ("moorland", "https://en.wikipedia.org/wiki/Moorland"),
    ("heath", "https://en.wikipedia.org/wiki/Heath"),
    ("badland", "https://en.wikipedia.org/wiki/Badland"),
]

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
    ap.add_argument("--holdout", action="store_true",
                    help="use the untouched holdout list instead of the tuned one")
    ap.add_argument("--holdout2", action="store_true",
                    help="use the second untouched list (generalisation estimate)")
    ap.add_argument("--holdout3", action="store_true",
                    help="use the third untouched list (clean post-fix estimate)")
    ap.add_argument("--holdout4", action="store_true",
                    help="use the fourth untouched list")
    args = ap.parse_args()

    from ravana.chat.engine import CognitiveChatEngine
    from ravana.language.learned_props import extract_sentence

    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="_prec_sample")
    eng.process_turn("hello")

    out = []
    _list = (HOLDOUT4 if args.holdout4 else
             HOLDOUT3 if args.holdout3 else
             HOLDOUT2 if args.holdout2 else
             HOLDOUT if args.holdout else ARTICLES)
    for topic, url in _list:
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
