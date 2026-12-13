#!/usr/bin/env python3
"""Harvest structured infobox facts for entities the store already knows about.

Why this exists
---------------
Measured defect: "what is the capital of peru" recited Peru's definition, because the
prose store had no capital relation for it. The fix on the chat side (attribute binding)
could then only fail closed -- honest, but not an answer.

Prose is the wrong source for attributes. Measured on the same store: at most 2-3 facts
per article are about the article's own subject, and they are all `is_a`. An infobox holds
~75 fields, and after fixing two parser defects (top-level pipe splitting, and a brace
counter that over-counted `}}}}` so the block truncated at `native_name`) the Peru article
yields `capital = Lima` directly.

The subject set is DERIVED, not authored: entities whose stored `is_a` target says they are
a country/state/nation. Nothing here types "Peru" by hand.

Usage:
    python scripts/learn_infobox_facts.py --want 40
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "ravana", "src"))

from ravana.language.infobox import fetch_infobox  # noqa: E402

STORE = os.path.join(PROJ, "data", "props_dep.jsonl")
OUT = os.path.join(PROJ, "data", "infobox_facts.jsonl")

# Fields worth keeping for language use. The rest of an infobox (flag filenames, seal
# descriptions, coordinates) is metadata, not knowledge about the entity.
WANTED = {
    "capital", "currency", "official_languages", "languages", "government",
    "demonym", "religion", "area_km2", "population_estimate", "population_census",
    "gini", "hdi", "drives_on", "calling_code", "largest_city", "anthem",
    "national_motto", "founded", "independence", "time_zone", "region",
    "continent", "leader_name", "leader_title", "seats", "federal_city",
}

# Marker phrases in an `is_a` target that identify a polity without a hand-written list of
# country names: the store's own text classifies the entity.
POLITY_HINTS = ("country", "sovereign state", "nation", "republic", "kingdom",
                "state in", "federal state", "island country", "territory")


def store_rows():
    rows = []
    with open(STORE, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def polity_subjects(rows):
    subs = {}
    for r in rows:
        if (r.get("relation") or "") != "is_a":
            continue
        target = (r.get("target") or "").lower()
        if any(h in target for h in POLITY_HINTS):
            s = (r.get("subject") or "").strip()
            if s and " " not in s:          # single-token entities fetch reliably
                subs.setdefault(s.lower(), s)
    return subs


def existing():
    done = set()
    if not os.path.exists(OUT):
        return done, []
    rows = []
    with open(OUT, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            rows.append(r)
            done.add(((r.get("subject") or "").lower(), r.get("relation")))
    return done, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=40)
    ap.add_argument("--sleep", type=float, default=3.0)
    args = ap.parse_args()

    rows = store_rows()
    subjects = polity_subjects(rows)
    have, kept = existing()
    targets = [s for k, s in sorted(subjects.items()) if (k, "capital") not in have]
    print(json.dumps({"polities_in_store": len(subjects),
                      "already_harvested": len({k for k, _ in have}),
                      "queue": len(targets)}))

    written = 0
    tries = 0
    misses = 0
    for subj in targets:
        if written >= args.want:
            break
        tries += 1
        try:
            facts = fetch_infobox(subj)
        except Exception as e:
            misses += 1
            time.sleep(args.sleep * 3)
            continue
        if not facts:
            misses += 1
            time.sleep(args.sleep)
            continue
        got = 0
        for rel, val in facts:
            if rel not in WANTED:
                continue
            if not val or len(val.split()) > 6:
                continue
            kept.append({"subject": subj.lower(), "relation": rel,
                         "target": val.lower(), "pattern": "infobox",
                         "evidence": "infobox: %s = %s" % (rel, val)})
            got += 1
        if got:
            written += 1
        time.sleep(args.sleep)
        if tries % 5 == 0:
            print(json.dumps({"tried": tries, "entities": written, "rows": len(kept)}))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    seen = set()
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in kept:
            key = (r["subject"], r["relation"], r["target"])
            if key in seen:
                continue
            seen.add(key)
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({"entities": written, "tried": tries, "misses": misses,
                      "rows": len(seen), "out": OUT}))


if __name__ == "__main__":
    main()
