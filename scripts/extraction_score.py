"""Score the sentence->proposition extractor against a gold set.

Phase 6a of docs/PHASE_PLAN_TRUE_RAVANA.md. The bottleneck measured in the last
three bursts: "Osmium has the highest density of any stable element" passes every
admission gate and stores NOTHING, because `extract_sentence` does not parse
verbal shapes. Copular "X is a Y" works; has/causes/grows/lives/used-for return
[] or invent a relation.

Each gold item is (sentence, expected_relation, expected_target_substring). The
target check is a substring test on purpose: the exact phrasing of an object is
a surface decision, the relation and the referent are the claim.

    uv run python scripts/extraction_score.py           # table + summary
    uv run python scripts/extraction_score.py --json    # machine readable
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "ravana/src")

# (sentence, relation, target substring, category)
GOLD = [
    # ── copula: identity ────────────────────────────────────────────────
    ("Osmium is a hard, brittle, bluish-white transition metal.", "is_a", "transition metal", "identity"),
    ("Loess is a clastic, predominantly silt-sized sediment.", "is_a", "sediment", "identity"),
    ("Plateaus are elevated flat areas of land.", "is_a", "flat areas", "identity"),
    ("Frogs are amphibians.", "is_a", "amphibians", "identity"),
    ("Mammals are warm-blooded animals.", "is_a", "animals", "identity"),
    ("A tributary is a stream that flows into a larger river.", "is_a", "stream", "identity"),
    ("A kilometer is a unit of length.", "is_a", "unit", "identity"),
    ("An estuary is a partially enclosed coastal body of brackish water.", "is_a", "coastal body", "identity"),

    # ── possession / composition ────────────────────────────────────────
    ("Octopuses have three hearts.", "has_part", "three hearts", "possession"),
    ("A spider has eight legs.", "has_part", "eight legs", "possession"),
    ("Mars has two moons.", "has_part", "two moons", "possession"),
    ("Insects have six legs.", "has_part", "six legs", "possession"),
    ("Granite contains quartz and feldspar.", "has_part", "quartz", "possession"),
    ("Estuaries contain brackish water.", "has_part", "brackish water", "possession"),
    ("A seed contains an embryo.", "has_part", "embryo", "possession"),
    ("Ice is made of water molecules.", "made_of", "water", "composition"),
    ("Basalt is formed from rapid cooling of lava.", "made_of", "lava", "composition"),
    ("Loess is formed by the accumulation of wind-blown dust.", "made_of", "dust", "composition"),

    # ── property (gradable / superlative) ──────────────────────────────
    ("Osmium has the highest density of any stable element.", "has_property", "density", "property"),
    ("The Pacific is the largest ocean.", "has_property", "ocean", "property"),
    ("Mercury is the smallest planet.", "has_property", "planet", "property"),

    # ── causation / production ─────────────────────────────────────────
    ("A monsoon causes heavy rainfall.", "causes", "rainfall", "causation"),
    ("Photosynthesis produces oxygen.", "causes", "oxygen", "causation"),
    ("Lightning causes thunder.", "causes", "thunder", "causation"),

    # ── use ────────────────────────────────────────────────────────────
    ("Osmium is used in fountain pen nibs and electrical contacts.", "used_for", "pen nibs", "use"),
    ("Copper is used for electrical wiring.", "used_for", "wiring", "use"),

    # ── location / habitat ─────────────────────────────────────────────
    ("The Sahara is located in northern Africa.", "located_in", "africa", "location"),
    ("Tundra is found near the poles.", "located_in", "poles", "location"),
    ("Lichen grows on rocks.", "grows_in", "rocks", "location"),
    ("Mushrooms grow in damp places.", "grows_in", "damp places", "location"),
    ("Fish live in water.", "lives_in", "water", "location"),

    # ── open-vocabulary verbs (SVO fallback; the Cognition/perception case) ──
    ("Bees pollinate flowers.", "pollinate", "flowers", "verb"),
    ("Plants absorb carbon dioxide from the air.", "absorb", "carbon dioxide", "verb"),
    ("Trees absorb water through their roots.", "absorb", "water", "verb"),
    ("Copper conducts electricity.", "conduct", "electricity", "verb"),
    ("Predators eat prey.", "eat", "prey", "verb"),
    ("The heart pumps blood.", "pump", "blood", "verb"),
    ("Plants need sunlight.", "need", "sunlight", "verb"),
    ("Birds migrate south in winter.", "migrate", "south", "verb"),
    ("Volcanoes erupt lava.", "erupt", "lava", "verb"),
    ("Iron reacts with oxygen.", "react_with", "oxygen", "verb"),
    ("The moon orbits the earth.", "orbit", "earth", "verb"),
    ("Coral reefs support many species.", "support", "species", "verb"),
    ("Wind erodes rock.", "erode", "rock", "verb"),
    ("Bacteria decompose organic matter.", "decompose", "organic matter", "verb"),
    ("Chlorophyll absorbs red light.", "absorb", "red light", "verb"),
    ("Plants convert sunlight into energy.", "convert", "energy", "verb"),
    ("A cell membrane controls what enters the cell.", "control", "enters", "verb"),
    ("Gravity pulls objects toward the earth.", "pull", "objects", "verb"),
    ("Wolves hunt in packs.", "hunt", "packs", "verb"),
    ("Snow melts in spring.", "melt", "spring", "verb"),
    ("The sun emits light and heat.", "emit", "light", "verb"),
    ("Nerves transmit signals.", "transmit", "signals", "verb"),
    ("A river flows to the sea.", "flow", "sea", "verb"),
    ("Rust forms on wet iron.", "form", "iron", "verb"),
    ("The liver filters blood.", "filter", "blood", "verb"),
    ("Oxygen supports combustion.", "support", "combustion", "verb"),
    ("A dam blocks a river.", "block", "river", "verb"),
    ("Rain falls from clouds.", "fall", "clouds", "verb"),
    ("Sound travels faster through water.", "travel", "water", "verb"),
]


def score():
    from ravana.language.learned_props import extract_sentence

    rows = []
    for sent, rel_exp, tgt_exp, cat in GOLD:
        got = extract_sentence(sent)
        # A verb+particle relation ("hunt_in") is the same claim as the bare
        # verb with the preposition kept in the relation rather than the target.
        ok_rel = any(r[1] == rel_exp or str(r[1]).startswith(rel_exp + "_")
                     for r in got)
        ok_tgt = any(tgt_exp.lower() in str(r[2]).lower() for r in got)
        # the subject must be the sentence's own subject, not a fragment
        head = (sent.split()[0] if not sent.lower().startswith(("a ", "an ", "the "))
                else sent.split()[1]).lower().strip(",.")
        subj = got[0][0] if got else ""
        ok_subj = head in subj.lower() or subj.lower().startswith(head[:5])
        rows.append({
            "sentence": sent, "category": cat, "expected": [rel_exp, tgt_exp],
            "got": got, "rel": ok_rel, "tgt": ok_tgt, "subj": ok_subj,
            "pass": bool(got) and ok_rel and ok_tgt and ok_subj,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rows = score()
    if args.json:
        print(json.dumps([{k: v for k, v in r.items() if k != "got"} for r in rows], indent=1))
        return 0

    if args.verbose:
        for r in rows:
            flag = "PASS" if r["pass"] else "FAIL"
            print(f"{flag} [{r['category']:10}] {r['sentence'][:56]}")
            if not r["pass"]:
                print(f"      want {r['expected'][0]} ~ {r['expected'][1]!r}")
                print(f"      got  {r['got']}")

    total = len(rows)
    passed = sum(r["pass"] for r in rows)
    print(f"\nextraction: {passed}/{total} = {passed / total:.0%}")
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], [0, 0])
        c[0] += bool(r["pass"])
        c[1] += 1
    for c, (p, n) in sorted(cats.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        print(f"  {c:10} {p}/{n} = {p / n:.0%}")
    missing = sum(1 for r in rows if not r["got"])
    print(f"  returned nothing: {missing}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
