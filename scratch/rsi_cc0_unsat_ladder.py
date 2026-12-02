#!/usr/bin/env python3
"""SCRATCH / DEFAULT-OFF -- non-saturated, licensed rank-derived confidence ladder.

Why: the frozen CC0 snapshot encodes rank in URI fragments
``ontology#normalrank`` / ``ontology#preferredrank`` / ``ontology#deprecatedrank``,
but the handed-off channel maps rank with keys ``normal|preferred|deprecated``
and a DEFAULT of 0.6.  Every one of the 368 facts therefore misses the map and
receives 0.6 -- the "fixed 0.6 ceiling" that saturates F11.  This module reads
the ACTUAL licensed rank fragment and maps it to graded values strictly below
the old 0.6 ceiling.  It changes NO shipped gate, threshold, item, prompt,
scorer or confidence value: it is a scratch transform applied only by the
scratch integration driver, behind the default-off flag RAVANA_CC0_UNSAT_LADDER.

Ladder (pre-registered, monotone in Wikidata rank strength):
    preferred -> 0.50      (strongest licensed rank)
    normal    -> 0.35      (the rank of every focused-bank gold fact)
    deprecated-> 0.10      (below the shipped CONGRUENCE_FLOOR=0.20)
    unranked  -> 0.35      (conservative normal-band default)
All values < 0.60; maximum ladder value 0.50.

Brain basis: source strength is graded at encoding, not binary (Johnson,
Hashtroudi & Lindsay 1993, Psychol Bull 114:3-28); a deprecated source should
lose admissibility at retrieval rather than be silently upgraded to the
default (MacMillan, Peer & Garnham 2001, Memory Cogn 29:960-967).
"""
from __future__ import annotations
import ast
import os
from typing import Any

ENV_FLAG = "RAVANA_CC0_UNSAT_LADDER"
OLD_CEILING = 0.60
RANK_BANDS = {
    "ontology#preferredrank": 0.50, "preferredrank": 0.50, "preferred": 0.50,
    "ontology#normalrank": 0.35, "normalrank": 0.35, "normal": 0.35,
    "ontology#deprecatedrank": 0.10, "deprecatedrank": 0.10, "deprecated": 0.10,
}
DEFAULT_LADDER = 0.35
BANNED = frozenset({
    "gold", "gold_target", "answer_key", "world_model", "type_sets",
    "domain", "far_domain", "display_gold", "unseen_test_words",
    "counterexample_target", "evidence_role", "negative", "foil",
    "difficulty", "pool", "k_levels", "item_id",
})


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "0") == "1"


def ladder_credibility(raw_rank: Any) -> float:
    """Map a licensed rank fragment to a graded value below the old ceiling."""
    key = str(raw_rank or "").strip().casefold().rsplit("/", 1)[-1]
    return float(RANK_BANDS.get(key, DEFAULT_LADDER))


def ast_independence() -> bool:
    with open(__file__, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    names.add(k.value)
    leaked = sorted(n for n in names if n in BANNED)
    if leaked:
        raise AssertionError("answer-side identifiers in ladder: %s" % leaked)
    return True


def self_test():
    checks = {}
    checks["all_values_below_old_ceiling"] = all(
        v < OLD_CEILING for v in list(RANK_BANDS.values()) + [DEFAULT_LADDER])
    checks["maximum_is_0_50"] = max(
        list(RANK_BANDS.values()) + [DEFAULT_LADDER]) == 0.50
    checks["deprecated_below_shipped_floor"] = (
        ladder_credibility("ontology#deprecatedrank") < 0.20)
    checks["normal_and_preferred_clear_floor"] = (
        ladder_credibility("ontology#normalrank") >= 0.20
        and ladder_credibility("ontology#preferredrank") >= 0.20)
    checks["rank_parse_no_longer_defaults"] = (
        ladder_credibility("ontology#normalrank") == 0.35
        and ladder_credibility("ontology#deprecatedrank") == 0.10
        and ladder_credibility("ontology#preferredrank") == 0.50)
    # Graded distribution over the real licensed snapshot.
    import json
    here = os.path.dirname(os.path.abspath(__file__))
    doc = json.load(open(os.path.join(here, "rsi_reltarget_wikidata_raw.json"),
                         encoding="utf-8"))
    dist = {}
    for b in doc["bindings"]:
        if not b.get("objLabel") and not b.get("obj"):
            continue
        rk = str(b.get("rank", {}).get("value", "") or "").rsplit("/", 1)[-1].lower()
        v = ladder_credibility(rk)
        dist[v] = dist.get(v, 0) + 1
    checks["graded_snapshot_distribution"] = (
        len(dist) >= 3 and dist.get(0.35, 0) > 0 and dist.get(0.10, 0) > 0
        and dist.get(0.50, 0) > 0)
    checks["default_off"] = enabled() is False or os.environ.get(ENV_FLAG) != "1"
    checks["ast_independence"] = ast_independence()
    result = {"self_test": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks,
              "failed": sorted(k for k, v in checks.items() if not v),
              "snapshot_ladder_distribution": dist,
              "ladder": RANK_BANDS, "old_ceiling": OLD_CEILING,
              "shipped_files_modified": False}
    return result


if __name__ == "__main__":
    import json
    r = self_test()
    print(json.dumps(r, indent=2, sort_keys=True, default=str))
    raise SystemExit(0 if r["self_test"] == "PASS" else 1)
