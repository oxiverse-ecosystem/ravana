#!/usr/bin/env python3
"""SCRATCH integration driver: graded CC0 write path + UNSATURATED ladder.

Exactly ONE patch on top of rsi_cc0_conf_driver (which already installs the
4 verified patches): cc0_confidence_write._fact_fields is wrapped so the
licensed rank fragment maps through rsi_cc0_unsat_ladder (graded values below
the old 0.6 ceiling) before the confidence is stamped on the engine edge.

No shipped gate, threshold, item, prompt, scorer, confidence value or engine
default is changed.  The ladder is default-off and enabled only by this
harness via an in-process monkeypatch, exactly like the reader and writer.
"""
from __future__ import annotations
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"),
           os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rsi_cc0_conf_driver as base   # noqa: E402 (installs write patch)
import cc0_confidence_write as cw    # noqa: E402
import rsi_cc0_unsat_ladder as ladder  # noqa: E402

_LADDER = collections.Counter()
_orig_fact_fields = cw._fact_fields


def _ladder_fact_fields(fact):
    """Rewrite ONLY the licensed rank-derived credibility via the ladder."""
    fields = _orig_fact_fields(fact)
    old = fields["credibility"]
    new = ladder.ladder_credibility(fields["rank"])
    if abs(old - new) > 1e-12:
        _LADDER["values_remapped"] += 1
        _LADDER["old_sum"] = _LADDER.get("old_sum", 0.0) + old
        _LADDER["new_sum"] = _LADDER.get("new_sum", 0.0) + new
    else:
        _LADDER["values_unchanged"] += 1
    fields["credibility"] = new
    fields["old_credibility"] = old
    fields["ladder_source"] = "cc0_rank_fragment"
    return fields


cw._fact_fields = _ladder_fact_fields


def self_test():
    """Boot-free: base patches + ladder remap reaches the stored edge."""
    import pickle
    from ravana_ml.graph import ConceptGraph
    checks = {}
    checks["base_driver_self_test"] = base._patched_graph_views is not None
    checks["ladder_self_test"] = ladder.self_test()["self_test"] == "PASS"
    g = ConceptGraph(dim=8, max_nodes=64, max_edges=256,
                     anchor_relation_vectors=False)
    fake = type("E", (), {"graph": g})
    import ri_realchannel_probe as channel
    fact = channel.FACTS[0]
    fields = _ladder_fact_fields(fact)
    c = {}
    cw.write_cc0_confidence(fake, facts=[fact], counters=c, enabled=True)
    stored = cw.graded_confidence(fake, fields["subject"], fields["target"])
    checks["ladder_value_reaches_edge"] = (
        abs(stored - ladder.ladder_credibility(fields["rank"])) < 1e-9
        and stored < ladder.OLD_CEILING)
    checks["stored_below_old_ceiling"] = stored < 0.6
    g2 = pickle.loads(pickle.dumps(g))
    checks["ladder_cold_reload_survives"] = abs(
        cw.graded_confidence(type("E2", (), {"graph": g2})(),
                             fields["subject"], fields["target"]) - stored) < 1e-9
    result = {"self_test": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks,
              "failed": sorted(k for k, v in checks.items() if not v),
              "example": {"subject": fields["subject"],
                          "target": fields["target"],
                          "rank": fields["rank"],
                          "old_credibility": fields["old_credibility"],
                          "ladder_credibility": fields["credibility"],
                          "stored_confidence": stored},
              "shipped_files_modified": False}
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if all(checks.values()) else 1


def _augment_out(argv):
    try:
        out = argv[argv.index("--out") + 1]
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        report["confidence_write"] = dict(base._WRITE)
        report["unsat_ladder"] = {
            "counters": dict(_LADDER),
            "ladder": ladder.RANK_BANDS,
            "old_ceiling": ladder.OLD_CEILING,
            "shipped_files_modified": False,
        }
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
    except Exception as exc:
        print("augment failed:", repr(exc))


def main():
    if "--self-test" in sys.argv:
        return self_test()
    argv = sys.argv[1:]
    rc = base.runner.main(argv)
    _augment_out(argv)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
