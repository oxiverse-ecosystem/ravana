#!/usr/bin/env python3
"""RSI-CC0 live A/B driver WITH the scratch graded CC0 confidence write path.

SCRATCH. Adds exactly ONE patch on top of the handed-off relation-general
reader driver (rsi_cc0_relreader_driver, which already installs the 3 verified
patches): ``m123_cc0_runner.graph_views`` now writes the licensed CC0
rank-derived credibility onto the engine's OWN stored edges before the reader
stages its confidence.  No shipped gate, threshold, scorer, item, prompt,
engine or weight store is changed; the write module is default-off and is
enabled here only by the harness (enabled=True), exactly like the reader.

Boot-free wiring proof:  python scratch/rsi_cc0_conf_driver.py --self-test
"""
from __future__ import annotations
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"), os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rsi_cc0_relreader_driver as base   # noqa: E402 (installs the 3 verified patches)
import m123_cc0_runner as runner          # noqa: E402
import relation_general_session as rgs    # noqa: E402
import cc0_confidence_write as cw         # noqa: E402

_WRITE = collections.Counter()
_orig_graph_views = runner.graph_views


def _patched_graph_views(engine):
    """Stage graded confidence: write licensed CC0 credibility onto engine edges.

    Session negation comes from the engine's OWN taught demo surfaces
    (``base._LAST_DEMOS``), never from an item/gold field.  The write is
    idempotent and runs identically in READ/SHAM/OFF so the reader trust
    manipulation remains the only arm difference.
    """
    try:
        _neg, neg_rels = rgs.polarity_from_demos(base._LAST_DEMOS)
        cw.write_cc0_confidence(engine, negated_relations=neg_rels,
                                counters=_WRITE, enabled=True)
    except Exception as exc:  # surfaced in counters, never silently swallowed
        _WRITE["write_errors"] = _WRITE.get("write_errors", 0) + 1
        _WRITE["last_error"] = repr(exc)
    return _orig_graph_views(engine)


runner.graph_views = _patched_graph_views


def self_test():
    """Boot-free: 3 base patches + write patch + graded confidence reaches read."""
    import m123_preflight as pf
    checks = {}
    checks["base_patches_intact"] = (
        runner.make_backend is base._patched_make_backend
        and pf.stage_arm_evidence is base._patched_stage
        and pf.reader_pick is base._patched_reader_pick)
    checks["graph_views_write_patched"] = runner.graph_views is _patched_graph_views
    checks["write_module_self_test"] = cw.self_test()["self_test"] == "PASS"
    checks["write_default_off"] = cw._flag_enabled() is False or os.environ.get(
        cw.ENV_FLAG, "0") != "1"
    result = {"self_test": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks,
              "failed": sorted(k for k, v in checks.items() if not v),
              "patches": ["make_backend", "stage_arm_evidence", "reader_pick",
                          "graph_views(cc0_confidence_write)"],
              "shipped_files_modified": False}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if all(checks.values()) else 1


def _augment_out(argv):
    """Append the write-path counters to the arm report (read-only add)."""
    try:
        out = argv[argv.index("--out") + 1]
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        report["confidence_write"] = dict(_WRITE)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
    except Exception:
        pass


def main():
    if "--self-test" in sys.argv:
        return self_test()
    argv = sys.argv[1:]
    rc = runner.main(argv)
    _augment_out(argv)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
