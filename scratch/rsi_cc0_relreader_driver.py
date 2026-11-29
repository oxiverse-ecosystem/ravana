#!/usr/bin/env python3
"""RSI-CC0 live A/B driver for the relation-general reader (SCRATCH).

Runs the UNMODIFIED m123_cc0_runner with only three process-local patches:
  1. make_backend   -- capture the demo triples the engine is actually taught
                       (engine-owned surfaces; NO gold key, world_model or item
                       answer field is read by any patch);
  2. stage_arm_evidence -- convert the staged M3 bundle to the relation-general
                       bundle and apply the session negation veto from those
                       surfaces (negative demos are "s not causes o");
  3. reader_pick    -- call the default-off relation-general reader with the
                       same READ/SHAM trust manipulation and matched counters.

No shipped gate, threshold, scorer, item, prompt, engine or weight store is
changed.  The shipped runner's run_sweep()/summarize()/C1-C8 and decide() are
called unchanged.  Each arm must be run in its own process on its own fresh
store copy; see scratch/rsi_cc0_relreader_live_driver.sh.

Boot-free wiring proof:  python scratch/rsi_cc0_relreader_driver.py --driver-self-test
"""
from __future__ import annotations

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

import m123_preflight as pf              # noqa: E402
import m123_cc0_runner as runner          # noqa: E402
import relation_general_reader as rgr     # noqa: E402
from relation_general_session import apply_session_negation  # noqa: E402

_LAST_DEMOS: list = []
_STAGE_CALLS = 0
_PICK_CALLS = 0
_DEMO_CAPTURES = 0
_NEGATED_REMARKS = 0


def _patched_make_backend(*args, **kwargs):
    backend = _orig_make_backend(*args, **kwargs)
    original_present = backend.present

    def present(demo_triples, item, k, condition):
        global _DEMO_CAPTURES
        _LAST_DEMOS.clear()
        _LAST_DEMOS.extend([tuple(t) for t in (demo_triples or ())])
        _DEMO_CAPTURES += 1
        return original_present(demo_triples, item, k, condition)

    backend.present = present
    return backend


def _patched_stage(subject, options, **kwargs):
    global _STAGE_CALLS, _NEGATED_REMARKS
    _STAGE_CALLS += 1
    base = _orig_stage(subject, options, **kwargs)
    records = apply_session_negation(base.m2_subject_evidence, _LAST_DEMOS)
    _NEGATED_REMARKS += sum(1 for r in records if r.get("negated"))
    return rgr.RelationEvidenceBundle(tuple(base.m1_records), tuple(records))


def _patched_reader_pick(subject, options, bundle, arm, counters):
    global _PICK_CALLS
    _PICK_CALLS += 1
    enabled = str(arm) in ("M1+M2+M3", "SHAM", "ARBITRATION")
    counters["hook_calls"] = counters.get("hook_calls", 0) + 1
    trust = rgr.wrong_tag_trust if str(arm) == "SHAM" else None
    kw = {} if trust is None else {"trust": trust}
    decision = rgr.graded_relation_pick(
        pf.permuted_subject(subject) if str(arm) == "SHAM" else subject,
        options, bundle, enabled=enabled, counters=counters, **kw)
    return None if decision is None else decision.pick


_orig_make_backend = runner.make_backend
_orig_stage = pf.stage_arm_evidence
runner.make_backend = _patched_make_backend
pf.stage_arm_evidence = _patched_stage
pf.reader_pick = _patched_reader_pick


def driver_self_test():
    """Boot-free: prove all three patches fire and the boundary admits CC0."""
    checks = {}
    # 1. Patches are installed on the exact objects the runner calls.
    checks["make_backend_patched"] = runner.make_backend is _patched_make_backend
    checks["stage_patched"] = pf.stage_arm_evidence is _patched_stage
    checks["reader_patched"] = pf.reader_pick is _patched_reader_pick

    # 2. Demo capture + session negation on real phrases, no gold key.
    _LAST_DEMOS.clear()
    _LAST_DEMOS.extend([("a", "not causes", "b"), ("c", "not causes", "d")])
    staged = [{"subject": "gale", "relation": "CAUSE", "label": "rainbow",
               "confidence": 0.8,
               "provenance": {"edge_kind": "curated", "source": "wikidata",
                              "source_type": "external"}}]
    vetoed = apply_session_negation(staged, _LAST_DEMOS)
    checks["session_negation_vetoes_cc0"] = all(r.get("negated") for r in vetoed)

    # 3. Boundary READ picks; SHAM defers with matched calls.
    opts = ["rainbow", "party"]
    ev = rgr.RelationEvidenceBundle((), ({
        "subject": "gale", "relation": "CAUSE", "label": "rainbow",
        "confidence": 0.8,
        "provenance": {"edge_kind": "curated", "source": "wikidata",
                       "source_type": "external"}},))
    cr, cs = rgr.new_counters(), rgr.new_counters()
    dr = rgr.graded_relation_pick("gale", opts, ev, enabled=True, counters=cr)
    ds = rgr.graded_relation_pick("gale", opts, ev, enabled=True,
                                  trust=rgr.wrong_tag_trust, counters=cs)
    keys = ("production_calls", "scorer_calls", "trust_calls", "records_scanned")
    checks["read_pick"] = dr is not None and dr.pick == "rainbow"
    checks["sham_none"] = ds is not None and ds.pick is None
    checks["counters_matched"] = all(cr[k] == cs[k] for k in keys)

    # 4. Default-off flag does nothing until the harness enables the arm.
    c = rgr.new_counters()
    checks["default_off"] = rgr.graded_relation_pick("gale", opts, ev, counters=c) is None

    result = {"driver_self_test": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks, "failed": sorted(k for k, v in checks.items() if not v),
              "patches": ["make_backend", "stage_arm_evidence", "reader_pick"],
              "shipped_files_modified": False}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if all(checks.values()) else 1


def main():
    if "--driver-self-test" in sys.argv:
        return driver_self_test()
    return runner.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
