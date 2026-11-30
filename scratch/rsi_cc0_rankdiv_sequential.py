#!/usr/bin/env python3
"""SCRATCH: sequential, per-item-checkpointed RSI-CC0 rank-diverse runner.

This is an INSTRUMENT/EXECUTION change only. It preserves, byte-for-byte:

  * the F1-F11 + B1-B4 rules (scratch/rsi_cc0_evaluator_repaired.py and
    scratch/rsi_cc0_rankdiv_evaluate.py are not edited);
  * the rank-diverse item cover (rsi_cc0_rankdiv_driver._rankdiv_select_items);
  * the repaired evaluator, the negation-veto articulation, the rank ladder
    and the subject-scoped licensed confidence write;
  * no shipped gate / TH / item / prompt / scoring / confidence change.

What changes: the three arms are launched ONE AFTER ANOTHER (no CPU
contention, no shared store), and each scored item is flushed to an atomic
per-item checkpoint beside --out.  A later invocation with --resume rebuilds
the DETAIL rows and cumulative counters from those checkpoints, skips finished
items and continues.  The arm report is rebuilt by the UNMODIFIED
m123_cc0_runner.run_stage from the stitched rows.

Each item uses a fresh copy of the isolated arm seed store (the same
``seed_data_dir`` primitive the runner already uses for TRA-K per-item
stores).  This makes an uninterrupted sweep and a resumed sweep byte-identical
in their item semantics: no item inherits another item's in-memory graph.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"),
           os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Importing the rank-diverse driver installs ALL pre-registered patches.
# When the driver is our CLI entry point it is already running as __main__;
# importing it a second time under its module name would duplicate its
# module-level counter globals, splitting veto-emission bookkeeping from the
# augmented report (B2 would read a zero counter).  Reuse the live instance.
_main = sys.modules.get("__main__")
if (_main is not None and str(getattr(_main, "__file__", ""))
        .replace("\\", "/").endswith("/rsi_cc0_rankdiv_driver.py")):
    rd = _main
else:
    import rsi_cc0_rankdiv_driver as rd      # noqa: E402
import m123_cc0_runner as runner             # noqa: E402
import rsi_cc0_unsat_driver as base          # noqa: E402
import rsi_cc0_conf_driver as conf           # noqa: E402
import measure_rsi_cc0 as mod                # noqa: E402

CHECKPOINT_SCHEMA = "rsi-cc0-rankdiv-resume-v1"
ENV_RESUME = "RSI_CC0_RANKDIV_RESUME"
ENV_OUT = "RSI_CC0_RANKDIV_OUT"

# Structural row count of ONE unmodified measure_rsi_cc0.run_sweep([item]).
ROWS_PER_ITEM = (len(mod.K_LEVELS) * len(mod.CONDITIONS) * len(mod.ARMS)
                 + len(mod.K_LEVELS) * 2 * len(mod.ARMS))

_ORIGINAL_RUN_SWEEP = mod.run_sweep


def expected_rows_per_item():
    return ROWS_PER_ITEM


def checkpoint_dir(out_path):
    return runner._checkpoint_dir(out_path)


def _item_store(arm_dir, item_id):
    return os.path.join(arm_dir, "item_" + str(item_id))


def load_checkpoints(cp_dir, items):
    """Rebuild detail rows + cumulative state from per-item DETAIL rows.

    Fail-closed on an incompatible, duplicate or incomplete checkpoint, exactly
    like the runner's TRA-K loader (which this mirrors with the RSI row count).
    """
    rows, done, state, state_seq, prior_s = [], set(), None, -1, 0.0
    extra = {}
    if not os.path.isdir(cp_dir):
        return rows, state, done, prior_s, extra
    valid = {it["item_id"]: i for i, it in enumerate(items)}
    for name in sorted(os.listdir(cp_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(cp_dir, name), "r", encoding="utf-8") as fh:
            rec = json.load(fh)
        iid = rec.get("item_id")
        if (rec.get("schema") != CHECKPOINT_SCHEMA or iid not in valid
                or rec.get("seq") != valid[iid]):
            raise RuntimeError("incompatible checkpoint: %s" % name)
        if iid in done:
            raise RuntimeError("duplicate checkpoint: %s" % iid)
        if len(rec.get("rows", [])) != ROWS_PER_ITEM:
            raise RuntimeError("incomplete checkpoint: %s" % iid)
        done.add(iid)
        rows.append((valid[iid], rec["rows"]))
        prior_s += float(rec.get("item_seconds", 0.0))
        if int(rec.get("seq", -1)) > state_seq:
            state_seq = int(rec["seq"])
            state = rec.get("state")
            extra = dict(rec.get("rankdiv_state", {}))
    rows.sort(key=lambda pair: pair[0])
    return ([r for _, group in rows for r in group], state, done, prior_s, extra)


def _restore_rankdiv_state(extra):
    """Restore the driver's own cumulative counters from the newest checkpoint."""
    if not extra:
        return
    for target, key in ((rd._COUNTS, "rankdiv_counts"),
                        (conf._WRITE, "conf_write"),
                        (base._LADDER, "ladder_counts")):
        saved = extra.get(key)
        if isinstance(saved, dict):
            target.clear()
            target.update(saved)


def _checkpointed_run_sweep(items, backend=None):
    """Drop-in replacement for mod.run_sweep used ONLY for live RSI resumes.

    The fake certification sweep and every non-resume run go through the
    UNMODIFIED shipped function (no checkpoints, no store redirection).
    """
    out = os.environ.get(ENV_OUT)
    resume = os.environ.get(ENV_RESUME) == "1"
    is_live = bool(getattr(backend, "engine_graded", False))
    if not (out and resume and is_live):
        return _ORIGINAL_RUN_SWEEP(items, backend=backend)

    cp_dir = checkpoint_dir(out)
    os.makedirs(cp_dir, exist_ok=True)
    cp_rows, cp_state, done, _prior_s, extra = load_checkpoints(cp_dir, items)
    counters = backend.m123_counters
    if cp_state is not None:
        runner._restore_state(backend, counters, cp_state)
    _restore_rankdiv_state(extra)

    rows = list(cp_rows)
    for seq, item in enumerate(items):
        iid = item["item_id"]
        if iid in done:
            print("ITEM_SKIP", iid, flush=True)
            continue
        # Fresh isolated store per item: identical on a fresh or resumed run.
        item_dir = _item_store(backend.data_dir, iid)
        runner.seed_data_dir(item_dir, wipe=True)
        backend.data_dir = item_dir
        backend._engine = None
        t0 = time.time()
        item_rows = _ORIGINAL_RUN_SWEEP([item], backend=backend)
        if len(item_rows) != ROWS_PER_ITEM:
            raise RuntimeError("unexpected row count for %s: %d"
                               % (iid, len(item_rows)))
        rec = {
            "schema": CHECKPOINT_SCHEMA,
            "item_id": iid,
            "seq": seq,
            "rows": item_rows,
            "state": runner._state_snapshot(backend, counters),
            "rankdiv_state": {
                "rankdiv_counts": dict(rd._COUNTS),
                "conf_write": dict(conf._WRITE),
                "ladder_counts": dict(base._LADDER),
            },
            "item_seconds": round(time.time() - t0, 3),
        }
        tmp = runner._checkpoint_path(cp_dir, iid) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, default=str)
        os.replace(tmp, runner._checkpoint_path(cp_dir, iid))
        rows.extend(item_rows)
        done.add(iid)
        print("ITEM_DONE", iid, len(item_rows), rec["item_seconds"], flush=True)

    order = {it["item_id"]: i for i, it in enumerate(items)}
    rows.sort(key=lambda r: order.get(r.get("id"), len(items)))
    print("CHECKPOINT_REBUILD rows=%d done=%d of %d" % (
        len(rows), len(done), len(items)), flush=True)
    return rows


def install():
    """Patch the frozen runner in-process; no file on disk is modified."""
    runner.CHECKPOINT_SCHEMA = CHECKPOINT_SCHEMA
    runner.expected_rows_per_item = expected_rows_per_item
    mod.run_sweep = _checkpointed_run_sweep


def augment_report(argv, resume):
    """Stamp resume/checkpoint provenance on the report, after the runner wrote it."""
    try:
        out = argv[argv.index("--out") + 1]
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        rd_blk = report.setdefault("rankdiv", {})
        rd_blk["sequential"] = True
        rd_blk["resume"] = bool(resume)
        rd_blk["checkpoint_dir"] = checkpoint_dir(out) if resume else None
        rd_blk["rows_per_item"] = ROWS_PER_ITEM
        report["config"]["resume"] = bool(resume)
        report["config"]["checkpoint_dir"] = (
            checkpoint_dir(out) if resume else None)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
    except Exception as exc:
        print("sequential augment failed:", repr(exc), flush=True)


def run(argv):
    """Driver entry point: strip --resume from the runner CLI, set env, run."""
    install()
    resume = "--resume" in argv
    stripped = [a for a in argv if a != "--resume"]
    os.environ[ENV_RESUME] = "1" if resume else "0"
    if "--out" in stripped:
        os.environ[ENV_OUT] = os.path.abspath(
            stripped[stripped.index("--out") + 1])
    saved_argv = sys.argv
    sys.argv = [saved_argv[0]] + stripped
    try:
        rc = base.main()          # installs patches, runs frozen runner.main()
    finally:
        sys.argv = saved_argv
    if "--out" in stripped and rc == 0:
        rd._augment(stripped)          # rankdiv counters (scoped/neg-veto)
        augment_report(stripped, resume)
    return rc


# ── boot-free self-test: checkpoint resume + report rebuild ─────────────────
def self_test():
    import tempfile

    checks = {}

    def add(name, ok, detail=""):
        checks[name] = {"ok": bool(ok), "detail": str(detail)}

    add("row_count_96", ROWS_PER_ITEM == 96, ROWS_PER_ITEM)

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "rsi_test.json")
        cp_dir = checkpoint_dir(out)
        os.makedirs(cp_dir, exist_ok=True)

        # Two real bank items, FRESH fake backend: no engine boot, no store.
        items = mod.build_items()[:2]
        all_rows = _ORIGINAL_RUN_SWEEP(items, backend=mod.FakeBackend())
        add("fake_full_rows", len(all_rows) == 2 * ROWS_PER_ITEM, len(all_rows))

        # A state snapshot to restore (stub carries the runner's fields).
        stub = type("B", (), {})()
        stub.engines_booted, stub.reloaded = 3, 1
        stub.api_calls = {"boot": 3, "process_turn": 96, "cold_reload": 1}
        stub.engine_response_unparsed = stub.engine_observation_missing = 0
        stub.synthetic_fallback_used = stub.m123_installed = 0
        stub._all_provenance_views = [{"source": "fruit"}]
        counters = collections.Counter({"turns": 96, "query_turns": 24})
        state = runner._state_snapshot(stub, counters)
        rd_extra = {"rankdiv_counts": {"scoped_writes": 24},
                    "conf_write": {"values_remapped": 1},
                    "ladder_counts": {"values_remapped": 1}}

        # Simulate a killed first run: only item 0 was flushed.
        iid0, iid1 = items[0]["item_id"], items[1]["item_id"]
        rows0 = all_rows[:ROWS_PER_ITEM]
        rows1 = all_rows[ROWS_PER_ITEM:]
        rec = {"schema": CHECKPOINT_SCHEMA, "item_id": iid0, "seq": 0,
               "rows": rows0, "state": state, "rankdiv_state": rd_extra,
               "item_seconds": 1.25}
        with open(runner._checkpoint_path(cp_dir, iid0), "w",
                  encoding="utf-8") as fh:
            json.dump(rec, fh)

        cp_rows, cp_state, done, prior_s, extra = load_checkpoints(cp_dir, items)
        add("resume_skips_completed", done == {iid0}, sorted(done))
        # JSON round-trip turns tuple demo triples into lists; compare the
        # on-disk (canonical) representation, as the runner does at resume.
        canonical_rows0 = json.loads(json.dumps(rows0, default=str))
        add("resume_rebuilds_detail_rows", cp_rows == canonical_rows0,
            len(cp_rows))
        add("resume_accumulates_time", prior_s == 1.25, prior_s)
        add("resume_restores_state",
            cp_state["backend"]["api_calls"]["cold_reload"] == 1
            and cp_state["counters"]["query_turns"] == 24, cp_state)
        add("resume_restores_driver_counters",
            extra.get("rankdiv_counts", {}).get("scoped_writes") == 24, extra)

        stub2 = type("B", (), {})()
        stub2.api_calls = collections.Counter()
        c2 = collections.Counter()
        runner._restore_state(stub2, c2, cp_state)
        _restore_rankdiv_state(extra)
        add("state_applied_to_live_objects",
            c2["query_turns"] == 24 and rd._COUNTS["scoped_writes"] == 24
            and stub2.api_calls["cold_reload"] == 1, dict(c2))

        # Simulate the resumed chunk: skip item 0, append item 1.
        stitched = list(cp_rows)
        for seq, it in enumerate(items):
            if it["item_id"] in done:
                continue
            stitched.extend(all_rows[seq * ROWS_PER_ITEM:
                                     (seq + 1) * ROWS_PER_ITEM])
        add("resume_stitches_all_rows",
            [r["id"] for r in stitched] == [r["id"] for r in all_rows],
            len(stitched))

        # REPORT REBUILD: frozen summarize() on rebuilt rows == full run.
        s_full = mod.summarize(items, all_rows)
        s_rebuilt = mod.summarize(items, stitched)
        add("report_rebuild_identical", s_full == s_rebuilt,
            {"full_near": s_full["primary"]["near"],
             "rebuilt_near": s_rebuilt["primary"]["near"]})

        # Fail-closed on a truncated checkpoint.
        bad = json.load(open(runner._checkpoint_path(cp_dir, iid0),
                             encoding="utf-8"))
        bad["rows"] = bad["rows"][:-1]
        with open(runner._checkpoint_path(cp_dir, iid0), "w",
                  encoding="utf-8") as fh:
            json.dump(bad, fh)
        try:
            load_checkpoints(cp_dir, items)
            add("incomplete_checkpoint_fails_closed", False)
        except RuntimeError:
            add("incomplete_checkpoint_fails_closed", True)

    result = {"self_test": "PASS" if all(v["ok"] for v in checks.values())
              else "FAIL",
              "schema": CHECKPOINT_SCHEMA,
              "rows_per_item": ROWS_PER_ITEM,
              "checks": checks,
              "shipped_files_modified": False}
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["self_test"] == "PASS" else 2


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    raise SystemExit(run(sys.argv[1:]))
