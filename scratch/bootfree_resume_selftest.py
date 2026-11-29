#!/usr/bin/env python3
"""BOOT-FREE self-test for the runner's resume/checkpoint helpers."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
for _p in (WT, os.path.join(WT, "scripts"), os.path.join(WT, "ravana", "src"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m123_combined_runner as r  # noqa: E402

items = [{"item_id": "tra_k_0001"}, {"item_id": "tra_k_0002"}]
checks = []


def add(name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})


n = r.expected_rows_per_item()
add("structural_row_count", n == 40, n)
with tempfile.TemporaryDirectory() as d:
    rows1 = [{"id": "tra_k_0001", "seq": i} for i in range(n)]
    rows2 = [{"id": "tra_k_0002", "seq": i} for i in range(n)]
    state = {"counters": {"turns": 40}, "backend": {
        "engines_booted": 2, "reloaded": 1,
        "api_calls": {"process_turn": 40, "save": 1, "cold_reload": 1},
        "engine_response_unparsed": 0, "engine_observation_missing": 0,
        "synthetic_fallback_used": 0, "m123_installed": 1,
        "all_provenance_views": [{"source": "x", "target": "y"}]}}
    for seq, iid, rows in ((1, "tra_k_0002", rows2), (0, "tra_k_0001", rows1)):
        rec = {"schema": r.CHECKPOINT_SCHEMA, "item_id": iid, "seq": seq,
               "rows": rows, "state": dict(state), "item_seconds": 1.5}
        with open(r._checkpoint_path(d, iid), "w", encoding="utf-8") as fh:
            json.dump(rec, fh)

    loaded, loaded_state, done, prior = r.load_checkpoints(d, items)
    add("resume_skips_completed", done == {"tra_k_0001", "tra_k_0002"}, sorted(done))
    add("resume_rebuilds_all_rows", [x["id"] for x in loaded] ==
        ["tra_k_0001"] * n + ["tra_k_0002"] * n, len(loaded))
    add("resume_restores_latest_state",
        loaded_state["counters"]["turns"] == 40 and
        loaded_state["backend"]["api_calls"]["cold_reload"] == 1, loaded_state)
    add("resume_accumulates_time", prior == 3.0, prior)
    add("checkpoint_path_beside_out", os.path.normpath(
        r._checkpoint_dir("C:/x/a/report.json")) ==
        os.path.normpath(os.path.join("C:/x/a", "report.json.checkpoints")),
        r._checkpoint_dir("C:/x/a/report.json"))

    # Fail closed on a corrupted / partial checkpoint.
    p = r._checkpoint_path(d, "tra_k_0002")
    rec = json.load(open(p, encoding="utf-8"))
    rec["rows"] = rec["rows"][:-1]
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    try:
        r.load_checkpoints(d, items)
        add("incomplete_checkpoint_fails_closed", False)
    except RuntimeError:
        add("incomplete_checkpoint_fails_closed", True)

ok = all(c["ok"] for c in checks)
print("BOOTFREE_RESUME_SELFTEST", "OK" if ok else "FAIL")
for c in checks:
    print(" ", "PASS" if c["ok"] else "FAIL", c["name"], c["detail"][:120])
sys.exit(0 if ok else 2)
