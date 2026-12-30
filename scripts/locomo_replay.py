#!/usr/bin/env python3
"""Ingest a LoCoMo dialogue ONCE, then re-ask any subset of its questions in seconds.

Why this exists: ingest is 438 full engine turns (~20-26 min) and question answering is seconds. A
stage that changes the answer path should be measured on the questions it targets, not by paying the
ingest cost again and again. This harness snapshots the in-memory stores the answer path reads
(participant-scoped utterance index, hippocampal buffer, episodic transcript, turn counter) after one
ingest, and restores them into a fresh engine for each replay.

Snapshots are conservatively invalidated by upstream source, dataset, configuration and declared
resource changes. Each query runs in a fresh process against a disposable store copy; query-time
mutations must never accumulate across evaluation cases. Startup is consequently not free.

Usage
  python scripts/locomo_replay.py --ingest --data-dir /tmp/locomo0 --resource-manifest resources.json
  python scripts/locomo_replay.py --ask --data-dir /tmp/locomo0 --all
  python scripts/locomo_replay.py --ask --data-dir /tmp/locomo0 \
      --failed-from reports/traces/<run>/cases.jsonl --out reports/traces/<run-new>/cases.jsonl

Equivalence rule: a snapshot replay of ALL questions must reproduce the full run's hits before any
subset number is trusted. `--ask --all` prints the comparison against `--compare` when given.
"""
from __future__ import annotations

import argparse
import hashlib
import copy
import json
import os
import pickle
import re
import sys
import time
import subprocess
import shutil
import tempfile
from pathlib import Path
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "ravana", "src"), os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.eval_longmem import (  # noqa: E402
    make_engine, grade, grade_all, gold_item_recall,
)
from scripts.bench_trace import classify_reply, summarize
from scripts.locomo_failure_audit import read_rows, diff_rows, validate_rows, merge_ledger

DATA = os.path.join(_ROOT, "data", "benchmarks", "locomo", "locomo10.json")
SNAP_NAME = "replay_snapshot.pkl"


# ── ingest identical to scripts/eval_longmem.run_locomo ──────────────────────

def _norm_dir(p: str) -> str:
    """Translate an MSYS mount path (`/c/Users/...`) to a native one (`C:/Users/...`).

    Python on Windows resolves a leading `/c/` against the CURRENT DRIVE, so an ingest run with
    `/c/Users/x/scratch/snap` silently writes to `C:\\c\\Users\\x\\scratch\\snap` while `--ask` with the
    same string reads a different tree than the shell's `ls` shows. Normalising here keeps the engine
    state where the caller can find it.
    """
    m = re.match(r"^/([a-zA-Z])/(.*)$", str(p or ""))
    if m:
        return f"{m.group(1).upper()}:/{m.group(2)}"
    return str(p or "")


def build_utterances(sample):
    conv = sample["conversation"]
    utter, n = [], 1
    while f"session_{n}" in conv:
        dt = conv.get(f"session_{n}_date_time", "")
        if dt:
            utter.append(f"(Session {n}, dated {dt})")
        for turn in conv[f"session_{n}"]:
            spk = turn.get("speaker", "")
            txt = turn.get("text", "")
            cap = (turn.get("blip_caption") or "").strip()
            query = (turn.get("query") or "").strip()
            if txt:
                markers = ""
                if cap:
                    markers += f"[image: {cap}] "
                if query:
                    markers += f"[query: {query}] "
                utter.append(f"{spk}: {markers}{txt}" if markers else f"{spk}: {txt}")
        n += 1
    return utter


SCHEMA_VERSION = 3          # old snapshots require fresh ingestion, not re-signing


def _sig():
    """Conservative upstream source identity until an encoding dependency graph exists."""
    h = hashlib.sha256()
    h.update(str(SCHEMA_VERSION).encode())
    root = Path(_ROOT)
    for package in ("ravana", "ravana-v2", "ravana_ml"):
        for path in sorted((root / package / "src").rglob("*.py")):
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
    for name in ("uv.lock", "scripts/eval_longmem.py", "scripts/ravana_chat.py", "scripts/locomo_replay.py",
                 "scripts/evaluation_isolation.py"):
        h.update((root / name).read_bytes())
    h.update(Path(DATA).read_bytes())
    return h.hexdigest()


def resource_identity(manifest):
    """Manifest is a JSON list of explicitly declared semantic-resource file paths."""
    files = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not isinstance(files, list) or not files:
        raise ValueError("resource manifest must be a nonempty list of file paths")
    result = {}
    for name in files:
        path = Path(name)
        if not path.is_absolute():
            path = Path(_ROOT) / path
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        result[str(path.resolve())] = digest.hexdigest()
    return result


def snapshot_context(manifest):
    return {"schema": SCHEMA_VERSION, "dataset_sha256": hashlib.sha256(Path(DATA).read_bytes()).hexdigest(),
            "config": {"seed": 42, "dim": 64, "baby_mode": True},
            "resources": resource_identity(manifest),
            "environment": {k: v for k, v in os.environ.items()
                            if k.startswith("RAVANA_") and k != "RAVANA_DATA_DIR"}}


def _stores(engine):
    """The in-memory stores the answer path reads. Miss one and the replay silently drifts.

    Measured the hard way: with only {index, buffer, transcript} the replay scored 69/154
    against the full run's 76, and ALL nine lost hits were cat-2 temporal — every one fell back
    to a single default date. Cause: `_all_episodic_records()` reads `_episodic_indexer`, which
    holds the episodes beyond the 100-turn transcript ring; un-snapshotted it is absent and the
    temporal path loses its date evidence. The indexer is therefore part of the contract.
    """
    return {
        "index": getattr(engine, "_participant_recall_idx", None),
        "buffer": getattr(engine, "hippocampal_buffer", None),
        "transcript": list(getattr(engine, "_episodic_transcript", []) or []),
        "episodic_indexer": getattr(engine, "_episodic_indexer", None),
        "turn_count": int(getattr(engine, "turn_count", 0) or 0),
    }


def do_ingest(data_dir: str, resource_manifest: str = "", freeze_to: str = "",
              reference_out: str = "", reference_case: str = "conv0_q1") -> int:
    os.environ["RAVANA_OFFLINE"] = "1"
    os.environ["RAVANA_DATA_DIR"] = data_dir
    target = Path(data_dir)
    if target.exists() and any(target.iterdir()):
        raise ValueError("fresh ingestion requires an empty isolated directory")
    if freeze_to and Path(freeze_to).exists():
        raise FileExistsError("--freeze-to must not exist")
    if reference_out and (not freeze_to or Path(reference_out).parent.exists()):
        raise ValueError("reference requires a new trace directory and --freeze-to")
    from scripts.evaluation_isolation import prepare_isolation
    prepare_isolation(data_dir)
    if not resource_manifest:
        raise SystemExit("--resource-manifest is required for fresh ingestion")
    context = snapshot_context(resource_manifest)
    signature = _sig()
    if os.path.exists(os.path.join(data_dir, SNAP_NAME)):
        raise SystemExit("refusing to overwrite an existing snapshot; use a new isolated directory")
    os.makedirs(data_dir, exist_ok=True)
    sample = json.load(open(DATA, encoding="utf-8"))[0]
    utter = build_utterances(sample)
    print(f"[ingest] utterances={len(utter)} data_dir={data_dir}")
    t0 = time.time()
    progress = Path(data_dir) / "ingest_progress.json"
    completed = 0
    _write_json(progress, {"status": "running", "completed": 0, "total": len(utter),
                           "signature": signature, "context": context, "argv": sys.argv})
    try:
        engine = make_engine("_locomo_0")
        for u in utter:
            engine.process_turn(u)
            completed += 1
            _write_json(progress, {"status": "running", "completed": completed,
                                   "total": len(utter), "elapsed_seconds": time.time() - t0})
    except BaseException as exc:
        _write_json(progress, {"status": "interrupted", "completed": completed,
                               "total": len(utter), "error": str(exc)})
        raise
    if signature != _sig() or context != snapshot_context(resource_manifest):
        raise RuntimeError("source or resources changed during ingestion; snapshot not published")
    dt = time.time() - t0
    stores = _stores(engine)
    if stores["index"] is None:
        print("[ingest] FATAL: no participant index was created during ingest")
        return 2
    snap = {"sig": signature, "stores": stores, "utterances": len(utter),
            "ingest_seconds": round(dt, 1), "n_records": len(stores["index"].records),
            "context": context, "resource_manifest": str(Path(resource_manifest).resolve())}
    path = os.path.join(data_dir, SNAP_NAME)
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(snap, fh, protocol=pickle.HIGHEST_PROTOCOL)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)
    _write_json(progress, {"status": "complete", "completed": completed, "total": len(utter),
                           "elapsed_seconds": dt, "signature": signature, "context": context,
                           "argv": sys.argv})
    if freeze_to:
        shutil.copytree(data_dir, freeze_to)
    if reference_out:
        if not freeze_to:
            raise ValueError("a direct-ingestion reference requires --freeze-to before querying")
        out = Path(reference_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cases = select_cases(sample, argparse.Namespace(failed_from="", limit=0, case_id=reference_case))
        if len(cases) != 1:
            raise ValueError("reference must select one existing case")
        _write_json(out.parent / "meta.json", {"bench": "locomo-direct-ingestion-reference",
            "argv": sys.argv, "seed": 42, "snapshot_sig": signature, "snapshot_context": context,
            "reference_case": reference_case, "frozen_snapshot": freeze_to,
            "scope": "one first query on the live ingestion engine, not full-suite equivalence"})
        with out.open("x", encoding="utf-8") as fh:
            row = _ask_row(engine, *cases[0])
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        _write_json(out.parent / "summary.json", {**summarize([row]), "status": "complete"})
    print(f"[ingest] {dt:.1f}s  records={snap['n_records']}  "
          f"buffer_facts={len(getattr(stores['buffer'], '_all_facts', []) or [])}  "
          f"transcript={len(stores['transcript'])}\n[ingest] snapshot -> {path} "
          f"({os.path.getsize(path) / 1e6:.1f} MB)")
    return 0


def load_snapshot(data_dir: str):
    os.environ["RAVANA_OFFLINE"] = "1"
    os.environ["RAVANA_DATA_DIR"] = data_dir
    path = os.path.join(data_dir, SNAP_NAME)
    if not os.path.exists(path):
        raise SystemExit(f"no snapshot at {path} — run --ingest first")
    with open(path, "rb") as fh:
        snap = pickle.load(fh)
    if snap.get("sig") != _sig():
        raise SystemExit(
            "snapshot is STALE: schema, source dependencies or dataset changed since ingest.\n"
            "  Re-run --ingest. Silently replaying a stale record layout would measure nothing.")
    if not snap.get("resource_manifest") or snap.get("context") != snapshot_context(snap["resource_manifest"]):
        raise SystemExit("snapshot context/resources changed or missing; re-ingest in a new directory")
    return snap


def _reattach_index_vectors(engine, idx):
    """Re-bind a (possibly deep-copied) participant index to the live engine's
    GloVe callable and clear vector-keyed caches.  A deepcopy of a bound method
    silently binds the copied engine instead of the query engine; __getstate__
    strips the callable entirely.  Both failures leave dense semantics inactive."""
    if idx is None:
        return idx
    vf = getattr(engine, "_glove_vector", None)
    if vf is not None:
        idx.vector_fn = vf
    for attr in ("_dense_cache", "_sent_cache"):
        if not isinstance(getattr(idx, attr, None), dict):
            setattr(idx, attr, {})
    return idx


def load_engine(data_dir: str):
    snap = load_snapshot(data_dir)
    from scripts.evaluation_isolation import prepare_isolation
    prepare_isolation(data_dir)
    engine = make_engine("_locomo_0")
    st = snap["stores"]
    engine.turn_count = st["turn_count"]
    if st.get("index") is not None:
        engine._participant_recall_idx = st["index"]
        # __getstate__ strips the callable during pickling; the live engine
        # contract attaches _glove_vector in _participant_recall_index().
        # Without this, replay silently loses all distributional semantics.
        _reattach_index_vectors(engine, engine._participant_recall_idx)
    if st.get("buffer") is not None and hasattr(engine, "hippocampal_buffer"):
        engine.hippocampal_buffer = st["buffer"]
    engine._episodic_transcript = list(st["transcript"])
    if st.get("episodic_indexer") is not None:
        engine._episodic_indexer = st["episodic_indexer"]
    return engine, snap


def select_cases(sample, args):
    """(case_id, qa) list in the same order/ids as eval_longmem.run_locomo."""
    cases, i = [], 0
    for qa in sample["qa"]:
        q, gold = qa.get("question"), qa.get("answer")
        if gold is None or q is None:
            continue
        i += 1
        cases.append((f"conv0_q{i}", qa))
    if args.failed_from:
        prior = read_rows(args.failed_from)
        validate_rows(prior, sample, complete=True)
        failed = {r["case_id"] for r in prior if r["exact"] != 1.0}
        cases = [(c, qa) for c, qa in cases if c in failed]
        print(f"[ask] failed-subset from {os.path.basename(args.failed_from)}: {len(cases)} questions")
    if getattr(args, "low_f1_from", ""):
        prior = read_rows(args.low_f1_from)
        validate_rows(prior, sample, complete=True)
        ids = {r["case_id"] for r in prior if r["exact"] == 1 and r["f1"] < args.low_f1}
        cases = [(c, qa) for c, qa in cases if c in ids]
    if getattr(args, "case_id", ""):
        cases = [(c, qa) for c, qa in cases if c == args.case_id]
    if args.limit:
        cases = cases[: args.limit]
    return cases


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temporary, path)


def _ask_row(engine, cid, qa):
    q, gold = qa["question"], str(qa["answer"])
    started = time.perf_counter()
    error = None
    try:
        engine._last_recall = None
        engine._last_strategy = ""
        resp = engine.process_turn(q) or ""
    except Exception as exc:
        error = repr(exc)
        resp = f"<error: {exc}>"
    ex, f1 = grade(resp, gold)
    return {"case_id": cid, "category": qa.get("category"), "question": q,
            "gold": gold, "response": resp, "exact": ex, "f1": f1,
            "strategy": str(getattr(engine, "_last_strategy", "") or ""),
            "gold_evidence": qa.get("evidence") or [],
            "item_recall": gold_item_recall(gold, resp),
            "recall": getattr(engine, "_last_recall", None),
            "latency_ms": (time.perf_counter() - started) * 1000,
            "shape": classify_reply(resp), "error": error, **grade_all(resp, gold)}


def isolated_row(data_dir, cid, timeout=120):
    """OS process isolation covers module caches as well as engine and persistent state."""
    scratch = Path(_ROOT) / "scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="locomo_case_", dir=scratch) as work:
        store = Path(work) / "store"
        shutil.copytree(data_dir, store)
        output = Path(work) / "trace" / "cases.jsonl"
        env = dict(os.environ, RAVANA_DATA_DIR=str(store), PYTHONHASHSEED="42")
        command = [sys.executable, str(Path(__file__).resolve()), "--ask", "--worker",
                   "--data-dir", str(store), "--case-id", cid, "--out", str(output)]
        subprocess.run(command, cwd=work, env=env, check=True, timeout=timeout)
        rows = read_rows(output)
        if len(rows) != 1 or rows[0]["case_id"] != cid:
            raise ValueError(f"worker returned wrong membership for {cid}")
        return rows[0]


def do_ask(data_dir: str, args) -> int:
    out = Path(args.out) if args.out else Path(_ROOT) / "reports" / "traces" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f_locomo") / "cases.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if any(p.exists() for p in (out, out.parent / "meta.json", out.parent / "summary.json")):
        raise FileExistsError(f"use a fresh trace directory: {out.parent}")
    inproc = getattr(args, "inproc", False)
    metadata = {
        "bench": "locomo-replay", "argv": sys.argv, "seed": 42,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=_ROOT, text=True),
        "env": {k: v for k, v in os.environ.items() if k.startswith("RAVANA_")},
        "protocol": "local-legacy-conv0-v1",
        "query_isolation": "in-process-deepcopy-per-case" if inproc else "fresh-process-and-store-per-case"}
    _write_json(out.parent / "meta.json", metadata)
    worker = getattr(args, "worker", False)
    try:
        if worker or inproc:
            engine, snap = load_engine(data_dir)
        else:
            snap = load_snapshot(data_dir)
        sample = json.load(open(DATA, encoding="utf-8"))[0]
        cases = select_cases(sample, args)
        if not cases:
            raise ValueError("selection contains no cases")
    except BaseException as exc:
        out.touch(exist_ok=False)
        _write_json(out.parent / "summary.json", {"n": 0, "status": "blocked", "error": str(exc)})
        raise
    print(f"[ask] {len(cases)} questions against records={snap['n_records']}")
    t0 = time.time()
    rows = []
    with out.open("x", encoding="utf-8") as fh:
        _write_json(out.parent / "meta.json", {**metadata,
            "snapshot_sig": snap.get("sig"), "snapshot_context": snap.get("context"),
            "selected_ids": [c for c, _ in cases]})
        _write_json(out.parent / "summary.json", {**summarize(rows), "status": "running"})
        try:
            for cid, qa in cases:
                if inproc:
                    st = snap["stores"]
                    engine.turn_count = st["turn_count"]
                    if st.get("index") is not None:
                        # Detach any bound vector callable before copying so
                        # deepcopy never clones the engine through a method;
                        # bind the live callable afterwards.
                        _src_idx = st["index"]
                        _saved_vf = getattr(_src_idx, "vector_fn", None)
                        try:
                            if hasattr(_src_idx, "vector_fn"):
                                _src_idx.vector_fn = None
                            _idx_copy = copy.deepcopy(_src_idx)
                        finally:
                            if hasattr(_src_idx, "vector_fn"):
                                _src_idx.vector_fn = _saved_vf
                        engine._participant_recall_idx = _reattach_index_vectors(engine, _idx_copy)
                    if st.get("buffer") is not None and hasattr(engine, "hippocampal_buffer"):
                        engine.hippocampal_buffer = copy.deepcopy(st["buffer"])
                    engine._episodic_transcript = list(st["transcript"])
                    if st.get("episodic_indexer") is not None:
                        engine._episodic_indexer = copy.deepcopy(st["episodic_indexer"])
                    row = _ask_row(engine, cid, qa)
                elif worker:
                    row = _ask_row(engine, cid, qa)
                else:
                    row = isolated_row(data_dir, cid)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                rows.append(row)
                _write_json(out.parent / "summary.json", {**summarize(rows), "status": "running"})
        except BaseException:
            _write_json(out.parent / "summary.json", {**summarize(rows), "status": "interrupted"})
            raise
    _write_json(out.parent / "summary.json", {**summarize(rows), "status": "complete"})
    dt = time.time() - t0
    n = len(rows)
    hits = sum(r["exact"] for r in rows)
    print(f"[ask] {dt:.1f}s  exact={hits}/{n} = {hits / max(n, 1):.4f}")
    for m in ("strict", "normalized"):
        k = f"exact_{m}"
        print(f"[ask]   judge {m:10s} {sum(r[k] for r in rows) / max(n, 1):.4f}")
    print(f"[ask]   token F1        {sum(r['f1'] for r in rows) / max(n, 1):.4f}")
    _cats = {}
    for r in rows:
        _cats.setdefault(r.get("category"), []).append(r)
    for _c in sorted(_cats, key=lambda x: (x is None, x)):
        _g = _cats[_c]
        print(f"[ask]     cat {_c}: n={len(_g):3d} exact {sum(r['exact'] for r in _g) / len(_g):.3f}"
              f" f1 {sum(r['f1'] for r in _g) / len(_g):.4f}")
    ir = [r["item_recall"] for r in rows if r["item_recall"] is not None]
    if ir:
        print(f"[ask]   [diag] set-item recall {sum(ir) / len(ir):.3f} (n={len(ir)})")

    comparison = args.compare or getattr(args, "regression_from", "")
    status = 0
    if comparison:
        delta = diff_rows(read_rows(comparison), rows)
        _write_json(out.parent / "comparison.json", delta)
        print(json.dumps(delta, indent=2))
        if args.compare and any(delta[k] for k in ("changed", "new_ids", "unmeasured")):
            status = 3
    if getattr(args, "ledger_from", ""):
        base = read_rows(args.ledger_from)
        for row in base:
            row.setdefault("measurement_source", args.ledger_from)
        merged = merge_ledger(base, rows, sample, str(out))
        with (out.parent / "ledger.jsonl").open("x", encoding="utf-8") as fh:
            for row in merged:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return status


def main() -> int:
    import random
    import numpy as np
    random.seed(42)
    np.random.seed(42)
    os.environ["RAVANA_OFFLINE"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest", action="store_true")
    ap.add_argument("--ask", action="store_true")
    ap.add_argument("--data-dir", default=os.environ.get("RAVANA_DATA_DIR", ""))
    ap.add_argument("--all", action="store_true", help="ask every graded question")
    ap.add_argument("--failed-from", default="", help="cases.jsonl; ask only its misses")
    ap.add_argument("--compare", default="", help="cases.jsonl of the full run, for equivalence check")
    ap.add_argument("--regression-from", default="", help="cross-version per-case gains/losses (not equivalence)")
    ap.add_argument("--ledger-from", default="", help="complete prior ledger to retain unmeasured cases")
    ap.add_argument("--low-f1-from", default="", help="complete ledger; select passing rows below threshold")
    ap.add_argument("--low-f1", type=float, default=0.5)
    ap.add_argument("--case-id", default="", help="single-case worker selection")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--inproc", action="store_true", help="fast single-process replay with deepcopy per-case store isolation")
    ap.add_argument("--resource-manifest", default="", help="JSON list of semantic-resource paths used at ingest")
    ap.add_argument("--freeze-to", default="", help="copy freshly ingested stores before direct-reference queries")
    ap.add_argument("--reference-out", default="", help="trace for one first query on the actual ingestion engine")
    ap.add_argument("--reference-case", default="conv0_q1")
    ap.add_argument("--out", default="", help="write the replay trace here")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.worker and not args.case_id:
        ap.error("worker requires a single case ID")
    if sum(bool(x) for x in (args.all, args.failed_from, args.low_f1_from, args.case_id)) > 1:
        ap.error("choose only one case selection mode")
    if args.compare and args.regression_from:
        ap.error("equivalence and regression comparison are separate modes")
    if not args.data_dir:
        raise SystemExit("--data-dir is required (it holds the snapshot)")
    args.data_dir = str(Path(_norm_dir(args.data_dir)).resolve())
    if not (args.ingest or args.ask):
        raise SystemExit("choose --ingest or --ask")
    if args.ingest:
        if args.reference_out and not args.freeze_to:
            ap.error("--reference-out requires --freeze-to")
        return do_ingest(args.data_dir, args.resource_manifest, args.freeze_to,
                         args.reference_out, args.reference_case)
    return do_ask(args.data_dir, args)


if __name__ == "__main__":
    raise SystemExit(main())
