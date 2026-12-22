#!/usr/bin/env python3
"""Ingest a LoCoMo dialogue ONCE, then re-ask any subset of its questions in seconds.

Why this exists: ingest is 438 full engine turns (~20-26 min) and question answering is seconds. A
stage that changes the answer path should be measured on the questions it targets, not by paying the
ingest cost again and again. This harness snapshots the in-memory stores the answer path reads
(participant-scoped utterance index, hippocampal buffer, episodic transcript, turn counter) after one
ingest, and restores them into a fresh engine for each replay.

The snapshot is only valid for the code that produced it: the answer path is pure over these stores,
but a change to `add_turn` (what a record contains) invalidates it — hence the recorded signature, and
the refusal below rather than a silently wrong replay.

Usage
  python scripts/locomo_replay.py --ingest --data-dir /tmp/locomo0
  python scripts/locomo_replay.py --ask --data-dir /tmp/locomo0 --all
  python scripts/locomo_replay.py --ask --data-dir /tmp/locomo0 \
      --failed-from reports/traces/<run>/cases.jsonl --out reports/traces/<run-new>/cases.jsonl

Equivalence rule: a snapshot replay of ALL questions must reproduce the full run's hits before any
subset number is trusted. `--ask --all` prints the comparison against `--compare` when given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "ravana", "src"), os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.eval_longmem import (  # noqa: E402
    make_engine, grade, grade_all, gold_item_recall,
)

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
            if txt:
                utter.append(f"{spk}: [image: {cap}] {txt}" if cap else f"{spk}: {txt}")
        n += 1
    return utter


SCHEMA_VERSION = 2          # bump when a record dict gains/loses a key


def _sig():
    """Fingerprint of what determines a RECORD, not of the whole file.

    Hashing whole modules made every answer-path edit force a 13-minute re-ingest, which defeats the
    point of the harness — and the guard then either blocks useful work or gets bypassed, both worse
    than a precise check. What must invalidate a snapshot is a change to how a record is BUILT:
    `ParticipantRecall.add_turn`, the triple extractor it calls, and the buffer's own `add`. Scoring
    changes (weights, branches, answer assembly) do not touch the stored records and must not.
    """
    import inspect
    import ravana.chat.participant_recall as PR
    h = hashlib.sha256()
    h.update(str(SCHEMA_VERSION).encode())
    for fn in (PR.ParticipantRecall.add_turn, PR.extract_deictic_triples):
        try:
            h.update(inspect.getsource(fn).encode())
        except (OSError, TypeError):
            pass
    try:
        from ravana.core.hippocampal_buffer import HippocampalBuffer
        h.update(inspect.getsource(HippocampalBuffer.add).encode())
    except Exception:
        pass
    return h.hexdigest()[:16]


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


def do_ingest(data_dir: str) -> int:
    os.environ.setdefault("RAVANA_OFFLINE", "1")
    os.environ["RAVANA_DATA_DIR"] = data_dir
    os.makedirs(data_dir, exist_ok=True)
    sample = json.load(open(DATA, encoding="utf-8"))[0]
    utter = build_utterances(sample)
    print(f"[ingest] utterances={len(utter)} data_dir={data_dir}")
    t0 = time.time()
    engine = make_engine("_locomo_0")
    for u in utter:
        try:
            engine.process_turn(u)
        except Exception:
            pass
    dt = time.time() - t0
    stores = _stores(engine)
    if stores["index"] is None:
        print("[ingest] FATAL: no participant index was created during ingest")
        return 2
    snap = {"sig": _sig(), "stores": stores, "utterances": len(utter),
            "ingest_seconds": round(dt, 1), "n_records": len(stores["index"].records)}
    path = os.path.join(data_dir, SNAP_NAME)
    with open(path, "wb") as fh:
        pickle.dump(snap, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[ingest] {dt:.1f}s  records={snap['n_records']}  "
          f"buffer_facts={len(getattr(stores['buffer'], '_all_facts', []) or [])}  "
          f"transcript={len(stores['transcript'])}\n[ingest] snapshot -> {path} "
          f"({os.path.getsize(path) / 1e6:.1f} MB)")
    return 0


def load_engine(data_dir: str):
    os.environ.setdefault("RAVANA_OFFLINE", "1")
    os.environ["RAVANA_DATA_DIR"] = data_dir
    path = os.path.join(data_dir, SNAP_NAME)
    if not os.path.exists(path):
        raise SystemExit(f"no snapshot at {path} — run --ingest first")
    with open(path, "rb") as fh:
        snap = pickle.load(fh)
    if snap.get("sig") != _sig():
        raise SystemExit(
            "snapshot is STALE: participant_recall.py or hippocampal_buffer.py changed since ingest.\n"
            "  Re-run --ingest. Silently replaying a stale record layout would measure nothing.")
    engine = make_engine("_locomo_0")
    st = snap["stores"]
    if st.get("index") is not None:
        engine._participant_recall_idx = st["index"]
    if st.get("buffer") is not None and hasattr(engine, "hippocampal_buffer"):
        try:
            engine.hippocampal_buffer = st["buffer"]
        except Exception:
            pass
    if st.get("transcript"):
        try:
            engine._episodic_transcript = list(st["transcript"])
        except Exception:
            pass
    if st.get("episodic_indexer") is not None:
        try:
            engine._episodic_indexer = st["episodic_indexer"]
        except Exception:
            pass
    try:
        _n_ep = len(engine._all_episodic_records())
        if _n_ep <= len(getattr(engine, "_episodic_transcript", []) or []):
            print(f"[ask] WARNING: only {_n_ep} episodic records restored (transcript ring only) — "
                  "the temporal path will drift; re-run --ingest with the indexer snapshotted.")
    except Exception:
        pass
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
        failed = set()
        with open(args.failed_from, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("exact") != 1.0:
                    failed.add(row["case_id"])
        cases = [(c, qa) for c, qa in cases if c in failed]
        print(f"[ask] failed-subset from {os.path.basename(args.failed_from)}: {len(cases)} questions")
    if args.limit:
        cases = cases[: args.limit]
    return cases


def do_ask(data_dir: str, args) -> int:
    engine, snap = load_engine(data_dir)
    sample = json.load(open(DATA, encoding="utf-8"))[0]
    cases = select_cases(sample, args)
    print(f"[ask] {len(cases)} questions against records={snap['n_records']}")
    t0 = time.time()
    rows = []
    for cid, qa in cases:
        q, gold = qa["question"], str(qa["answer"])
        try:
            engine._last_recall = None
            resp = engine.process_turn(q) or ""
        except Exception as e:                                  # noqa: BLE001
            resp = f"<error: {e}>"
        ex, f1 = grade(resp, gold)
        rows.append({
            "case_id": cid, "category": qa.get("category"), "question": q,
            "gold": gold, "response": resp, "exact": ex, "f1": f1,
            "strategy": str(getattr(engine, "_last_strategy", "") or ""),
            "gold_evidence": qa.get("evidence") or [],
            "item_recall": gold_item_recall(gold, resp),
            "recall": getattr(engine, "_last_recall", None),
            **grade_all(resp, gold),
        })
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

    if args.compare:
        base = {}
        with open(args.compare, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    base[r["case_id"]] = r
        pa = pb = same = diff = 0
        for r in rows:
            b = base.get(r["case_id"])
            if not b:
                continue
            if b.get("exact") == 1.0 and r["exact"] == 1.0:
                pa += 1
            elif b.get("exact") == 1.0:
                pb += 1
            if b.get("response") == r["response"]:
                same += 1
            else:
                diff += 1
        print(f"[ask] vs full run: both_hit={pa} lost={pb} identical_response={same} differing={diff}")
        if diff:
            print("[ask] EQUIVALENCE FAILED — do not trust subset numbers from this snapshot")
            for r in rows[:400]:
                b = base.get(r["case_id"])
                if b and b.get("response") != r["response"]:
                    print(f"   [{r['case_id']}] full={b.get('response')[:90]!r}")
                    print(f"                replay={r['response'][:90]!r}")
                    break
        return 0 if diff == 0 else 3

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[ask] wrote {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest", action="store_true")
    ap.add_argument("--ask", action="store_true")
    ap.add_argument("--data-dir", default=os.environ.get("RAVANA_DATA_DIR", ""))
    ap.add_argument("--all", action="store_true", help="ask every graded question")
    ap.add_argument("--failed-from", default="", help="cases.jsonl; ask only its misses")
    ap.add_argument("--compare", default="", help="cases.jsonl of the full run, for equivalence check")
    ap.add_argument("--out", default="", help="write the replay trace here")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not args.data_dir:
        raise SystemExit("--data-dir is required (it holds the snapshot)")
    args.data_dir = _norm_dir(args.data_dir)
    if not (args.ingest or args.ask):
        raise SystemExit("choose --ingest or --ask")
    if args.ingest:
        return do_ingest(args.data_dir)
    return do_ask(args.data_dir, args)


if __name__ == "__main__":
    raise SystemExit(main())
