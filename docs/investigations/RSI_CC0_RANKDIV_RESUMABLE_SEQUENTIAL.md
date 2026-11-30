# RSI-CC0 rank-diverse — resumable sequential arms (2026-11-30)

Worktree: `C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv`
Branch: `experiment/rsi-cc0-rankdiv-unsat`.

## 1. What failed and what changed

The pre-registered parallel run (`RSI_CC0_RANKDIV_NO_ENDPOINT.md`) launched
three 4 h arms at n=14/pool. All three were killed mid-turn: no arm report, no
evaluator input, no endpoint. This note is an EXECUTION repair only:

* arms now run **one after another** (`scratch/rsi_cc0_rankdiv_sequential_live_driver.sh`);
* each scored item is flushed as an atomic per-item checkpoint beside `--out`;
* a later `--resume` invocation rebuilds detail rows + cumulative counters from
  those checkpoints, skips completed items and re-emits the arm report.

Nothing else changed: F1–F11 (`rsi_cc0_evaluator_repaired.py`), B1–B4
(`rsi_cc0_rankdiv_evaluate.py`), the rank-diverse cover selector, the repaired
evaluator, the subject-scoped licensed confidence write, the negation-veto
articulation, the ladder values, and every shipped gate/TH/item/prompt/scorer/
confidence value are byte-identical. No production file is modified.

## 2. Checkpoint contract

* `scratch/rsi_cc0_rankdiv_sequential.py` patches the frozen
  `m123_cc0_runner` **in process**: `CHECKPOINT_SCHEMA =
  "rsi-cc0-rankdiv-resume-v1"`, `expected_rows_per_item() == 96`
  (`4 k-levels x (4 conditions x 4 arms + 2 permutation probes x 4 arms)`).
* Each item: fresh isolated seed store (`runner.seed_data_dir`) under
  `arm_dir/item_<item_id>`, one unmodified `measure_rsi_cc0.run_sweep([item])`,
  then `os.replace` of a `<item_id>.json` detail record containing the 96 rows,
  a cumulative backend/counter snapshot and the driver's own counters.
* Fresh and resumed runs therefore have identical item semantics: no item
  inherits another item's in-memory graph. A killed chunk costs at most one item.
* The fake certification sweep and all non-resume runs go through the
  UNMODIFIED shipped `run_sweep`; the checkpoint path is live-RSI + `--resume`
  only.
* Fail-closed: an incompatible, duplicate or incomplete checkpoint aborts the
  arm (no score) instead of silently dropping rows.

## 3. Verification

### Boot-free self-test (`--self-test`, no engine boot)

`scratch/rsi_cc0_rankdiv_sequential_selftest.console` holds two PASS blocks:
the original six rankdiv checks, and eleven new checks covering resume skip,
detail-row rebuild, state/counter restoration, row stitching, truncated-checkpoint
fail-closed behaviour, and `report_rebuild_identical` (frozen `summarize()` on
rebuilt rows equals the uninterrupted fake sweep).

### End-to-end checkpoint resume (real engine, n=1/pool smoke)

* Run 1: 2 items, 553 s, `ITEM_DONE` twice, two checkpoint files, arm report
  written (`scratch/rsi_cc0_rankdiv_seq_smoke/`).
* Run 2 (`--resume`): 8 s, `ITEM_SKIP` twice, `CHECKPOINT_REBUILD rows=192`,
  report rebuilt with **identical endpoints and counters** to run 1.

### Instrument bug found and fixed before the scored run

The first smoke augmented B2 with `neg_reject_emitted = 0` although the
articulation had fired: launching via the driver imported it twice
(`__main__` plus a named import), so the emission counter and the augmented
report read different module instances. `sequential.py` now reuses the running
`__main__` driver instance instead of re-importing it. The relaunched full run
shows `neg_veto_detected=16` **and** `neg_reject_emitted=16` in its first
per-item checkpoint; no gate, evaluator or pre-registered rule was changed.

## 4. Live protocol

```
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv
CAP=2400 MAX_CHUNKS=14 NP=14 bash \
  scratch/rsi_cc0_rankdiv_sequential_live_driver.sh
```

Three arms in order (READ `M1+M2+M3`, SHAM, OFF), isolated stores under
`scratch/rsi_cc0_rankdiv_data/<tag>`, `PYTHONHASHSEED=0`, `RAVANA_OFFLINE=1`,
GloVe memo on, 40 min per chunk with automatic `--resume` until the report is
complete or `MAX_CHUNKS` is exhausted. The rank-diverse cover at n=14/pool is
unchanged (`rsi_cc0_rankdiv_cover_checklist.json`).

Evaluate with the frozen path (no edits):

```
C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe \
  scratch/rsi_cc0_rankdiv_evaluate.py
```

## 5. Live result

_Pending the sequential run; filled in from
`scratch/rsi_cc0_rankdiv_out/evaluator_ranked.json` once all three reports exist._
