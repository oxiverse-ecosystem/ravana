# TRA-K full-bank runner: runtime profile, root cause and bounded resume path

Scope: runner-only instrumentation in `scratch/m123_combined_runner.py`. No gate,
threshold, item, prompt, gold key, scorer or production default path was changed.
Base `cffeec3` (`main`), isolated worktree
`C:/Users/Likhith/Documents/projects/ravana_trak_perf`, branch
`perf/trak-full-bank-resume`.

## Boot-free checks (before any engine boot)

* `scratch/m123_combined_runner.py --self-test`: `SELFTEST OK`
  (preflight, arbitration wiring, taught-focus selector and all SHA pins clean).
* `scratch/bootfree_resume_selftest.py`: 7/7 PASS — structural row count 40
  validated against `FakeBackend`; completed items skipped; all detail rows
  rebuilt; latest cumulative counter/backend state restored; elapsed time
  accumulated; incomplete checkpoint rejected (fail closed).
* Bank census: 400 items total; the shipped selector with no cap returns **4**
  items, with an explicit full-bank cap returns **400**.

## Profile of the reported slow path

One `tra_k_0020` (k=8) item through the shipped `mtk.run_sweep` + the runner's
`ArmBackend`, fresh per-item store copy, GloVe cache present, `OFF` arm, 424
engine turns. `cProfile` sorted by cumulative time, unmodified engine code
(`scratch/profile_trak_perf.py`, `scratch/perf_glove_ab.json`):

| phase / hotspot | measured |
|---|---:|
| fresh store copy (64 MB pkl + 9 MB db + junk) | **0.52 s/item** |
| first engine boot (GloVe cache load, 400,001 vectors) | **1.7 s** |
| whole item sweep (cProfile) | 272.4 s |
| `re._compile` | 671,703 calls, **108.7 s cumulative** |
| `re._compiler.compile` | 142,990 real compiles, 101.7 s |
| `re`/`sre_parse` `_parser.parse` | 142,990 calls, 59.9 s |
| `CoherenceNetwork.settle` (ECHO) | 274 calls, **64.3 s** |
| `numpy.clip` inside `settle` | 5,118,277 calls, 46.8 s |
| `_sleep_consolidate` | 31 calls, 39.3 s |

Warm unprofiled repeats of the same item: 126.0 s (cold process), 82.4 s,
75.0 s, 71.2 s. Two arms with identical flags run in the same process did
**not** produce byte-identical row digests (4 unique digests for 4 arms), so
that A/B cannot attribute a speedup to any flag; the numbers above are a
profile of where time goes, not a flag-effect measurement.

The per-item cost is therefore dominated by **in-turn hot loops** (dynamic
regex compilation / cache thrash and scalar `np.clip` in ECHO settle), not by
fresh store copies (~0.5 s), repeated GloVe loads (~2 s per boot), or graph
growth across items (each item has its own fresh store). No gate or scoring
change was made on the basis of this profile.

A second, independent finding: with no `--max-per-pool` the runner silently
selects only 2 items per pool (`args.max_per_pool or 2`), so the reported
"400-family full run" could never have started 400 items. `--full-bank` now
selects all 400 explicitly.

## Runner-only changes

* `--resume` — one atomic JSON checkpoint per item beside `--out`
  (`<report>.json.checkpoints/<item_id>.json`), containing the 40 detail rows,
  cumulative hook/backend counters and the provenance-view union. Later
  invocations skip completed items and rebuild the aggregate from those DETAIL
  rows; a partial/corrupt checkpoint fails closed. The sweep still calls the
  unmodified `mtk.run_sweep` for each item.
* `--glove-memo {0,1}` (default 1) — enables the repository's existing
  default-off, vector-identical `RAVANA_GLOVE_BOOT_MEMO` for runner-owned boots.
* `--re-cache N` (default 8192) — enlarges CPython's private regex caches for
  this runner process; compiled `Pattern` objects are immutable, so match
  results cannot change.
* `--full-bank` — score every bank item instead of the silent 4-item default.

No production file under `ravana/src/` was edited.

## Equivalence evidence (executed, not projected)

Resumable ARBITRATION 20/pool replication with the same selector, store and
gates as the frozen replication, split into three `timeout 2700 s` chunks
(15 + 16 + 9 items; 46 `ITEM_SKIP` replays across chunks):

* `ENDPOINTS_BYTE_IDENTICAL=True` — all 19 keys in BOTH pools identical to
  `scratch/m123_ab_out_f5fix/trak_arb.json` (far 1.0/0.95, near 1.0/0.95,
  delayed 1.0/1.0, retention 1.0/1.0, growth 1.0/1.0, foil/negative 0/0).
* Counters identical: 7118 turns / 7118 `process_turn`, 80 boots, 833 emitted
  picks, 1102 arbitration calls. `status=OK`, `scored=true`, no falsifiers.
  Store start hashes match the frozen report.
* Resume markers: `CHECKPOINT_RESUME 0 of 40`, then `15 of 40`, then
  `31 of 40`; 40/40 items flushed, one 40-row checkpoint each.
* Elapsed 6473.9 s versus the frozen single-process 6097.4 s. **No raw
  speedup was measured** (about 6 % slower, attributable to three process
  cold starts plus re-running the gates each chunk). The value delivered here
  is bounded, loss-tolerant completion, not a faster per-item engine.
  Full-bank ETA from the measured 161.8 s/item is ~18 h per arm; each
  invocation is capped at 45 min and any kill costs at most one item.

Evidence: `scratch/equivalence_result.txt`, `scratch/perf_glove_ab.json`,
`scratch/clean_re_ab.json`, `scratch/m123_perf_out/driver.log`.

## Exact full-bank command

Run `scratch/run_full_bank_resumable.sh` from the worktree. Core invocation
(repeated with a 2700 s cap until `ITEMS_DONE >= 400`):

```bash
cd C:/Users/Likhith/Documents/projects/ravana_trak_perf
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
export TRAK_CHANNEL_JSON="$PWD/scratch/trak_channel_from_substrate.json"
PY=C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe
timeout 2700 "$PY" scratch/m123_combined_runner.py --stage trak \
  --arm ARBITRATION --tag arb --full-bank --resume \
  --base "$PWD/scratch/full_bank_data" \
  --out "$PWD/scratch/full_bank_out/trak_arb.json"
```

`--full-bank` is required: without it the selector silently keeps 4 items.
The script loops all five arms (OFF, OFF2, M123, ARBITRATION, SHAM), each with
up to 32 bounded chunks. Do not edit gates/thresholds/items/scoring when
re-running; compare the resulting `endpoints` dicts as above.
