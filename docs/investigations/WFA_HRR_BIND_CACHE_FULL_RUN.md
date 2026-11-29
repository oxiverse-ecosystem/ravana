# WFA GloVe-present full-bank run with HRR bind cache — RUNTIME-BLOCKED

**Date:** 2026-11-29. **Code:** `perf/hrr-encode-cache` @ `c0fca05`; the same
production commit is on `main` as `c66e80c` (PR #580 range). **No gate,
threshold, item, prompt, scoring rule or production default was changed.** The
only difference between arms is the `RAVANA_HRR_BIND_CACHE` environment flag.

## Setup and invariants

- Arm ON ran in the isolated worktree
  `C:/Users/Likhith/Documents/projects/ravana_hrr_encode` with its own copied
  `weights/` store. Exact command from `docs/investigations/WFA_HRR_BIND_CACHE.md`,
  with `RAVANA_HRR_BIND_CACHE=1`, `RAVANA_GLOVE_BOOT_MEMO=1`,
  `RAVANA_PRIOR_ACT_TRACE=1`, `RAVANA_OFFLINE=1`, `PYTHONHASHSEED=0`,
  `timeout 3600`.
- Arm OFF (matched control, cache **unset**, otherwise byte-identical command)
  ran in a second isolated worktree
  `C:/Users/Likhith/Documents/projects/ravana_hrr_wfa_off` @ `c0fca05`, with a
  byte-identical copied store. SHA-256 of both stores before AND after the runs:
  `ravana_weights.pkl` `181f1c6a…f80f`, `ravana_weights.db` `48057b89…6e18`,
  `ravana_glove_cache.npz` `92b3c65d…3931` — no save, no store mutation.
- Process environments were read from `/proc/<pid>/environ`: ON had all five
  flags including `RAVANA_HRR_BIND_CACHE=1`; OFF had the four shared flags and
  **no** `RAVANA_HRR_BIND_CACHE` entry.
- Runner: `scratch/run_wfa_full_hrr_ab.sh` (both arms sequential, one 3600 s
  `timeout` each). Scripts/results/logs: `scratch/report_wfa_hrr_ab.py`,
  `scratch/wfa_full_glove_hrr_cache.log`, `scratch/wfa_full_glove_hrr_off.log`.
- Harness printed `items=272`, `manifest_sha256=119b9d91fe43a060…` on both arms
  (same frozen bank; `--validate-only` also reports all 272 items valid).
- An unrelated TRAK/M123 engine process (different store) was active until
  ~18:45, i.e. during the first ~38 min of the ON arm; this would depress, not
  inflate, ON throughput.

## Result — both caps hit, no endpoint

| arm | start | exit | code | `[ground_query] input=` lines | PD header | summary/probes |
|---|---|---|---:|---:|---|---|
| ON (cache=1) | 18:07:51 | 19:07:53 | **124** | 616 | absent | absent (`NO_SUMMARY_ON`) |
| OFF (cache unset) | 19:07:53 | 20:07:58 | **124** | 589 | absent | absent (`NO_SUMMARY_OFF`) |

Both logs are ~1.6 MB, show exactly one `[GloVe] Loaded 400001 projected
vectors` line, zero exceptions, the `--- answer-only arm` header, and **no**
`--- process-dissociation arms` / `--- internal-source arm` header. The caches
were therefore never scored. ON/OFF progress ratio at full-bank scale is
616/589 = **1.046**, far below the 1.79× measured on the 3-item slice: most
full-bank cost lies outside the cached binding primitive. Both runs are slower
than the completed no-GloVe run (855.5 s, 2981 input lines); the earlier
no-cache GloVe run also hit 3600 s with 646 lines and no summary.

## Verdict

- **The full 272-item GloVe-present run does NOT complete within the
  pre-registered 3600 s cap, with or without the HRR bind cache.** No R/F,
  wfa_valid, withdrawal, internal-source rates, PASS/FAIL or elapsed_s endpoint
  exists for this condition — a timeout is not a score.
- **WFA still FAILs.** The last complete full-bank run (no-GloVe store, both
  flags; `WFA_GLOVE_BOOT_MEMO.md` §4) had `pass=false`, exit 1, with the PD gates
  failing (`R=0`, withdrawal 0, `unparseable_rate=1.0`) and internal-source
  `pass=true`. This run produced no evidence that the GloVe-present condition
  changes that verdict, and changed no gate or scoring rule that could do so.
- Not a PASS, not a new FAIL measurement: **runtime-blocked**. No threshold,
  item, prompt or scoring change was made to obtain a number.

## Next work item

Before any GloVe-present endpoint can be claimed, profile the remaining
full-bank hotspot (the focused slice profiled only 13 turns) and remove it with
a byte-identical A/B, or fund a longer cap as an explicitly new measurement
condition. Do not tune gates or thresholds to create headroom.
