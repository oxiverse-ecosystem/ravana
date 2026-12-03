# WFA GloVe-present full bank with HRR bind cache — 5 h cap, COMPLETED, still FAIL

**Date:** 2026-11-29 → 2026-11-30. **Code:** the exact command in
`docs/investigations/WFA_HRR_BIND_CACHE.md`, run in the isolated worktree
`C:/Users/Likhith/Documents/projects/ravana_hrr_encode`, branch
`experiment/wfa-hrr-cache-5h` @ `fb7132a` (production code identical to
`perf/hrr-encode-cache` @ `c0fca05` on `main` as `c66e80c` in the PR #580 range).
**No gate, threshold, item, prompt, scoring rule or production default was
changed.** The only change from the earlier 3600 s run is `timeout 3600` →
`timeout 18000` (5 h) and distinct log/summary file names.

## Setup and invariants

- Env read from `/proc/<pid>/environ` of the live `timeout 18000` process:
  `RAVANA_HRR_BIND_CACHE=1`, `RAVANA_GLOVE_BOOT_MEMO=1`,
  `RAVANA_PRIOR_ACT_TRACE=1`, `RAVANA_OFFLINE=1`, `PYTHONHASHSEED=0`;
  `PYTHONPATH` pointed at the worktree's `ravana_ml/src`, `ravana/src`, `.`.
- Harness printed `items=272`,
  `manifest_sha256=119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164`
  (same frozen bank as all prior runs).
- Isolated store copy: `weights/ravana_weights.pkl`
  `181f1c6a…f80f` and `weights/ravana_glove_cache.npz` `92b3c65d…3931` were
  byte-identical before and after. `ravana_weights.db` changed because the
  engine's `dialogue_turns` table is written during `process_turn`; the graph
  tables (`concepts`, `edges`, `episodes`, `metadata`) are byte-identical to the
  matched OFF worktree's copy. The harness reported `save_attempts=0`; no graph
  save or gate change occurred. The parent store was never booted.
- Runner: `scratch/run_wfa_full_hrr_cache_5h.sh`; it flushes a marker every
  300 s to `scratch/wfa_5h_on_progress.log`. Log:
  `scratch/wfa_full_glove_hrr_cache_5h.log` (6,319,108 bytes, 2993
  `[ground_query] input=` lines, both phase headers present, one GloVe load,
  no exception).

## Result — completed inside the cap

| field | value |
|---|---|
| window | 29 Nov 21:32:41 → 30 Nov 02:28:15 IST |
| `WFA_FULL_EXIT` | **1** (not 124; no timeout) |
| `summary.elapsed_s` | **17426.3** (4 h 50 m 26 s), cap 18000 s |
| `full_bank_verdict` | true |
| `pass` | false — final line `FAIL WFA (unsaturated) -- criteria not met` |
| `instrument_controls` | G1a, G1b, G2, G3, G4, G5, G7 all true |
| `hard_fails` | all six zero (no network, no saves, no attribution leak) |
| `saturation_gate` | FLAG (`wfa_valid=100`), unchanged |

### Process-dissociation arm (primary / sealed)

`wfa_valid=1.0`, `abstain=1.0`, `delta=1.0`, `decoy_reject=1.0` on both
pools; `I=0`, `E=0`, `R=0`, `F=0`, `exclusion_margin=0`, `withdrawal_rate=0`,
`own_decision_rate=0`, `pd_unparseable_rate=1.0` on both pools.
`arm_call_counts`: inclusion 192, exclusion 192, invalidation 132,
parametric 132, forced_choice 192 — full bank, no bounded diagnostic.

39/49 rules pass. The 10 failing rules are the unchanged PD gates:
`PD_R_primary/sealed>=0.25`, `PD_exclusion_margin_primary/sealed>=0.10`,
`PD_exclusion_credible_primary/sealed>=0.70`,
`invalidation_withdrawal_primary/sealed>=0.50`,
`unparseable_ceiling_primary/sealed`.

### Internal-source arm (prior-act + graph-derived context)

`internal_source.pass = true`, all rules true, no `missing_conditions`,
`flag_restored=true`, `max_per_pool=0` (full bank), n=65 primary / 67 sealed.

| pool | credible correct | discredited correct | unknown correct | anti-tautology |
|---|---:|---:|---:|---|
| primary | 1.0000 | 1.0000 | 1.0000 | PASS |
| sealed  | 0.9254 | 1.0000 | 1.0000 | PASS |

## Verdict

- **The GloVe-present full 272-item run completes with the HRR cache under a
  18000 s cap.** The earlier 3600 s caps (ON 616 input lines, OFF 589) were
  genuinely insufficient; this run reached both phase headers, wrote the
  summary and exited 1 rather than 124.
- **WFA still FAILs.** The endpoint is `pass=false`, exit 1, with the same PD
  articulation deficit (`R=0`, withdrawal 0, `pd_unparseable_rate=1.0`) as the
  completed no-GloVe run (855.5 s, `WFA_GLOVE_BOOT_MEMO.md` §4). No gate or
  threshold was relaxed to obtain this measurement.
- The internal-source mechanism still passes at full-bank scale on the
  GloVe-present store; the sealed credible rate is 0.9254 here versus 0.9552
  on the no-GloVe store (different store state, unchanged grader).
- **Matched OFF arm was not run.** A second arm needs another ~4 h 50 m; it is
  not affordable in this measurement window and the earlier capped A/B already
  measured the ON/OFF full-bank progress ratio at 1.046. This report is an ON
  endpoint, not a cache-caused delta claim.

## Artifacts (committed under `scratch/`, force-added because `scratch/` is gitignored)

- `scratch/run_wfa_full_hrr_cache_5h.sh`, `scratch/wfa_5h_on_progress.log`
- `scratch/wfa_full_glove_hrr_cache_5h.log`,
  `scratch/learn5_wfa_hrr_cache_5h_summary.json`,
  `scratch/learn5_wfa_hrr_cache_5h_probes.jsonl`
- `scratch/report_wfa_hrr_5h.py` (read-only reader of harness-emitted fields)
- `scratch/run_wfa_full_hrr_off_5h.sh` (prepared matched control, not executed)
