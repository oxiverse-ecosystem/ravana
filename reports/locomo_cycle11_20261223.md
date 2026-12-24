# LoCoMo Cycle 11 Verification Report (Reverted Regression)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Trace:** `reports/traces/20261223_cycle11_full/cases.jsonl`
- **Prior Trace:** `reports/traces/20261223_cycle10b_full/cases.jsonl` (`82/154 = 0.5325`, `0.4133` F1)
- **Outcome:** Reverted — 2-sentence window probes and single-stem `conj_frame` caused `conv0_q107` and `conv0_q111` to regress (`82/154 -> 80/154`, F1 `0.4133 -> 0.4069`). Codebase restored to verified Cycle 10b state (`82/154 = 0.5325`).
