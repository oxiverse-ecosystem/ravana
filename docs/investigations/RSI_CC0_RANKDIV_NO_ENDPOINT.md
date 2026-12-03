# RSI-CC0 rank-diverse run — no endpoint (2026-11-30)

The pre-registered rank-diverse unsaturated RSI-CC0 A/B was launched with
three arms in parallel (`M1+M2+M3`, `SHAM`, `OFF`), 14 items/pool each,
isolated stores, 4 h (`timeout 14400`) per arm.

Outcome: `DRIVER_DONE` at 10:47:59Z, `DRIVER_SHELL_EXIT=0`, but **no arm
report was written**. Logs end mid-turn (`ground_query` lines); all three
processes were killed by their caps before producing `rsi_<tag>.json`.

Therefore:
- no endpoint, no PASS/NO-GO claim;
- the evaluator could not run (`FileNotFoundError` for `rsi_m123.json`);
- raw logs are preserved as evidence of a runtime/instrument failure, not a
  benchmark result.

Next work item: resumable/checkpointed sequential arms (or a realistic cap)
with the same pre-registered F1–F11 and B1–B4 rules. No gate, threshold,
item, prompt, scoring or confidence change.
