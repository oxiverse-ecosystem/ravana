# Brain-gap workstreams — LoCoMo conv-0 result (2026-12-24)

**Research gate:** `docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md`.
**Split:** conversation-0 development split only, `n=154`, seed=42.
**Environment:** `RAVANA_OFFLINE=1`, `RAVANA_TEST_MODE=1`,
`PYTHONHASHSEED=42`. GloVe cache absent; WordNet corpus absent; local
immutable resource manifest `scratch/local_resources_20261224_v2.json`.
All numbers below are the same-condition baseline vs the final code.

## Baseline (clean snapshot, pre-mechanism)

- exact **69/154 = 0.4481**, token F1 **0.3450**.
- trace: `reports/traces/20261224_brain_gaps_baseline/cases.jsonl`
- failed cohort: **85/154** cases (cat-4 41, cat-1 22, cat-2 13, cat-3 9).

## Failed-cohort replay (final code)

- n=85, exact **0/85**, response F1 **0.1802**.
- recovered: **0**, lost: **0**, changed responses: **0**.
- trace: `reports/traces/20261224_brain_gaps_failed/cases.jsonl`.

## Verdict

**H1 (relational slots) — NOT CONFIRMED on LoCoMo.** The learned relational
store is wired only as a fallback when the existing recall abstains, so no
baseline hit can regress. On the 85 failures it produced no exact answer:
offline snapshot analysis showed it fires on 35/85 but with 0 exact and 21
potential losses if allowed to intercept early. The parser's patient-phrase
extraction is not yet precise enough for open-domain multi-value retrieval;
this is recorded as a negative benchmark result rather than tuned with a
string rule. The unit-level mechanisms (multi-value slots, frame precedence,
multi-hop traversal, adaptive set stopping) are verified in
`tests/unit/test_relational_store.py`.

Workstreams 2–5 have their measurement evidence in
`reports/brain_gaps_fronts_20261224.md` and their unit tests in
`tests/unit/test_*`. No claim is made that the full 154-case score improved.

Repro:
```
RAVANA_OFFLINE=1 RAVANA_TEST_MODE=1 PYTHONHASHSEED=42   .venv/bin/python scripts/locomo_replay.py --ask   --data-dir scratch/locomo_snap_final24c   --failed-from reports/traces/20261224_brain_gaps_baseline/cases.jsonl   --out reports/traces/20261224_brain_gaps_failed/cases.jsonl
```
