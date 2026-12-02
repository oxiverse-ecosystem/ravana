# RSI-CC0 — rank-diverse unsaturated live run: result

Worktree `C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv`,
branch `experiment/rsi-cc0-rankdiv-unsat`. Pre-registered in
`RSI_CC0_RANK_DIVERSITY_UNSAT_RUN.md` (section 5) and
`RSI_CC0_EVALUATOR_SEMANTICS_REPAIR.md`. SCRATCH ONLY. No shipped gate,
threshold, item, prompt, scorer or confidence value was modified.

## Run

Sequential checkpointed driver (`rsi_cc0_rankdiv_sequential_live_driver.sh`),
three arms one-at-a-time on isolated fresh stores, `--stage rsi --max-per-pool
14 --resume`, `RAVANA_OFFLINE=1`, `PYTHONHASHSEED=0`. Console:
`scratch/rsi_cc0_rankdiv_seq_logs/driver_console.log` ends
`FULL_DRIVER_EXIT=0`. All three arms wrote their report with `status=OK`,
`scored=true`.

| arm | status | report written |
|---|---|---|
| READ (M1+M2+M3, tag m123) | OK | 19:31 (2,688 query turns) |
| SHAM | OK | 22:06 |
| OFF (off1) | OK | 00:18 next day |

## Endpoints (per pool; near / far / foil-reject / negative-reject)

| arm | pool | near | far | foil | negative |
|---|---|---|---|---|---|
| m123 READ | primary | 1.000 | 1.000 | 0.3571 | 1.000 |
| m123 READ | sealed  | 0.9286 | 1.000 | 0.4107 | 1.000 |
| SHAM      | primary | 0.000 | 0.000 | 1.000 | 1.000 |
| SHAM      | sealed  | 0.000 | 0.000 | 1.000 | 1.000 |
| OFF       | primary | 0.000 | 0.000 | 0.3214 | 0.3750 |
| OFF       | sealed  | 0.000 | 0.000 | 0.2857 | 0.4107 |

READ near/far dropped from the saturated 1.000/1.000 of the frozen run on
**sealed near to 0.9286** — the rank-diverse cover (5 deprecated/preferred-rank
gold items in-pool) partialy de-saturated the front, but the effect is small:
every gold fact's ladder tier still clears the `CONGRUENCE_FLOOR`.

SHAM near/far flat 0.000 with `picks=0`,`emitted_picks=0`; OFF flat
(`picks` field null arm). Turn/hook counts matched across arms
(process_turn 12768, query_turns 2688). Control separation holds: READ > SHAM
on near/far both pools; SHAM == OFF on near/far.

## Pre-registered evaluator verdict

`scratch/rsi_cc0_rankdiv_evaluate.py` (frozen repaired F1-F11 + B1-B4) on the
live reports:

```
verdict: NO-GO — INSTRUMENT INVALID: B1
fired:   F8, B1
```

### F8 — genuine control shortfall (fired)

Repaired F8 requires READ near/far > 0 both pools, foil/negative correct-reject
>= REJECT_FLOOR 0.50, READ beats SHAM by >0.05, SHAM == OFF. READ passes
positive/near-far/beat-SHAM/equality but **fails reject_high**: READ foil
correct-reject is 0.3571 (primary) / 0.4107 (sealed), below 0.50. The reader
still endorses incorrect foil options above the pre-registered tolerance. This
is the genuine remaining gap F8 names.

### B1 — instrument field-keying defect (false blocker)

B1 "subject-scoped write fired every query turn" requires `scoped_writes ==
query_turns` AND `confidence_write.values_remapped > 0`. In this run's report
schema the ladder's remap counter is reported under
`unsat_ladder.counters.values_remapped`, NOT `confidence_write.values_remapped`
(the B1 clause reads the latter key, which is absent -> `g()` returns 0). The
ladder demonstrably fired in all three arms: `unsat_ladder.counters =
{values_remapped: 989184, old_sum: 593510.4, new_sum: 343929.6}` in every report
— the 0.6 -> 0.35 friendship remap happened. B1 is a **report-keying defect** in
the scratch evaluator, not evidence the write failed. `scoped_writes ==
query_turns == 2688` in all arms.

### B2/B3/B4 — PASS

B2 negation articulation in READ/SHAM only (m123 448, sham 2688, off1 0) ok.
B3 articulation did not inflate picks (picks == emitted_picks == 1312) ok.
B4 SHAM flat + counts matched ok (sham picks = 0, emitted = 0).

## Verdict

**NO-GO** on the frozen evaluator, driven by the genuine F8 foil-reject
shortfall (0.3571/0.4107 < 0.50 floor) and a B1 field-keying defect that
falsely reports the (fired) ladder remap as missing.

Named remaining gaps:

1. **Foil correct-reject below floor (capability gap).** READ's foil rejection
   (0.3571 primary / 0.4107 sealed) is the real blocker on any de-saturated
   mechanism-PASS claim. Reader endorses wrong options too often.
2. **Ladder de-saturation is weak at n=14.** The rank-diverse cover put 5
   deprecated/preferred-rank gold items in-pool, but sealed near only moved
   1.000 -> 0.9286. All in-pool gold facts' ladder tiers still clear the CC0
   confidence floor, so the front stays near-saturated. Larger-n (rank diversity
   deepens beyond ~14/pool) is still the named measurement, not a threshold
   change.
3. **B1 report-keying defect (instrument).** `rsi_cc0_rankdiv_evaluate.py`
   reads `confidence_write.values_remapped`; the driver reports the ladder
   counter under `unsat_ladder.counters.values_remapped`. Fix the key before
   the B1 guard is interpretable. This is a scratch-evaluator fix, not a
   shipped-gate change.

Mechanism evidence is otherwise intact: READ near/far 1.0/0.93 vs SHAM/OFF
0.0; SHAM == OFF; credibility-inversion signal from the earlier frozen run.

## Artifacts

- `scratch/rsi_cc0_rankdiv_out/rsi_{m123,sham,off1}.json` — live arm reports
- `scratch/rsi_cc0_rankdiv_out/evaluator_ranked.json` — pre-registered eval output
- `scratch/rsi_cc0_rankdiv_seq_logs/{driver_console,rsi_m123,rsi_sham,rsi_off1}.log`
