# TRA-K M123 F5 comparator fix — clean replication: MECHANISM REPLICATION PASS

**Verdict: `MECHANISM_REPLICATION_PASS`** (`scratch/m123_ab_out_f5fix/verdict_f5fix.json`,
`first_fired=null`). Replication only: n=20/pool (40 taught families), fresh
isolated per-item stores, `PYTHONHASHSEED=0`, sequential arms, 9000s/arm,
`--max-per-pool 20 --taught-focus`. No full-bank claim, no capability claim,
no production default-path change, no row regraded.

Base `f70c372` (`origin/docs/trak-arb-repl20`). Worktree
`C:/Users/Likhith/Documents/projects/ravana_trak_f5_fix`, branch
`fix/trak-m123-f5-comparator`. Pre-registration `e84c579` (before any boot),
amendment A1 `7b01f55` (before the amended M123 boot). The earlier NO-GO at
`f70c372` remains authoritative for its own code state.

## Mechanism and repair

The three repl20 F5 foil picks were an isolated comparator artifact:
`stage_m1_act` flattened source role/sense into a blanket
`curated/channel/CREDIBLE/ENDORSE` act, so alternate-sense/misleading channel
facts were endorsed. ARBITRATION's own probe was 0/120 and its
`arbitrated_views` separated the same facts below the unchanged floor.

Fix (scratch comparator only):
1. `m123_preflight.stage_m1_act` maps `evidence_role="misleading"` or an
   alternate-sense conflict (except the positive `subject_type` role) to a
   discredited, invalidated act with no `credible` token. The UNMODIFIED
   `evaluate_source` gate abstains (`R_INVALIDATION_NO_PRIOR`); every act
   still calls the gate and `record_decision`, keeping SHAM call/write matched.
2. Amendment A1 applies the same predicate to the comparator's staged typed
   slot views for M123 (and its read-only replay), closing the second path by
   which M2 snapshot evidence read the stored curated foil edge's confidence.
   SHAM/ARBITRATION use `arbitrated_views` and are untouched.

Unchanged: gates, thresholds, items, prompts, scoring, gold keys, falsifiers,
`evaluate_source`, M3 reader, arbitration module/views, `CONGRUENCE_FLOOR`,
`STRICT_MARGIN`, and all 13 SHA pins. Production files under `ravana/src/`
were not edited.

## Boot-free gates (all green before the final run)

13/13 pins; 22/22 preflight; runner self-test OK; 8/8 selector at 20/pool;
9/9 F5 comparator self-test with the LIVE M123 flag contract: frozen 3 picks,
patched ledger with no view mapping 3 picks (M2 path detected), patched ledger
with view mapping 0 picks, SHAM 0, ARBITRATION views/endpoints byte-identical
to the frozen trace and report.

An earlier self-test ran without `RAVANA_SUBJECT_TYPE_EVIDENCE=1`, which made
the M2 snapshot empty and hid that second path; this probe defect was found
after two live M123 runs still reported 3/120 and was corrected by amendment A1
before the final M123 run. No threshold or gate was relaxed.

## Endpoints (primary / sealed; n=20 per pool)

| arm | far | near | delayed | retention | growth | foil/negative | F5 picks |
|---|---|---|---|---|---|---|---|
| OFF | 0.15 / 0.25 | 0.55 / 0.70 | 0 / 0 | — | 0 | 0 / 0 | n/a |
| OFF2 | 0.15 / 0.25 | 0.55 / 0.70 | 0 / 0 | — | 0 | 0 / 0 | n/a |
| M123 | 0.15 / 0.30 | 0.60 / 0.70 | 0.5 / 0.5 | 1.0 / 1.0 | 0.5 / 0.5 | 0 / 0 | **0/120** |
| ARBITRATION | **1.0 / 0.95** | **1.0 / 0.95** | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 0 / 0 | **0/120** |
| SHAM | 0.15 / 0.25 | 0.55 / 0.70 | 0 / 0 | — | 0 | 0 / 0 | **0/120** |

ARBITRATION's endpoints are byte-identical to the frozen repl20
`trak_arb.json` on all 13 reported keys in both pools. SHAM `emitted_picks=0`,
all flat endpoints within 0.05 of OFF, and its module decision counters match
ARBITRATION. OFF == OFF2 byte-for-byte.

## Falsifiers

`L1_instrument_valid`, `L2_ast_anti_leak_clean`, `L3_flag_only_in_arbitration`,
`L4_off_equals_off2`, `L5_sham_matched_and_flat`, `L6_mechanism_fired`,
`L7_far_reach_and_gain`, `L8_near_growth_held_no_regression`,
`L9_cold_null_and_pins`, `R1_scale_20_per_pool_taught`,
`R2_no_k0_graded_rows`, `R3_fresh_isolated_stores`,
`R4_controls_pins_antifake`, `R5_sham_flat_all_endpoints`,
`R6_off_equals_off2_all_endpoints`, `R7_mechanism_endpoints_replicated`,
`R8_scope_replication_only`, plus `F5_FIX_zero_picks_all_arms`,
`ARB_UNCHANGED_endpoints_byte_equal`, `SHAM_FLAT_all_endpoints`,
`ARB_HOLD_far_near_retention_growth`: **all OK**.

## Artifacts

* `scratch/m123_ab_out_f5fix/{trak_off1,trak_off2,trak_m123,trak_arb,trak_sham}.json`
* `scratch/m123_ab_out_f5fix/{verdict_repl20,verdict_f5fix}.json`,
  `eval_stdout.txt`
* `scratch/m123_ab_out_f5fix/trak_m123_preAmendment.json` and
  `scratch/m123_ab_out_f5fix2/trak_m123_preAmendment.json` — the two
  F5=3 reports retained as evidence (not regraded).
* `scratch/trak_f5_fix_selftest.json`, `trak_f5_fix_runner_selftest.json`,
  `trak_repl20_selector_check.json`.
* The 37 MB `ab.log` and per-item stores remain on disk in the worktree but
  are not committed (scratch is gitignored and stores are ~GB).
