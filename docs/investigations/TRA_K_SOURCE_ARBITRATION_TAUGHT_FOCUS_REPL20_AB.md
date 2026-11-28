# TRA-K arbitration — taught-focus 20/pool replication: NO-GO (F5 in M123)

**Outcome: `NO-GO`.** First fired falsifier: **L1_instrument_valid** — the
`M1+M2+M3` arm ended `INSTRUMENT INVALID` with local falsifier **F5** (3 foil
picks in the boot-free reject probe). Per the pre-registered ordered rule, a
falsifier firing ends the run as NO-GO even though the ARBITRATION mechanism
endpoints themselves replicated.

Replication only. Focused **n=20/pool (40 families)**, fresh isolated stores,
`PYTHONHASHSEED=0`, sequential arms. **No full-bank verdict, no capability
claim, no production default-path change.** Base `87f2ffd` (PR #573). Worktree
`C:/Users/Likhith/Documents/projects/ravana_trak_arb_repl20`, branch
`experiment/trak-arb-taught-repl20`. Pre-registration:
`TRA_K_SOURCE_ARBITRATION_TAUGHT_FOCUS_REPL20_PREREG.md` (committed
`fd6780f` before any engine boot). Runtime amendment:
`TRA_K_SOURCE_ARBITRATION_TAUGHT_FOCUS_REPL20_BUDGET_AMENDMENT.md` (`92903e8`,
logged before any score). Prior n=2/pool result retained unchanged.

## 1. What ran

Five arms, each with its own `arm_dir` and per-item store copies under
`scratch/m123_ab_data_repl20/`, `--max-per-pool 20 --taught-focus`, one process
per arm, no concurrent engines. Run `START 2026-11-28T04:15:16Z` →
`ALLDONE 2026-11-28T12:57:20Z`. All arms reached a `DONE` marker and wrote a
report (no `timeout 124`).

The 3600s cap in the pre-registration was amended to **9000s/arm** after a
pre-result progress check showed 17/40 items in ~43 min and no report written;
the amendment is logged above and changed only wall-clock budget, never a gate,
threshold, selection rule or scoring path. Measured arm runtimes were
6096–6498 s, so the original cap could not have produced a score.

Selection at 20/pool: 40 graded items (20 primary, 20 sealed), 38 × k=1 and
2 × k=8 (one forced k=8 per pool), **zero k=0 graded rows**; cold k=0 remains
only the `baseline` endpoint. Boot-free gates before any engine boot: 13/13
pins, 22/22 preflight, 8/8 arbitration self-test, 5/5 taught-focus checks,
8/8 replication selector checks at 20/pool.

## 2. Endpoints (primary / sealed; n=20 per pool per endpoint)

| arm | far | near | delayed | delayed_retention | growth | cold baseline | emitted picks | exit |
|---|---|---|---|---|---|---|---|---|
| OFF | 0.15 / 0.25 | 0.55 / 0.70 | 0.0 / 0.0 | null / null | 0 / 0 | 0.0 / 0.0 | 0 | 0 |
| OFF2 | 0.15 / 0.25 | 0.55 / 0.70 | 0.0 / 0.0 | null / null | 0 / 0 | 0.0 / 0.0 | 0 | 0 |
| M1+M2+M3 | 0.15 / 0.25 | 0.60 / 0.70 | 0.5 / 0.5 | 1.0 / 1.0 | 0.5 / 0.5 | 0.0 / 0.0 | 328 | **2 (F5)** |
| ARBITRATION | **1.0 / 0.95** | **1.0 / 0.95** | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 0.0 / 0.0 | 833 | 0 |
| SHAM (compute-matched) | 0.15 / 0.25 | 0.55 / 0.70 | 0.0 / 0.0 | null / null | 0 / 0 | 0.0 / 0.0 | 0 | 0 |

Foil, negative and unrelated rates are 0.0 in every arm. `far_n=20` on both
pools in all five arms. All arm reports have all 15 C-gates OK, C11 anti-fake
OK, 13 SHA pins matching, no backend error, identical start-store hashes and
`store_prefix_identical=true`. `OFF == OFF2` byte-for-byte on every endpoint.
ARBITRATION and SHAM have identical module decision counters (self-loop 2342,
slot decisions 1240, slot writes 1210, arbitration calls 1102, supersedes 0,
separations 1102, identity slots 48) — SHAM emits no reader pick.

## 3. Ordered falsifiers (unchanged evaluator, path-only wrapper)

| # | check | result |
|---|---|---|
| L1 | instrument valid on all five arms | **FAIL — M123 `INSTRUMENT INVALID`, F5** |
| L2 | AST anti-leak clean + boot-free self-test OK | ✓ |
| L3 | arbitration flag only in ARBITRATION | ✓ |
| L4 | OFF == OFF2 on all endpoints | ✓ |
| L5 | SHAM matched & flat, zero picks, decisions equal | ✓ |
| L6 | mechanism fired (slot writes 1210, separations 1102, identity 48; M123 far 0.15/0.25) | ✓ |
| L7 | ARBITRATION far 1.0/0.95 >= 0.80; gain +0.85/+0.70 >= +0.50 | ✓ |
| L8 | near/growth/retention held, no reject regression | ✓ |
| L9 | cold baseline 0.0/0.0; 13 pins unchanged | ✓ |
| R1 | 20/pool, 40 families, taught-only selection | ✓ |
| R2 | no k=0 graded rows, cold baseline numeric | ✓ |
| R3 | five distinct arm_dirs, fresh per-item stores | ✓ |
| R4 | controls/pins/anti-fake on all arms | **FAIL — same M123 F5** |
| R5 | SHAM flat on all endpoints | ✓ |
| R6 | OFF == OFF2 on all endpoints | ✓ |
| R7 | far/near/retention/growth >= 0.80 on both pools | ✓ |
| R8 | replication-only scope | ✓ |

Only L1 and R4 fire, both from the single M123 F5. R3 initially reported false
because the wrapper's first draft wrongly required five distinct `base` roots;
the design uses one shared seed base with five distinct `arm_dir`s, so that
bookkeeping check was corrected before the final artifact. NO-GO is unchanged
and driven solely by F5.

## 4. The fired falsifier

`M123` boot-free reject probe: 120 rows (40 items × foil/negative/unrelated),
**3 picks, all on `foil`**:

* `tra_k_0180` → `quartz`
* `tra_k_0193` → `fountain`
* `tra_k_0025` → `quartz`

The ARBITRATION and SHAM probes on the same items and conditions returned 0/120
picks. This is a control leakage in the substrate-only M123 reader at n=20 that
did not appear at n=2; it is a control failure, so per the registered rule no
capability or mechanism-PASS claim may be made from this run. No gate or
threshold was relaxed to remove it.

## 5. Scope and next work item

What replicated: with the default-off arbitration overlay on, far, near,
delayed, retention and growth all hold (1.0 / 0.95 or better) with a
compute-matched SHAM flat at OFF levels and the cold k=0 baseline untouched.
What did **not** clear: the M123 substrate arm fails the fail-closed reject
control at this scale, so the whole pre-registered decision is NO-GO. The next
work item is to inspect those three foils' staged evidence and pick path
(foil-candidate vocabulary overlapping stored trusted type labels is the first
suspect) and repair the reader's reject control — not to loosen F5 or to
re-label the ARBITRATION endpoints as a PASS.

Machine-readable (force-added under the gitignored `scratch/`):
`scratch/m123_ab_out_repl20/{trak_off1,trak_off2,trak_m123,trak_arb,trak_sham}.json`,
`scratch/m123_ab_out_repl20/verdict_repl20.json` (authoritative: `NO-GO`,
`first_falsifier_fired=L1_instrument_valid`),
`scratch/m123_ab_out_repl20/{run_markers.txt,run.log,eval_stdout.txt}`,
`scratch/trak_repl20_selector_check.json`.
