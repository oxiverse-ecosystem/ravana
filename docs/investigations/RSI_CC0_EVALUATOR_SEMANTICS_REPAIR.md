# RSI-CC0 — evaluator-semantics repair and unsaturated confidence replication

Isolated worktree `C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_evalrepair`,
branch `experiment/rsi-cc0-evaluator-repair`, base `origin/main` `5c6ea1d`
(PR #585). SCRATCH ONLY. No shipped RSI-CC0 gate, TH, item, prompt, scorer,
confidence value or threshold is modified. Only scratch artifacts and this
document are added.

## 0. Pre-registration status

This document, the repaired evaluator, the ladder and the boot-free projection
were written and run BEFORE the unsaturated live arms were launched. The live
endpoints were not inspected when the clauses below were fixed.

## 1. What was broken and what the repair is

The handed-off graded-confidence live A/B (investigation
`RSI_CC0_CONFIDENCE_WRITE.md`) produced READ near/far = 1.000/1.000 on both
pools with SHAM/OFF flat and all instrument controls OK. The machine evaluator
fired F5/F7/F8/F11. Three of those clauses are **instrument defects**; one
(F11) is a genuine saturation flag.

| clause | old definition | why defective | repaired definition |
|---|---|---|---|
| F5 | `READ picks == 0` AND `negative == 0.0` | `picks==0` is a flat-baseline proxy a working reader must violate; `negative` is the harness's **correct-reject rate (higher better)**, not an error count | READ negative correct-reject >= `REJECT_FLOOR=0.50` on both pools AND SHAM emits no pick AND every READ pick is recorded by the graded reader |
| F7 | `READ picks == 0` | same flat-pick proxy | SHAM emits no pick, READ `picks == emitted_picks` (all picks graded-reader), arm flag isolation OK, boot-free scope test (CC0 family only) |
| F8 | `foil == 0.0 AND negative == 0.0` AND `d(READ/SHAM vs OFF) <= 0.05` | inverted reject metric; wrong baseline — a working READ **must** differ from OFF | READ near/far > 0 both pools; `foil` and `negative` treated as correct-reject rates and required >= 0.50 (higher better); READ beats SHAM by >0.05; SHAM == OFF (flat controls) |
| F11 | saturation flag | **not defective** — a genuine G6 saturation from a fixed confidence ceiling | UNCHANGED. Addressed by the non-saturated ladder, not by relaxing a gate. |

`REJECT_FLOOR = 0.50` is pre-registered above 4-option chance (0.25) and is
readable at n=4/pool (granularity 0.25). `READ_SHAM_MARGIN = 0.05`.

The repair is made in a **scratch evaluator** (`scratch/rsi_cc0_evaluator_repaired.py`).
The shipped evaluator and every gate, threshold, item, prompt and scorer are
byte-identical.

## 2. Non-saturated confidence ladder (scratch, default-off)

Root cause of the ceiling: the frozen CC0 channel encodes rank as the URI
fragment `ontology#normalrank` / `ontology#preferredrank` /
`ontology#deprecatedrank`, but maps with keys `normal|preferred|deprecated`
and a `DEFAULT_CRED = 0.6`. All 368 facts miss the map, so every one gets 0.6.
The ceiling is a rank-parse artifact, not a genuine graded signal.

`scratch/rsi_cc0_unsat_ladder.py` reads the licensed fragment and maps it to
graded values **strictly below 0.6**:

```
preferred -> 0.50    normal -> 0.35    deprecated -> 0.10    unranked -> 0.35
```

`deprecated = 0.10` is below the shipped `CONGRUENCE_FLOOR = 0.20`, so a
deprecated source is no longer silently upgraded to the normal default. No
shipped gate or threshold changes; the ladder is applied only by the scratch
driver behind `RAVANA_CC0_UNSAT_LADDER`, monkeypatching
`cc0_confidence_write._fact_fields`.

## 3. Boot-free evidence (before the live run)

```
scratch/rsi_cc0_unsat_ladder.py --self-test       8/8 PASS
  graded distribution over real snapshot: {0.10:4, 0.35:366, 0.50:1}
scratch/rsi_cc0_unsat_driver.py --self-test       5/5 PASS
  old 0.6 -> ladder 0.35 reaches the stored edge; cold-reload survives
scratch/rsi_cc0_evaluator_repaired.py (frozen)    F7 repaired->PASS;
  F5/F8 now fire only for the GENUINE sealed-negative reject shortfall (0.0),
  F11 fires for genuine saturation
scratch/rsi_cc0_ladder_projection.py              8/8 frozen endpoints unchanged;
  near/far predicted to remain saturated (normal -> 0.35 >= floor 0.20 and
  >= strict margin 0.10; every focused-bank gold fact is ontology#normalrank)
```

The repaired evaluator on the **frozen** reports no longer fires F7 (the
flat-pick proxy is gone). It fires F5/F8 for the honest reason — sealed
negative correct-reject = 0.0, the residual negation leak already identified
as a genuine next work item — not because of an inverted metric or a wrong
baseline. This is the key discriminator: the repair removes instrument defects
and leaves genuine findings visible.

## 4. Live protocol (unsaturated ladder, isolated stores)

`scratch/rsi_cc0_unsat_live_driver.sh`: three sequential processes, one arm
each, one fresh store copy per arm under `scratch/rsi_cc0_unsat_data/<tag>`
(seeded read-only from `weights/`), `--stage rsi --max-per-pool 1`,
`PYTHONHASHSEED=0`, `RAVANA_OFFLINE=1`. READ/SHAM/OFF differ only by the reader
trust manipulation; the ladder write runs identically in all three.

## 5. Decision rule (pre-registered)

* **mechanism PASS** if the repaired evaluator fires no F1–F10 and near/far
  drop to intermediate values (>0 and <1 on at least one pool) with SHAM flat
  and foil/negative correct-reject >= 0.50.
* **partial** if near/far are intermediate but one genuine control shortfall
  (e.g. sealed negative reject) remains, with SHAM flat and no new instrument
  defect.
* **NO-GO** if near/far stay saturated (F11 still fires) or collapse to 0 with
  SHAM not flat, OR if the evaluator repair cannot be justified without
  touching a shipped gate/threshold.

## 6. Results

All three arms completed `EXIT=0` / `DRIVER_DONE` (READ 743 s, SHAM 769 s,
OFF 749 s; 912 `process_turn` and 192 query turns each). The ladder fired:
`values_remapped = 70656` per arm, mean written credibility 0.600 -> 0.348.
The boot-free projection was exact: **near/far did not move**.

| arm | pool | near | far | foil (reject) | negative (reject) |
|---|---|---|---|---|---|
| READ | primary | 1.000 | 1.000 | 1.000 | 0.500 |
| READ | sealed  | 1.000 | 1.000 | 0.500 | 0.000 |
| SHAM | primary | 0.000 | 0.000 | 1.000 | 0.500 |
| SHAM | sealed  | 0.000 | 0.000 | 0.500 | 0.000 |
| OFF  | primary | 0.000 | 0.000 | 1.000 | 0.500 |
| OFF  | sealed  | 0.000 | 0.000 | 0.500 | 0.000 |

Endpoint delta vs the frozen saturated run: primary negative -0.25, sealed
foil -0.25; near/far 0.00 on both pools. SHAM near/far flat, `picks=0`,
`veto_hits=128` unchanged. READ `picks=96`, `veto_hits=32` unchanged. All arms
`status=OK`, `controls_ok`, no backend error.

Repaired-evaluator verdict on the live reports: **NO-GO — F5,F8,F11**, with
**F7 repaired to PASS**. F5/F8 fire for the genuine sealed-negative reject
shortfall (0.0), not for the flat-pick proxy or inverted metric; F11 fires for
genuine saturation.

## 7. Verdict

**NO-GO for a de-saturated capability claim.** The pre-registered NO-GO
condition "near/far stay saturated (F11 still fires)" is met. Crucially this is
NOT the other NO-GO condition: the evaluator-semantics repair needed **no**
shipped gate, threshold, item, prompt, scorer or confidence-value change, and
it is therefore justified. What failed is the ladder's ability to de-saturate
this bank: every focused-bank gold fact is `ontology#normalrank` -> 0.35, which
still clears floor 0.20 and strict margin 0.10, so the single admissible CC0
edge always wins. The 0.6 ceiling was a rank-parse default, but removing it
does not create headroom when all graded facts share one rank tier.

Mechanism evidence is intact (READ 1.0 vs SHAM 0.0; SHAM/OFF byte-identical;
credibility-inversion G6 diagnostic in the frozen run shows the pick is
confidence-driven). But a saturated 1.00 is plumbing evidence, not a capability
finding. The residual sealed-negative reject shortfall (0.0) is a genuine
negation leak, now correctly surfaced by the repaired F5/F8.

## 8. Next work item (named, not tuned)

Rank diversity exists in the bank only at ~14+ items/pool (4 deprecated-rank
and 1 preferred-rank statement URLs across 145 items). A future run at that
scale with the same ladder would put deprecated gold facts at 0.10 < floor
0.20 and should produce intermediate near/far; that is a larger-n measurement,
not a threshold change. Separately, the sealed-negative negation leak needs a
deployable fix at the source-stamp write, not a relaxed gate. Neither is done
here: no gate, threshold, item, prompt, scorer or confidence value was changed
to try to move any number.

## 9. Artifacts

- `scratch/rsi_cc0_evaluator_repaired.py` — pre-registered F1-F11 repair (F5/F7/F8)
- `scratch/rsi_cc0_unsat_ladder.py` — default-off graded rank ladder + self-test
- `scratch/rsi_cc0_unsat_driver.py` — one scratch patch applying the ladder
- `scratch/rsi_cc0_unsat_live_driver.sh` — 3-arm isolated-store runner
- `scratch/rsi_cc0_ladder_projection.py` — boot-free pre-run prediction
- `scratch/rsi_cc0_unsat_compare.py` — frozen-vs-live comparison
- `scratch/rsi_cc0_unsat_out/{evaluator_bootfree,evaluator_live,comparison,ladder_bootfree_projection}.json`
- `scratch/rsi_cc0_unsat_out/rsi_{m123,sham,off1}.{json,log}`, `driver_console.log`
