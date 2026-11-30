# RSI-CC0 — rank-diverse unsaturated run and negation-reject root cause

**Worktree:** `C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv`
**Branch:** `experiment/rsi-cc0-rankdiv-unsat` (base `docs/rsi-cc0-eval-repair` @ `2e7b54f`)
**Scope:** SCRATCH ONLY. No shipped gate, threshold, item, prompt, scorer,
confidence value, engine default or weight store is modified. Only scratch
artifacts and this document are added.

## 0. Pre-registration status

This document, the two scratch fixes, the boot-free probes and the boot-free
self-tests were written and run BEFORE any live arm was launched. No live
endpoint was inspected while the clauses below were fixed.

## 1. Boot-free root cause of the sealed-negative reject shortfall

Prior hand-off: READ sealed `negative`/`negative_reject = 0.0`, called a
"genuine negation leak". Two boot-free probes locate it as a **scratch
emission/grading staging defect**, not a mechanism leak:

1. **Arm-independence.** On the saved frozen run the READ and SHAM negative
   by-k rows are byte-identical (primary `1,0,1,0`; sealed `0,0,0,0`) although
   SHAM emits zero picks and READ emits 96. A reader-side leak cannot be
   arm-independent; the endpoint is produced downstream of the reader.
   Artifact: `scratch/rsi_cc0_rankdiv_audit.json` → `saved_reports`.
2. **Reader veto fires.** `scratch/rsi_cc0_negation_bootfree_replay.py` replays
   the saved READ store under the FULL env-flag contract and all four live
   patches (`patches_active` all true). On sealed `negative` at k=1 and k=8,
   demo polarity is `negated=[PART_OF]`, one staged record is marked
   `negated=True`, and `reader_pick` returns `None` (`veto_fired=true` in 2/2
   rows). The reader already refuses the negated fact.
3. **Staging gap.** `m123_cc0_runner.py` `_boot.wrapped` returns `str(pick)`
   when the reader picks, otherwise the engine's ORIGINAL free text. The
   shipped `measure_learn5_rsi._parse_engine_answer` then reads a `match`
   verdict out of that text and `grade()` scores `verdict != 'reject'` as a
   failed reject. The decision is formed engine-side but never articulated at
   the graded surface — the documented "decision formation vs articulation"
   failure mode.

**Missing input named:** an answer-emission path that carries the engine's own
negation decision to the graded surface. The reader and the demo-polarity
write are intact; no gate or threshold is implicated.

## 2. Scratch-only fixes (pre-registered)

`scratch/rsi_cc0_rankdiv_driver.py` layers two changes on the UNMODIFIED prior
scratch stack. Both are default-off in production and installed only by this
driver.

* **(A) Subject-scoped licensed write.** `cw.write_cc0_confidence` is called
  with `subjects={current_query_subject}` (captured from the prompt the engine
  actually received, via wrapped `runner.subject_from_prompt`). The reader
  only reads `(subject,label)` edges for that subject. Boot-free equivalence:
  all-facts write 0.35, scoped write 0.35, cold-reload 0.35 — byte-identical.
  This removes 70,656 edge writes per 192 query turns (3.87 s/turn) without
  changing any written value, provenance or decision.
* **(B) Negation-veto articulation.** At the answer-emission gate, when an
  enabled arm's reader returns no pick AND a staged record is `negated`, the
  wrapper returns `verdict=reject`. The shipped parser maps this to
  `verdict='reject'` (boot-free self-test), which is exactly what the
  UNCHANGED grader requires for a correct reject. It does **not** increment
  `picks`/`emitted_picks`, and the OFF arm never reaches the branch.

**Boot-free self-test (`--self-test`): PASS.** Checks: prior patches intact,
ladder patch intact, scoped-write equivalence + cold reload, negation emission
contract, OFF never articulates, shipped files unmodified. Artifact:
`scratch/rsi_cc0_rankdiv_selftest.console`.

## 3. Item count: rank-diverse cover at n=14/pool

Boot-free census of the 145-item bank (`scratch/rsi_cc0_rankdiv_audit.py`,
`rsi_cc0_rankdiv_audit.json`):

* 145 items (69 primary / 76 sealed). Gold-rank counts: 144 `normalrank`,
  **1** `deprecatedrank`, **0** `preferredrank`. The 4 deprecated + 1 preferred
  URLs live in *evidence*, and their targets never appear in any displayed
  option set except one.
* The only item whose GOLD is deprecated-rank is `rsi_cc0_098` (sealed), at
  **pool rank 48** under first-N selection. A first-N run with N<48 (including
  N=14) contains only `normalrank -> 0.35` gold, above `CONGRUENCE_FLOOR=0.20`
  and the strict margin 0.10, so near/far is saturated by construction; a
  first-N run at N=48 is ~8 h per arm (measured 630 s for 2 items, 456
  `process_turn`/item).
* **Amendment before any scored arm:** the pre-registered n stays **≥14
  items/pool**, but selection is a scratch rank-diverse COVER: include every
  item carrying a non-normal-rank statement URL (5 items total, source-rank
  metadata only — no gold/world_model/domain read), then fill to n=14 per
  pool in bank order. This reaches `rsi_cc0_098` at n=14 and makes the
  ladder's `deprecated -> 0.10` observable without an 8-hour arm. Selection
  reads source provenance only, so answer-key independence is preserved.
  A boot-free checklist of both covers is written to the run artifact.
* The primary pool has no rank-diverse gold; a primary/sealed asymmetry is
  an honest bank property, reported as such, not a falsifier to tune away.

## 4. Live protocol (pre-registered)

`scratch/rsi_cc0_rankdiv_live_driver.sh`: three arms run on isolated stores,
one process per arm, in parallel on the 16-core host (no engine shares a
`data_dir`). Stores are seeded read-only from `weights/` under
`scratch/rsi_cc0_rankdiv_data/<tag>`:

```
python scratch/rsi_cc0_rankdiv_driver.py --stage rsi \
  --arm {M1+M2+M3,SHAM,OFF} --tag {m123,sham,off1} \
  --base <...>/<tag> --out <...>/rsi_<tag>.json \
  --max-per-pool 14
```

`PYTHONHASHSEED=0`, `RAVANA_OFFLINE=1`, glove-memo default on, per-arm timeout
14400 s (no `--resume`: the runner rejects it for the rsi stage). Arms differ ONLY by the reader trust
manipulation; the ladder write and the two scratch fixes run identically.
The cap-1 dry run was an instrument calibration only (aborted on the tool
timeout, no scored endpoint) and is NOT used in any verdict.

## 5. Falsifiers — F1–F11 (repaired F5/F7/F8) plus scratch-fix blockers

Evaluated by the FROZEN `scratch/rsi_cc0_evaluator_repaired.py` on the new
reports, with `REJECT_FLOOR=0.50`, `READ_SHAM_MARGIN=0.05` unchanged. Added
scratch blockers (instrument-validity, not capability):

* **B1** — `rankdiv.scoped_writes == query_turns` and
  `confidence_write.values_remapped > 0` in every arm; otherwise the write
  patch no-oped → `INSTRUMENT INVALID`.
* **B2** — `rankdiv.neg_reject_emitted > 0` in READ and SHAM and `== 0` in OFF;
  otherwise the articulation fix no-oped or leaked to OFF → `INSTRUMENT INVALID`.
* **B3** — repaired evaluator's F7 `read_picks == emitted_picks`; articulation
  must not inflate the pick counter.
* **B4** — repaired evaluator's F2/F9 SHAM-flat and matched counters; B2 must
  not perturb turn/hook counts.

## 6. Decision rule (pre-registered)

* **MECHANISM PASS** requires: no F1–F10 fired, no B1–B4 fired; near/far > 0
  on both pools and **not all 1.0** (F11 clear or mutation-moved); SHAM flat
  and equal to OFF; READ beats SHAM by >0.05; foil and negative correct-reject
  >= 0.50 on both pools with **sealed negative reject > 0**.
* **PARTIAL** if near/far is genuinely graded and SHAM flat but one residual
  control shortfall remains with no instrument defect.
* **NO-GO** if near/far stays saturated (F11 fires), collapses with SHAM not
  flat, any instrument blocker fires, or any F1–F10 fires. A NO-GO must name
  the missing input; no gate/threshold/item/prompt/scorer/confidence value may
  be changed to recover a number.

## 7. Honest caveats fixed before the run

* The primary pool has no rank-diverse gold; primary near/far is expected to
  stay 1.00 while sealed moves. This is a bank property, reported as such.
* The ranked ladder (preferred 0.50 / normal 0.35 / deprecated 0.10) and the
  repaired evaluator are the FROZEN artifacts from `2e7b54f`; neither is
  edited here.
* Boot-free replay of a single shared post-sweep store is a decision probe,
  not a capability score; no boot-free near/far number is claimed.

## 8. Run status (operational, not part of the pre-registration)

The three scored arms were launched at `2026-11-30T06:47:59Z` with
`--max-per-pool 14` (28 items each, isolated stores, 16-core host). At
`~2026-11-30T08:00Z` each log had ~5,600/21,980 expected `ground_query` turns
(~26%); an unrelated full-bank TRA-K run on the same host is still consuming
CPU, so the projected remaining wall time is several hours. The live process
was handed to the parent agent; this document does NOT claim any live endpoint.

To obtain the verdict once `DRIVER_DONE` appears in
`scratch/rsi_cc0_rankdiv_out/driver_console.log`:

```
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv
C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe \
  scratch/rsi_cc0_rankdiv_evaluate.py
```

The evaluator writes `scratch/rsi_cc0_rankdiv_out/evaluator_ranked.json`
(F1–F11 from the FROZEN repaired evaluator + B1–B4 blockers, endpoints, cover).
The pre-run evaluator path was validated on the prior frozen reports:
`NO-GO — F5,F8,F11` with F7 PASS, as expected for the saturated n=1 run.
