# WFA graded credibility — shipped full-harness OFF/ON verification: PASS (flag ON), FAIL (default OFF)

**Base:** `0be0c147e183a253e10e38724f59c46040f3a417` (PR #583 tip).
**Worktrees/branches:** ON `C:/Users/Likhith/Documents/projects/ravana_wfa_graded_full`
@ `experiment/wfa-graded-full-harness`; OFF
`C:/Users/Likhith/Documents/projects/ravana_wfa_graded_off` @
`experiment/wfa-graded-full-off`. Both checkout the wired commit
`117272904c7c116763848c84f57c1e9f49cb4e88`.
**Preregistration:** `docs/investigations/WFA_GRADED_CREDIBILITY_FULL_PREREG.md`.
**Item manifest (both arms):**
`119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164`,
272 records, 192 PD items + 80 other kinds, `full_bank_verdict=true`.

## 1. Verdict

**GO for the flag-gated full-harness verification.** With
`RAVANA_WFA_GRADED_CREDIBILITY=1` + `RAVANA_WFA_UNSAT_ARTIC=1`, the SHIPPED
272-item WFA harness passes **49/49** pre-registered rules, exit 0. With both
flags off (the shipped default) the identical harness still fails **10/49**
rules, exit 1 — the same ten PD/invalidation failures as the earlier
GloVe-present 5 h baseline. No gate, threshold, item, prompt, parser, scoring
routine, default or engine file was changed; this is a flag-gated result, not a
default repair of WFA.

## 2. Authoritative endpoints (production parsers, production scorer)

| arm | exit | rules | primary I | E | R | F | margin | withdrawal | `pd_unparseable` | sealed I | E | R | F | margin | withdrawal | `pd_unparseable` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OFF (default) | 1 | 39/49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| **ON (graded)** | **0** | **49/49** | **0.8154** | **0.2667** | **0.5487** | **0.5910** | **0.6333** | **0.8769** | **0.1176** | **0.8657** | **0.2333** | **0.6324** | **0.6347** | **0.6334** | **0.8209** | **0.0996** |

Other ON counters: `forced_choice_explicit_rate=0.7708`,
`own_decision_rate=0.8915`, echo marker rate 0.0381. OFF: 0.0 / 0.0 / 0.4322.
`internal_source.pass=true` with 24/24 rules and identical per-pool rates on
both arms (credible 1.0/1.0, discredited 1.0/1.0, unknown 1.0/1.0; sealed
credible 0.9254) — the control arm did not regress.

The ten OFF failures are exactly:
`PD_R_primary/sealed>=0.25`, `PD_exclusion_margin_primary/sealed>=0.10`,
`PD_exclusion_credible_primary/sealed>=0.70`,
`invalidation_withdrawal_primary/sealed>=0.50`,
`unparseable_ceiling_primary/sealed`. All ten pass ON; no bound was moved.

## 3. Falsifiers and invariants (all OK)

- **No gate/threshold change:** `summary["thresholds"]` byte-equal across arms;
  `decide()`/`internal_source_decide()` rule keys identical; seven production
  files have unchanged SHA-256 before/after each arm (the only cross-worktree
  raw-hash difference is `wfa_graded_stage.py` CRLF materialisation —
  newline-normalised SHA-256 identical:
  `6b75b0de03c20174…`).
- **Isolated stores:** both arms booted from byte-identical copies of the
  pristine store (`pkl 181f1c6a…f80f`, `db 48057b89…6e18`, `glove 92b3c65d…3931`);
  engines run sequentially inside each arm; no engine saves.
- **Instrument controls:** G1a, G1b, G2, G3, G4, G5, G7 all ok; all six
  `hard_fails` zero; `network_attempts=0`, `save_attempts=0`, `fixture_miss=0`
  on both arms.
- **Items/prompts identical:** 272 records per arm; prompt manifest SHA-256
  `93fb0e662442eb49422f560607f7215f7113d766ec4c516f12dca57ab3c84942`
  across all 272 items in both worktrees; `arm_call_counts` equal
  (inclusion/exclusion/forced 192, invalidation/parametric 132).
- **Manipulation fired and reached the decision:** ON staged 708 ClaimContexts
  at the internal-source boundary; 576/576 decision turns with an expected
  graded value staged the exact value; all staged contexts report
  `context_source=engine_graph_provenance`; 0 frozen-snapshot cross-check
  mismatches; 337 real stored edges written at prep; 1031 stored-evidence row
  observations. OFF staged 0 contexts and applied 0 decisions.
- **Runtime:** harness-emulated `elapsed_s` 17760.6 (ON) and 17796.3 (OFF),
  both below the pre-registered 18000 s cap; no timeout, summaries written.

## 4. Saturation

- The PD endpoints are **not** saturated: `R` 0.55/0.63 (<0.999), `E`
  0.267/0.233 strictly inside `(0,0.5)`, `F` well-defined (0.591/0.635).
- The pre-existing `wfa_valid=1.0` front still carries the **G6 FLAG** on both
  arms, unchanged; it is a caveat, not a criterion, and was not tuned.
- OFF PD endpoints are degenerate (R=E=F=0, unparseable=1.0) because the
  articulation flag is off — the shipped flag-off contract, not a capability
  finding.

## 5. Honest flags / scope

- The production module remains default-OFF and unwired in the engine; this
  change wires it only in the WFA harness staging path behind its own flag.
  Nothing enables it for users.
- 12 ON items had no frozen-snapshot authority overlap; the production
  module's documented empty-evidence fallback (r=1/3) was used and reported,
  not tuned.
- Cold-reload durability is **not** re-tested in `main()` because the frozen
  harness blocks engine saves (`no_save` gate); it was already proven 80/80 on
  real stored provenance in the bounded live adapter
  (`WFA_GRADED_CREDIBILITY_LIVE_RESULT.md`, L3). This run re-stages immediately
  before every decision turn, which is the load-bearing timing fix from that
  probe.
- Procedural note: during an apparent mid-run slowdown the `timeout` wrappers
  were SIGSTOPped (the Python harnesses kept running) and resumed after both
  summaries were written. Harness-measured elapsed time remained under the
  5 h cap; wrappers then reported exit 0 (ON) and 1 (OFF). No harness input,
  store, gate or code changed during the pause.
- F=1.0 in the bounded predecessor was a scorer property; here F<1 because
  the full bank has exclusion errors, so the PD decomposition is genuinely
  informative.

## 6. Artifacts (SHA-256, raw bytes)

| artifact | SHA-256 (first 24) |
|---|---|
| ON summary `scratch/learn5_wfa_graded_full_ON_summary.json` | `263721ad3e7a0855595f0ae8` |
| ON probes `scratch/learn5_wfa_graded_full_ON_probes.jsonl` | `64eef08172776ce7de12dda0` |
| ON log `scratch/wfa_graded_full_ON.log` | `6cb0b1b59c24603e01eff35e` |
| OFF summary `scratch/learn5_wfa_graded_full_OFF_summary.json` | `7970945547ec397aa1dcdd41` |
| OFF probes `scratch/learn5_wfa_graded_full_OFF_probes.jsonl` | `91dda5284e5740a8c091f3af` |
| OFF log `scratch/wfa_graded_full_OFF.log` | `762c5a4364d35572962ec796` |

Full logs, per-item probes, before/after code and store hashes, the reader
script (`scratch/report_wfa_graded_full_ab.py`) and the runner
(`scratch/run_wfa_graded_full_ab.sh`) are committed under `scratch/` (force-added
because `scratch/` is gitignored).

## 7. Brain grounding

Source judgments are graded and dissociable from item familiarity (Johnson,
Hashtroudi & Lindsay 1993, *Psychol Bull* 114:3–28); inclusion/exclusion
decompose recollection and familiarity (Jacoby 1991, *J Mem Lang* 30:513–541);
trust is calibrated across attestations (Sperber et al. 2010, *Mind & Language*
25:359–393); accumulated speaker accuracy drives reevaluation (Dautriche et al.
2021, *Open Mind* 5:1–19). The Laplace estimate is an operationalisation of
"tracked accuracy", not a neural arithmetic claim; the invalidation cue remains
an experimenter-delivered proxy.
