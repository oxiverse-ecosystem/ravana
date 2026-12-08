# TRA-K full-bank verdict

**Date:** 2026-12-08
**Data:** `ravana_trak_perf/scratch/full_bank_out/_archive/pre596_20261205/`
(pre-#596 archive, all arms vectorised)
**Pre-registration:** `docs/investigations/M123_COMBINED_PREREG.md` §4.3

## The question

Does ARBITRATION beat M1+M2+M3 on taught transfer — at the level the
pre-registration actually required?

## The registered criteria (§4.3, verbatim)

| endpoint | PASS criterion |
|---|---|
| `transfer`, `near`, `far` | `D_tot ≥ +0.10` on **both** pools |
| cold-reload `retention` | `≥ 0.80` when defined |
| `foil_reject`, `negative_reject`, `chance` | drop `≤ 0.05` |
| baselines / sham | `D_off = 0`; `|D_sham| ≤ 0.05` |

**Note on "+0.50":** a stricter bar of +0.50 has been used in conversation and in
my own planning. It is **not** the pre-registered criterion. It is reported
separately below because it is a much harder test and the arms split on it.

## Data

| pool | arm | transfer | near | far | retention | growth | foil_rej | neg_rej |
|---|---|---|---|---|---|---|---|---|
| primary | **ARB** | 0.9625 | **0.7900** | **0.7450** | 1.0000 | 0.9375 | 0.0350 | 0.0150 |
| primary | M123 | 0.5500 | 0.4900 | 0.2400 | 0.9444 | 0.4500 | 0.0450 | 0.0050 |
| primary | SHAM | 0.4875 | 0.4450 | 0.2450 | 1.0000 | 0.2125 | 0.0350 | 0.0050 |
| primary | OFF | 0.4500 | 0.4300 | 0.2450 | 1.0000 | 0.1875 | 0.0300 | 0.0050 |
| sealed | **ARB** | 0.9500 | **0.7600** | **0.7600** | 1.0000 | 0.9125 | 0.0200 | 0.0100 |
| sealed | M123 | 0.5250 | 0.4700 | 0.2950 | 0.9259 | 0.3375 | 0.0350 | 0.0250 |
| sealed | SHAM | 0.5250 | 0.4400 | 0.2950 | 0.9444 | 0.2250 | 0.0400 | 0.0200 |
| sealed | OFF | 0.5125 | 0.4500 | 0.2950 | 0.9412 | 0.2125 | 0.0400 | 0.0200 |

## Result — all six registered contrasts pass

| pool | endpoint | D_tot (ARB − M123) | vs +0.10 |
|---|---|---|---|
| primary | transfer | +0.4125 | PASS |
| primary | near | +0.3000 | PASS |
| primary | far | **+0.5050** | PASS |
| sealed | transfer | +0.4250 | PASS |
| sealed | near | +0.2900 | PASS |
| sealed | far | **+0.4650** | PASS |

Retention: ARB 1.0000 on both pools (criterion ≥ 0.80). Growth: ARB 0.9375/0.9125
vs M123 0.4500/0.3375, comfortably above the +0.15 criterion.

**Controls.** SHAM − OFF is +0.0150 / 0.0000 (primary) and −0.0100 / 0.0000
(sealed), all within `|D_sham| ≤ 0.05`. SHAM sits on OFF as a compute-matched
control should, so the mechanism arms are not benefiting from compute alone.

**Integrity.** Every arm reports `status=OK`, `falsifiers_local: []`,
`controls_ok: True`, `failed_controls: []`, `c11_anti_fake_ok: True`,
`preflight_ok: True`, `sha_pins_match: True`. The anti-leakage scan reports
`answer_key_leak: 0`, `oracle_domain_tag_leak: 0`, `provenance_missing: 0` across
5,600 facts, with no banned-token hits in the scanned functions.

## The +0.50 bar, reported separately

It is met on one pool and missed on the other:

- primary far: **+0.5050** — passes by 0.005
- sealed far: **+0.4650** — fails by 0.035

So under the registered criterion this is a clear pass; under the stricter bar it
is a split decision that would not survive being called a pass.

## Caveats, stated rather than buried

1. **Store drift.** The arms were measured on different `ravana_weights.db` states.
   The drift was measured directly: on the OFF arm it moved `near` by ≤ 0.04 and
   `far` by 0.00 (`MEASUREMENT_HYGIENE_LEARNING_STATE.md`). The smallest margin
   here (+0.29, sealed near) is ~7× the largest measured drift, and the far
   margins are ~12×. Drift cannot account for these differences.
2. **The archive predates #596.** #596 is exonerated by measurement, not argument:
   the current build reproduced 800/800 rows identically on a re-run
   (`MEASUREMENT_HYGIENE...`), so the engine is deterministic and the archived
   numbers are reproducible in principle.
3. **`chance` is not comparable across arms in this archive.** ARB reports
   `chance` 0.7575/0.7425 while every other arm reports ~0.25, because ARB's report
   predates the #604 fix that redefined `chance` as the guess floor `1/|candidates|`.
   With the corrected floor of 0.25, ARB's far is **+0.495 above chance** on
   primary. Do not read the 0.7575 as "ARB is at chance" — it is the old probe.
4. **n = 200 per condition per pool.** These are full-bank numbers, not samples.

## Verdict

**PASS under the pre-registered criteria.** ARBITRATION beats M1+M2+M3 by
+0.29 to +0.51 across all six registered contrasts, with retention at ceiling,
growth far above criterion, a clean compute-matched sham, and no falsifier or
integrity violation in any arm.

**Not established:** the +0.50-on-both-pools bar. Primary passes at +0.505,
sealed fails at +0.465. If that harder bar is the one that matters to you, the
honest verdict is "one of two pools", not "pass".

## What would overturn this

- A re-run of ARB or M123 on an isolated store that disagrees with the archive by
  more than the drift margin (~0.05). Verified only indirectly so far: the engine
  is deterministic, and ARB reproduced at `near 1.0 / far 1.0` on a 1-item-per-pool
  spot check with vectors present.
- Any arm showing `answer_key_leak > 0` or a tripped falsifier on re-run. None do
  in this archive.
- If the full-bank scorer is changed, this verdict does not carry over.
