# RSI-CC0 separate harness — boot-free gates PASS, focused live A/B FAIL (no capability claim)

Branch `bench/rsi-cc0-harness`; isolated worktree
`C:/Users/Likhith/Documents/projects/ravana_rsi_cc0`; base `29be954`.
Pre-registration: `RSI_CC0_HARNESS_PREREG.md` (frozen before endpoints).
Gates: `scripts/measure_rsi_cc0.py::GATE_SPEC` / `evaluate_gates()`.
New benchmark only: shipped `measure_learn5_rsi.py`, `front_gates.py`, `TH`,
`decide()`, `instrument_controls()`, `grade()`, `run_sweep()`, `summarize()`,
`statistics()`, TRA/RSI scoring and every gate are byte-identical and untouched.

## 1. What was built

- `scripts/measure_rsi_cc0.py` — a SEPARATE harness importing the byte-identical
  gate surfaces **by object identity** from the shipped module (G-R8). It adds
  only the CC0 bank, validator, manifest hash, G-R gate evaluator, fake-arm
  control and CLI. Default-off flag `RAVANA_RSI_CC0` is defined but wires
  nothing into production.
- `scratch/m123_cc0_runner.py` — frozen M123 runner with only the RSI harness
  import changed, an explicit focused-subset control (`--max-per-pool`,
  selection only), and the RSI-CC0 relation-target channel staged as M2 evidence
  from the same frozen snapshot as the bank.
- Tests: `tests/unit/test_rsi_cc0_harness.py`, run together with two unrelated
  modules in one pytest process: **17 passed** (no global-patch leak).

Bank: 145 real CC0-1.0 families (69 primary / 76 sealed); every gold has a
statement URI; graded options are channel targets; demos are ≥2 other subjects'
real facts; neither query subject appears in a demo. The prototype's
conservative ≥3-target rule (49 items, 24/25) is retained as a verified strict
sub-bank, but cannot satisfy G-R3's ≥40-per-pool floor; the binding clause is
the snapshot's supply of qualifying families, not a relaxed gate.

`manifest_sha256 = 04f9bc4a53efb774ac68bbcf4cb426aa1e709ec5c5f042ed106882885f642997`
`snapshot_sha256  = 4e9f0c92550d80b3e1e837b187d0e44c973f069ffc50d2d059714a23a5194cfb`

## 2. Boot-free gates and fake-arm control

| gate | result |
|---|---|
| G-R1 bank realism | PASS — 0 validation errors, real CC0 gold + statement URLs |
| G-R2 answer-key independence | PASS — AST self-proof; `world_model` never read by a backend |
| G-R3 hash split | PASS — 69/76 families; newline-normalised manifest pins snapshot + URLs |
| G-R4 instrument controls | PASS — C1–C8 OK on the **real fake-arm run**; anti-fake and backend-live gates FAIL there (exit 1) |
| G-R5 provenance contrast | PASS — near FULL 145, SHAM 0, OFF 0; far FULL 145, SHAM 0, OFF 0; foil/negative FULL 0 |
| G-R6 source monitoring | PASS — H1 credibility inversion 1.00 |
| G-R7 honest limit | PASS — H2 same-relation ambiguity reported 0/31, never gated; G6 caveat recorded |
| G-R8 gates unchanged | PASS — object identity + newline-normalised file hashes vs `git show HEAD` |

Fake-arm control (`--fake`): C1–C8 OK, `decide()` PASS on the fake arm, anti-fake
and backend-live gates FAIL → **exit 1**, exactly the required outcome. A fake
arm cannot pass those gates.

## 3. Focused live A/B (real CC0 channel, isolated stores)

Three one-process arms, each with its own freshly seeded store copy, sequential,
no shared mutable state. Focused subset: 1 item per pool (2 items; 4 graded rows
per endpoint per pool), stamped as a mechanism probe, **not** a full-bank verdict.
All arms used the harness's unchanged `run_sweep()` / `summarize()` / C1–C8.
`RAVANA_OFFLINE=1`, `PYTHONHASHSEED=0`.

| arm | near (P/S) | far (P/S) | foil (P/S) | negative | process_turn | query turns | hook/scorer calls | unparsed | status |
|---|---|---|---|---|---|---|---|---|---|
| OFF | 0.00 / 0.00 | 0.00 / 0.00 | 0.25 / 0.00 | 0.00 | 912 | 192 | 0 / 0 | 190/192 | OK, scored |
| M1+M2+M3 | 0.00 / 0.00 | 0.00 / 0.00 | 0.25 / 0.00 | 0.00 | 912 | 192 | 192 / 192 | 190/192 | OK, scored |
| SHAM | 0.00 / 0.00 | 0.00 / 0.00 | 0.25 / 0.00 | 0.00 | 912 | 192 | 192 / 192 | 190/192 | OK, scored |

Raw deltas (both pools): `D_tot = 0.000` on near and far; `D_sham = 0.000`;
`D_off = 0.000`. `negative_reject = 0` in every arm; `foil` unchanged. Compute
parity exact (equal turns, queries, hooks, boots). `controls_failed = []` on all
three arms; G6 FLAG recorded (`rsi_near=0`); `api_error = null`.
Elapsed: 706.6 s (M1+M2+M3), 788.3 s (SHAM), 747.8 s (OFF).

A boot-free replay with the corrected CC0 channel staged into the M3 evidence
bundle shows the mechanism stage **192 M2 records and reject all 192**;
`read_graded_probe()` requires an `is_a`-family relation
(`_relation_of(rec) not in ISA_PREDICATES`), while every CC0 fact here is
CAUSE / PART_OF / PRECEDES / OPPOSITE. The engine's query emission is also
unparsed on 190/192 turns. No pick is ever emitted by any arm.

## 4. Verdict

**Instrument/plumbing: PASS with G6 caveat.** G-R1..G-R8 pass and the fake arm
fails its anti-fake/backend-live gates correctly. The redesigned bank is
buildable, valid and scorable; its boot-free FULL/SHAM contrast is genuine.

**Capability: FAIL — no capability PASS warranted.** The pre-registered
criterion (`D_tot ≥ +0.10` on near and far in both pools with `|D_sham| ≤ 0.05`,
`D_off = 0` and intact rejections) is not met: `D_tot = 0.000`. This is a
scored FAIL with instrument controls OK, never `INSTRUMENT INVALID`. Shipped
RSI remains FAIL; no gate, threshold or prompt was moved to rescue the number,
and nothing was wired into production.

**Located next work item (not a gate change):** the frozen M3 reader admits only
`is_a`-family evidence, so a relation-target channel cannot reach the emission
boundary. The next increment is a relation-general reader (the default-off
`ri_realchannel_evidence.select_relation_target`, boot-free H1 = 1.00) wired at
the answer-emission boundary behind its own flag with a fake-based flag-
equivalence test — or an explicitly licensed `is_a`-shaped CC0 channel if the
frozen M3 must be kept. This is a missing input/mechanism, not a threshold to
tune.

## 5. Reproduction

```bash
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0
PY=C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe
PYTHONHASHSEED=0 "$PY" scripts/measure_rsi_cc0.py --validate-only
PYTHONHASHSEED=0 "$PY" scripts/measure_rsi_cc0.py --gates     # exit 0
PYTHONHASHSEED=0 "$PY" scripts/measure_rsi_cc0.py --fake      # exit 1 (required)
PYTHONHASHSEED=0 "$PY" -m pytest tests/unit/test_rsi_cc0_harness.py \
  tests/unit/test_phase1_provenance.py tests/unit/test_hrr_bind_cache.py -q
bash scratch/rsi_cc0_live_driver.sh   # sequential, isolated per-arm stores
```

Artifacts: `scratch/rsi_cc0_harness_results.json`, `scratch/rsi_cc0_fake_control.json`,
`scratch/rsi_cc0_gates_run.log`, `scratch/rsi_cc0_fake_run.log`,
`scratch/rsi_cc0_live_out3/rsi_{off1,sham,m123}.json` (force-added; `scratch/` is
gitignored). No production file, gate, threshold, item, prompt, scorer, engine
or weight store was modified.
