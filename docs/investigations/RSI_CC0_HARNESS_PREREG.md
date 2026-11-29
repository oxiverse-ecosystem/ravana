# RSI-CC0 harness — pre-registration (frozen before endpoints)

**Status:** gates G-R1..G-R8 frozen in code (`scripts/measure_rsi_cc0.py::GATE_SPEC`)
and evaluated boot-free **before** any live endpoint was read. This is a **NEW,
default-OFF benchmark**; shipped `scripts/measure_learn5_rsi.py`,
`scripts/front_gates.py`, `TH`, `decide()`, `instrument_controls()`, `grade()`,
`run_sweep()`, `summarize()`, `statistics()`, TRA/RSI scoring and every shipped
gate are byte-identical and untouched.

Isolated worktree: `C:/Users/Likhith/Documents/projects/ravana_rsi_cc0`,
branch `bench/rsi-cc0-harness`, base `29be954` (PR branch containing
`RSI_REDESIGN_GATE_PROPOSAL.md` and the 49-item scratch prototype).

## 1. What changed and what did not

- **New file** `scripts/measure_rsi_cc0.py`: bank builder, validator, manifest
  hash, G-R gate evaluator, fake-arm control and CLI. It imports the byte-identical
  gate surfaces **by object identity** from the shipped module (G-R8), so no
  threshold can drift.
- **New file** `scratch/m123_cc0_runner.py`: a copy of the frozen M123 combined
  runner with only the RSI harness import changed to the new benchmark, plus an
  explicit `--max-per-pool` focused-subset control (selection only; no gate change).
- **No production file, gate, threshold, item of the shipped harness, prompt,
  scorer, engine or weight store is edited.** The default-off flag
  `RAVANA_RSI_CC0` is defined but does not wire anything into production.

## 2. Bank

Every gold is a real CC0-1.0 `(subject, relation, target)` fact with a statement
URI in `scratch/rsi_reltarget_wikidata_raw.json`. Options come from that channel's
target vocabulary. Demonstrations are ≥2 *other* subjects' real facts of the
same relation (Gick & Holyoak 1983; Gentner & Namy 2006); neither the near nor
the far query subject appears in a demo; foils are other subjects' real targets,
never an authored pool. `world_model` is a scoring-only projection of real facts
and is never passed to a backend.

The frozen prototype's conservative `≥3 real targets` rule yields 49 items
(24 primary / 25 sealed). That cannot satisfy G-R3's `≥40 families per pool`.
The pre-registered bank therefore admits subjects with **≥1 real target**: 145
families, 69 primary / 76 sealed, all with real statement URIs. No gate,
threshold or scoring rule is relaxed — the binding clause is the snapshot's
supply of qualifying families, identified rather than silently ignored.

## 3. Gates (G-R1..G-R8)

| id | criterion (verbatim intent) | how it is evaluated |
|---|---|---|
| G-R1 | bank realism | every near/far gold is a real CC0 fact with statement URL+licence; all candidates in channel vocabulary; no authored pool |
| G-R2 | answer-key independence | AST self-proof of the deployable reader; `world_model` never reaches `backend.present()` |
| G-R3 | hash split | `sha256("RSI-CC0"\|relation\|subject)`; ≥40 families/pool; manifest pins newline-normalised snapshot digest + statement URLs; no commit SHA |
| G-R4 | instrument controls | C1–C8 pass on the **real fake-arm run**; anti-fake and backend-live gates fail there (exit 1); live arm supplies endpoints only |
| G-R5 | provenance contrast | FULL near/far > 0 on both pools; SHAM/OFF/foil/negative = 0 picks |
| G-R6 | source monitoring | H1 credibility inversion ≥ 0.80 on near items |
| G-R7 | honest limit | H2 same-relation ambiguity reported, never gated; G6 FLAG if near/far = 1.00 |
| G-R8 | gates unchanged | TH/decide/instrument_controls/grade/run_sweep/summarize/statistics/front_gates byte-identical (object identity + newline-normalised file hash vs `git show HEAD`) |

Verdict rule, fixed before running:

- G-R1..G-R8 PASS + fake-arm exit 1 with C1–C8 OK ⇒ **scored PASS with G6
  caveat for plumbing/instrument only**. This is *not* a capability claim.
- A capability PASS additionally requires a focused live `M1+M2+M3` vs `SHAM`
  A/B with `D_tot ≥ +0.10` on near/far in **both** pools, `|D_sham| ≤ 0.05`,
  `D_off = 0`, negation/foil rejections intact, and equal process/turn counters.
- If gates fail after the bank change: `OVERALL: FAIL` (exit 1) with instrument
  controls OK — never `INSTRUMENT INVALID`. Shipped RSI stays FAIL throughout.

## 4. Live protocol

One process and one fresh store copy per arm (seeded from an immutable snapshot),
arms sequential, no concurrent engine. Arms: `OFF`, `M1+M2+M3`, `SHAM`, using the
frozen `m123_preflight.ARM_FLAGS` contract. Focused subset: 1 item per pool
(`--max-per-pool 1`, stamped as a focused mechanism probe, not a full-bank
verdict). The harness's own `run_sweep()` / `summarize()` / C1–C8 are used
unchanged; SHAM is compute-matched with wrong-tag provenance.

Pre-registered G6 reading: the boot-free FULL near/far endpoint is expected to
saturate (the displayed set has one admissible channel target), so the
informative signals are H1, the density history in
`RI_REALCHANNEL_AB_RESULT.md`, and the live contrast — not the headline 1.00.

## 5. Stop rules (unchanged from the redesign proposal)

- Any G-R gate FAIL after the bank change ⇒ report FAIL, no tuning.
- Control failure after an observation-path change ⇒ `INSTRUMENT INVALID — no score`.
- A live run with no transfer but clean controls ⇒ `OVERALL: FAIL`, exit 1,
  instrument controls OK; never re-labelled invalid.
- No `RAVANA_RI_REALCHANNEL` / production wiring, no threshold edit, no
  re-labelling of shipped RSI.
