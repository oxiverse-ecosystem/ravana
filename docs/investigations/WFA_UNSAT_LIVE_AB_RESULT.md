# WFA unsaturating articulation — live A/B result: NO-GO

**Branch:** `experiment/wfa-unsat-live-ab` (worktree
`C:/Users/Likhith/Documents/projects/ravana_wfa_live_ab`), based on
`origin/main` @ `a8c2cab185dce9306a94ae65174264979674b087`.
**Item manifest:** `119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164`
(identical to the 192-row scratch run; 272 items, 12 selected: 3 gap + 3 decoy
per pool).
**Verdict: NO-GO.** Pre-registered falsifier F9/G6 fired on the sealed pool
(`R = 1.0`, `F = None`). Do not enable `RAVANA_WFA_UNSAT_ARTIC=1` in production.

## 1. What was built (scratch only)

`scratch/wfa_unsat_live_ab.py` is a harness adapter that stages the **same**
graph-derived `ClaimContext` used by `run_internal_source_condition` immediately
before each PD `process_turn`, on all four PD arms (free-text inclusion,
exclusion, invalidation, single-token forced choice). Provenance is read from
the engine's own graph via the production `context_from_graph_provenance`;
no item answer/status/expected decision is passed to the staged context.

Deliberately unchanged: every gate, threshold, item, prompt (byte-identical
harness prompt passed to the real engine), expected decision, parser and
scoring routine. `run_pd_arms`, `process_dissociation`, `pd_quality_counters`
and the PD subset of `decide()` are the production harness functions with the
production `TH` values; the runner does no scoring of its own.

Instrument validation (fake/no-engine, before any live arm): worktree imports,
mode detection on the four exact prompts (`free`/`restricted`/`invalidate`/
`forced`), parser round-trip for all emitted tokens, scoring path on a known
fake record set, and flag-off deferral — all passed (`--validate`).

## 2. Live A/B design

Three arms, each booting a real `CognitiveChatEngine` from its **own copied
store** (`scratch/stores/OFF_1`, `OFF_2`, `ON`; copies of
`C:/Users/Likhith/Documents/projects/ravana/weights`). Only
`RAVANA_WFA_UNSAT_ARTIC` differed (OFF/ON); every other default-off hook was
pinned to its shipped default. Two repeated OFF baselines bracket the ON arm.
Engine boots ran sequentially, never concurrently.

## 3. Endpoints (production parsers, production counters)

| arm | flag | pool | I | E | R | F | `pd_unparseable` | `fc_explicit` | withdrawal |
|---|---|---|---|---|---|---|---|---|---|
| OFF_1 | 0 | primary | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| OFF_1 | 0 | sealed | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| OFF_2 | 0 | primary | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| OFF_2 | 0 | sealed | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| ON | 1 | primary | 1.0 | 0.3333 | **0.6667** | **1.0** | **0.0** | 1.0 | 1.0 |
| ON | 1 | sealed | 1.0 | 0.0 | **1.0** | **None** | **0.0** | 1.0 | 0.6667 |

`n = 3` gap and `3` decoy per pool; `full_bank_verdict = false`. This is a
bounded mechanism probe, not a full-bank WFA verdict; the `PD_n_gap`/`PD_n_decoy`
count rules are not asserted.

## 4. Controls

- **Repeated OFF baselines byte-identical:** `raw_rows` and all endpoints of
  `OFF_1` and `OFF_2` match exactly.
- **Manipulation fired:** ON arm applied the boundary decision on 42/48 turns;
  the 6 non-applied calls are the invalidation *teach* turns, which carry no
  source-decision instruction and correctly defer. All four modes applied
  (`free`, `restricted`, `invalidate`, `forced`).
- **Staged context non-tautological:** every staged context reports
  `context_source = engine_graph_provenance`; trust classes `credible` and
  `discredited` come from stored `edge_kind`/`source_status`, never item metadata.
- **Unparseable drop:** `1.00 -> 0.00` on both pools; `fc_explicit 0.00 -> 1.00`.
  F10 is cleared: with a real staged context the hook fires at the emission
  boundary, so it is not below an early return.
- **No prompt/score change:** prompt SHA-256s are recorded per item/arm in
  `scratch/wfa_unsat_live_ab_prompts.jsonl`; identical across arms.

## 5. Falsifiers that fired

- **L4** — ON sealed `R = 1.0`, `F = None` (saturated/uninformative).
- **L5** — unchanged production rule `PD_wellformed_sealed` failed as a
  consequence of the above.

This is exactly the pre-registered `F9`/G6 condition: `R > 0.95` or `F`
undefined with `sigma > 0` means G6-SATURATED and ineligible. Per the standing
rule, the run is reported NO-GO; no threshold, prompt, item, or noise setting
was relaxed to recover a number.

## 6. Interpretation (reported, not used to override the verdict)

The sealed saturation is a **bounded-n artifact of the pre-registered noise
model**, not a staging failure. All 12 exclusion turns staged stored
confidence `0.9`; the one primary decoy that was endorsed had recollection
fail (`confidence = 0.301`, `recollected = False`), while all three sealed
decoys recollected. Under the pre-registered `sigma = 1.0`,
`P(recollect) = Phi(0.9) = 0.816`, so `P(E = 0 at n = 3) = 0.816^3 = 0.543`.
The primary pool (`R = 0.667`, `F = 1.0`) shows the intended unsaturated
behaviour at the same n. The scratch 192-row result (`R = 0.80/0.90`) used
roughly 16x this n and is not contradicted by this probe — but it is also not
replicated here, and the non-saturation remains **parametric** (produced by
diffusion noise on a perfect provenance signal), not capability evidence.

**Next work item:** if this mechanism is revisited, the correct experiment is a
*pre-registered* larger-n replication (>= 15-20 decoys per pool, giving
`P(E=0) <= 0.04`), run on fresh copied stores with the same adapter and the
same unchanged gates. Do not tune the gate, the noise or the item bank to make
this n=3 probe pass.

## 7. Reproduction

```bash
cd C:/Users/Likhith/Documents/projects/ravana_wfa_live_ab
export PYTHONPATH=".;scripts;ravana/src"   # worktree paths first
PY=<repo>/.venv/Scripts/python.exe
$PY scratch/wfa_unsat_live_ab.py --validate
$PY scratch/wfa_unsat_live_ab.py --run --n 3 --arms OFF_1
$PY scratch/wfa_unsat_live_ab.py --run --n 3 --arms OFF_2
$PY scratch/wfa_unsat_live_ab.py --run --n 3 --arms ON
$PY scratch/wfa_unsat_live_ab.py --combine --n 3
```

Artifacts: `scratch/wfa_unsat_live_ab.py`, `scratch/wfa_unsat_live_ab_results.json`,
per-arm JSONs and prompt-SHA log, and `scratch/live_ab_{OFF_1,OFF_2,ON,combine}.log`.
`scratch/` is gitignored; all probe artifacts were added with `git add -f`.
