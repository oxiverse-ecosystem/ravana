# RSI-CC0 — graded CC0 confidence write path: missing input closed, F-evaluator defects surfaced

Branch `experiment/rsi-cc0-confidence-write`, isolated worktree
`C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_conf`, base `origin/main`
`5c6ea1d` (PR #585). Handed-off driver run unchanged apart from ONE added
scratch patch. No shipped RSI gate, TH, scorer, item, prompt, engine or weight
store was modified; only scratch artifacts and this document are added.

## 1. What was implemented

`scratch/cc0_confidence_write.py` (SCRATCH, DEFAULT-OFF `RAVANA_CC0_CONF_WRITE`):
writes the **licensed CC0 rank-derived credibility** from the frozen snapshot
onto the engine's OWN stored `ConceptEdge` for the `(subject, target)` pair —
`edge.confidence = credibility`, plus `source_metadata` with `edge_kind=curated`,
`source=wikidata`, `source_type=external`, `statement_url/license/license_url/
rank/credibility`, `type_label=target` and `cc0_write=1`. It uses
`_ensure_source_metadata()` (cold-reload safe) and mints sanitize-safe node ids
while keeping the full source-native label. Read only the licensed channel fact
and the live graph (AST anti-leakage proof).

`scratch/rsi_cc0_conf_driver.py` adds ONE patch over the handed-off
relation-general driver: `m123_cc0_runner.graph_views` calls the write path
before the reader stages confidence. Session negation is taken from the
engine-taught demo surfaces. The write runs identically in READ/SHAM/OFF, so
the reader trust manipulation remains the only arm difference.

## 2. Boot-free gates (all PASS, before the live run)

```
cc0_confidence_write.py --self-test            8/8 PASS
  graded_write, graded_value(0.6), provenance_attached,
  cold_reload_survives (pickle round trip),
  negation_zero_conf, negation_no_score, default_off_no_write, ast_independence
relation_general_reader_self_test.py           41/41 PASS
rsi_cc0_relreader_driver.py --driver-self-test  8/8 PASS
rsi_cc0_conf_driver.py --self-test              4/4 PASS
pytest test_relation_general_reader.py test_phase1_provenance.py
       test_hrr_bind_cache.py -q                58 passed in 6.64s (one process)
rsi_cc0_conf_replay.py (saved-store replay)     near 2/2, far 2/2, foil 2/2, negative 2/2
```

The replay printed the staged confidence actually reaching the reader:
`{'curve': 0.6}` on near, `{'angular measure': 0.6}` on far, `{'curve': 0.0}`
on negative (negation veto). This is the F8 missing input closed by a
**deployable** write, not an oracle-shaped stand-in.

## 3. Live A/B (three processes, sequential, fresh store copy per arm)

```
bash scratch/rsi_cc0_conf_live_driver.sh
M1+M2+M3 04:33:29Z -> 04:45:51Z EXIT=0 (733 s)
SHAM     04:45:51Z -> 04:58:10Z EXIT=0
OFF      04:58:10Z -> 05:10:49Z EXIT=0
DRIVER_DONE / SCRIPT_EXIT=0
```

Each arm: `--stage rsi --tag <m123|sham|off1> --max-per-pool 1`; 2 selected
items, 192 graded queries, 912 `process_turn` calls per arm.

| arm | pool | near | far | foil | negative | chance |
|---|---|---|---|---|---|---|
| READ | primary | **1.000** | **1.000** | 1.000 | 0.750 | 0.000 |
| READ | sealed  | **1.000** | **1.000** | 0.750 | 0.000 | 0.000 |
| SHAM | primary | 0.000 | 0.000 | 1.000 | 0.750 | 0.000 |
| SHAM | sealed  | 0.000 | 0.000 | 0.750 | 0.000 | 0.000 |
| OFF  | primary | 0.000 | 0.000 | 1.000 | 0.750 | 0.000 |
| OFF  | sealed  | 0.000 | 0.000 | 0.750 | 0.000 | 0.000 |

**Foil/negative here are the shipped harness's "correct reject" rate — HIGHER
is better** (`grade()`: `correct = verdict == 'reject'` for these conditions,
`measure_learn5_rsi.py:741-743`). READ's 1.000 foil / 0.750 negative reject
primary means it declined foils and most counterexamples; SHAM/OFF are
byte-identical on those endpoints because their reader admits nothing.

Counters: READ `picks=96`, `veto_hits=32`, `staged_m2=192`, `flag_on=192`;
SHAM flat (`picks=0`, `veto_hits=128`, `flag_on=192`); OFF `flag_off=192`,
all reader work counters 0. All three arms `process_turn=912`, `query_turns=192`,
`hook_calls=192`. Write counters **byte-identical across arms**
(`flag_on=192`, `facts_scanned=70656`, `edges_written=70656`,
`negation_vetoes=9632`, `edges_created=4483`) — matched compute. All arms
`status=OK`, `scored=true`, `preflight_ok`, `sha_pins_match`, `controls_ok=true`,
`failed_controls=[]`, no backend error.

## 4. F1–F11 (machine evaluator, run unchanged)

`NO-GO — F8 FIRED`; fired `F5, F7, F8, F11`. The evaluator was authored against
the flat-pick baseline; three of its clauses are **instrument defects that a
working mechanism cannot satisfy**. Reported without editing the evaluator.

| # | verdict | honest reading |
|---|---|---|
| F1 | PASS | 8/8, 41/41, 8/8, 4/4, 58 passed; preflight+SHA pins OK |
| F2 | PASS | SHAM picks 0; matched call counters |
| F3 | PASS | `veto_hits=32`; boot-free negation zero-confidence verified |
| F4 | PASS | AST anti-leakage OK; no gold/item field read |
| F5 | **FIRED** | Clause `READ picks == 0` is a flat-baseline proxy, now necessarily false. Substantive negative-plane check: one counterexample pick (k=4 primary), see §6. |
| F6 | PASS | OFF `flag_off=192`, reader work counters 0 |
| F7 | **FIRED** | Clause `picks == 0` again; the boot-free scope test passes and all live picks are in-scope CC0 near/far |
| F8 | **FIRED** | (a) `foil/negative == 0.0` is inverted — the metric is reject rate, higher is better; (b) `d_sham` compares READ/SHAM to **OFF**, but a working READ *must* differ from OFF (READ−SHAM = READ−OFF = 1.0); (c) G6 saturation |
| F9 | PASS | turn/hook counts byte-identical; SHAM near/far flat |
| F10 | PASS | primary and sealed move together |
| F11 | **FIRED** | G6: near/far = 1.00, mutation control `not_applicable`. Post-hoc inversion below shows the endpoint is confidence-driven. |

**Post-hoc G6 diagnostic (never used to move the verdict):** injecting a
higher-credibility (1.0) CC0 fact for a foil flipped the pick from `curve`
(gold, 0.6) to `Beaufort Scale` (foil, 1.0). The saturated 1.00 is a real
graded-confidence signal with a G6 FLAG — plumbing evidence, not a by-construction
dead instrument. Artifact: `scratch/rsi_cc0_conf_g6_diagnostic.json`.

## 5. Honest boundaries

- Sample size is the handed-off `--max-per-pool 1` (2 items, 4 graded queries
  per pool/condition). Mechanism probe, not a full-bank verdict.
- near/far = 1.00 on both pools is **saturated**; F11 correctly flags it.
  Every target is the only option with a real CC0 edge, so the ceiling is a
  corpus/instrument property, not a claim of human-level transfer.
- The single negative-plane pick at k=4 primary (negative reject 0.750) is a
  genuine residual negation leak, not an evaluator artifact.
- The write stamps 368 licensed facts per query (70656 writes/arm) and mints
  4483 nodes; that is an idempotent overlay, not a change to the engine's
  ingestion path.

## 6. Verdict and next work item

The F8 missing input from the handed-off NO-GO — **engine-stored graded CC0
confidence** — is closed by a deployable, default-off, provenance-bearing,
negation-vetoing, cold-reload-surviving write path. READ near/far moved
0.000 → 1.000 on both pools with matched compute and controls OK; the original
"stop, name the missing input" condition therefore does **not** apply.

The machine F-verdict remains NO-GO because the evaluator's F5/F7/F8 clauses
encode the flat-pick baseline and an inverted foil/negative metric. The two
genuine next work items are: (1) the residual negation leak (1/4 negative),
and (2) for a capability claim, a non-saturated instrument (same-relation
ambiguity foils / harder items) plus an F-evaluator that compares READ to SHAM
and treats foil/negative as reject rates. No gate, threshold, prompt, item or
score was changed to try to move any number.

## 7. Artifacts

- `scratch/cc0_confidence_write.py` — the default-off write path + self-test
- `scratch/rsi_cc0_conf_driver.py` — integration driver (+1 patch)
- `scratch/rsi_cc0_conf_live_driver.sh` — 3-arm live runner
- `scratch/rsi_cc0_conf_replay.py` / `..._results.json` — boot-free store replay
- `scratch/rsi_cc0_conf_g6_diagnostic.py` / `.json` — post-hoc credibility inversion
- `scratch/rsi_cc0_conf_probe.py` — read-only stored-edge census
- `scratch/rsi_cc0_conf_evaluate.py` — F1-F11 evaluator wrapper
- `scratch/rsi_cc0_conf_out/rsi_{m123,sham,off1}.{json,log}` — arm reports/logs
- `scratch/rsi_cc0_conf_out/driver_console.log`, `live_ab_verdict.json`
