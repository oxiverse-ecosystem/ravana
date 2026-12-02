# RSI-CC0 — relation-general reader LIVE A/B: NO-GO (F8 fired)

Branch `experiment/rsi-relreader-live-ab`, isolated worktree
`C:/Users/Likhith/Documents/projects/ravana_rsi_relreader`, base `origin/main`
`173f651` (PR #583 merge; driver and production code byte-identical to the
handed-off `invest/rsi-relation-general-reader` commit `298a81c`).  The exact
handed-off driver was run unchanged.  No shipped RSI gate, TH, item, prompt,
scorer, bench harness, engine or weight store was modified; only scratch
artifacts and this document are added.

## 1. What was run

Boot-free (no engine, PYTHONHASHSEED=0, RAVANA_OFFLINE=1):

```
relation_general_reader_self_test.py  -> 41/41 PASS
rsi_cc0_relreader_driver.py --driver-self-test -> 8/8 PASS
pytest test_relation_general_reader.py test_phase1_provenance.py test_hrr_bind_cache.py -q
                                      -> 58 passed in 7.23s (one process)
```

Live, three processes, sequential, one FRESH store copy per arm (no
`scratch/rsi_cc0_relread_data` existed before the run):

```
bash scratch/rsi_cc0_relreader_live_driver.sh
# M1+M2+M3 22:00:34Z -> 22:13:07Z  EXIT=0  743.5 s
# SHAM     22:13:07Z -> 22:25:47Z  EXIT=0  750.5 s
# OFF      22:25:47Z -> 22:38:11Z  EXIT=0  734.8 s
# LIVE_AB_EXIT=0 / DRIVER_DONE
```

Each arm: `--stage rsi --tag <m123|sham|off1> --max-per-pool 1`, 2 selected
items (`rsi_cc0_001` primary, `rsi_cc0_000` sealed) from the 145-item frozen
bank, 192 graded queries per arm, 912 `process_turn` calls per arm.  The
relation-general default-off hook was enabled only through the driver's
READ/SHAM manipulation (`enabled=True`); the OFF arm did zero reader work
(`flag_off=192`, all reader work counters 0).  No environment flag was set
outside the shipped `pf.ARM_FLAGS` contract.

## 2. Endpoints (structural arm, `n=4` per pool/condition)

| arm | pool | near | far | foil | negative | negative_reject | chance |
|---|---|---|---|---|---|---|---|
| READ (M1+M2+M3) | primary | **0.000** | **0.000** | 0.250 | 0.000 | 0.000 | 0.000 |
| READ (M1+M2+M3) | sealed | **0.000** | **0.000** | 0.000 | 0.000 | 0.000 | 0.000 |
| SHAM | primary | 0.000 | 0.000 | 0.250 | 0.000 | 0.000 | 0.000 |
| SHAM | sealed | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| OFF | primary | 0.000 | 0.000 | 0.250 | 0.000 | 0.000 | 0.000 |
| OFF | sealed | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Reader counters: READ `flag_on=192`, `production_calls=192`, `scorer_calls=192`,
`trust_calls=192`, `records_scanned=192`, `records_admitted=192`,
`veto_hits=32`, `staged_m2=192`, **picks=0**.  SHAM matches READ on all six
matched call counters (192/192/192/192/0/192), `veto_hits=128`, **picks=0**.
OFF: `flag_off=192`, all reader work counters 0.  RUNNER controls OK in all
three arms (`controls_ok=true`, `failed_controls=[]`, `preflight_ok=true`,
`sha_pins_match=true`, `status=OK`, `scored=true`); no backend error.

## 3. F1–F11, evaluated in order

| # | falsifier | verdict | evidence |
|---|---|---|---|
| F1 | boot-free self-test/unit suite fails | PASS | 41/41, 8/8, 58 passed; all arms preflight+SHA pins OK |
| F2 | SHAM pick or READ/SHAM counter difference | PASS | SHAM picks 0; six call counters byte-identical |
| F3 | negation does not veto a higher-confidence positive | PASS | boot-free veto test PASS; live READ `veto_hits=32`, no negative picks (see §5 caveat) |
| F4 | untrusted record / gold / type_sets / world_model decoy moves a pick | PASS | AST anti-leakage OK in all arms; live picks 0; gold-mutation invariant PASS |
| F5 | negative-plane pick or production overwrite | PASS | negative endpoints 0; picks 0; structural deferral self-test PASS |
| F6 | default-off flag does work | PASS | OFF `flag_off=192`, work counters all 0 |
| F7 | out-of-scope relation admitted | PASS | scoped CC0 family only; live picks 0; self-test scope PASS |
| **F8** | **READ near/far stays 0.000 on both pools, controls OK** | **FIRED** | near/far 0.000/0.000 on both pools, `d_sham=0.0`, `d_off=0.0`, controls OK; foil primary 0.250 (also not the required 0) |
| F9 | SHAM rises or compute differs | PASS | all three arms identical `process_turn=912`, `query_turns=192`, `hook_calls=192`; SHAM flat |
| F10 | primary moves, sealed does not | PASS | neither pool moves — no primary-only carryover |
| F11 | unexplained G6 saturation | PASS | endpoints 0.000, not 1.00; mutation control recorded as not applicable |

**Verdict: NO-GO.  F8 fired.  Per the pre-registration, stop; do not relax a
threshold, change a prompt, regrade a row or widen the relation set.**

## 4. Missing input (the next work item)

**Engine-stored graded confidence for the CC0 `(subject, target)` facts.**

The relation fix itself worked: 192/192 live staged M2 records were admitted
by the generalized relation gate (the shipped is_a-only reader rejected all
192).  But `m123_preflight.stage_arm_evidence()` stamps each M2 record's
`confidence` with `view_confidence(graph_views, subject, label)`, i.e. the
highest confidence of a matching typed edge **stored in the engine graph**.
The frozen CC0 channel's rank-derived `credibility` rides on the snapshot
`Fact`/`Evidence` object and is never written to those stored edges.  A
read-only replay of the saved READ store (`scratch/rsi_cc0_relreader_diag.py`,
`diag_m123.json`) found 18,984 graph views but **0.0 confidence on every one
of the 8 staged CC0 records** for the selected items, with decision reasons
`no_trusted_label_above_floor` (6) and `no_admitted_subject_evidence` (2).
The unchanged `CONGRUENCE_FLOOR=0.20` therefore rejects every admitted fact.
The boot-free replay reached 145/145 near and far picks only because it used
rank-derived confidence as an **oracle-shaped, non-deployable** stand-in —
exactly the caveat in the handed-off doc.

The deployable repair is upstream of articulation: write the licensed CC0
provenance **and its rank-derived confidence/credibility** into the engine's
own stored evidence/typed-edge surface so `view_confidence()` returns a real
graded value for the CC0 `(subject, label)` pair, then re-run this A/B with
the same gates.  This is a missing input channel, not a gate or threshold
defect; no shipped file was changed to try to rescue the number.

## 5. Honest boundaries

- Sample size is the handed-off driver's `--max-per-pool 1` (2 items, 4 graded
  queries per pool/condition).  It is a mechanism probe, not a full-bank
  verdict; it was run exactly as pre-registered and both pools were flat.
- Live negation had **no headroom to prove a higher-confidence veto** because
  all staged confidences were 0.0; F3 is certified by the boot-free test and
  by `veto_hits>0`, not by a live inverted-confidence trial.
- `foil=0.250` on primary is a live structural-arm failure even under flat
  READ; the shipped C1–C8 controls are certified on the fake arm by design,
  so this does not make the instrument invalid — it is part of the flat live
  result.
- `engine_response_unparsed=190/192` confirms the baseline engine still emits
  no parseable forced-choice token; the reader's admitted records did not
  reach a pick because of the confidence floor, not because of ARTICULATION
  alone.

## 6. Artifacts

- `scratch/rsi_cc0_relread_out/rsi_{m123,sham,off1}.json` — full arm reports
- `scratch/rsi_cc0_relread_out/rsi_{m123,sham,off1}.log` — raw arm logs
- `scratch/rsi_cc0_relread_out/driver_console.log` — arm boundaries + exit codes
- `scratch/rsi_cc0_relread_out/live_ab_verdict.json` — F1–F11 machine verdict
- `scratch/rsi_cc0_relread_out/diag_m123.json` — read-only missing-input replay
- `scratch/rsi_cc0_relreader_{diag,evaluate}.py` — scratch-only probes
