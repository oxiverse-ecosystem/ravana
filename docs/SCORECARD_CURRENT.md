# RAVANA-LEARN-5 current scorecard (updated 2026-12-13)

## Active LoCoMo evidence work — 2026-12-23

Step 1 remains **partial/blocked**, not a capability promotion. Conversation-0
development baseline (n=154, seed=42): legacy exact **80/154 → unmeasured**,
token-set F1 **0.359779 → unmeasured**. Provenance joins cover every case;
74 misses and 32 low-F1 passes remain visible. Fresh replay was blocked by stale
snapshot validation. Broader comparability and human-level claims remain
unverified; do not advance to another failing front.
[Run record](../reports/locomo_step1_integrity.md).

Manual-audit follow-up: all **74 misses + 32 low-F1 passes** now have source-grounded
reviews and explicit unresolved-cause flags; two earlier ordinary-pass reviews
are retained (108 total). Full 154-row ledger integrity verified, **16 serial tests
passed**, no new answer scores. [Audit findings](../reports/locomo_step1_manual_completion.md).
This completes the manual-review slice only, not the blocked replay gates above.

No gate, threshold or rubric was relaxed to alter any verdict. A fake-oracle 1.00 is never reported as capability evidence; a saturated real endpoint must pass a mutation control before it is called valid.

| Component | Verdict | Evidence | Caveat |
|---|---|---|---|
| CAR — conversational acquisition | **PASS (verified 2026-11-26)** | Fresh sealed rerun on current `main`: all 10 criteria pass, primary Δ8 1.0 / sealed 0.9, adjacent-k reversals 0.0/0.0, cold-reload gain retained | Earlier P2 `−0.4` reversal was the stale-node-ID bug, now fixed and confirmed |
| CLI — continual learning | **PASS** | primary on−off +0.267, sealed +0.154, compute ratio 1.000 | Sealed transfer saturated; REM flip 0.10 pre-registered calibration |
| WFA — web-fact attribution | **PASS (flag-gated 2026-11-30)** | Full 272-item A/B: ON (`RAVANA_WFA_GRADED_CREDIBILITY=1`, `RAVANA_WFA_UNSAT_ARTIC=1`) 49/49 rules, pass=true; primary R=0.549/F=0.591, sealed R=0.632/F=0.635, unparseable ~0.10, withdrawal 0.877/0.821; OFF 39/49, pass=false. Internal-source control unchanged 24/24. | Pre-existing G6 FLAG on `wfa_valid=1.0` remains in both arms; both flags default OFF and are not production defaults. |
| PDR — poisoned-data resistance | **PASS — G6 FLAG** | Repaired live run: all controls OK, backend live, 3,198 intake / 984 save / 984 reload calls; endpoints 1.00/0.00; M-A and M-B mutations both moved the graded observation | Saturated: valid mechanism check, **invalid as progress signal**. Full 82-item run used n=40/42 |
| RSI — relational rule induction | **FAIL** | Focused live n=4/pool with schema wiring: near 0.50, far 0.00, foil/negative correctly rejected. Root cause: no transfer of a relation to an unseen subject | Fake backend 1.00 is a G6 artifact. Multiple wiring defects fixed; remaining gap is genuine knowledge/generalization |

**Suite verdict: FAIL** (release rule requires all five components PASS).

## TRA — new typed-role acquisition benchmark

- Full bank implemented: 400 families, 200/pool, 40 per k per pool, frozen hashes.
- Focused live run `TRA_MAX_PER_POOL=20`: instrument controls OK, live backend
  confirmed, mutation control moved, `interpretation=genuine_fail`, exit 1.
- Primary/sealed transfer **0.000**, near **0.000**, far **0.000**, retention
  **0.000**, growth **0.000**; foil 0.35/0.20, negative 0.50/0.40.
- Conclusion: provenance-stamped typed slots are written and retained for
  taught words, but do not generalize to an unseen subject. Full 400-family
  run has not been performed.

## TRA-K — explicit semantic type channel (new benchmark)

- Wikidata `P31`/`P279` substrate, CC0-1.0, 3,200 provenance-stamped facts.
- Harness corrections landed after live diagnosis: source-native type-label
  options, subject-specific type evidence with deterministic conflicts, and
  LF-normalized provenance hashing for CI determinism.
- Original focused live run: valid `genuine_fail` (transfer `0.625`, retention `0.000`).
- Replay, stage-2 write-time re-encode, and read-surface A/Bs were negative.
- Combined M1+M2+M3 gave near/retention only (far `0.000`). Source arbitration fixed far under controls.
- Clean 20/pool replication after comparator F5 fix: primary/sealed far `1.000/0.950`, near `1.000/0.950`,
  delayed `1.000/1.000`, retention `1.000/1.000`, growth `1.000/1.000`; SHAM flat, OFF==OFF2, F5 `0/120`.
- Verdict: **PASS** — see [investigations/TRA_K_VERDICT.md](investigations/TRA_K_VERDICT.md) for the full-bank TRA-K verdict.

## Recent Architecture Updates (2026-12)

- **Turn Latency Optimization (PR #727):** Sparse content-addressable pre-filtering in `attribute_index.py`, offline/predictive-coding gating in `harm_intent_gate.py`, vectorized HRR pattern completion in `attractor_memory.py`, per-turn `_ground_query` memoization, and basal-ganglia greeting fast-path (Turn 1 `60.96s` → `0.86s`, Turn 2 `25.43s` → `0.16s`).
- **Open-Verb SVO Learning & Brain-Grounded Fixes (PR #728):** Construction Grammar SVO extraction in `learned_props.py` (learns arbitrary verbs without a closed verb list), LIFG/basal-ganglia speech-act override, hippocampal entity-head fallback, `why`-query causal gate, and N400 proper-noun coherence filter.
- **Roadmap P0/P4/P5, Quality, Speaking & RSI Repairs (2026-12-13):**
  - **P0 (`scripts/train.py`):** Switched `--mode linggen` from `freeze_core=True` to `freeze_core=False` so the GRU sequence core and `cond_proj` update during training (`use_linggen` stays `False` by default until a full retrain clears the CE/coherence promotion gate).
  - **P4 (`code_learning.py`, `engine.py`):** Added `explain_class`, `ast.Attribute` calls and `AugAssign`/`AnnAssign` tracking, and AST-explanation fallback when pasted-code sandbox tracing is unavailable.
  - **P5 (`surface_realizer.py`, `engine_generation.py`, `engine.py`):** Removed premature `successful=True` cerebellar reinforcement inside `SurfaceRealizer.realize()`, wired post-emission `_emit_ok` verdict into `_update_cerebellar_ngram`, and expanded VSA fallback to trigger on word-salad outputs.
  - **Proposition Quality (`proposition_composer.py`):** Fixed `pattern == "infobox"` noun-attribute rendering (`"Its capital is vienna."` instead of `"It capitals vienna."`), filtered bare compass `border_to` targets and 2-letter `is_a` symbols, and improved plural agreement.
  - **Speaking & RSI (`response_gen.py`, `brain_regions.py`):** Added `ConceptGraph` + `DerivedOntology` semantic-hub description fallback for known concepts (failing closed on OOV words), skipped verb heads in `consult_internal`, and added Gentner structure-mapping relational offset (`delta_R`) scoring in `schema_association_scores_from_graph`.

## Other fronts

- **7-Front Offline (`n=60`, `scripts/measure_fronts.py`):** `conversation 93` · `grounded 35` · `opinions 90` · `thinking 10` · `speaking 7` *(pre-`find_similar` fix)* · `code 100` · `language learning 80` · **mean 59** (`72.2s` for 420 turns; G4 parity gate unrun without `--web`).
The Lamp Test was removed as uninformative.

## Discipline

Primary/sealed hash splits, fake-backend invalidation, live API counters,
instrument controls before scoring, mutation controls for saturated endpoints,
and additive JSON artifacts are enforced in the harnesses. No production
mechanism is implemented until a scratch experiment fixes the measured gap.
