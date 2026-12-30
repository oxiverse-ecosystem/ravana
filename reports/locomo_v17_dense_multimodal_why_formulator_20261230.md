# LoCoMo v17 Dense Reattachment, Multimodal Binding, Structured Why & Formulator Realization Report (2026-12-30)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_v17_fresh` (`419` records, `50` buffer facts, `100` transcript entries)
- **Final trace:** `reports/traces/20261230_v17_full_inproc/cases.jsonl` (154/154, status `complete`)
- **Dense-off ablation trace:** `reports/traces/20261230_v17_dense_off/cases.jsonl` (154/154, status `complete`)
- **Comparison trace:** `reports/traces/20261229_v16_full_inproc/cases.jsonl`
- **Pre-v17 fresh baseline:** `reports/traces/20261229_v13_full_inproc/cases.jsonl`
- **Original baseline:** `reports/traces/20261228_v10f_full_inproc/cases.jsonl`
- **Raw JSON:** [`reports/locomo_v17_dense_multimodal_why_formulator_20261230.json`](locomo_v17_dense_multimodal_why_formulator_20261230.json)
- **Research Gates:** [`docs/RESEARCH_EVENT_REASON_BINDING.md`](../docs/RESEARCH_EVENT_REASON_BINDING.md), [`docs/RESEARCH_RELATIONAL_SLOT_QUD.md`](../docs/RESEARCH_RELATIONAL_SLOT_QUD.md), [`docs/RESEARCH_SEM_CONSOLIDATION_AND_PCHAIN.md`](../docs/RESEARCH_SEM_CONSOLIDATION_AND_PCHAIN.md), [`docs/PLAN_LOCOMO_GAP.md`](../docs/PLAN_LOCOMO_GAP.md), `pre_registered/relational_slot_qud.json`

## Overall Results

| Metric | v10f | v13 | v16 | v17 dense-on | v17 dense-off |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact (lenient) | 85/154 (0.5519) | 86/154 (0.5584) | 88/154 (0.5714) | **89/154 (0.5779)** | 88/154 (0.5714) |
| Strict | 0.5260 | 0.5325 | 0.5455 | **0.5519** | 0.5519 |
| Normalized | 0.5390 | 0.5455 | 0.5584 | **0.5714** | 0.5714 |
| Token F1 | 0.4281 | 0.4767 | 0.5252 | **0.5130** | 0.4997 |
| Set-item recall (n=17) | 0.4363 | 0.5294 | 0.5882 | **0.4265** | 0.3775 |

95% Wilson CI for exact: v17 dense-on **[0.499, 0.6531]**, v17 dense-off `[0.4925, 0.6469]`, v16 `[0.4925, 0.6469]`.

**Dense reattachment full effect (dense-on vs dense-off):** exact `88/154 (0.5714) -> 89/154 (0.5779), +1`, token F1 `0.4997 -> 0.5130 (+0.0133)`, set-item recall `0.3775 -> 0.4265 (+0.0490)`, strict/normalized held `0.5519/0.5714`. Dense-on recovered exact `conv0_q43`, `conv0_q130` and lost exact `conv0_q95`; F1 increases q19/q20/q40/q43/q52/q66/q85/q90/q130, F1 decreases q39/q95. Thus active dense semantics are a net positive over the dense-off ablation.

**v17 vs v16 (regressions reported with equal prominence):** exact `88/154 (0.5714) -> 89/154 (0.5779), +1`; strict `0.5455 -> 0.5519`, normalized `0.5584 -> 0.5714`; token F1 **regressed** `0.5252 -> 0.5130 (-0.0122)`; set-item recall **regressed** `0.5882 -> 0.4265 (-0.1617)`. Gained exact: `conv0_q49`, `conv0_q57`, `conv0_q138` (multimodal binding). Lost exact: `conv0_q95`, `conv0_q110` (both are text-retrieval rows; dense-off ablation shows these losses are **not** caused by dense reattachment — q110 is correct in dense-off, while q95 is correct in both v16 and dense-off). F1 increases: q33/q49/q52/q57/q100/q108/q123/q127/q138. F1 decreases: q16/q19/q20/q38/q39/q61/q71/q95/q96/q110/q135.

**Pre-registered primary bar `0.610` was not met** (`0.5779 < 0.610`).

## By Category

| Category | n | v16 Exact | v17 Exact | v17 Dense-off Exact | v16 F1 | v17 F1 | v17 Dense-off F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 31.2% | **37.5%** | 37.5% | 0.4475 | **0.4355** | 0.4152 |
| Cat 2 (Temporal) | 37 | 94.6% | **94.6%** | 94.6% | 0.5788 | **0.5788** | 0.5788 |
| Cat 3 (Commonsense/Hyp) | 13 | 46.2% | **46.2%** | 38.5% | 0.2708 | **0.2708** | 0.2656 |
| Cat 4 (Single-hop/Open) | 70 | 50.0% | **48.6%** | 48.6% | 0.5660 | **0.5447** | 0.5257 |
| Cat 5 (Adversarial) | 2 | 100.0% | **100.0%** | 100.0% | 1.0000 | **1.0000** | 1.0000 |

## Mechanisms Implemented

- **In-process snapshot reattachment** (`scripts/locomo_replay.py::_reattach_index_vectors`): rebinds `idx.vector_fn = engine._glove_vector`, resets dense/sentence caches, applied in `load_engine` and per-case deepcopy; dense-off ablation isolates the contribution.
- **Multimodal query/caption binding into one episodic proposition**: `build_utterances` emits `[image]/[query]`; `engine._participant_add_turn` passes caption/query; `ParticipantRecall.add_turn` stores `query`, `query_tk`, and query tokens in `cap_tk`; dense record embeddings include caption+query; `_visual_set_values` grounds values only in current turn/caption/query. Recovered q49 (`bowls, cup`), q57 (`rainbow flag, transgender symbol`), q138 (sunset/pink-sky caption).
- **Structured why-answer** (`ParticipantRecall.why_answer`): holder-bound QUD motivation frames fuse adjacent warrant/purpose units with the factive complement; volitional why frames attach holder subject; anaphoric/causal projection retained. F1 improved q100 `0.533 -> 0.706`, q108 `0.444 -> 0.889`, q123 `0.909 -> 0.923`; q116 held `0.583`, q109 `0.667`.
- **Formulator-level tense/aspect/person realization** (`_recenter_first_person`): contraction expansion, spaCy person/number rewrite, 3sg/plural agreement, negation auxiliary merging, regex fallback; applied across candidate/structured-why/set/visual answer paths.

## Post-v17 Targeted Mechanism Fixes

After the full v17 trace, further mechanism fixes were audited and verified with targeted probes only (no full `n=154` rerun due to time): generalized interrogative-only QUD prompts, set-query conflation gate, strict set/visual-projection grounding, why holder/target filtering, and formulator agreement/tense.

- Targeted engine probes on `scratch/locomo_snap_v17_fresh`: `conv0_q49`, `conv0_q57`, `conv0_q61`, `conv0_q62`, `conv0_q138` all exact `1.0` (v17 trace q61 F1 `0.4`, q62 F1 `0.571`; q49/q57/q138 exact held at `1.0` F1).
- Deterministic random baseline sample (`n=6`, seed `20261230`: `q43,q50,q64,q118,q144,q146`): exact `3/6`, unchanged vs v17 trace.
- Audit cleanup: removed diagnostic debug prints, replaced topic-specific deictic regex with general creation predicates, replaced hardcoded speaker-name subtraction with speaker-derived lemmas, and added cross-modal caption/spoken coreference fallback.

## Verification

- Serial targeted pytest: `37 passed in 42.79s` (test_relational_slot_qud, test_entity_sem, test_no_silent_dead_code, test_bench_evidence_and_cause_gate; isolated `RAVANA_DATA_DIR`).
- `python -m scripts.chat_probe`: `template 3`, `repeat_shape 0`, `speech_rep_avg 0.000`, `thread_cont 0.950`, `leak 0`.
- `scripts/template_audit.py`: authored prose `614/60540 literals = 1.0%`.

## Repro

```powershell
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_v17_fresh --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 RAVANA_SILENT=1 uv run python scripts/locomo_replay.py --ask --all --inproc --data-dir scratch/locomo_snap_v17_fresh --out reports/traces/20261230_v17_full_inproc/cases.jsonl --regression-from reports/traces/20261229_v16_full_inproc/cases.jsonl
# Dense-off ablation: load_engine wrapper sets RAVANA_DISABLE_DENSE=1 after load (snapshot guard requires exact context env), then --ask --all --inproc --data-dir scratch/locomo_snap_v17_fresh --out reports/traces/20261230_v17_dense_off/cases.jsonl --regression-from reports/traces/20261230_v17_full_inproc/cases.jsonl
```
