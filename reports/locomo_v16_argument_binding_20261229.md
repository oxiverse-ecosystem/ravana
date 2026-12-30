# LoCoMo v16 Argument-Frame & Provenance Binding Verification Report (2026-12-29)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_v16_fresh` (`419` records, `50` buffer facts, `100` transcript entries)
- **Final trace:** `reports/traces/20261229_v16_full_inproc/cases.jsonl` (154/154, status `complete`)
- **Comparison trace:** `reports/traces/20261229_v15_full_inproc/cases.jsonl`
- **Pre-v16 fresh baseline:** `reports/traces/20261229_v13_full_inproc/cases.jsonl`
- **Original baseline:** `reports/traces/20261228_v10f_full_inproc/cases.jsonl`
- **Raw JSON:** [`reports/locomo_v16_argument_binding_20261229.json`](locomo_v16_argument_binding_20261229.json)
- **Prior v15 JSON:** [`reports/locomo_v15_stage_mechanisms_20261229.json`](locomo_v15_stage_mechanisms_20261229.json)
- **Research Gates:** [`docs/RESEARCH_RELATIONAL_SLOT_QUD.md`](../docs/RESEARCH_RELATIONAL_SLOT_QUD.md), [`docs/RESEARCH_EVENT_REASON_BINDING.md`](../docs/RESEARCH_EVENT_REASON_BINDING.md), [`docs/RESEARCH_SEM_CONSOLIDATION_AND_PCHAIN.md`](../docs/RESEARCH_SEM_CONSOLIDATION_AND_PCHAIN.md), [`docs/PLAN_LOCOMO_GAP.md`](../docs/PLAN_LOCOMO_GAP.md), `pre_registered/relational_slot_qud.json`

## Overall Results

| Metric | v15 | v16 | Delta | v13 -> v16 | v10f -> v16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact (lenient) | 86/154 (0.5584) | **88/154 (0.5714)** | +2, 0 lost | +2 (0.5584 -> 0.5714) | +3 (0.5519 -> 0.5714) |
| Strict | 0.5455 | **0.5455** | 0.0000 | +0.0130 | +0.0195 |
| Normalized | 0.5584 | **0.5584** | 0.0000 | +0.0129 | +0.0194 |
| Token F1 | 0.5079 | **0.5252** | +0.0173 | +0.0485 | +0.0971 |
| Set-item recall (n=17) | 0.5882 | **0.5882** | 0.0000 | +0.0588 | +0.1519 |

95% Wilson CI for exact: v15 `[0.4795, 0.6345]`, v16 **`[0.4925, 0.6469]`** (overlapping point-estimate gain). Against v15: recovered exact `conv0_q12`, `conv0_q141`; lost exact none; F1 decreases none; `conv0_q89` changed F1 `0.500 -> 0.667`. Against v13: exact 86 -> 88, token F1 0.4767 -> 0.5252, with no lost baseline-correct rows. **Pre-registered primary bar 0.610 was not met** (`0.5714 < 0.610`).

## By Category

| Category | n | v15 Exact | v16 Exact | v15 F1 | v16 F1 | v13 Exact | v13 F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 28.1% | **31.3%** | 0.4163 | **0.4475** | 31.3% | 0.4371 |
| Cat 2 (Temporal) | 37 | 94.6% | **94.6%** | 0.5788 | **0.5788** | 89.2% | 0.5581 |
| Cat 3 (Commonsense/Hyp) | 13 | 46.2% | **46.2%** | 0.2708 | **0.2708** | 46.2% | 0.2708 |
| Cat 4 (Single-hop/Open) | 70 | 48.6% | **50.0%** | 0.5422 | **0.5660** | 50.0% | 0.4751 |
| Cat 5 (Adversarial) | 2 | 100.0% | **100.0%** | 1.0000 | **1.0000** | 100.0% | 1.0000 |

Remaining v16 misses: **66** total (Cat 1 = 22, Cat 2 = 2, Cat 3 = 7, Cat 4 = 35, Cat 5 = 0). v14 intermediate full trace had exposed baseline-correct regressions; those were repaired in v15 (hypothetical/vector-equivalence verification) and in v16 the remaining q12/q141/q89 regressions were fixed with argument-frame and temporal-anaphora provenance binding before this final fresh-ingest trace.

## Mechanisms Landed (Structure Only)

- **Event/argument anchoring and temporal relation congruence** in `participant_recall.py`: session pools restricted by `_event_anchor_sessions`; question `after/before/during` + event stems matched near the same relation in a record (`_rel_m`/`_rel_event_stems`/`temporal_relation_fit`).
- **Classifier WH-head focus** (`_wh_kind_q`): "what kind/type/sort of X" boosts clauses/records whose focus head is X; modal desiderative stems (`want/wanna/wanted`) excluded from QUD topical overlap (`_frame_modal_stems`).
- **Reason/why causal binding** (`why_answer`): causal regex with purpose-attached gerund, topic purpose, anaphoric clause continuation bundles skipping acknowledgement clauses, and `"what made/inspired/motivated/spurred/prompted/led"` route expansion (`_project_reason_clause`, `_recenter_first_person`).
- **Appraisal experiencer binding** (`_focus_clause`, `_appraisal_clause_binding`, `_appraisal_q`): affect predicates filtered to clauses whose experiencer is the queried owner (first-person/owner-name bound); hyphenated lexical compounds excluded from affect stems; copula/stance and novel-proper-name penalties.
- **Argument-frame binding for predicative "great for"** (`_for_frame_adj`), question-purpose exclusion for predicative `has/have/had been + adj + for` (`_question_asks_purpose`), set query classifiers excluded (`what kind/type/sort of` in `remerge_integrator.is_multi_episode_query`), interrogative-only QUD prompts (`qud_resolver.is_interlocutor_qud_prompt`), mixed-turn speech-act dominance penalties, and ack/vocative discourse-lead cleanup (`_strip_discourse_lead`).
- **Temporal reconsolidation** (`engine_reasoning.py`): a later co-referring mention with a precise deictic (`yesterday`, `last week`, `last year`) upgrades a vague first mention, gated by event-identity lemma overlap, speaker match, and rare-lemma overlap (Johnson 1993 source monitoring; Friedman 1993 mental time), preventing collapse into unrelated same-topic events.
- **Argument-frame & source-binding repair in v16 final**: broadened `_appraisal_q` for affect-topic `what ... about/of/for` questions, gated manual QUD adjacency reorder by owner, and required two non-temporal content overlaps (or direct/quote overlap) for `ctx_anaphor_bind` (excluded closed-class `_time_adj_stems`). Recovered q12 "Sweden" and q141 "trans lives matter"; q89 F1 improved to 0.667.

All mechanism claims, citations, computations, and falsifiers are recorded in `docs/RESEARCH_*.md`; no templates, per-question rules, slang dictionaries, or token-subset heuristics were added.

## Validation

- Serial targeted tests: `tests/unit/test_relational_slot_qud.py`, `tests/unit/test_entity_sem.py`, `tests/unit/test_no_silent_dead_code.py` → 15 passed.
- `scripts/template_audit.py`: clean, authored prose 1.0% of literals.
- `scripts/chat_probe.py`: `20 turns | template 3 | repeat_shape 0 | thread_cont 0.950 | echo 1 | empty 0 | leak 0`.
- Gate anchors preserved: q100 F1 0.533 on engine why route, q90 0.167, q138 0.667, q85 0.710, q12 exact 1, q141 exact 1, q89 0.667.
- Isolated probe/snapshot data dirs: `scratch/locomo_snap_v16_fresh` and `$env:TEMP\opencode\...`; `RAVANA_DATA_DIR` never pointed at live store.

## Reproducibility

```bash
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_v16_fresh --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 RAVANA_SILENT=1 uv run python scripts/locomo_replay.py --ask --all --inproc --data-dir scratch/locomo_snap_v16_fresh --out reports/traces/20261229_v16_full_inproc/cases.jsonl --regression-from reports/traces/20261229_v15_full_inproc/cases.jsonl
```

Note: `--ask --all --inproc` on this host took ~6,800 s (113 min) for 154 cases; allow at least 2 hours. The trace `meta.json` records git sha/status, argv, and `RAVANA_*` env; per-case rows are flushed as `cases.jsonl`.
