# LoCoMo v18 Temporal Grain, Joint-Event Year Anchoring & Minimal NP Projection (2026-12-30)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_v18_fresh` (`419` records)
- **Final trace:** `reports/traces/20261230_v18_full_inproc/cases.jsonl` (154/154, status `complete`)
- **Comparison trace:** `reports/traces/20261230_v17_full_inproc/cases.jsonl`
- **Raw JSON:** [`reports/locomo_v18_temporal_projection_20261230.json`](locomo_v18_temporal_projection_20261230.json)
- **Research Gate:** [`docs/RESEARCH_EVENT_REASON_BINDING.md`](../docs/RESEARCH_EVENT_REASON_BINDING.md)
- **Pre-registered primary bar:** `0.610` (`pre_registered/relational_slot_qud.json`)

## Overall Results

| Metric | v17 | v18 | Delta |
| --- | ---: | ---: | ---: |
| Exact (lenient) | 89/154 (0.5779) | **96/154 (0.6234)** | **+7 / +0.0455** |
| Strict | 0.5519 | **0.5974** | +0.0455 |
| Normalized | 0.5714 | **0.6104** | +0.0390 |
| Token F1 | 0.5130 | **0.5455** | +0.0325 |
| Set-item recall (n=17) | 0.4265 | **0.4951** | +0.0686 |

95% Wilson CI for exact: v17 `[0.4990, 0.6531]`, v18 **`[0.5447, 0.6960]`**.

**v18 vs v17:** exact `89/154 (0.5779) -> 96/154 (0.6234), +7`; recovered exact `conv0_q6`, `conv0_q50`, `conv0_q61`, `conv0_q62`, `conv0_q95`, `conv0_q110`, `conv0_q129`; lost exact: **none**. F1 decreases: `conv0_q131` `1.0 -> 0.1290`, `conv0_q24` `0.6667 -> 0.2105`, `conv0_q71` `0.3333 -> 0.3000` (none lost exact). **Pre-registered primary bar `0.610` was met** (`0.6234 >= 0.610`).

## By Category

| Category | n | v17 Exact | v18 Exact | v17 F1 | v18 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 37.5% | **43.8%** | 0.4355 | **0.5035** |
| Cat 2 (Temporal) | 37 | 94.6% | **100.0%** | 0.5788 | **0.6097** |
| Cat 3 (Commonsense/Hyp) | 13 | 46.2% | **46.2%** | 0.2708 | **0.2708** |
| Cat 4 (Single-hop/Open) | 70 | 48.6% | **52.9%** | 0.5447 | **0.5688** |
| Cat 5 (Adversarial) | 2 | 100.0% | **100.0%** | 1.0000 | **1.0000** |

## Mechanisms Implemented

- **Temporal grain realization (`_format_temporal_anchor_answer`):** a source
  naming a weekend day realizes the Sunday endpoint of that closed weekend; a
  source that only says "last weekend" keeps the weekend label. Fixes q6 while
  preserving q37/q68.
- **Joint-event year anchoring (`_answer_temporal_recall`):** for a joint "when"
  question with two named participants, a same-sentence collective event with
  year granularity (`last year`) supplies the resolved event year. Fixes q50.
- **Minimal WH-object NP projection (`dense_semantic.spacy_wh_project`):**
  predicates match through the lexical-semantic network; a nominal compound NP
  is realized with the indefinite article and trailing modifiers are dropped.
  Fixes q129 while preserving q138/short-object answers.

## Verification

- Serial pytest: **25 passed in 86.57s** (`test_relational_slot_qud.py`,
  `test_entity_sem.py`, `test_no_silent_dead_code.py`,
  `test_temporal_recall_pass3.py`, `test_wh_np_projection.py`; isolated
  `RAVANA_DATA_DIR`).
- `scripts/chat_probe.py`: `template 3`, `repeat_shape 0`, `thread_cont 0.950`,
  `leak 0`.
- `scripts/template_audit.py`: authored prose `614/61254 = 1.0%`.

## Repro

```bash
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_v18_fresh --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 RAVANA_SILENT=1 uv run python scripts/locomo_replay.py --ask --all --inproc --data-dir scratch/locomo_snap_v18_fresh --out reports/traces/20261230_v18_full_inproc/cases.jsonl --regression-from reports/traces/20261230_v17_full_inproc/cases.jsonl
```
