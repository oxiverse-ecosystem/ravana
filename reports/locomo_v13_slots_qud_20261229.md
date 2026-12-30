# LoCoMo v13 Relational Slots / QUD Verification Report (2026-12-29)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_v13_fresh` (`419` records, `50` buffer facts, `100` transcript entries)
- **Final trace:** `reports/traces/20261229_v13_full_inproc/cases.jsonl`
- **Baseline:** `reports/traces/20261228_v10f_full_inproc/cases.jsonl`
- **Intermediate (regressions fixed before v13):** `reports/traces/20261229_v12_slots_inproc/cases.jsonl`
- **Research Gates:** [`docs/RESEARCH_RELATIONAL_SLOT_QUD.md`](../docs/RESEARCH_RELATIONAL_SLOT_QUD.md), [`docs/PLAN_LOCOMO_GAP.md`](../docs/PLAN_LOCOMO_GAP.md), `pre_registered/relational_slot_qud.json`

## Overall Results

| Metric | Baseline (v10f) | Final (v13) | Delta |
| --- | ---: | ---: | ---: |
| Exact (lenient) | 85/154 (0.5519) | **86/154 (0.5584)** | +1 case, 0 lost |
| Strict | 0.5260 | **0.5325** | +0.0065 |
| Normalized | 0.5390 | **0.5455** | +0.0065 |
| Token F1 | 0.4281 | **0.4767** | **+0.0486** |
| Set-item recall (n=17) | 0.4363 | **0.5294** | **+0.0931** |

95% Wilson CI for exact: baseline `[0.4731, 0.6283]`, final `[0.4795, 0.6345]` (overlapping; report as a point-estimate gain). Recovered exact: `conv0_q95`; lost exact: none; F1 decreases: none. **Pre-registered primary bar 0.610 was not met** (`0.5584 < 0.610`).

## By Category

| Category | n | Baseline Exact | Final Exact | Baseline F1 | Final F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 31.2% | 31.2% | 0.3681 | **0.4371** |
| Cat 2 (Temporal) | 37 | 89.2% | 89.2% | 0.5581 | 0.5581 |
| Cat 3 (Commonsense/Hyp) | 13 | 46.2% | 46.2% | 0.2708 | 0.2708 |
| Cat 4 (Single-hop/Open) | 70 | 48.6% | **50.0%** | 0.3998 | **0.4751** |
| Cat 5 (Adversarial) | 2 | 100.0% | 100.0% | 1.0000 | 1.0000 |

## Mechanism and Failure Diagnosis

- Typed relational slots (`DialogueSlotIndex`) fire via the `dialogue_slot` branch on **9 cases** (mean F1 `0.6235`, exact `1/9` on `conv0_q112`). QUD adjacency, dependency frames, type/taxonomy gates, and set/topic aggregation produced 17 F1 increases and 0 decreases.
- Remaining 68 misses: Cat 1 = 22, Cat 2 = 4, Cat 3 = 7, Cat 4 = 35. The slot branch now retrieves relevant Cat-1 values (e.g. `mountains, beach, and forest`; `violin and clarinet`) but exact fails on set completeness/extra values/conjunction, showing that Stage 3 multi-hop joins with provenance, Stage 4 reason/why routes, Stage 5 attribution/kind, and cardinality/set normalization are still missing. Cat 3 needs hypothetical/planning projection rather than retrieval.
- Intermediate v12b (`81/154`, F1 `0.4390`) had regressions from listener-question crossing, QUD recurrence rerank removal, and owner override; these were fixed before the attached v12b→v13 fresh-ingest verification.

## Reproducibility

```bash
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_v13_fresh --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 RAVANA_SILENT=1 uv run python scripts/locomo_replay.py --ask --all --inproc --data-dir scratch/locomo_snap_v13_fresh --out reports/traces/20261229_v13_full_inproc/cases.jsonl --regression-from reports/traces/20261228_v10f_full_inproc/cases.jsonl
```
