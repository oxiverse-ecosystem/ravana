# LoCoMo Cycle 10 Verification Report (2026-12-23)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_c10b` (`419` records, `50` buffer facts, `100` transcript entries)
- **Trace:** `reports/traces/20261223_cycle10b_full/cases.jsonl`
- **Prior Trace:** `reports/traces/20261223_cycle9_full/cases.jsonl`
- **Research Gate:** [`docs/RESEARCH_COMPOUND_BRIDGE_AND_CAPTION_SALIENT.md`](../docs/RESEARCH_COMPOUND_BRIDGE_AND_CAPTION_SALIENT.md)

## Overall Results

| Metric | Baseline | Cycle 9 | Cycle 10 | Delta vs C9 |
| --- | ---: | ---: | ---: | ---: |
| Exact (lenient) | 80/154 (0.5195) | 81/154 (0.5260) | **82/154 (0.5325)** | **+0.0065** (`+1`: `conv0_q54`, `0` lost) |
| Strict | 0.5065 | 0.5065 | **0.5130** | **+0.0065** |
| Normalized | — | 0.5195 | **0.5260** | **+0.0065** |
| Token F1 | 0.3598 | 0.4125 | **0.4133** | **+0.0008** (`0` F1 decreases) |
| Set-item recall (n=17) | — | 0.426 | 0.426 | +0.000 |

## By Category

| Category | n | C9 Exact | C10 Exact | C9 F1 | C10 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 31.2% | 31.2% | 0.3278 | 0.3278 |
| Cat 2 (Temporal) | 37 | 86.5% | **89.2%** | 0.5546 | **0.5581** |
| Cat 3 (Commonsense/Hyp) | 13 | 38.5% | 38.5% | 0.2618 | 0.2618 |
| Cat 4 (Single-hop/Open) | 70 | 45.7% | 45.7% | 0.3873 | 0.3873 |
| Cat 5 (Adversarial) | 2 | 100.0% | 100.0% | 1.0000 | 1.0000 |

## Reproducibility
```bash
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_c10b --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap_c10b --all --regression-from reports/traces/20261223_cycle9_full/cases.jsonl --out reports/traces/20261223_cycle10b_full/cases.jsonl
```
