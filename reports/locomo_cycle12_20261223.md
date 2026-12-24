# LoCoMo Cycle 12 Verification Report (2026-12-23)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_c12` (`419` records, `50` buffer facts, `100` transcript entries)
- **Trace:** `reports/traces/20261223_cycle12_full/cases.jsonl`
- **Prior Trace:** `reports/traces/20261223_cycle10b_full/cases.jsonl`

## Overall Results

| Metric | Baseline | Cycle 10b | Cycle 12 | Delta vs C10b |
| --- | ---: | ---: | ---: | ---: |
| Exact (lenient) | 80/154 (0.5195) | 82/154 (0.5325) | **82/154 (0.5325)** | +0.0000 (`0` lost, `0` recovered) |
| Strict | 0.5065 | 0.5130 | **0.5130** | +0.0000 |
| Normalized | — | 0.5260 | **0.5260** | +0.0000 |
| Token F1 | 0.3598 | 0.4133 | **0.4177** | **+0.0044** (`+0.0579` vs baseline) |
| Set-item recall (`n=17`) | — | 0.426 | 0.426 | +0.000 |

## By Category

| Category | n | C10b Exact | C12 Exact | C10b F1 | C12 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 31.2% | 31.2% | 0.3278 | 0.3215 |
| Cat 2 (Temporal) | 37 | 89.2% | 89.2% | 0.5581 | 0.5581 |
| Cat 3 (Commonsense/Hyp) | 13 | 38.5% | 38.5% | 0.2618 | 0.2618 |
| Cat 4 (Single-hop/Open) | 70 | 45.7% | 45.7% | 0.3873 | **0.3998** |
| Cat 5 (Adversarial) | 2 | 100.0% | 100.0% | 1.0000 | 1.0000 |

## Reproducibility
```bash
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_c12 --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap_c12 --all --regression-from reports/traces/20261223_cycle10b_full/cases.jsonl --out reports/traces/20261223_cycle12_full/cases.jsonl
```
