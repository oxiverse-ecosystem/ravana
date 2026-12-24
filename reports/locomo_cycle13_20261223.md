# LoCoMo Cycle 13 Verification Report (2026-12-24)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_c13` (`419` records, `50` buffer facts, `100` transcript entries)
- **Trace:** `reports/traces/20261223_cycle13_full/cases.jsonl`
- **Prior Trace:** `reports/traces/20261223_cycle12_full/cases.jsonl`

## Overall Results

| Metric | Baseline | Cycle 12 | Cycle 13 | Delta vs C12 |
| --- | ---: | ---: | ---: | ---: |
| Exact (lenient) | 80/154 (0.5195) | 82/154 (0.5325) | **82/154 (0.5325)** | +0.0000 (`0` lost, `0` F1 decreases) |
| Strict | 0.5065 | 0.5130 | **0.5130** | +0.0000 |
| Normalized | — | 0.5260 | **0.5260** | +0.0000 |
| Token F1 | 0.3598 | 0.4177 | **0.4199** | **+0.0022** (`+0.0601` vs baseline) |
| Set-item recall (`n=17`) | — | 0.426 | 0.426 | +0.000 |

## By Category

| Category | n | C12 Exact | C13 Exact | C12 F1 | C13 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 31.2% | 31.2% | 0.3215 | 0.3215 |
| Cat 2 (Temporal) | 37 | 89.2% | 89.2% | 0.5581 | 0.5581 |
| Cat 3 (Commonsense/Hyp) | 13 | 38.5% | 38.5% | 0.2618 | 0.2618 |
| Cat 4 (Single-hop/Open) | 70 | 45.7% | 45.7% | 0.3998 | **0.4045** |
| Cat 5 (Adversarial) | 2 | 100.0% | 100.0% | 1.0000 | 1.0000 |

## Reproducibility
```bash
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_c13 --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap_c13 --all --regression-from reports/traces/20261223_cycle12_full/cases.jsonl --out reports/traces/20261223_cycle13_full/cases.jsonl
```
