# LoCoMo Cycle 9 Verification Report (2026-12-23)

- **Benchmark:** LoCoMo (`conv0`, `n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Snapshot:** `scratch/locomo_snap_c9` (`419` records, `50` buffer facts, `100` transcript entries)
- **Trace:** `reports/traces/20261223_cycle9_full/cases.jsonl`
- **Prior Trace:** `reports/traces/20261223_cycle8_full/cases.jsonl`
- **Research Gate:** [`docs/RESEARCH_DISCRIMINATIVE_CUE_COMPETITION_AND_RRF.md`](../docs/RESEARCH_DISCRIMINATIVE_CUE_COMPETITION_AND_RRF.md)

## Overall Results

| Metric | Baseline | Cycle 8 | Cycle 9 | Delta vs C8 |
| --- | ---: | ---: | ---: | ---: |
| Exact (lenient) | 80/154 (0.5195) | 81/154 (0.5260) | 81/154 (0.5260) | +0.0000 (0 lost, 0 recovered) |
| Strict | 0.5065 | 0.5065 | 0.5065 | +0.0000 |
| Normalized | — | 0.5195 | 0.5195 | +0.0000 |
| Token F1 | 0.3598 | 0.3947 | **0.4125** | **+0.0178** |
| Set-item recall (n=17) | — | 0.397 | **0.426** | **+0.029** |

## By Category

| Category | n | C8 Exact | C9 Exact | C8 F1 | C9 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cat 1 (Multi-hop) | 32 | 31.2% | 31.2% | 0.3266 | 0.3278 |
| Cat 2 (Temporal) | 37 | 86.5% | 86.5% | 0.5426 | 0.5546 |
| Cat 3 (Commonsense/Hyp) | 13 | 38.5% | 38.5% | 0.2667 | 0.2618 |
| Cat 4 (Single-hop/Open) | 70 | 45.7% | 45.7% | 0.3541 | **0.3873** |
| Cat 5 (Adversarial) | 2 | 100.0% | 100.0% | 1.0000 | 1.0000 |

## Reproducibility
```bash
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ingest --data-dir scratch/locomo_snap_c9 --resource-manifest reports/locomo_resources_v2.manifest.json
RAVANA_OFFLINE=1 uv run python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap_c9 --all --regression-from reports/traces/20261223_cycle8_full/cases.jsonl --out reports/traces/20261223_cycle9_full/cases.jsonl
```
