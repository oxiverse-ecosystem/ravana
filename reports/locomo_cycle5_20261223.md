# LoCoMo Cycle 5 Verification Report (2026-12-23)

- **Baseline trace:** `reports/traces/20261222_full_replay_final/cases.jsonl` (`80/154 = 0.5195` exact, `0.3598` F1)
- **Cycle 5 trace:** `reports/traces/20261223_cycle5_full/cases.jsonl` (`78/154 = 0.5065` exact, `0.4870` strict, `0.5000` normalized, **`0.3851` F1**, `+0.0253` F1)
- **Research docs:** `docs/RESEARCH_EVENT_FRAME_AND_ARGUMENT_PROJECTION.md`, `docs/RESEARCH_SENTENCE_UNIFICATION_AND_CAPTION_INDEXING.md`
- **Verification:** `37` serial unit tests passed; `scripts/template_audit.py` = `1.1%` authored prose (`614/58163`).

| Category | `n` | Baseline Exact | Cycle 5 Exact | Baseline F1 | Cycle 5 F1 |
|---|---:|---:|---:|---:|---:|
| **Cat 1** (Multi-hop) | 32 | 0.3125 | 0.3125 | 0.2468 | **0.2943** |
| **Cat 2** (Temporal) | 37 | 0.8649 | 0.8378 | 0.5658 | 0.5503 |
| **Cat 3** (Inference) | 13 | 0.2308 | **0.3846** | 0.1572 | **0.2624** |
| **Cat 4** (Single-hop) | 70 | 0.4714 | 0.4286 | 0.3219 | **0.3446** |
| **Cat 5** (Adversarial) | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Total** | **154** | **0.5195** | **0.5065** | **0.3598** | **0.3851** |

- **Recovered (`+2`):** `conv0_q28` (Cat 3 contrastive career conflict), `conv0_q51` (Cat 3 domain-contrastive bipolar stance `Liberal`, `F1=1.000`).
- **Lost (`-4`):** `conv0_q54` (Cat 2), `conv0_q112`, `conv0_q122`, `conv0_q131` (`F1=1.000` `"Bach, Mozart"` vs `"Bach and Mozart"`).
- **Repro:**
  ```powershell
  $env:RAVANA_OFFLINE='1'; $env:PYTHONHASHSEED='42'
  uv run python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap_c5 --all --regression-from reports/traces/20261222_full_replay_final/cases.jsonl --out reports/traces/20261223_cycle5_full/cases.jsonl
  ```
