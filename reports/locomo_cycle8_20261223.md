# LoCoMo Cycle 8 Verification Report (2026-12-23)

- **Baseline trace:** `reports/traces/20261222_full_replay_final/cases.jsonl` (`80/154 = 0.5195` exact, `0.3598` F1)
- **Cycle 8 trace:** `reports/traces/20261223_cycle8_full/cases.jsonl` (**`81/154 = 0.5260` exact**, `0.5065` strict, `0.5195` normalized, **`0.3947` F1**, **`+0.0349` F1**, set-item recall **`0.397`**)
- **Research docs:** `docs/RESEARCH_EVENT_FRAME_AND_ARGUMENT_PROJECTION.md`, `docs/RESEARCH_SENTENCE_UNIFICATION_AND_CAPTION_INDEXING.md`
- **Verification:** `37` serial unit tests passed; `scripts/template_audit.py` = `1.1%` authored prose (`614/58221`).

| Category | `n` | Baseline Exact | Cycle 8 Exact | Baseline F1 | Cycle 8 F1 |
|---|---:|---:|---:|---:|---:|
| **Cat 1** (Multi-hop) | 32 | 0.3125 | 0.3125 | 0.2468 | **0.3266** |
| **Cat 2** (Temporal) | 37 | 0.8649 | 0.8649 | 0.5658 | 0.5426 |
| **Cat 3** (Inference) | 13 | 0.2308 | **0.3846** | 0.1572 | **0.2667** |
| **Cat 4** (Single-hop) | 70 | 0.4714 | 0.4571 | 0.3219 | **0.3541** |
| **Cat 5** (Adversarial) | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Total** | **154** | **0.5195** | **0.5260** | **0.3598** | **0.3947** |

- **Recovered (`+3`):** `conv0_q28` (Cat 3), `conv0_q42` (Cat 2 `18 July 2023 — the tuesday before 20 July 2023`, `F1=0.714`), `conv0_q51` (Cat 3 `Liberal`, `F1=1.000`).
- **Notable F1 wins:** `conv0_q53` (`Luna, Oliver, Bailey`, `F1=1.000`), `conv0_q128` (`a stained glass window`, `F1=1.000`), `conv0_q131` (`Bach and Mozart`, `F1=1.000`), `conv0_q85` (`me-time` preserved, `F1=0.710`).
- **Lost (`-2`):** `conv0_q54` (Cat 2), `conv0_q112` (Cat 4).
- **Repro:**
  ```powershell
  $env:RAVANA_OFFLINE='1'; $env:PYTHONHASHSEED='42'
  uv run python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap_c8 --all --regression-from reports/traces/20261222_full_replay_final/cases.jsonl --out reports/traces/20261223_cycle8_full/cases.jsonl
  ```
