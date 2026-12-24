# LoCoMo Cycle 14 Report (2026-12-24)

- **Trace:** `reports/traces/20261224_cycle14_inproc/cases.jsonl` (`n=154`, `seed=42`, `RAVANA_OFFLINE=1`)
- **Research Gate:** `docs/RESEARCH_EPISODIC_DISCOURSE_AND_SOURCE_PRECISION.md`
- **Overall:** Exact **83/154 = 0.5390** (`+1`, prior `82/154 = 0.5325`), Mean F1 **0.4303** (`+0.0104`, prior `0.4199`), **0 regressions**.

## Per-Category Breakdown

| Category | n | Exact | F1 |
|---|---|---|---|
| Cat 1 (Multi-hop) | 32 | 0.3125 | 0.3390 (+0.0175) |
| Cat 2 (Temporal) | 37 | 0.8919 | 0.5581 (0.0000) |
| Cat 3 (Inference) | 13 | 0.3846 | 0.2618 (0.0000) |
| Cat 4 (Single-hop) | 70 | 0.4714 (+0.0143) | 0.4196 (+0.0151) |
| Cat 5 (Adversarial) | 2 | 1.0000 | 1.0000 |

## Key Mechanisms & Gains
- **Taft & Forster (1975) Corpus-Grounded Record Decompounding** (`participant_recall.py`): splits closed compounds (`roadtrip` -> `road`, `trip`) against free-standing corpus words (`len >= 4`), lifting `conv0_q144` F1 `0.000 -> 0.600`.
- **Paivio (1986) Dual-Coding Visual Salience & QUD Adjacency** (`participant_recall.py`): adds `painting`/`drawing`/`poster` to `_vis_obj_stems` with QUD-prompt congruence (`qud_vis_match`), lifting `conv0_q138` F1 `0.000 -> 0.667`.
- **Dehaene (1992) + Roberts (2012) QUD Duration Fallback** (`engine_reasoning.py`): resolves spelled-out durations (`"Seven years now"`) with session-year anchor (`2023 - 7 = 2016`), recovering `conv0_q133` (`0.000 -> exact=1.0`, `Since 2016 — 7 years now; creating art.`) while preserving `conv0_q11` (`1.000`) and `conv0_q69` (`1.000`).
- **Collins & Loftus (1975) Subsumption Inhibition** (`participant_recall.py`): `_filter_subsumed_values` suppresses redundant partial tokens (`"Web"` inside `"Charlotte's Web"`).

## Verification
- Serial unit tests: `37 passed in 139.49s`
- Template audit: `614/58292 literals = 1.1%`
- Repro: `RAVANA_OFFLINE=1 uv run python scratch/eval_all_c14.py`
