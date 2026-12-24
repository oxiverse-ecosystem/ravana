# Candidate Gist Gates Report (2026-12-24)

- **Research Gate:** `docs/RESEARCH_CANDIDATE_GIST_GATES.md`
- **G1 Precision (Kept):** **0.715 → 0.803** (`95% CI [0.752, 0.845]`, `n=408`, `PASS`, bar `0.80`)
- **G2 Recall:** **0.815** (bar `0.30`, `PASS`)
- **G3 McNemar p:** **0.0** (`PASS`)
- **Scoreboard (`scripts/measure_all.py` fast mode):** **3/3 PASS** (`pbe 8/3`, `transitions 10/8`, `gates 0.803/0.8`)
- **Repro:** `uv run python scripts/probe_gates_paired.py; uv run python scripts/measure_all.py`
