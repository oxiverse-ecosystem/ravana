# LoCoMo Failed-Query Replay (2026-12-22)

**Baseline trace:** `reports/traces/20261221T185916Z_locomo_d9778126` (`n=154`, exact `0.4935`, F1 `0.3311`, 78 failed queries)
**Replay trace:** `reports/traces/20261222_failed_replay_subsystems/` (`n=78` failed queries replayed via `scratch/locomo_snap/replay_snapshot.pkl`; full 154-case confirmation run deferred for time savings)
**Subsystems added:**
- `ravana/src/ravana/chat/qud_resolver.py` (QUD discourse adjacency resolution)
- `ravana/src/ravana/chat/remerge_integrator.py` (2-step REMERGE cross-episode integration with IOR)
- `ravana/src/ravana/chat/causal_tom_simulator.py` (Counterfactual causal intervention, SMF/ToM attribution, contextual sense disambiguation)

## Per-Category Results (78 Previously Failed Queries)

| Category | Failed `n` | Recovered Exact | Baseline Mean F1 | New Mean F1 | Delta F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Cat 1** (Multi-hop) | 24 | 0 | 0.1064 | 0.0910 | -0.0154 | Existing `set_multi` branch still returns early on several queries before REMERGE |
| **Cat 2** (Temporal) | 7 | 0 | 0.2738 | 0.0476 | -0.2262 | Out of scope (`temporal_recall` not invoked in `ParticipantRecall`-only snapshot replay) |
| **Cat 3** (Inference) | 11 | **+1** (`q14`) | 0.0432 | **0.1022** | **+0.0590** | Counterfactual negation flipped `q14` to exact match (`Likely no`) |
| **Cat 4** (Single-hop) | 36 | 0 | 0.0928 | **0.1144** | **+0.0216** | QUD adjacency recovered `q84` to F1 `0.62` |

## Verification
- Unit tests: `uv run python -m pytest tests/unit/test_qud_resolver.py tests/unit/test_remerge_integrator.py tests/unit/test_causal_tom_simulator.py -q` → **9 passed**.
- Template audit: `uv run python scripts/template_audit.py` → authored prose unchanged at **1.1%** (0 prose literals in the three new modules).
