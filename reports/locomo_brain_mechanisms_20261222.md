# LoCoMo Brain-Inspired Mechanisms Evaluation (2026-12-22 / 2026-12-23)

**Baseline trace:** `reports/traces/20261221T185916Z_locomo_d9778126` (`n=154`, exact `76/154 = 0.4935`, strict `74/154 = 0.4805`, F1 `0.3311`)
**Verified final trace:** `reports/traces/20261223_full_replay_dense2` (`n=154`, exact **`80/154 = 0.5195`**, strict **`77/154 = 0.5000`**, normalized **`0.5130`**, F1 **`0.3681`**)
**JSON summary:** `reports/locomo_brain_mechanisms_20261222.json`
**Research docs:**
- `docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md`
- `docs/RESEARCH_DISCOURSE_ANAPHORA_AND_SIMULATION.md`
- `docs/RESEARCH_SEMANTIC_COMPRESSION_AND_GLOVE_INFERENCE.md`
- `docs/RESEARCH_CONCEPT_SYNTHESIS_AND_TRAIT_INDUCTION.md`
- `docs/RESEARCH_DENSE_EPISODIC_RETRIEVAL_AND_SPACY_SYNTAX.md`

## Overall & Per-Category Results (`n=154`)

| Category | `n` | Baseline Exact | New Exact | Baseline F1 | New F1 | Delta Exact | Delta F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cat 1** (Multi-hop) | 32 | 0.250 | **0.344** | 0.2063 | **0.2941** | **+0.094** | **+0.0878** |
| **Cat 2** (Temporal) | 37 | 0.811 | **0.865** | 0.5255 | **0.5658** | +0.054 | +0.0403 |
| **Cat 3** (Inference) | 13 | 0.154 | **0.308** | 0.0709 | **0.1576** | **+0.154** | **+0.0867** |
| **Cat 4** (Single-hop) | 70 | 0.486 | 0.443 | 0.3147 | **0.3186** | -0.043 | +0.0039 |
| **Cat 5** (Adversarial) | 2 | 1.000 | **1.000** | 1.0000 | **1.0000** | 0.000 | 0.0000 |
| **Total** | **154** | **0.4935** | **0.5195** | **0.3311** | **0.3681** | **+0.0260** (+4) | **+0.0370** |

- **Set-item recall:** `0.284 → 0.373` (`n=17`).
- **Verification:** `uv run python -m pytest tests/unit/test_dense_semantic.py tests/unit/test_qud_resolver.py tests/unit/test_remerge_integrator.py tests/unit/test_causal_tom_simulator.py tests/unit/test_participant_recall.py tests/unit/test_no_silent_dead_code.py -q` → **37 passed** (`22.15s`); `scripts/template_audit.py` → **1.1%** authored prose (`614/57869`).
