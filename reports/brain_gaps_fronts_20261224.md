# Brain-gap mechanisms — 7-front probes (2026-12-24)

**Research gate:** `docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md`.
**Environment:** `RAVANA_OFFLINE=1`, `RAVANA_TEST_MODE=1`, `PYTHONHASHSEED=42`,
isolated `RAVANA_DATA_DIR` per run. **GloVe cache is absent locally**
(`data/ravana_glove_cache.npz` not present; the offline engine skips the 822 MB
download), so this run is explicitly the degraded condition and is not
compared against the documented GloVe-enabled baseline.

| Front | n | Before (same no-GloVe condition) | After | Delta |
|---|---|---|---|---|
| opinions / stance | 60 | 0/60 (reported raw probe without GloVe) | **39/60 (65.0%)** | **+39** |
| grounded factual | 60 | 40/60 (66.7%) | 40/60 (66.7%) | 0 |
| speaking / surface realization | 60 | 17/60 (28.3%) | 17/60 (28.3%) | 0 |
| thinking / reasoning | 60 | 3/60 (5.0%) | 3/60 (5.0%) | 0 |

- **Opinion front** now produces committed substantive stances through the
  constructed value function `V(x)=sigmoid(b+sum w_i a_i(x))` without GloVe.
  The evidence control (`reports/value_model_evidence_control_20261224.json`)
  flips `gardening` from +1 to -1 when negative evidence is presented
  (`V 0.5136 -> 0.4796`), showing the output is computed from evidence rather
  than looked up.
- **Grounded/speaking/thinking** are flat under the degraded condition: the
  semantic-hub fallback and causal-graph fallback are only consulted on paths
  that these probes did not hit (semantic hub fires only on consult_internal
  MISS; causal graph answers only when lexical why-evidence is absent), so no
  passing probe regressed and no new probe was recovered in this condition.
- Workstream 0 restored G4 parity: `scoring regions identical=True`
  (`scripts/measure_fronts.py` / `measure_fronts_web.py`).

Artifacts: `reports/front_opinion_brain_gaps_20261224.json`,
`reports/front_gs_thinking_brain_gaps_20261224.json`,
`reports/value_model_evidence_control_20261224.json`.
