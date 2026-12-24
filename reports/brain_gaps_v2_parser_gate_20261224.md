# Brain-gap v2 — dependency-frame parser + GloVe semantic gate (2026-12-24)

**Pre-registration:** `pre_registered/brain_gaps_v2_parser_gate.json`.
**Research gate:** `docs/RESEARCH_HUMAN_BRAIN_GAPS_20261224.md` §1.
**Environment:** GloVe cache warmed (`data/ravana_glove_cache.npz`, 400,001 words,
64D); optional spaCy `en_core_web_sm` dependency frames; isolated
`RAVANA_DATA_DIR`; `RAVANA_OFFLINE=1`, `seed=42`.

## Failed-cohort result (n=85, from the same-condition baseline)

- exact **10/85** (previous v1 run: 0/85), token F1 **0.2383**.
- relational-attributed recovery: **conv0_q61** *What instruments does Melanie play?*
  → `clarinet and violin` (gold exact, branch `relational_high_conf`).
- The other 9 exact cases are temporal answers recovered because GloVe is now
  warm; they are **not** attributed to the relational mechanism.
- lost baseline hits on the failed cohort: **0**.

## What changed

- `relational_store.spacy_frame_triples`: dependency-role extraction
  (`nsubj/dobj/obj/attr/prep+pobj/conj` + subject-control inheritance) when
  spaCy is present, with the closed-class frame fallback when absent; no authored
  verb/noun lists.
- GloVe compatibility gate: the syntactic WH head noun must be semantically
  compatible with the candidate value (cosine ≥ 0.30 recall, ≥ 0.50 early
  interception); question-echo values are rejected; two-item sets use the
  closed-class conjunction `and`.
- Deterministic title answers keep precedence over early relational interception
  (this prevents a confident wrong-title override; verified by unit tests).

## GloVe-warm opinion front

- opinions: **52/60 = 86.7%** (`reports/front_opinion_brain_gaps_glove_20261224.json`)
  versus the documented GloVe-enabled 7-front baseline **50/60 = 83.3%** (+2).

## Scope caveat

The full 154-case confirmation on the final snapshot is recorded in
`reports/traces/20261224_brain_gaps_full_v6/` when it finishes; failed-cohort
was clean first. No full-suite claim is made from the failed subset.
