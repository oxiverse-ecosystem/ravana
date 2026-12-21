# Event-time binding, speaker source monitoring, situation-model neighbors & co-construction (2026-12-21)

Research: `docs/RESEARCH_EVENT_TIME_BINDING.md` sections 2-7; `docs/RESEARCH_DISCOURSE_RECALL_20261220.md`; `docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md`. Seed 42, offline, fresh isolated `RAVANA_DATA_DIR` per clean run.

## Headline: pass-7 vs pass-6 clean LoCoMo conv-0 (n=154)

- Exact: **73/154 (0.4740) -> 76/154 (0.4935)**; delta `+0.0195`, 95% Wilson CI `[0.4157, 0.5717]`
- F1: `0.3239 -> 0.3310` (`+0.0071`)
- Paired: gains `3` [37, 120, 142], regressions `0` [], both-hit `73`, both-miss `78`, exact McNemar p=`0.25`
- By cat before: Cat-1 `7/32 (0.219)`, F1 `0.190`; Cat-2 `30/37 (0.811)`, F1 `0.533`; Cat-3 `2/13 (0.154)`, F1 `0.071`; Cat-4 `32/70 (0.457)`, F1 `0.302`; Cat-5 `2/2 (1.000)`, F1 `1.000`
- By cat after: Cat-1 `8/32 (0.250)`, F1 `0.206`; Cat-2 `30/37 (0.811)`, F1 `0.530`; Cat-3 `2/13 (0.154)`, F1 `0.071`; Cat-4 `34/70 (0.486)`, F1 `0.312`; Cat-5 `2/2 (1.000)`, F1 `1.000`
- Trace: `reports/traces/20261221T094039Z_locomo_ba11ad6d`

## Headline: pass-7 vs pass-2 (n=154)

- Exact: **61/154 (0.3961) -> 76/154 (0.4935)**; delta `+0.0974`, CI `[0.4157, 0.5717]`
- F1: `0.3007 -> 0.3310`; gains `15`, regressions `0` [], McNemar p=`6.1e-05`
- Pass-7 direct simulation: `45/154` (gains Q37, Q66, Q91, Q102, Q120, Q142 and earlier direct gains; no losses vs direct baseline 40).

## LongMemEval (n=50, temporal-reasoning)

- Exact: **50/50 (1.0000) -> 50/50 (1.0000)**, F1 `0.6549 -> 0.6549`, delta `+0.0000`, CI `[0.9287, 1.0]`, gains `0` losses `0`, McNemar p=`1.0`
- Trace: `reports/traces/20261221T100253Z_longmem_ba11ad6d`

## Clean LoCoMo chain (all isolated runs)

- **pass-2 baseline**: `61/154` exact (`0.3961`), F1 `0.3007`; trace `reports/traces/20261221T014458Z_locomo_7c37337d`
- **pass-3 temporal grounding (regression)**: `54/154` exact (`0.3506`), F1 `0.2759`; trace `reports/traces/20261221T032414Z_locomo_ba11ad6d`
- **pass-4 temporal consolidation**: `67/154` exact (`0.4351`), F1 `0.3071`; trace `reports/traces/20261221T040237Z_locomo_ba11ad6d`
- **pass-5 event-time/duration fixes**: `70/154` exact (`0.4545`), F1 `0.3194`; trace `reports/traces/20261221T051249Z_locomo_ba11ad6d`
- **pass-6 aspect/activity-script/typography**: `73/154` exact (`0.4740`), F1 `0.3239`; trace `reports/traces/20261221T070730Z_locomo_ba11ad6d`
- **pass-7 speaker binding/neighbors/co-construction/surface**: `76/154` exact (`0.4935`), F1 `0.3310`; trace `reports/traces/20261221T094039Z_locomo_ba11ad6d`

## Intermediate regressions reported explicitly

- Pass-3 regressed to 54/154 exact (0.351), F1 0.276 (trace `reports/traces/20261221T032414Z_locomo_ba11ad6d`) due to dropping unattributed facts; pass-4 fixed it and reached 67/154.
- Pass-6 -> pass-7 regressions: [] (if non-empty, reported with same prominence as gains).
- Pass-2 -> pass-7 net regressions: [].

## Mechanisms (brain-grounded; details/citations/falsifiers in research doc)

- P1 conversational temporal grounding: weekday abbreviations, last-night anchor, N-weekends-ago arithmetic, sentence-scoped relative-time resolution before whole-utterance fallback (temporal_grounding.py); preserves month-year precision
- P2 source-monitored temporal recall: question-named speaker filter keeps own AND unattributed facts, filters other-speaker hearsay only when own/unknown evidence exists; exact content-lemma cues primary, WordNet synonym/hypernym hits capped, explicit event-time grounding tie-break (engine_reasoning.py::_answer_temporal_recall)
- P3 explicit duration disclosure: numeric/word durations normalized; direct content overlap dominates single WordNet neighbours; surface inflections used for synsets; source monitoring retained
- P4 present-habitual aspect congruence + activity-script focus: bare present-habitual do-support questions match non-past habitual markers; what...do questions join declarative action clauses (Reichenbach 1947; Comrie 1976; Klein 1994; Schank & Abelson 1977; Bower et al. 1979)
- P5 surface typography normalization: hyphen spacing, adjacent punctuation, coordinated-list serial comma only; never changes lexical content (Ehri 2005)
- P6 issue-focused spotlight retrieval: rare non-AUX question noun boosted, structured event fields searchable only when question invokes them, category needs evidence overlap, answer-type compatibility boosts/penalizes (participant_recall.py)
- P7 speaker source binding: speaker-prefixed turns propagate _speaker into engine.py::_ingest_episodic so FactTriple.said_by is bound; engine_memory.py::_answer_typed_question uses exact (engram_id, object) metadata with engram-level fallback (Johnson, Hashtroudi & Lindsay 1993)
- P8 situation-model neighbor context + bidirectional nbr_tk on adjacent turns for present-tense self-description; pair coverage bonus with >=2 components; co-construction of two named speakers adjacent turns; quote/title preservation, scope/category-only gating, present-description recency guard (Zwaan & Radvansky 1998; Grosz et al. 1995; Sacks et al. 1974; Clark & Brennan 1991)

## Verification

- Targeted pytest (serial, `RAVANA_OFFLINE=1`): **76 passed, 1 warning in 130.14 s**
- Reproduction:
  - LoCoMo: `RAVANA_OFFLINE=1 RAVANA_SILENT=1 RAVANA_DATA_DIR=<fresh temp dir> uv run python scripts/eval_longmem.py --bench locomo --limit 1`
  - LongMemEval: `RAVANA_OFFLINE=1 RAVANA_SILENT=1 RAVANA_DATA_DIR=<fresh temp dir> uv run python scripts/eval_longmem.py --bench longmem --limit 50`
- Probes (isolated `RAVANA_DATA_DIR`, `RAVANA_OFFLINE=1`): `chat_probe` `template 3`, `repeat_shape 0 (0.000)`, `speech_rep_avg 0.000`, `thread_cont 0.900`, `curiosity_asks 0`, `no-question 7`, `echo 1`, `empty 0`, `leak 0`; `template_audit` authored prose `619/56907 literals = 1.1%`.

## Remaining misses / human-brain gap

Exact-substring scoring requires gold wording verbatim; remaining misses split across participant/attribute paraphrase (cat1/3/4), temporal/count aggregation, and discourse items whose gold is an abstractive paraphrase. These are reported as the open gap and were not patched with Q->A tables or per-question regexes. Full per-case evidence is in `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl`.
