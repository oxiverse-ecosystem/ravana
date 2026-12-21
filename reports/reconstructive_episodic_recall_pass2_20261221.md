# Reconstructive episodic recall — pass 2 (2026-12-21)

Research: `docs/RESEARCH_EVENT_TIME_BINDING.md`, `docs/RESEARCH_DISCOURSE_RECALL_20261220.md`, `docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md` — seed 42, offline, isolated `RAVANA_DATA_DIR`.

## Headline

| Benchmark | Before | After | Delta | Gains / losses |
|---|---:|---:|---:|---:|
| LoCoMo conv-0 `n=154` | 54/154 (0.3506), F1 0.2541 | **61/154 (0.3961), F1 0.3007** | +0.0455 exact, +0.0466 F1 | **7 / 0** |
| LongMemEval `n=50` | 50/50 (1.0000), F1 0.6549 | **50/50 (1.0000), F1 0.6549** | +0.0000 exact, +0.0000 F1 | **0 / 0** |

- LoCoMo final trace: `reports/traces/20261221T014458Z_locomo_7c37337d` (before `reports/traces/20261220T171939Z_locomo_fbea01ee`). 95% Wilson CI after `[0.3223, 0.475]` vs before `[0.2798, 0.4288]`; paired table `{'both_miss': 93, 'both_hit': 54, 'old_hit_new_miss': 0, 'old_miss_new_hit': 7}`; exact McNemar `p=0.015625`.
- Per category (before -> after): Cat-1 `5/32 (0.156)`, F1 `0.162`; Cat-2 `20/37 (0.540)`, F1 `0.435`; Cat-3 `2/13 (0.154)`, F1 `0.073`; Cat-4 `25/70 (0.357)`, F1 `0.213`; Cat-5 `2/2 (1.000)`, F1 `1.000` -> Cat-1 `6/32 (0.188)`, F1 `0.185`; Cat-2 `21/37 (0.568)`, F1 `0.462`; Cat-3 `2/13 (0.154)`, F1 `0.071`; Cat-4 `30/70 (0.429)`, F1 `0.291`; Cat-5 `2/2 (1.000)`, F1 `1.000`.
- Gained cases: `[10, 55, 117, 119, 127, 129, 140]`. Regressed cases: `[]`.
- LongMemEval final trace: `reports/traces/20261221T020322Z_longmem_7c37337d` (before `reports/traces/20261220T153640Z_longmem_fbea01ee`); exact score and F1 held identically.

## Mechanisms added

- M10 recency-aware topic selection under QUD for enumerative what-do questions; recency picks latest topic-matching episode only when question has no explicit date and top scores are close (ravana/src/ravana/chat/participant_recall.py)
- M11 canonicalized book/film title binding removes leading articles (the/a/an) from title spans for recommendation and takeaway recall
- M12 stem/gloss equivalence augmentation and extraction precedence (visible caption text, fixed YYYY-MM-DD dates) for multi-clause turn evidence
- M13 dual-frame aggregation expands matching records via event-frame slots and joins multi-evidence clauses for set/attribute questions
- M14 elaboration binding selects clause-level elaborations after a presented object and post-reaction clauses
- M15 pronominal creation-object resolution binds 'It was made...' to the speaker's preceding presented NP, guarded against identity questions
- M16 temporal event-duration branch anchors duration questions to session date and returns grounded intervals; preprint identity guard restricts pronominal object inheritance to creation questions
- M17 orthographic/lexical normalization and source-monitored participant recall in engine.py; typed-count speaker/dedupe logic in engine_memory.py; event-time planner hooks in engine_reasoning.py

## Verification

- Targeted pytest: **56 passed** (isolated `RAVANA_DATA_DIR`, serial, never concurrent with benchmarks).
- `scripts/chat_probe.py` (isolated temp dir): `20 turns | template 3 | repeat_shape 0 (0.000) | speech_rep_avg 0.000 | thread_cont 0.900 | curiosity_asks 0 (total '?' 9) | no-question 7 | echo 1 | empty 0 | leak 0`.
- `scripts/template_audit.py` (isolated temp dir): authored prose `621/56723 literals = 1.1%`.
- All changes follow `docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md` §2.1–2.5 and §4 human-brain gap analysis; no Q→A lookup tables, canned essays, or phrase-ban lists were added.

## Remaining misses

LoCoMo final misses: 93/154 by strategy `{'code_learning': 1, 'internal_knowledge': 1, 'memory_recall': 4, 'participant_recall': 69, 'temporal_recall': 14, 'typed_count': 1, 'typed_interval': 3}`. Only 3 misses contain verbatim gold in transcript/caption; the remaining 90 need multi-evidence aggregation, relative-time response realization, hypothetical projection, or paraphrase/multi-hop synthesis.

## Repro

```powershell
$env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'; $env:PYTHONIOENCODING='utf-8'
$env:RAVANA_DATA_DIR='<fresh-temp-dir>'
uv run python scripts/eval_longmem.py --bench locomo --limit 1
# fresh $env:RAVANA_DATA_DIR again
uv run python scripts/eval_longmem.py --bench longmem --limit 50
$env:RAVANA_DATA_DIR='<fresh-temp-dir>'
uv run python -m pytest tests/unit/test_reconstructive_recall_pass2.py tests/unit/test_discourse_recall_20261220.py tests/unit/test_reconstructive_episodic_recall.py tests/unit/test_participant_recall.py tests/unit/test_dialogue_focus.py tests/unit/test_temporal_context.py tests/unit/test_no_silent_dead_code.py -q
uv run python scripts/chat_probe.py
uv run python scripts/template_audit.py
```
