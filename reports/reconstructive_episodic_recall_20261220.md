# Event-grounded reconstructive episodic recall (2026-12-20)

Research: `docs/RESEARCH_EVENT_TIME_BINDING.md`, `docs/RESEARCH_DISCOURSE_RECALL_20261220.md`, `docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md` — seed 42, offline, isolated `RAVANA_DATA_DIR`.

## Headline

| Benchmark | Before | After | Delta | Gains / losses |
|---|---:|---:|---:|---:|
| LoCoMo conv-0 `n=154` | 48/154 (0.3117), F1 0.2169 | **54/154 (0.3506), F1 0.2541** | +0.0389 exact, +0.0372 F1 | **7 / 1** |
| LongMemEval `n=50` | 50/50 (1.0000), F1 0.6549 | **50/50 (1.0000), F1 0.6549** | +0.0000 exact, +0.0000 F1 | **0 / 0** |

- LoCoMo final trace: `reports/traces/20261220T171939Z_locomo_fbea01ee` (before `reports/traces/20261220T085621Z_locomo_d35f12dd`). 95% Wilson CI after `[0.2798, 0.4288]` vs before `[0.2439, 0.3887]`; paired table `(both miss 99, both hit 47, old hit/new miss 1, old miss/new hit 7)`; exact McNemar `p=0.0703125`.
- Per category (before -> after): Cat-1 `4/32 (0.125)`, F1 `0.147`; Cat-2 `20/37 (0.540)`, F1 `0.435`; Cat-3 `2/13 (0.154)`, F1 `0.073`; Cat-4 `21/70 (0.300)`, F1 `0.166`; Cat-5 `1/2 (0.500)`, F1 `0.000` -> Cat-1 `5/32 (0.156)`, F1 `0.162`; Cat-2 `20/37 (0.540)`, F1 `0.435`; Cat-3 `2/13 (0.154)`, F1 `0.073`; Cat-4 `25/70 (0.357)`, F1 `0.213`; Cat-5 `2/2 (1.000)`, F1 `1.000`.
- Gained cases: `[4, 71, 101, 103, 110, 112, 152]`. Regressed cases: `[40]`.
- LongMemEval final trace: `reports/traces/20261220T153640Z_longmem_fbea01ee` (before `reports/traces/20261220T092751Z_longmem_d35f12dd`); exact score and F1 held identically.

## Root causes fixed

1. Asking about an event that named both participants attributed ownership by alphabetical speaker fold instead of syntactic role (`from Caroline's suggestion`), selecting the other person's memories.
2. Retrieval returned the single best-matching clause, losing the rest of a multi-sentence turn for contrastive/set questions (`besides pottery`, `what did ... make`) and splitting coordinated events.
3. LoCoMo image captions were absent from the harness; naive inclusion as raw text polluted temporal and count recall with caption nouns and image-frame tokens. Captions are now parsed into structured `Caption` metadata, stripped before episodic ingestion, resolved only for demonstrative/visual questions, and quoted when the caption contains visible text.
4. Relative/event time was not anchored to 2023 session dates for participant-scoped questions; explicit month/date questions now filter owners' records by session date.
5. Recommendation/reading-title follow-ups (`what book did X read from Y's suggestion`) needed dialogue title binding rather than entity bags.
6. Identity questions were won by incidental category-word mentions instead of categorical predication (`I am ...` / `identify as ...`).
7. Polar yes/no questions were routed to the generic memory echo; source-monitored verification now returns Yes/No and denies third-party actions.
8. Compound spellings (`road trip` vs `roadtrip`), contrastive exclusions, question/assertion hybrid turns, and anaphoric answer focus were handled with heuristic paths; each has a structural mechanism documented with citations and falsifiers.

## Mechanisms and human-brain gap

All mechanisms and falsifiers are in `docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md` §2.1-2.5; §4 records the remaining gap between RAVANA and human episodic memory (situation-model binding, multimodal scene memory, QUD answer-type tracking, event-time timeline reconstruction, and non-verbatim LoCoMo gold phrasing). No Q->A lookup tables, canned essays, or phrase-ban lists were added; `template_audit.py` remained at authored prose 1.1% and `chat_probe.py` stayed unchanged.

## Remaining misses

LoCoMo final misses: 100/154 by strategy `{'code_learning': 1, 'internal_knowledge': 2, 'memory_recall': 4, 'participant_recall': 74, 'temporal_recall': 15, 'typed_count': 1, 'typed_interval': 3}`. These cluster around paraphrase/abstraction gold answers, clause-level semantic inference (`feel`, `realize`), multimodal affect not present in captions, and cross-session event timelines rather than missing storage. Regressions and flat results are reported with the same prominence as wins; there were **1** LoCoMo regressions and **0** LongMemEval regressions in the final trace.

## Verification

- Targeted pytest: **80 passed** (isolated `RAVANA_DATA_DIR`, serial, never concurrent with benchmarks).
- `scripts/chat_probe.py` (isolated temp dir): `20 turns | template 3 | repeat_shape 0 (0.000) | speech_rep_avg 0.000 | thread_cont 0.900 | curiosity_asks 0 (total '?' 9) | no-question 7 | echo 1 | empty 0 | leak 0`.
- `scripts/template_audit.py` (isolated temp dir): authored prose `621/56581 literals = 1.1%`.
- Intermediate trace `reports/traces/20261220T151315Z_locomo_fbea01ee` (pre-caption-isolation fix) measured 51/154 exact with 4 caption-pollution regressions; the final clean trace above re-measures after the fix.

## Repro

```powershell
$env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'; $env:PYTHONIOENCODING='utf-8'
$env:RAVANA_DATA_DIR='<fresh-temp-dir>'
uv run python scripts/eval_longmem.py --bench locomo --limit 1
# fresh $env:RAVANA_DATA_DIR again
uv run python scripts/eval_longmem.py --bench longmem --limit 50
$env:RAVANA_DATA_DIR='<fresh-temp-dir>'
uv run python -m pytest tests/unit/test_no_silent_dead_code.py tests/unit/test_participant_recall.py tests/unit/test_dialogue_focus.py tests/unit/test_discourse_recall_20261220.py tests/unit/test_reconstructive_episodic_recall.py tests/unit/test_event_grounded_recall_20261220.py tests/unit/test_temporal_context.py tests/unit/test_event_time_binding.py tests/unit/test_event_time_planner.py tests/unit/test_brain_memory_reasoning_2026.py -q
uv run python scripts/chat_probe.py
uv run python scripts/template_audit.py
```
