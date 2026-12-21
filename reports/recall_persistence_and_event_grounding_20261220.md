# Recall persistence and event-time grounding (2026-12-20)

Research: `docs/RESEARCH_RECALL_PERSISTENCE_AND_EVENT_TIME.md` · harness: `scripts/eval_longmem.py` · seed 42 · offline.

All runs below were clean isolated-persistence runs (`RAVANA_OFFLINE=1 RAVANA_SILENT=1 PYTHONUTF8=1` with a fresh `RAVANA_DATA_DIR` temp dir per run). The previous commit's harness fix (`scripts/eval_longmem.py::make_engine` passes explicit `data_dir`, and `process_turn` records speaker turns once before early returns) is already present in both clean-before and clean-after traces.

## Headline

| Benchmark | Clean before | Clean after | Delta | Gains / losses |
|---|---:|---:|---:|---:|
| LongMemEval `n=50` | 49/50 (0.9800), F1 0.6449 | **50/50 (1.0000), F1 0.6549** | +0.0200 exact, +0.0100 F1 | 1 / 0 |
| LoCoMo conv-0 `n=154` | 29/154 (0.1883), F1 0.1385 | **34/154 (0.2208), F1 0.1593** | +0.0325 exact, +0.0208 F1 | 7 / 2 |

- LongMemEval trace: `reports/traces/20261220T040951Z_longmem_33fa9afe` (clean-before `reports/traces/20261219T211728Z_longmem_add5dacd`). 95% Wilson CI after: `[0.929, 1.000]` vs before `[0.895, 0.996]`. Single flip is a gain: row 39 (`gpt4_88806d6e`, *Who did I meet first, Mark and Sarah or Tom?*) changed from `the mark and sarah came first.` to `the tom came first.` (exact hit). Versus the pre-event-frame baseline 23/50 (0.4600, F1 0.3119; trace `reports/traces/20261219T141730Z_longmem_67d1ab92`): 27/0, +0.5400 exact.
- LoCoMo trace: `reports/traces/20261220T045907Z_locomo_33fa9afe` (clean-before fix1 `reports/traces/20261220T033730Z_locomo_33fa9afe`). 95% Wilson CI after `[0.163, 0.293]` vs before `[0.134, 0.257]` (overlapping); exact McNemar p=0.1797. Versus add5dacd clean `reports/traces/20261219T210002Z_locomo_add5dacd` (27/154, F1 0.1359): 9 gains / 2 losses (p=0.0654). Versus pre-event-frame `reports/traces/20261219T152243Z_locomo_67d1ab92` (25/154, F1 0.1260): 11 gains / 2 losses (p=0.0225).

## Regressions (reported as prominently as wins)

Two LoCoMo conv-0 cases flipped exact → miss between clean-before fix1 and clean-after:

- `i=64` — *Would Melanie likely enjoy the song "The Four Seasons" by Vivaldi?* (gold `Yes; it's classical music`): response changed from `Yes — "Summer Sounds"...` to `Likely no — "Summer Sounds"...`; strategy `participant_recall`, F1 0.1111 → 0.0.
- `i=74` — *When did Melanie's family go on a roadtrip?* (gold `The weekend before 20 October 2023`): response changed from the correct anchored answer `you mentioned that around 14 October 2023 — the weekend before 20 October 2023.` to `you mentioned that around 27 June 2023.`; strategy `temporal_recall`, F1 0.7143 → 0.1818.

The LoCoMo net gain is a point estimate at n=154 with overlapping Wilson CIs and two regressions, so it is reported as an improvement with known regressions, not an unqualified win.

## Mechanisms

- `ravana/src/ravana/chat/engine.py::process_turn`: speaker-prefixed declarative transcript lines are recorded into `ParticipantRecall` at the turn boundary before wrapper-level early returns; `_turn_speaker_episode_recorded` stops the later transcript fast path from ingesting the same line twice.
- `ravana/src/ravana/chat/engine_memory.py::_ingest_episodic`: uses `GroundedDate.date` and `GroundedDate.granularity` (the old `.dt`/`.precision` attributes do not exist), so relative event dates persist instead of silently falling back to `session_date`.
- `ravana/src/ravana/chat/engine_reasoning.py::_answer_temporal_recall`: falls back to the unbounded episodic record store when the hippocampal buffer has no or weaker content-lemma match, and formats both stores through `_format_temporal_anchor_answer` (weekend/week-before wording).
- `ravana/src/ravana/chat/participant_recall.py::ParticipantRecall.answer`: removes attribute-category words from `q_raw` after category filtering, preventing WordNet gloss leakage into BM25 for category-only questions.
- `ravana/src/ravana/core/temporal_grounding.py`: approximate magnitude quantifiers (`few`/`several`/`couple`), `_num` stripping ` of`, and tightened bare-weekend relative-date recognition.

## Verification

- Targeted pytest: **47 passed** (serial; `test_no_silent_dead_code.py`, `test_event_time_binding.py`, `test_event_time_planner.py`, `test_participant_recall.py`, `test_brain_memory_reasoning_2026.py`, `test_temporal_context.py`).
- `scripts/chat_probe.py` (isolated temp data dir): `20 turns | template 3 | repeat_shape 0 (0.000) | speech_rep_avg 0.000 | thread_cont 0.950 | curiosity_asks 0 (total '?' 8) | no-question 8 | echo 1 | empty 0 | leak 0`.
- `scripts/template_audit.py` (isolated temp data dir): authored prose `621/55736 literals = 1.1%`.

## Repro

```powershell
$env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'; $env:PYTHONUTF8='1'
$env:RAVANA_DATA_DIR='<fresh-temp-dir>'
uv run python scripts/eval_longmem.py --bench longmem --limit 50

# fresh $env:RAVANA_DATA_DIR again
uv run python scripts/eval_longmem.py --bench locomo --limit 1

# tests (serial, never concurrent with benchmarks)
uv run python -m pytest tests/unit/test_no_silent_dead_code.py tests/unit/test_event_time_binding.py tests/unit/test_event_time_planner.py tests/unit/test_participant_recall.py tests/unit/test_brain_memory_reasoning_2026.py tests/unit/test_temporal_context.py -q
```
