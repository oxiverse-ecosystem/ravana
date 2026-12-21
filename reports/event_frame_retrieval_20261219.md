# Event-Frame Encoding & IDf Retrieval Planner (2026-12-19)

Research specification: [docs/RESEARCH_EVENT_FRAME_RETRIEVAL.md](../docs/RESEARCH_EVENT_FRAME_RETRIEVAL.md).

All runs: `RAVANA_OFFLINE=1`, `seed=42`, isolated `RAVANA_DATA_DIR` in a fresh temp directory.
LongMemEval scores are exact-substring recall and token-overlap F1 on temporal-reasoning questions (not LLM-judged accuracy on the full 500-question corpus).

## Summary

| Benchmark | Prior | New | Delta | Trace |
|---|---|---|---|---|
| LongMemEval (`n=50`) | `23/50` exact (`0.460`), F1 `0.312` | **`49/50` exact (`0.980`), F1 `0.645`** | **`+26/50` (`+0.520` exact, `+0.333` F1)** | `reports/traces/20261219T211728Z_longmem_add5dacd` |
| LoCoMo conv-0 (`n=154`) | `25/154` exact (`0.162`), F1 `0.126` | **`27/154` exact (`0.175`), F1 `0.136`** | **`+2/154` (`+0.013` exact, `+0.010` F1)** | `reports/traces/20261219T210002Z_locomo_add5dacd` |

- Baseline LongMemEval trace: `reports/traces/20261219T141730Z_longmem_67d1ab92` (95% Wilson CI `[0.330, 0.596]`; new CI `[0.895, 0.996]`).
- Baseline LoCoMo trace: `reports/traces/20261219T152243Z_locomo_67d1ab92` (95% Wilson CI `[0.112, 0.229]`; new CI `[0.123, 0.243]`).
- LongMemEval flips vs prior trace: **26 gains, 0 losses**. The single remaining miss is row 39 (`gpt4_88806d6e`, *Who did I meet first, Mark and Sarah or Tom?*, gold `Tom`); it fell through to `sequence_recall` and answered `the mark and sarah came first.` This is reported as a miss, not hidden.
- LoCoMo flips vs prior trace: **4 gains, 2 regressions** (net `+2/154`). Gains: `i=1` (Melanie sunrise year `2022`), `i=16` (pottery class date `2 July 2023`), `i=17` (transgender conference `July 2023`), `i=40` (beach count `2`). Regressions: `i=7` (Caroline relationship status, gold `Single`, answered a mentee-support snippet) and `i=36` (Caroline mentorship program date, gold `The weekend before 17 July 2023`, answered `22 October 2023`). Both regressions are reported alongside the gains; the Wilson CIs overlap, so this is a point-estimate net gain.
- The clean numbers required fixing benchmark persistence isolation: `scripts/eval_longmem.py::make_engine` previously created the engine without an explicit `data_dir`, so `RAVANA_DATA_DIR` was ignored and `weights/ravana_weights<user_suffix>.db` leaked dialogue-memory state across runs. `make_engine` now passes an explicit isolated `data_dir`; speaker turns are registered with `ParticipantRecall` at the top of `process_turn` before early router returns and exactly once per turn.

## What changed

1. **Encoding-time event frames** in `ravana/src/ravana/core/event_time.py`: per-sentence clause/time/context binding (`EventFrame`), calendar arithmetic (`DurationSpec`, `_shift`, `_parse_duration`), and persisted `event_frames` on `FactTriple` (`ravana/src/ravana/core/hippocampal_buffer.py`).
2. **Ingestion and persistence** in `ravana/src/ravana/chat/engine.py`: `_collect_mentions` extracts explicit, relative, state, clock, advance-booking, and deictic time expressions; `_split_clauses` binds time mentions to clauses; `event_frames` are stored per episode fact; episodic ingestion now runs ahead of all router early returns (with a session-date-marker guard); `_resolve_discourse_context` resolves deictic focus to the preceding clause/entity.
3. **Retrieval planner** in `ravana/src/ravana/chat/engine_memory.py::_answer_event_temporal` and `event_time.py::EventTimePlanner`: IDF-weighted frame recollection (`0.55 * coverage + 0.45 * weighted + rare_boost`, head-anchor bonus, dated-frame tie-break) and structural temporal operators for date-first, duration/elapsed spans, duration sums, age, clock shifts, recency, count-before, ordering, advance-booking age, first issue after anchor, and frequency in a named period. No topic-specific reply dictionaries or Q→A tables were added.
4. **Anaphora/deictic refinement** in `engine.py`: `_resolve_discourse_context` restricts pronoun resolution to text before the first pronoun and binds possessive/pronoun references to the current event frame; single-turn vs multi-turn checks are covered by unit tests.

## Verification

- Targeted tests (serial):
  `RAVANA_OFFLINE=1 uv run python -m pytest tests/unit/test_no_silent_dead_code.py tests/unit/test_event_time_binding.py tests/unit/test_event_time_planner.py tests/unit/test_participant_recall.py tests/unit/test_brain_memory_reasoning_2026.py tests/unit/test_temporal_context.py -q`
  → **44 passed**.
- `scripts/chat_probe.py` (isolated temp data dir): `20 turns | template 3 | repeat_shape 0 (0.000) | speech_rep_avg 0.000 | thread_cont 0.900 | curiosity_asks 0 (total '?' 9) | no-question 7 | echo 1 | empty 0 | leak 0`. Thread continuity moved from `0.950` to `0.900` (reported without suppression); templates, repetition, empty, and leak counts did not regress.
- `scripts/template_audit.py` (isolated temp data dir): `authored prose 616/55677 literals = 1.1%` (authored-prose literal count unchanged at 616; total literals increased from 55463 to 55677 due to new structural strings).

## Reproducibility

```bash
RAVANA_OFFLINE=1 RAVANA_SILENT=1 RAVANA_DATA_DIR=<fresh-temp-dir> \
  uv run python scripts/eval_longmem.py --bench longmem --limit 50

RAVANA_OFFLINE=1 RAVANA_SILENT=1 RAVANA_DATA_DIR=<fresh-temp-dir> \
  uv run python scripts/eval_longmem.py --bench locomo --limit 1
```
