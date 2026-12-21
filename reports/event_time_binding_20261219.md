# Event-Time Binding, Discourse Anaphora & Quote-Faithful Options (2026-12-19)

Research specification: [docs/RESEARCH_EVENT_TIME_BINDING.md](../docs/RESEARCH_EVENT_TIME_BINDING.md).

All runs: `RAVANA_OFFLINE=1`, `seed=42`, isolated `RAVANA_DATA_DIR` in a temp directory.
LongMemEval scores are exact-substring recall and token-overlap F1 on temporal-reasoning questions (not LLM-judged accuracy on the full 500-question corpus).

## Summary

| Benchmark | Prior | New | Delta | Trace |
|---|---|---|---|---|
| LongMemEval ordering subset (`n=22`) | `11/22` exact (`0.500`) | **`17/22` exact (`0.773`)**, F1 `0.475` | **`+6/22` (`+0.273`)** | `reports/traces/20261219T134735Z_longmem_order_subset_67d1ab92` |
| LongMemEval (`n=50`) | `17/50` exact (`0.340`), F1 `0.257` | **`23/50` exact (`0.460`), F1 `0.312`** | **`+6/50` (`+0.120` exact, `+0.055` F1)** | `reports/traces/20261219T141730Z_longmem_67d1ab92` |
| LoCoMo conv-0 (`n=154`) | `25/154` exact (`0.162`), F1 `0.126` | **`25/154` exact (`0.162`), F1 `0.126`** | **`0` (no regression)** | `reports/traces/20261219T152243Z_locomo_67d1ab92` |

- Baseline LongMemEval trace: `reports/traces/20261219T080050Z_longmem_67d1ab92`.
- Baseline LoCoMo trace: `reports/traces/20261219T120213Z_locomo_67d1ab92`.
- The `n=22` ordering-subset baseline is the 22 subset question IDs filtered from the prior full LongMemEval trace (`11/22` exact).
- Full LongMemEval `n=50`: 95% Wilson CI for the new exact rate `[0.330, 0.596]` overlaps the prior `[0.224, 0.478]`, so `+6/50` is reported as a point-estimate gain at `n=50`, not a statistically separable effect.
- LoCoMo conv-0 per category held: cat-1 `2/32`, cat-2 `12/37` (F1 `0.332`), cat-3 `2/13`, cat-4 `8/70`, cat-5 `1/2`.

## What changed

1. **Quote-aware option parsing** in `ravana/src/ravana/chat/engine_reasoning.py::_answer_sequence_recall`: quoted options keep their quotation marks (e.g. `'The Hate U Give'`, `'Data Analysis using Python'`); only a bare leading determiner outside quotes is stripped.
2. **Discourse entity binding** in `ravana/src/ravana/core/hippocampal_buffer.py` (`FactTriple.context_entity`) and `ravana/src/ravana/chat/engine.py::_salient_discourse_entity` / `_ingest_episodic`: the preceding sentence's salient noun phrase (including demonstratives and possessives: `those eco-friendly training pads`) is carried into the next sentence as a binding edge, letting pronoun-only relative-time sentences (`I got a set of 10 ... about a month ago`) acquire the entity's event date without rewriting the stored utterance.
3. **Event-time onset binding + relation features** in `_answer_ordering_episodic`: ordering options are compared on content lemmas (function words excluded, shared WordNet lemma, leading determiner only) with WordNet associates (`purchase` ↔ `buy`) and `context_entity`; among facts clearing the recollection bar, the earliest dated fact (onset) supplies the event time. The single-binding guard remains: only a bound option may assert an order; an unbound option is named as a gap.

## Remaining misses (reported, not hidden)

- **Dog bed/training pads** is now fixed (`the training pads for luna came first.`).
- **5/22 subset items still wrong or partial:** road trip vs prime lens, Mark/Sarah vs Tom, phone charger vs case, necklace vs photo album, volleyball vs charity 5K. The fence/goats case is exact but low-F1 partial.

## Verification

- `RAVANA_OFFLINE=1 uv run python -m pytest tests/unit/test_no_silent_dead_code.py tests/unit/test_event_time_binding.py tests/unit/test_brain_memory_reasoning_2026.py tests/unit/test_temporal_context.py -q` → **30 passed**.
- `scripts/chat_probe.py` (isolated store): `20 turns | template 3 | repeat_shape 0 (0.000) | speech_rep_avg 0.000 | thread_cont 0.950 | empty 0 | leak 0`.
- `scripts/template_audit.py`: authored prose `616/55463` literals = `1.1%`.

## Repro commands

```powershell
# LongMemEval n=50 (about 65 min)
$env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'; $env:RAVANA_DATA_DIR='C:\Users\Likhith\AppData\Local\Temp\opencode\ravana_eventtime_lme'
uv run python scripts/eval_longmem.py --bench longmem --limit 50

# LoCoMo conv-0, n=154 (about 24 min)
$env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'; $env:RAVANA_DATA_DIR='C:\Users\Likhith\AppData\Local\Temp\opencode\ravana_eventtime_locomo'
uv run python scripts/eval_longmem.py --bench locomo --limit 1

# Ordering subset n=22 (experiment runner; scratch file is gitignored)
$env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'; $env:RAVANA_DATA_DIR='C:\Users\Likhith\AppData\Local\Temp\opencode\ravana_eventtime_subset'
uv run python scratch/run_lme_subset.py
```
