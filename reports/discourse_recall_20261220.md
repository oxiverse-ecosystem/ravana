# Discourse-grounded reconstructive recall (2026-12-20)

Research: `docs/RESEARCH_DISCOURSE_RECALL_20261220.md` and `docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md` · seed 42 · offline.

Both runs used a fresh isolated `RAVANA_DATA_DIR` and the harness isolation path (`scripts/eval_longmem.py::make_engine` passes an explicit `data_dir`).

## Headline

| Benchmark | Before | After | Delta | Gains / losses |
|---|---:|---:|---:|---:|
| LoCoMo conv-0 `n=154` | 34/154 (0.2208), F1 0.1593 | **48/154 (0.3117), F1 0.2169** | +0.0909 exact, +0.0575 F1 | **14 / 0** |
| LongMemEval `n=50` | 50/50 (1.0000), F1 0.6549 | **50/50 (1.0000), F1 0.6549** | 0.0000 exact, 0.0000 F1 | 0 / 0 |

- LoCoMo trace: `reports/traces/20261220T085621Z_locomo_d35f12dd` (before `reports/traces/20261220T045907Z_locomo_33fa9afe`). 95% Wilson CI after `[0.244, 0.389]` vs before `[0.163, 0.293]`; paired table `(both miss 106, both hit 34, old hit/new miss 0, old miss/new hit 14)`; exact McNemar `p=0.000122`.
- Per category (before → after): Cat-1 `3/32 (0.094) → 4/32 (0.125)`; Cat-2 `20/37 (0.541) → 20/37 (0.541)` held; Cat-3 `1/13 (0.077) → 2/13 (0.154)`; Cat-4 `9/70 (0.129) → 21/70 (0.300)`; Cat-5 `1/2 (0.500) → 1/2 (0.500)`.
- Fourteen gained cases: `i=11, 64, 85, 96, 97, 98, 104, 106, 111, 114, 118, 121, 123, 125`. **Zero regressions** on LoCoMo.
- LongMemEval trace: `reports/traces/20261220T092751Z_longmem_d35f12dd` (before `reports/traces/20261220T040951Z_longmem_33fa9afe`); exact score and F1 held identically.

## Root causes fixed

1. Query-time `DialogueFocus` rewriting mutated speaker-prefixed transcript lines before ingestion (`my family's ... their love` → `been love`), and plural pronouns collapsed onto singular focus entities.
2. Turns ending in `?` were dropped wholesale, losing declarative tag-question assertions such as `Sunflowers mean warmth and happiness, right?`.
3. The QUD bridge compared raw token sets rather than stems, only kept one preceding turn, and did not weight anaphoric answers following a question by IDF.
4. Participant names were counted as content tokens (`Melanie` in `What book did Caroline recommend to Melanie?`), rewarding turns that merely addressed someone.
5. Category membership gave a blanket bonus to unrelated questions.
6. Question focus was topically matched only: no predicate morphology, answer-type/title/person congruence, purpose construction, QUD recurrence, focused echo, or clause-level answer selection.

## Mechanisms and research

The implemented mechanisms follow the human-brain mechanisms and falsifiers in `docs/RESEARCH_DISCOURSE_RECALL_20261220.md` (§2.9 gives the explicit human-brain vs RAVANA gap table, and §3 the pre-registered ablators):

- **M1 source-preserving focus** (`dialogue_focus.py`, `engine.py`): speaker-prefixed transcript lines are never pronoun-rewritten; only singular pronouns bind to named antecedents.
- **M2 participant-scoped scoring** (`participant_recall.py`): name/topic decoupling, clause-level pure-question detection, two-turn QUD context with IDF-weighted anaphoric bridge, category bonus only for category-only queries, contrastive exclusion.
- **M3 possessive appositive bridge**: indexes `my <NP>, <Value>` pairs and resolves location questions through them.
- **M4 hypothetical preference projection**: WordNet definition-bag spreading activation (no lexical lookup tables).
- **M5 predicate agreement**: question predicate expanded through WordNet verb synsets, irregular verb groups and morphology.
- **M6 answer-type and purpose congruence**: person proper-name and WordNet title-root quoted-title priors; `for V-ing`/`to V` purpose answers; past-habitual `used to` explicitly not treated as purpose.
- **M7 QUD recurrence and short focused echo**: preceding question topic recurrence and short alternative replies.
- **M8 clause-level answer focus**: drops interrogative clauses, prefers predicate-bearing clauses, resolves backward pronouns to explicit quoted antecedents, and derives predicate forms from unfiltered content words so short verbs (`go`) are not lost.

## Remaining misses (honest gaps)

Of the 106 remaining exact misses, by answering strategy: `participant_recall 79`, `temporal_recall 15`, `memory_recall 6`, `typed_interval 3`, `internal_knowledge 2`, `code_learning 1`. By category, Cat-1 has 28 misses, Cat-2 17, Cat-3 11, Cat-4 49, Cat-5 1. These are consistent with the research-doc gaps: no persistent cross-turn entity stack, no full typed/compositional question semantics, no learned event/schema graph with replay/consolidation, and no complete proposition-level encoding. They are not patched with question-specific rules.

## Verification

- Targeted pytest: **73 passed** (`no_silent_dead_code`, `participant_recall`, `dialogue_focus`, `discourse_recall_20261220`, `reconstructive_episodic_recall`, `temporal_context`, `event_time_binding`, `event_time_planner`, `brain_memory_reasoning_2026`), isolated `RAVANA_DATA_DIR`, serial.
- `scripts/chat_probe.py` (isolated temp dir): `20 turns | template 3 | repeat_shape 0 (0.000) | speech_rep_avg 0.000 | thread_cont 0.900 | curiosity_asks 0 (total '?' 9) | no-question 7 | echo 1 | empty 0 | leak 0` (thread_cont prior 0.950 → 0.900; template/leak unchanged).
- `scripts/template_audit.py` (isolated temp dir): authored prose `621/56416 literals = 1.1%`.

## Repro

```powershell
$env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'; $env:PYTHONUTF8='1'
$env:RAVANA_DATA_DIR='<fresh-temp-dir>'
uv run python scripts/eval_longmem.py --bench locomo --limit 1

# fresh $env:RAVANA_DATA_DIR again
uv run python scripts/eval_longmem.py --bench longmem --limit 50

# tests (serial, never concurrent with benchmarks)
$env:RAVANA_DATA_DIR='<fresh-temp-dir>'
uv run python -m pytest tests/unit/test_no_silent_dead_code.py tests/unit/test_participant_recall.py tests/unit/test_dialogue_focus.py tests/unit/test_discourse_recall_20261220.py tests/unit/test_reconstructive_episodic_recall.py tests/unit/test_temporal_context.py tests/unit/test_event_time_binding.py tests/unit/test_event_time_planner.py tests/unit/test_brain_memory_reasoning_2026.py -q

# probes (isolated temp dirs)
uv run python scripts/chat_probe.py
uv run python scripts/template_audit.py
```
