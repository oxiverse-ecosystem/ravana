# Language acquisition — what exists, what is live, what is missing

Written 2026-12-07. Read-only survey; nothing here was measured by running the
engine except where it cites D20/T2.

## Correction to an earlier claim

I previously said language acquisition is "92 lines" in this repo. **That was
wrong.** It counted only `chat/learned_lexicon.py` (a word→meaning store) and
missed `ravana/src/ravana/language/`, which is **6,592 lines and wired into the
engine** at `engine.py:266-270` and `:451`.

| module | lines |
|---|---|
| `language/prefrontal_workspace.py` | 2,143 |
| `language/surface_realizer.py` | 1,336 |
| `language/verb_lexicon.py` | 1,055 |
| `language/syntactic_cell_assembly.py` | 785 |
| `language/cerebellar_ngram.py` | 428 |
| `language/basal_ganglia.py` | 328 |
| `language/schemas.py` | 279 |
| `language/register.py` | 222 |
| `chat/learned_lexicon.py` | 92 |

For comparison: facts `chat/engine_memory.py` 3,735, web `chat/web_learning.py` 3,149.

## What actually learns during a conversation

Not what exists — what is **called**:

| mechanism | call sites | where |
|---|---|---|
| `learn_from_turn` | 1 | `engine.py:9690`, inside `_process_turn_impl` — live on every turn |
| `learn_chain` | 2 | `engine_generation.py:451`, `:668` — generation path |
| `learn_phrase` | 1 | `engine_generation.py:454` |
| `learn_from_feedback` | 2 | `engine.py:12277` (syntactic frame), `:12280` (surface variant) |
| `learn_function_word` | **0** | dead |
| `learn_novel` | **0** | dead |

So the online machinery is real and mostly wired: phrase chains, function-word
transitions, frame selection and surface-variant weights all update from turns.
Two entry points are dead code, and they are the two closest to *acquisition* —
learning a novel word's sense (`learn_novel`) and learning a new function-word
transition (`learn_function_word`).

## Parallel learning: one stream, not three

There is exactly one background thread — `_bg_learn_loop` at
`web_learning.py:2303`, started from `engine.py:14559`, daemon, 30 s idle
timeout, draining a single queue of web queries.

Language and fact learning are **synchronous inside the turn**. So the picture
is: one turn-synchronous learning path plus one idle web queue. Not "language,
facts and knowledge in parallel" — those are sequential, and the web stream is
the only thing that runs concurrently.

## What is genuinely missing

1. **No grammar induction.** Nothing derives a new syntactic rule from input.
   `syntactic_cell_assembly` holds frames whose selection weights are adjusted
   by feedback — that is *selection among authored frames*, not induction of new
   ones. There is no parser producing structure to induce from, so there is
   nothing to learn grammar *from*.
2. **The learner's output is not the system's voice.** Whatever the language
   modules learn feeds a generator that measurably loses to templates
   (shared-ref CE +0.0435, CI [0.0114, 0.0763]; coherence −0.0388, CI
   [−0.0631, −0.0171], n=101 — see `docs/LINGGEN_CE_COMPARISON.md`). Learning
   into a path that never wins cannot show up in behaviour.
3. **No acquisition-shaped evaluation.** The only promotion gate scores
   perplexity and topical coherence. Neither asks "did it learn a construction
   it did not have before".

## Minimum path to real acquisition (ordered, cheapest first)

1. **Wire `learn_novel` and `learn_function_word`**, with a test that asserts a
   word introduced on turn N is usable on turn N+1. Cheap, but validate before
   claiming: 0 call sites means these paths have never run.
2. **Build the structure source.** Acquisition needs input structure. Either a
   lightweight chunker over incoming text, or `syntactic_cell_assembly`'s
   existing frames used as supervision. Without this, step 1 learns vocabulary,
   not grammar.
3. **Tie the objective to generation quality**, not teacher-forced CE. CE
   rewards predictability; the templates are predictable by construction.
4. **Evaluate on unseen constructions**, not on held-out sentences from the same
   distribution.

## Guardrails

- Do not author a new corpus for these evaluations. The TRA-K week and the D20
  metric both failed the same way: a measurement designed by the person being
  measured.
- Do not enable `use_linggen` to "let learning show". The gate is a measurement,
  and the measurement currently says no.
- Before claiming a learning mechanism works, confirm it has a non-zero call
  site and can be observed changing state.
