# AGENTS.md — Architectural Doctrine for RAVANA

## 1. Core Principle: Learn Mechanisms, Never Hardcode Language

RAVANA is a **brain-inspired cognitive architecture**, not an LLM wrapper or a template chatbot.
Every change must pass the deciding test:

> **Can RAVANA learn, adapt, or generalize this by itself through experience?**

### Forbidden
- **Never** hardcode slang, idioms, per-topic/per-entity reply dictionaries, Q→A lookup tables, or canned multi-sentence essays.
- **Never** patch a single failing phrase (e.g. `"catch you later"`, `"not bad"`) with a one-off regex or word-ban list. Language evolves continuously (new slang, new words, new constructions).
- **Never** bypass a failing mechanism with a string heuristic when a structural or learning mechanism is missing.
- **Never present token matching as a mechanism.** A fix whose rule is "match these tokens / take the token subset / strip the hypernym" is a heuristic even when it improves a benchmark. Example of a rejected proposal: linking a question's option (`"the Dell XPS 13"`) to an episode that only said `"my new laptop"` by token-subset scoring. If the brain does it, name the mechanism and the computation (pattern completion, temporal context drift, relational binding — with citations), implement THAT, and say what would falsify it. If researched evidence says the brain *cannot* do it either (a brand name it never heard), then the correct behaviour is to infer only what is inferable and otherwise abstain — never to guess with a heuristic.

### Allowed (Seed Knowledge & Mechanisms)
- Closed-class structural/grammatical vocabulary (pronouns, prepositions, auxiliaries, wh-operators, determiners).
- Structural & neuro-inspired mechanisms:
  - **Parsing / Comprehension (Hickok–Poeppel Dual-Stream + Gleitman Syntactic Bootstrapping):** Infer unknown verbs from syntactic frames (`NP + V(-s) + PP`), learn `(verb, prep)` frames dynamically into `verb_frames`, and keep closed-class wh-syntax authoritative over bag-of-words similarity.
  - **Slang & Pragmatic Speech Acts (Tomasello Usage-Based Acquisition + Construction Grammar + Basal Ganglia Chunking):** Learn new slang and multi-word constructions from distributional context and conversational teaching (`learned_constructions`, `EmergentCategoryLearner`) rather than frozen phrase lists.
  - **Source Monitoring & Perspective (Johnson 1993 SMF + TPJ Deictic Shift + Broca's Agreement):** Keep `USER` vs. `SELF` attribution strict (`"what did I tell you"` → user episodic memory; `"what did YOU say"` → agent reply store), and shift person with full morphosyntactic agreement (`i am` → `you are`, never `you am`).
  - **Affect & Appraisal (Scherer CPM + Barrett Constructed Emotion):** Generalize OOV affect words via distributed semantic projection in GloVe space, respect negation scope (`not bad` ≠ `bad`), and separate ACC error detection from ToM distress (`"everything went wrong"` is distress, not a correction).
  - **Generation (Levelt Conceptualizer → Formulator):** Compose replies from live cognitive state (`_self_state_facts`), graph relations (`SurfaceRealizer`), and learned propositions.

---

## 2. How to Investigate & Fix Any Issue

1. **Chat with RAVANA first** (or run `scripts/chat_probe.py`) and read the transcript for unnatural, robotic, or wrong-source replies.
2. **Find the root cause** in the cognitive pipeline — ask *why* the mechanism failed rather than patching the surface string.
3. **Research how the human brain solves that problem** (psycholinguistics, cognitive neuroscience, memory/affect literature) before designing the code fix.
   - **Hard gate:** the research is written down first — `docs/RESEARCH_<topic>.md` with real citations (author, year, venue) — naming the mechanism, its computation (equations/update rules), and its falsifier. Code that cannot point at that document does not land.
   - **No benchmark-driven heuristics.** Improving a score with a string rule that has no mechanism behind it is a rejection, not a win (see §1). If the literature says the brain cannot do it either, RAVANA abstains honestly.
4. **Verify after your final edit:**
   - Run `uv run python -m pytest tests/unit/test_no_silent_dead_code.py -q` and targeted unit tests **serially** (never run pytest concurrently — SQLite stores will lock).
   - Re-run `scripts/chat_probe.py` and `scripts/template_audit.py` to confirm templates did not regress.
   - Isolate probes with `RAVANA_DATA_DIR` pointing to a temp directory so test/probe runs never pollute the live knowledge store.

---

## 3. Commit Doctrine: Benchmarks Travel With the Commit

Every commit is a claim, and every claim needs a number. **No commit lands
without new benchmark evidence in `README.md` and in the benchmark files.**

### Required in every non-docs commit
1. **`README.md` → `## Benchmarks & Evaluation`** updated with the *current*
   numbers for every front/benchmark the change touches: value, delta vs. the
   prior baseline (`old → new`), `n`, `seed`, split, and 95% CI where the n is
   small. Regressions and flat results are reported with the same prominence as
   wins — an unmeasured commit is worse than a bad number.
2. **Benchmark artifact committed alongside the code**, in whichever of these
   the change touches:
   - `docs/BENCHMARKS.md` — harness/entrypoint or methodology changes.
   - `docs/SCORECARD_CURRENT.md` / `docs/ACCEPTANCE_LEDGER.md` — canonical
     scoreboard and gate/ledger deltas.
   - `reports/*.json` + `reports/*.md` — raw per-run result pairs (both files;
     the JSON is the source of truth, the MD is the readable diff).
   - `data/benchmarks/` / `data/benchmarks_external/` — new datasets or
     regenerated splits/expected outputs.
   - `pre_registered/` — when the change is hypothesis-driven: the hypothesis,
     metric, and pass/fail bar must be committed *before* the run.

### Benchmark rules
- **Every run leaves inspectable evidence.** Harness runs write a per-case
  trace to `reports/traces/<UTC>_<bench>_<sha8>/`: `meta.json` (bench, git sha,
  argv, `RAVANA_*` env, config), `cases.jsonl` (question, gold, reply, exact,
  F1, the handler that answered, latency, reply shape — flushed per case), and
  `summary.json` (totals, per-category rollup, shape taxonomy). Investigating a
  miss must never require re-running the benchmark: read the trace, or run
  `uv run python scripts/bench_trace.py reports/traces/<run_dir>`. A commit that
  cites a score cites the trace directory too. Traces are local evidence and are
  gitignored; curated artifacts still go in `reports/*.json`.
- **Same-command reproducibility:** the committed number must come with the
  exact invocation (`RAVANA_OFFLINE=1`, `seed=42`, isolated `RAVANA_DATA_DIR`)
  so anyone can re-derive it. Benchmarks run through `scripts/measure_fronts.py`,
  `scripts/measure_all.py --full`, `scripts/evaluate_ravana.py`, or the external
  harnesses — never an ad-hoc throwaway probe that only exists in your shell.
- **No silent gate movement.** Bars, splits, seeds, and `grade()` semantics are
  frozen per run. A commit that changes a bar or a grader is a benchmark commit
  itself and must state `old bar → new bar` plus the rationale in `README.md`
  and `docs/ACCEPTANCE_LEDGER.md`.
- **No number without a baseline.** New benchmarks must also be run against the
  prior commit (or nanoGPT / sham controls where the harness defines them), so
  the delta is measured, not asserted.
- **Never delete or mute a failing row** to make the suite green. Fix it, or
  record it as a known failure with its number.
- **Docs-only / whitespace-only commits** are the only exception: state
  `no benchmark delta (docs-only)` in the commit body rather than omitting the
  section silently.

### Commit message shape
```
<area>: <what changed>

Benchmarks (README.md § Benchmarks & Evaluation):
  <front/benchmark>: <old> → <new> (n=<n>, seed=<s>, <split>)
  <new benchmark>: <value> (baseline <value>, delta <±>)
Artifacts: reports/<name>.json, docs/BENCHMARKS.md, README.md
Repro: <exact command(s) run>
```
