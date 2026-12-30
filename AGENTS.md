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

### 2.1 LoCoMo / Participant-Recall Debugging Playbook

Learned from the 2026-12-28 slot-QUD investigation (`v10f` baseline `85/154` exact,
F1 `0.4281`; misses concentrated in Cat-1 `10/32`, Cat-3 `6/13`, Cat-4 `34/70`):

1. **Start from the trace, not a fresh run.** Read
   `reports/traces/<run>/summary.json` (per-category exact/F1, strategies) and
   `cases.jsonl` (`question`, `gold`, `reply`, `exact`, `f1`, handler/strategy,
   `evidence`). Re-running LoCoMo to inspect one miss is a ~30-minute waste.
2. **Check answerability before blaming retrieval.** Locate the gold turn IDs
   in `data/benchmarks/locomo/locomo10.json` and compare with the trace's
   evidence/source turn IDs. Separate: (a) gold absent from memory, (b) gold
   present but wrong turn selected, (c) right turn selected but answer span is
   a whole turn/noisy list/wrong owner, (d) mechanism deliberately abstained.
   Fix (b) with retrieval/binding, (c) with clause/argument projection, never
   by widening a keyword match.
3. **Snapshot replay is the fast loop.** Ingesting LoCoMo once takes ~20-34
   minutes; asking a subset takes seconds. Use an isolated scratch dir:
   ```powershell
   $env:RAVANA_OFFLINE='1'; $env:RAVANA_SILENT='1'
   uv run python scripts/locomo_replay.py --ingest --data-dir scratch\locomo_snap_<tag> --resource-manifest reports\locomo_resources_v2.manifest.json
   uv run python scripts/locomo_replay.py --ask --all --inproc --data-dir scratch\locomo_snap_<tag> `
     --out reports\traces\<run>\cases.jsonl --regression-from reports\traces\<baseline>\cases.jsonl
   # subset only (diagnosis): --failed-from reports\traces\<run>\cases.jsonl
   ```
   **Snapshot guard:** the snapshot signature hashes package source, dataset,
   config and declared resources. Never edit `ravana/`, `ravana-v2/`,
   `ravana_ml/` source while an ingest is running; the snapshot will refuse to
   publish after ~30 minutes of work. Freeze code, then ingest.
4. **Equivalence before subset claims.** A snapshot subset must reproduce
   the prior full run on shared cases (`--all` with `--compare`); wrapper-only
   probes that call one handler directly (e.g.
   `engine._participant_recall_answer(q)`) skip the engine's top-level routes
   and rewrite passes. They are valid for diagnosing a mechanism, **not** for
   reporting a full-suite score. Confirm every claimed gain in a full `--all`
   replay against `--regression-from`.
5. **Measure route precision before wiring it.** For a new answer route,
   compute on all 154 in isolation: fired count, fired exact/F1 vs baseline on
   the same fired rows, gains, and **baseline-correct regressions**. Require
   zero baseline-correct regressions before wiring; if it fires on
   baseline-correct rows, add a structural gate or fall through, do not loosen
   its threshold to chase recall.
6. **Common failure shapes in this codebase** (re-check these first):
   - QUD/adjacency matching over a *mixed* turn matches acknowledgements or
     tag questions (`"... right?"`); match only the interrogative clause and
     require interrogative-clause stem overlap.
   - Topic/restrictor stems matching the whole source turn instead of the
     candidate *value phrase* pulls in unrelated values.
   - WordNet all-POS closures or late polysemous senses make `cat`/`violin`
     "activity"; check first non-`Tops` noun sense and primary sense only.
   - Slot answers need owner + question-type + frame agreement + answer-type
     gate; dependency slots alone produce confident-but-wrong arrays
     (activity/topic/plural questions are the usual false-positive zone).
   - Paths in `scratch/` snapshots are stale-state guarded; never bypass the
     guard in a benchmark, only in throwaway diagnosis.
7. **Leave clean evidence.** Remove all debug prints before tests; run
   `tests/unit/test_no_silent_dead_code.py` plus targeted tests **serially**;
   record the trace dir, exact command, baseline delta, and per-category
   numbers in `README.md` and `reports/*.json`/`*.md` per §3. Report flat or
   negative mechanism results honestly (e.g. a slot route that fires 8/154
   with 0 exact gains is not a win even if it improves F1 on 6 cases).

### 2.2 Fast Per-Case Debugging Loop (use this before touching code)

1. **Make a per-case wrapper probe in the temp directory** (not in the repo).
   Load the latest snapshot, bypass the signature only inside the probe so you
   can edit code without waiting ~30 min for re-ingest, then call the real
   handler with a subset of `case_id`s:
   ```python
   import json, os, pickle, sys
   from pathlib import Path
   from types import SimpleNamespace
   ROOT = Path(r"C:\Users\Likhith\Documents\projects\ravana")
   for p in (ROOT, ROOT / "ravana" / "src", ROOT / "scripts"):
       sys.path.insert(0, str(p))
   os.environ["RAVANA_OFFLINE"] = "1"
   os.environ["RAVANA_SILENT"] = "1"
   import scripts.locomo_replay as lr
   work = ROOT / "scratch" / "locomo_snap_v13_fresh"
   os.environ["RAVANA_DATA_DIR"] = str(work)
   snap = pickle.load(open(work / lr.SNAP_NAME, "rb"))
   lr._sig = lambda: snap["sig"]
   lr.snapshot_context = lambda m: snap["context"]
   engine, snap = lr.load_engine(str(work))
   pr = engine._participant_recall_index()
   # Optional mechanism ablations: monkeypatch one function on `pr`.
   sample = json.load(open(lr.DATA, encoding="utf-8"))[0]
   cases = lr.select_cases(sample, SimpleNamespace(
       failed_from="", low_f1_from="", limit=0, case_id=""))
   for cid, qa in cases:
       if cid not in {"conv0_q116", "conv0_q123"}:
           continue
       resp = engine._participant_recall_answer(qa["question"])
       print(cid, qa["answer"], resp, getattr(engine, "_last_recall", {}))
   ```
   This wrapper bypasses top-level engine routes / rewrites; use it for
   mechanism diagnosis only, then confirm on a full `--ask --all --inproc`
   replay (or subset replay with `--compare` equivalence).
2. **Diff a new trace against the baseline** without re-running:
   ```powershell
   uv run python -c "import json; \
   b={x['case_id']:x for x in map(json.loads,open(r'reports\traces\<base>\cases.jsonl',encoding='utf-8'))}; \
   n={x['case_id']:x for x in map(json.loads,open(r'reports\traces\<new>\cases.jsonl',encoding='utf-8'))}; \
   print([(k,b[k]['exact'],n[k]['exact'],round(b[k]['f1'],2),round(n[k]['f1'],2)) for k in b if (b[k]['exact'],round(b[k]['f1'],2))!=(n[k]['exact'],round(n[k]['f1'],2))])"
   ```
   Inspect `question`, `gold`, `response`, `strategy`, `gold_evidence` side by
   side; always check both gains and **baseline-correct regressions**.
3. **Pinpoint branch and evidence per case.** Set `RAVANA_TOP_DEBUG=1` (top
   scoring), `RAVANA_FOCUS_DEBUG=1`, `RAVANA_SET_DEBUG=1`, or
   `RAVANA_DENSE_DEBUG=1` only for diagnosis. `engine._last_recall` exposes
   `branch`, `slot`, `owner`, `winner`, `reply`, `ev`; read the gold evidence
   turns from `data/benchmarks/locomo/locomo10.json` and print the exact
   `dia_id`, speaker, text, caption and nearby turns (`D<session>:<turn>`).
4. **Run targeted tests individually, never concurrently**, and isolate data:
   ```powershell
   $env:RAVANA_DATA_DIR="$env:TEMP\ravana_test_$$"
   uv run python -m pytest tests/unit/test_relational_slot_qud.py -q
   uv run python -m pytest tests/unit/test_no_silent_dead_code.py -q
   ```
   Never run pytest while an ingest/replay job is active. Background long jobs
   via the shell tool are fine, but check their log tail and exit code before
   trusting a trace.
5. **Validate a new gate/mechanism before wiring it globally.** Compute on all
   154 cases in the snapshot: fired count, fired exact/F1, baseline-correct
   rows it changes, and whether chosen evidence/session contains
   `gold_evidence`. Require zero baseline-correct exact regressions before
   keeping it; otherwise add a structural gate or fall through. A mechanism
   that only helps after hand-tuning a threshold is not a mechanism.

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
