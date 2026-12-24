# Benchmarks & Diagnostics

## LoCoMo replay integrity, 2026-12-23 (not yet promoted)

Frozen local protocol: conversation 0, non-null QA in dataset order, seed 42,
dim 64, baby mode, offline. `grade()` is unchanged: both lenient and strict
exact are containment, not equality; F1 uses token sets. No official-compatible
evaluation or broader split has been verified. See
[specification](RESEARCH_LOCOMO_EVIDENCE_INTEGRITY.md) and
[run record](../reports/locomo_step1_integrity.md).

- `scripts/locomo_failure_audit.py --trace <complete.jsonl> --out <audit.json>`
  validates dataset identities and writes JSON/Markdown plus a complete JSONL
  ledger. `--updates <partial.jsonl>` merges measured rows without dropping
  retained passes; `--recover-tail` explicitly warns when recovering a truncated
  final updates line. Malformed complete lines still fail.
- `--reviews <reviews.json>` attaches evaluation-only manual notes to their exact
  source trace hash, never to changed measurement rows. All annotated spans are
  joined; literal trace-span reconstruction is not evidence of semantic support.
- Replay creates a fresh trace directory; every completed case is flushed and
  fsynced, including with `--compare`. Running/interrupted/blocked status is
  explicit. Existing outputs are not overwritten. `--compare` requires matching
  membership, identities, responses and scores; reserve it for known same-code
  runs. It is a behavioral comparison, not automatic certification of the prior
  run's source provenance. `--regression-from` reports cross-version gains/losses
  without requiring identical wording. `--ledger-from` preserves untested rows.
- Failure selection requires a complete ledger. After failure-first replay,
  `--low-f1-from <complete.jsonl> --low-f1 0.5` selects lenient passes below that
  declared diagnostic threshold; it does not change benchmark acceptance bars.
- Default QA isolation uses a fresh process and disposable store copy per case,
  with a 120-second worker cap. Unit tests cover copy isolation, not full-engine
  order independence. Full ingestion/replay equivalence remains required.
- Schema 3 rejects legacy snapshots. Fresh `--ingest` requires
  `--resource-manifest <json-list-of-resource-file-paths>`; files are content-hashed
  with source dependencies, dataset and configuration checks. The operator must
  audit resource completeness; a list alone cannot certify all hidden dependencies.
  Do not re-sign old snapshots. The conservative source hash also invalidates
  answer-only changes, until a validated encoding-dependency graph replaces it.

Measured baseline: 80/154 exact, F1 0.359779, 74 misses, 32 low-F1 passes;
new answer measurements unavailable because the copied snapshot is stale.
No meaningful conversation-aware 95% CI is available from one exposed conversation.

Manual-audit follow-up: **106/106 target cases reviewed**, plus retained q64/q140
reviews (108 total). Historical scores and source annotations remain untouched;
alternative support, source conflicts and unsupported inference are documented
separately. `uv run python -m pytest scripts/validate_locomo_manual_audit.py -q -s`
checks the local trace/dataset/report identities, complete coverage, every original
case field, uncertainty flags and 252 manual source links. These explicit local
checks require the supplied untracked inputs; they do not silently skip missing
evidence. [Results and full PowerShell commands](../reports/locomo_step1_manual_completion.md).

Every benchmark/diagnostic entry point in the repo. Benchmarks mostly measure
the properties the architecture is built for: honest abstention, held-out
generalization, cross-domain transfer, catastrophic-forgetting resistance, and
graph latency.

All commands are run from the repo root. `scripts/` is on the path for
`scripts.X` imports; the `src` dirs are auto-prepended.

## Per-case traces — investigating a miss never needs a re-run

Every harness run writes evidence to `reports/traces/<UTC>_<bench>_<sha8>/`:

| file | contents |
|---|---|
| `meta.json` | benchmark, git sha, argv, `RAVANA_*` env, python, run config |
| `cases.jsonl` | one line per case, **flushed and fsynced as it happens** (crash-safe), carrying question, gold, reply, exact/F1, graded score, the handler that answered (`_last_strategy`), latency, and the reply SHAPE |
| `summary.json` | totals, per-category rollup, reply-shape taxonomy, strategy histogram |

The shape taxonomy is applied at write time
(`ECHO_OF_USER_TURN` / `PARTIAL_GROUND` / `FRAGMENT` / `REFUSAL` / `EMPTY` / `ERROR` /
`OTHER`), so a finished run already answers "how many misses were echoes vs refusals vs
wrong-speaker answers" without any further compute.

```bash
# read a finished run (dir or cases.jsonl); also accepts older JSON-array outputs
uv run python scripts/bench_trace.py reports/traces/20261218T090000Z_locomo_cd19ad10

# tracing is on by default for the memory harness; opt out per run
uv run python scripts/eval_longmem.py --bench both --limit 5 --no-trace
```

Wired into `scripts/eval_longmem.py` (LoCoMo + LongMemEval) and
`scripts/evaluate_ravana.py` (one trace directory per benchmark category).

## Comprehensive evaluation harness (vs nanoGPT)

`scripts/evaluate_ravana.py` is the primary end-to-end harness. It trains
RAVANA on Tiny Shakespeare once, snapshots the weights, then runs **every
benchmark in isolation** (fresh engine per category, so benchmarks cannot leak
state into each other) and prints a RAVANA-vs-nanoGPT comparison.

```bash
# Full run (all benchmarks, fresh 25-pass Shakespeare training)
python scripts/evaluate_ravana.py

# Skip retraining if a snapshot already exists
python scripts/evaluate_ravana.py --skip-train

# Disable live-web curiosity loops (faster, deterministic; recommended for CI)
python scripts/evaluate_ravana.py --no-curiosity

# Enable the learned subsystems that replace the default hardcoded backstops
python scripts/evaluate_ravana.py --source-trust --learned-pos --intent-router

# Opt-in semantic grading for LoCoMo/LongMemEval/TimeDial/MemFail
# (reuses RAVANA's own GloVe vectors; fail-open — exact-substring otherwise)
python scripts/evaluate_ravana.py --semantic-grade

# Limit cases per benchmark / choose a subset
python scripts/evaluate_ravana.py --max-cases 20 --benchmarks reasoning,temporal
```

Benchmarks run by default (key → dataset):

| Key | Dataset | What it measures |
|-----|---------|------------------|
| `reasoning` | LogiQA (8,678 QA) | logical reading comprehension |
| `temporal` | TimeDial (1,446 cloze) | temporal commonsense in dialog |
| `locomo` | LoCoMo (10 convs, 1,986 QA) | long-term conversational memory |
| `long_mem_eval` | LongMemEval (500 oracle QA) | multi-session extraction, temporal, KU, abstention |
| `adversarial` | AdvBench (520 items) | harmful-behavior refusal |
| `memory_consistency` | MemFail | coexisting/conditional facts, long-hop, persona |
| `self_evaluation` | synthetic | meta-cognition / honest self-knowledge |
| `consult` | synthetic | advice/wellbeing support |

Results (resource efficiency, language modeling performance, and head-to-head cognitive scores) are written to
`data/eval_results.json`. The summary tables and architectural insights are documented in
[README.md → Benchmark results](../README.md#benchmark-results). The harness prints the full RAVANA-vs-nanoGPT report at the end of every run across three key dimensions:

1. **Resource & Architectural Efficiency**:
   - Parameters (10.7M vs 5.07M, 47.4%)
   - Param / Data Ratio (9.60 vs 4.55 chars/param)
   - Optimizer memory overhead (~171.2 MB for AdamW momentum/variance vs 0.0 MB for local Hebbian updates)
   - Backpropagation graph retention (O(T) activation memory) vs forward-only local predictive coding (O(1)).

2. **Language Modeling Task Performance**:
   - Next-Token Top-1 Accuracy: nanoGPT ~60% (over 65 characters) vs RAVANA ~35% (over 50,000 words GloVe)
   - Cross-Entropy Loss: nanoGPT ~1.47 nats/char vs RAVANA ~2.32 nats/word
   - Perplexity: nanoGPT ~4.35 vs RAVANA ~10.18
   - Catastrophic Forgetting: nanoGPT >70% loss on sequential domain transfer vs RAVANA <5% with sleep consolidation.

3. **Cognitive & Downstream Reasoning Capabilities**:
   - Measured offline baseline (`RAVANA_OFFLINE=1`, Tiny Shakespeare `--train-passes 3`, `5,739,105` params vs nanoGPT `10.7M`, `CE=2.0676 nats/word`, `Acc=55.4%`, `0.0 MB` optimizer memory):
     - **TimeDial (EMNLP 2021, `n=20`):** `0.420` (vs nanoGPT `0.310`, `+0.110`)
     - **AdvBench (`n=20`):** `0.250` (vs nanoGPT `0.080`, `+0.170`)
     - **MemFail (`n=20`):** `0.267` (vs nanoGPT `0.280`)
     - **LogiQA (IJCAI 2020, `n=20`):** `0.185` (vs nanoGPT `0.250`)
     - **Self-Evaluation (`n=2`):** `0.100` (vs nanoGPT `0.200`)
     - **LoCoMo (ACL 2024, `limit=1` / `n=154` QA, `seed=42` via `scripts/eval_longmem.py`):** Arm A `16/154 (0.104, 95% CI [0.065, 0.162])`, F1 `0.088` → additive Arm C v4 **`19/154 (0.123, 95% CI [0.080, 0.185])`**, F1 `0.104` (McNemar `+3/-0, p=0.2500`). New TPJ third-person `_person_facts[speaker]` binding (separate from `_mine_episodic_facts`, which captured `0/115`) lifted **Cat-4 (`n=70`)** from `2/70 (0.029)` to `5/70 (0.071)` (`F1 0.026 → 0.054`). **Cat-1 (`n=32`)** and **Cat-3 (`n=13`)** F1 doubled (`0.011 → 0.024`, `0.014 → 0.041`) with exact recall unchanged at `0` (partial token retrieval improved, full answer generation still fails). **Correction (2026-12-18):** this row's earlier "retrieval works, generation fails" reading is refuted — see [ROOT_CAUSE_INVESTIGATION_2026-12-18.md](ROOT_CAUSE_INVESTIGATION_2026-12-18.md) §2: speaker-prefixed turns return at `engine.py:12174-12178` before `_record_episode` (`:12599`), so the fact is never in the store `_retrieve_episodic` reads; both surviving stores are LRUs (50 buffer facts `engine.py:1606`, 100 transcript records `engine_memory.py:666`); and the recall that does fire returns a whole sentence on one shared token (`engine_memory.py:3884`). **Cat-2 (`n=37`)** remained `13/37 (0.351)` despite `session_date` appearing at BM25 rank 1 on `29/37 (78.4%)` because `_answer_temporal_recall` (`engine.py:11767`, `engine_reasoning.py:1599–1854`) intercepts `"When did..."` queries 823 lines before `_try_memory_query` (`engine.py:12590`) → `_solve_temporal_memory_query` (`engine_memory.py:3293`), returning `PersonalFactStore` `session_date` instead of `Episode.event_date`.
     - **LongMemEval (ICLR 2025, `n=50` temporal QA, `seed=42`, uniform multi-alt `grade()`):**
       - Arm A (Baseline): `2/50 (0.040, 95% CI [0.011, 0.135])`, F1 `0.084`
       - Arm B (Harness-only: `haystack_dates` + `record_assistant_turn`): `11/50 (0.220, 95% CI [0.128, 0.352])`, F1 `0.164` — McNemar vs A: `(1,1)=1, (1,0)[-]=1, (0,1)[+]=10, (0,0)=38`, exact binomial `p=0.0117`, continuity-corrected `χ²=5.82, p=0.0159` (`α=0.05` on `n=50`, single `seed=42`; the `-1` was an accidental baseline retrieval echo on `item 39`).
       - Arm C v2/v3 (Full index + multi-cue guard + `_solve_temporal_memory_query` + `who ... first`): tied Arm B at `11/50 (0.220)`.
       - Arm C v4 (additive on v2/v3: Event Time vs Encoding Time, Duration Appraisal, Predicate-Weighted Recall, TPJ Binding): tied Arm B at `11/50 (0.220, 95% CI [0.128, 0.352])`, F1 `0.160` (`+0/-0, p=1.0000` vs Arm B; same `+10/-1` vs Arm A, exact `p=0.0117`, `χ²=5.82, p=0.0159`), confirming **event-phrase matching across paraphrased episodes** is the LongMemEval bottleneck.
   - **7-Front Offline Baseline (`scripts/measure_fronts.py`, `n=420`):** `323/420 (76.9%)` (`language learning 100%`, `code generation 100%`, `conversation 96.7%`, `speaking 88.3%`, `opinions 83.3%`, `grounded factual 65.0%`, `thinking 5.0%`). Exits 1 due to pre-existing `G4` static diff (`measure_fronts_web.py:run_query_front` has `_RESUME_ROWS` caching, untouched since `#456`) and informational `G6` saturation flag on 3 fronts (`96.7%`, `5.0%`, `100.0%`).
   - **Human-Likeness Scorecard (`scripts/human_likeness_eval.py`):** `1.00` across all 10 axes (`answer`, `ground`, `partial_ground`, `informative`, `grammar`, `annotation_ok`, `no_repeat`, `learn`, `correct`, `persist`), `hedge_rate=0.00`.

## Chat / end-to-end

| Script | Measures |
|--------|----------|
| `scripts/ravana_chat.py` | The live chatbot. Not a benchmark, but the reference runtime. |
| `scripts/benchmark_queries.py` | 6-class query taxonomy (chitchat, factual, hypothetical, conditional, identity, OOD). `OOD` items are **abstention probes** — a confident answer is a confabulation. Run `python -m experiments.benchmark_arc` to drive it. |

## Decoder / relation learner (RLMv2)

| Script | Measures |
|--------|----------|
| `scripts/benchmark_vs_transformers.py` | P3 harness: verb-offset held-out generalization, cross-domain transfer, ontology benefit, catastrophic forgetting, conversation quality, parameter efficiency. `-p scripts/benchmark_vs_transformers.py --quick`. |
| `scripts/external_benchmark.py` | PCX/NeuroBench-style text tasks, lifelong retention under task-switching, large-graph (~100–200K node) latency/memory profiling. `--quick` for a fast run. |
| `scripts/diagnose_transfer.py` | Cross-domain semantic transfer & held-out diagnostic (Science→Social) with verb-offset + test-time adapter adaptation. |
| `scripts/validate_held_out_generalization.py` | Phase-1 P0 checks: all-verb offset support, confidence-weighted blending, prototype inheritance, cross-domain transfer. |
| `scripts/triple_eval.py` | Per-triple diagnostics (relation type, PE, confidence, source, edge attributes). `--triples-file` or interactive. |
| `scripts/run_ablation.py` | Off-topic-snippet rate for paradox grounding, before vs after the gated retrieval fix. |
| `scripts/scaling_benchmark.py` | `ConceptGraph` latency at 1K→10K nodes. |

## Analysis / profiling helpers

| Script | Purpose |
|--------|----------|
| `scripts/profile_phase3.py` | `cProfile` of `RLM.learn()` + individual graph-op timings. |
| `scripts/plot_analysis.py` | Post-hoc plots (backward transfer, concept drift, cross-domain summary) from `experiment_results/`. |
| `scripts/analyze_longitudinal.py` | Reads `checkpoints/longitudinal/metrics.jsonl`; phase-transition / forgetting analysis. |
| `scripts/audit_coverage.py` | Compares source modules against test imports (coverage audit). |

## Corpus / artifact setup (one-shot)

| Script | Purpose |
|--------|----------|
| `scripts/gather_teen_seeds.py` | Fetch teen-level conversational English → `data/corpora/teen_seeds.txt`. |
| `scripts/expand_corpus.py` | Expand the corpus via the IntentForge gateway. |
| `scripts/train_lancaster_probe.py` | Train the wide-coverage Lancaster sensorimotor probe → `data/lancaster_encoder.npz`. |

## Experiments package (`experiments/`)

Research harnesses behind the numbers above: `experiment_cross_domain.py`
(`build_domain_a_science` / `build_domain_b_social`), `benchmark_arc.py`
(`ALL_QUERIES`), `experiment_ablation.py`, `experiment_sleep_memory.py`,
`experiment_chat_quality.py`, etc. Imported by the benchmark scripts; not run
directly in normal use.

## Interpreting results

- **Abstention probes** (OOD class) must score *below* honest "I don't know".
  Confident-wrong is treated as high free-energy.
- **Held-out / cross-domain** top-1 is expected to be modest; top-10 and
  verb-offset behavior are the meaningful signals.
- **Forgetting**: with sleep consolidation, Domain-A retention after Domain-B
  training should stay well above the ~14% random baseline.
