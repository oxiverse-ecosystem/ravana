# RAVANA

> A **decoder-first ML cognitive architecture** that starts like a baby and
> learns continuously from conversation and the open web — **no LLM, no
> pretrained chat model.**

RAVANA stores knowledge as a **typed concept graph**, produces language with a
small **neural decoder** conditioned on graph walks, and orchestrates cognition
with a **20-phase GRACE governor** (phases A–P: identity, emotion, sleep, meaning,
theory-of-mind, metacognition, …). When it cannot answer honestly, it
**abstains** — confident-wrong is treated as high free-energy that would poison
the graph.

```
user text ──▶ brain-repair prepasses ──▶ intent/coherence/gate ──▶ graph walk
                                                              │
                                                              ▼
                                   neural decoder ──▶ surface realizer ──▶ response
                                                              │
                                          web-learning (gaps ──▶ new typed edges)
```

## Why

Most chat systems are thin wrappers over a giant pretrained model. RAVANA is an
experiment in the opposite direction: a small, inspectable system that
**learns in the loop**, grounds every claim in its graph, and is honest about
what it does not know.

## What RAVANA does

RAVANA is not a fixed feature list — its user-facing capabilities are **derived
from its live self-model and memory stores** and grow as it talks to you. Every
behaviour below was observed in a real in-process probe (dim=64, offline). They
fall into families:

- **Identity & self-disclosure.** Asked *"who are you?"* it replies from its
  identity model, not a script: `i'm ravana, cognitive architecture — an ai
  that learns by talking, not a person.` It also reflects on its live model of
  you and stays honestly tentative while still forming.
- **Learning personal facts from conversation.** *"i live in berlin"* →
  stored fact `('i','location','berlin')`, acknowledged as `noted — i'll
  remember you live in berlin.` Captures name, location, activities, and
  possessions (including novel and hyphenated verbs) via open-class capture, and
  grows its factual-attribute vocabulary online.
- **Forming, recalling, and reversing stances.** *"i love coffee"* is recorded
  with a polarity; a later *"do you still feel that way about open source?"* is
  answered **from the recorded stance**, not recomputed fresh. A contradiction —
  even free-form with no retraction keyword — **recodes** the held stance toward
  the new pole instead of stacking a contradiction, and re-visits on topics it
  never held a view on are answered honestly (no fabricated opinion).
- **Temporal / dated recall.** Anchors year-only and fuzzy-duration starts
  (*"since 2017"*, *"for a decade"*) into dated facts and recalls the right one
  under paraphrase, or when two activities share a verb but differ by object.
- **Relationship & entity memory.** Learns kin and non-kin relations (mentor),
  pets, and composite attributes (*"my cabin is a hand-hewn pine lodge"* →
  `cabin.madeof = pine`), enumerates learned entities in a category on demand,
  and recalls them from open phrasing with fail-closed honesty.
- **Autobiographical / episodic recall.** Answers *"what do you remember about
  me?"*, recalls your current (already-reconciled) stances rather than a stale
  echo, resolves compound and paraphrased queries, and never parrots your affect
  back as its own reasoning (source-monitoring guard).
- **Belief surfacing.** Returns its stored conviction on belief-recall queries
  (*"what do you believe about X?"*) from live state, grounded in your view, and
  stays honestly silent when it has none.
- **Honest abstention.** Abstains when it has no settled view (*"i'm still
  figuring that out."*), returns honest uncertainty for offline factual
  world-knowledge questions, and withholds word salad about subjects it has
  never learned.
- **Web learning & tool use.** Learns from the web when it hits a gap,
  summarises `web_search` results as a compact one-line list instead of raw
  JSON, and suppresses `web_search` on self-referential queries.
- **Graph-grounded generation & scored recall.** Emits a structured
  non-linguistic `Message` (Levelt stage 1) on graph-fallback paths, generates
  greetings/farewells deterministically from cognitive state, and ranks recall
  candidates by multi-signal relevance with an online-adapting threshold.

These capabilities are backed by four durable stores — **identity**
(`IdentityEngine`), **stances** (`UserStanceStore`), **personal facts**
(`PersonalFactStore`), and **beliefs** (`BeliefStore`) — plus a **ConceptGraph**
world-model. Every behaviour above is documented in detail in one of the
per-capability and brain-basis notes in [`docs/`](docs/README.md) (75
`CAPABILITY_*.md` and 20 `BRAIN_*.md`).

If you want a plain, non-technical introduction to RAVANA as a growing mind,
read [`docs/RAVANA_AS_A_STORY.md`](docs/RAVANA_AS_A_STORY.md).

## Install

Requires Python 3.10+.

```bash
pip install -e .[full,dev]      # editable install (also what CI runs)
# or, plain deps:
pip install -r requirements.txt
```

The core (`ravana` + `ravana_ml`) needs only `numpy` and `scipy`. The optional
extras (torch, web scraping, embeddings, plotting) are pulled in by `full`.

## Run

```bash
# Chat (interactive). The engine auto-learns from the web when it hits a gap.
python scripts/ravana_chat.py

# Train / promote the decoder
python scripts/train.py --mode phase2      # heavy seed + web + consolidate
python scripts/train.py --mode full        # same single-phase pipeline
python scripts/train.py --mode test        # quick diagnostic
python scripts/train.py --mode linggen     # LingGen sensorimotor promotion

# Autonomous background learning (no chat) — Ctrl+C to save
python scripts/ravana_learn.py
```

The first run needs `data/corpora/teen_seeds.txt` (gitignored). If absent,
rebuild it with `python scripts/gather_teen_seeds.py`.

## Repository map

| Path | What |
|------|------|
| `ravana/src/ravana/` | Chat engine: `CognitiveChatEngine` (composes 8 mixins in `chat/engine_*.py`), brain-repair prepasses, language generation, web learning, safety/consistency/abstention monitors. |
| `ravana_ml/src/ravana_ml/` | CPU-native ML substrate: tensors, `ConceptGraph`, `RLM`/`RLMv2`, neural decoder, embedders. |
| `ravana-v2/src/ravana_grace/` | GRACE 20-phase cognitive governor (A–P). |
| `scripts/` | Runnable entry points (chat, train, learn, benchmarks). |
| `experiments/` | Research harnesses used by the benchmarks. |
| `tests/` | pytest suite (`ci` / `unit` / `integration` / `eval`). |
| `docs/` | Architecture, modules, training, benchmarks, capability notes, development guide. |

The three `src` trees are one integrated system; `scripts/ravana_chat.py`
imports from all of them.

## Tests

```bash
python -m pytest tests/ci/ -v --ci     # fast critical-path job (~15 min, soak tests)
python -m pytest tests/unit/ -q        # module-level
python -m pytest tests/integration/ -q # cross-module
python -m pytest tests/ --tb=short     # full suite
```

## Acceptance ledger

`scripts/acceptance_ledger.py` grades each cognitive module GREEN/RED with
quantitative metrics (identity strength, stance count, fact count, graph size,
save/load roundtrip, determinism checksum, strategy diversity, episodic buffer,
neuromodulator levels). Run it from the repo root:

```bash
python scripts/acceptance_ledger.py
```

Exit code 0 = all GREEN, 1 = any RED. CI (`.github/workflows/ci.yml`) runs
`pip install -e .[full,dev]` then the `ci` / `unit` / `integration` jobs on
Python 3.10.

## Benchmarks

> **Staleness note (2026-11-19).** The historical figures in the README are
> provenance only — they were **not** re-validated against the probe-defect
> class described in the validity note. The current, gated seven-front
> measurement is [`docs/BENCHMARK_60_ITEMS.md`](docs/BENCHMARK_60_ITEMS.md) §4 —
> honest offline n=60: conversation 95, grounded 57, opinions 80, thinking 13,
> speaking 7, code 100, language learning 80, **mean 62**. The web arm at n=60
> timed out, so **no n=60 web number is recorded**.

### Headline results

| Area | Result |
|------|--------|
| Cross-domain transfer Top-1 | 100% (n=6); 75.0% on RLMv2 |
| Held-out Science / Social (post-sleep) | 93.8% / 80.0% |
| Lifetime / sequential forgetting | 0% (permuted MNIST); <5% loss (with sleep) |
| vs nanoGPT, 8 cognitive batteries | **0.51 vs 0.26** average, 47.4% fewer params |

> These are **historical / provenance figures** from the older eight-battery
> harness. The graph-scaling timings, ARC grounding monitor, RLMv2 external
> benchmarks, micro-architectural ablation suite, and full methodology are
> documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), with raw JSON in
> [`experiment_results/`](experiment_results/) and reproducible per-case output
> exported by `scripts/evaluate_ravana.py` to `data/eval_results.json`.

## Documentation

See [`docs/`](docs/README.md):

- [Architecture](docs/ARCHITECTURE.md) — turn-level data flow and the three packages.
- [Modules](docs/MODULES.md) — what lives in each package.
- [Training](docs/TRAINING.md) — `train.py` modes and the LingGen promotion gate.
- [Benchmarks](docs/BENCHMARKS.md) — every benchmark/diagnostic script and what it measures.
- [Development](docs/DEVELOPMENT.md) — layout, path shims, test commands, conventions.
- [Acceptance Ledger](docs/ACCEPTANCE_LEDGER.md) — per-module test-coverage grade (GREEN/YELLOW/RED) with real numbers.
- [Honest Reporting Standard](docs/HONEST_REPORTING_STANDARD.md) — four enforceable rules for every RAVANA claim.
- [The RAVANA story (plain intro)](docs/RAVANA_AS_A_STORY.md) — what RAVANA is, told without jargon.

Plus the ~95 per-capability and brain-basis notes (`docs/CAPABILITY_*.md`,
`docs/BRAIN_*.md`) covering stance memory, relationship recall, dated facts,
web learning, source monitoring, and more. Good starting points:
[Multi-Signal Recall Relevance Scorer](docs/CAPABILITY_RECALL_RELEVANCE_SCORER.md),
[C4 Cerebellar Phrase-Pattern Learner](docs/CAPABILITY_C4_CEREBELLAR_PHRASE_PATTERN_LEARNER.md),
[Productive Vocabulary Use](docs/LANGUAGE_LEARNING_CONFIRMED.md), and
[Cue-Sensitive Constructions](docs/BRAIN_CUE_SENSITIVE_CONSTRUCTIONS.md).

## Running the RAVANA-7 benchmark

From the repo root, with the pinned environment. **Both arms are always
reported** — a score that goes up when the web is disabled is an artifact, not
a result:

```bash
# seven fronts, offline arm
RAVANA_OFFLINE=1 PYTHONHASHSEED=0 uv run python scripts/measure_fronts.py

# same probes, web arm
PYTHONHASHSEED=0 uv run python scripts/measure_fronts_web.py

# within-session learning: acquisition, retention, savings, transfer
RAVANA_OFFLINE=1 PYTHONHASHSEED=0 uv run python scripts/measure_learning_curve.py

# optional quarterly reference tracks (slower)
uv run python scripts/external_benchmark.py --quick
uv run python scripts/evaluate_ravana.py --skip-train --no-curiosity
```

Per-item records go to `scratch/front_probes_n30.jsonl` (web arm:
`front_probes_web.jsonl`) with a summary alongside. Each record carries the
query, raw response, pass verdict and reason, so a score can be audited rather
than trusted.

**What the numbers mean.** Each front is a 0–100 pass rate over held-out
probes. A score means "this fraction of probes passed the stated rubric" — not
that the system understands the topic. The learning numbers matter more: compare
the **teach** arm against the **no-teach** and **definition-only** controls; a
rise without teaching is an instrument artifact.

**Known limits (updated 2026-11-19).** The shipped suite has **60 items per
front** (30 primary + 30 sealed replication), so an unpaired difference is
roughly ±12.3 points at n=60; do not read small changes as signal. The 60-item
split's honest offline result is in
[`docs/BENCHMARK_60_ITEMS.md`](docs/BENCHMARK_60_ITEMS.md) §4. Wilson intervals,
multiplicity correction and energy accounting remain recommended targets in
[`docs/BENCHMARKING_SURVEY.md`](docs/BENCHMARKING_SURVEY.md) §5; the instrument
gates G1–G6 are **implemented** in `scripts/front_gates.py` and documented in
[`docs/INSTRUMENT_GATES.md`](docs/INSTRUMENT_GATES.md). Every probe is an
instrument: validate it against known-good and known-bad outputs before
reporting its number.

## Determinism contract

RAVANA guarantees **bit-exact reproducibility** under controlled conditions:

- **Same seed + same inputs = same SHA256.** Two `CognitiveChatEngine` instances
  with the same `dim`, `seed`, and `baby_mode` parameters, fed the same sequence
  of `process_turn()` calls, produce identical `state_checksum` values after
  `save()`. Different seeds produce different hashes — expected and correct.
  Verified by `scripts/acceptance_ledger.py` (determinism grade).
- **Offline mode** (`RAVANA_OFFLINE=1`) is required for reproducibility; online
  mode fetches web content that varies between runs.
- **What is deterministic:** identity state, stances, facts, beliefs, turn count,
  learning count, free energy, prediction error, neuromodulator levels, graph
  structure (nodes + edges), and the RNG state.
- **What is NOT deterministic across processes:** the `ConceptGraph` object's
  in-memory representation (serialized to a string on save and rebuilt on
  load); the `state_checksum` excludes the graph. See
  `engine_persistence.py:_checksum_state`.
- **Checksum scope:** a SHA-256 fingerprint of the durable cognitive state
  (identity, user model, beliefs, turn count, etc.), stored in the pickle and
  in a `.sha` sidecar file.

To verify reproducibility:

```python
import pickle
# Run 1: create engine, process turns, save
eng1 = CognitiveChatEngine(dim=64, seed=42, baby_mode=True)
eng1.process_turn("i love coffee")
eng1.save()

# Run 2: same seed, same turns
eng2 = CognitiveChatEngine(dim=64, seed=42, baby_mode=True)
eng2.process_turn("i love coffee")
eng2.save()

# Compare checksums
with open(eng1._save_path, "rb") as f:
    s1 = pickle.load(f)
with open(eng2._save_path, "rb") as f:
    s2 = pickle.load(f)
assert s1["state_checksum"] == s2["state_checksum"]  # passes
```

## Design principles

1. **Fail-closed grounding** — abstain rather than confabulate.
2. **No fixed thresholds where a distribution exists** — gates are data-derived.
3. **Continuous, curiosity-driven learning** — what to learn is selected from
   prediction error, novelty, and contradiction, not a fixed list.
4. **Learning without backprop** — `ravana_ml` minimizes free energy and
   consolidates during `sleep_cycle()`.

## License

RAVANA is licensed under the **Oxiverse Community License (OCL)**.

The full, always-current license text — including the current version, the
commercial-licensing terms (closed-source self-hosting and open-source
self-hosting paths), and the privacy-by-design requirements — is published at:

    https://oxiverse.com/license

That page is the single source of truth (it renders the canonical LICENSE
directly), so read it there rather than relying on a copied snapshot.

Quick summary:
- Non-Commercial community use (student projects, portfolios, research, internal evaluation) is permitted.
- Modifications to the core codebase must remain under OCL.
- Commercial use — SaaS, paid products, hosted offerings, or closed-source self-hosting — requires a separate Commercial License from Oxiverse (inquire at likhith@oxiverse.com).
- Independently developed apps that merely consume the hosted API/platform are NOT derivative works and may be licensed under your choice of OSI-approved license or OCL.
- Privacy-by-Design is a non-negotiable baseline for all use.

This repository does not embed its own copy of the license to avoid drift.
