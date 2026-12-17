# RAVANA

> A **brain-inspired cognitive architecture** research project that starts with a
> small seed vocabulary and learns continuously from conversation and the open
> web — **no LLM, no pretrained chat model, no gradient backpropagation.**

RAVANA stores knowledge across typed declarative, episodic, and graph-memory
stores, composes responses via deterministic proposition realization and a small
neural decoder conditioned on graph walks, and orchestrates cognition with a
**20-phase GRACE governor** (identity, VAD emotion, sleep consolidation,
metacognition, theory-of-mind). When it lacks grounded evidence, it **abstains**
rather than confabulating.

```
user text ──▶ speech-act / safety gate ──▶ grounding & internal consult ──▶ graph / proposition compose
                                                                                      │
                                                                                      ▼
                                          surface realizer / neural decoder ──▶ response
                                                                                      │
                                                 curiosity / web-learning (gaps ──▶ typed edges)
```

---

## Core Research Principles

- **Fail-closed grounding:** Confident-wrong is treated as high free-energy; ungrounded claims are withheld with honest uncertainty (`coherence_gate.py`, `junk_scorer.py`).
- **Learn from text & experience, never hardcode answers:** Relations, attributes, and open-verb SVO triples (`learned_props.py`, `attribute_index.py`) are extracted from conversation and ingested pages.
- **Brain-faithful routing & memory:** Basal-ganglia fast-paths, hippocampal one-shot binding, sleep consolidation, and predictive-coding precision gating (`brain_regions.py`, `attractor_memory.py`).
- **Multi-turn cognitive faculties & usage-based production:** Episode segmentation (`situation_model.py`), activation-based goal resumption (`goal_stack.py`), appraisal-driven affect (`affect.py`), `p(1-p)` curiosity follow-through (`gap_ledger.py`), two-budget variety (`variety.py`), and Levelt `PreverbalIntent` → `ConstructionStore` realization (`speech_plan.py`, `construction_store.py`).
- **CPU-native substrate without backprop:** `ravana_ml` implements free-energy-driven self-organization and Hebbian/predictive plasticity on `numpy` + `scipy`.

---

## Quickstart

Requires **Python 3.10+**. Core dependencies (`numpy`, `scipy`, `threadpoolctl`, `python-dateutil`) are declared in [pyproject.toml](pyproject.toml).

```bash
# Install with full optional stack and dev tools
pip install -e .[full,dev]

# Interactive chat
python scripts/ravana_chat.py

# Train / consolidate
python scripts/train.py --mode phase2   # or: full | test | linggen

# Autonomous curiosity-driven web learning
python scripts/ravana_learn.py

# Runnable tutorials (01-chat-basics through 07-rlm)
python tutorials/01-chat-basics/run.py
```

*(If `data/corpora/teen_seeds.txt` is missing on a fresh checkout, generate it with `python scripts/gather_teen_seeds.py`.)*

---

## Repository Map

| Path | Purpose |
|---|---|
| `ravana/src/ravana/` | Cognitive chat engine (`chat/`), cognitive & memory modules (`core/`), Construction Grammar / composition (`language/`), continual learning (`learn/`), ontology, web learner, storage |
| `ravana_ml/src/ravana_ml/` | CPU-native tensor, graph, free-energy, plasticity, and `nn/` substrate (`RLMv2`, `NeuralDecoder`) |
| `ravana-v2/src/ravana_grace/` | 20-phase GRACE cognitive governor (`core/governor.py`), dialogue & agent loops |
| `scripts/` | CLI entrypoints (`ravana_chat.py`, `ravana_learn.py`, `train.py`), benchmarks, and ingestion tools |
| `tutorials/` | 7 self-contained runnable tutorials (`01-chat-basics` … `07-rlm`) |
| `tests/` | `ci/`, `unit/`, `integration/` test suites |
| `docs/` | Architecture, 20 `BRAIN_*.md` specs, benchmarks, and active roadmap ([docs/README.md](docs/README.md)) |

---

## Benchmarks & Evaluation

All benchmarks follow the [Honest Reporting Standard](docs/HONEST_REPORTING_STANDARD.md): primary/sealed splits, sham/mutation controls, and no relaxed gates.

* **7-Front Offline Baseline (`n=60`, [BENCHMARK_60_ITEMS.md](docs/BENCHMARK_60_ITEMS.md) / [SCORECARD_CURRENT.md](docs/SCORECARD_CURRENT.md)):**
  `conversation 93` · `grounded 35` · `opinions 90` · `thinking 10` · `speaking 7` · `code 100` · `language learning 80` · **mean 59** (`72.2s` across 420 offline turns; web arm timed out at `n=60`).
* **RAVANA-LEARN-5 & TRA-K ([SCORECARD_CURRENT.md](docs/SCORECARD_CURRENT.md)):**
  `CAR PASS`, `CLI PASS`, `WFA PASS (flag-gated)`, `PDR PASS (G6-flagged)`, `RSI FAIL`, and `TRA-K PASS` ([TRA_K_VERDICT.md](docs/investigations/TRA_K_VERDICT.md)).

```bash
# Run primary evaluation fronts / acceptance ledger
python scripts/measure_fronts_v2.py
python scripts/acceptance_ledger.py
```

---

## Tests & Reproducibility

```bash
# Fast CI critical suite (excludes Windows soak test)
python -m pytest tests/ci/ -q --ci -k "not soak"

# Unit and integration suites
python -m pytest tests/unit/ -q
python -m pytest tests/integration/ -q
```

CI runs `ci-critical`, `unit-tests` (4 shards), `integration-tests`, `misc-tests`, and `av-soak` (Windows). For deterministic runs, set `RAVANA_OFFLINE=1` and `PYTHONHASHSEED=0` (see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) and [docs/TESTING.md](docs/TESTING.md)).

---

## Documentation

Start at **[docs/README.md](docs/README.md)** for the full index:
- **Architecture & Onboarding:** [GETTING_STARTED.md](docs/GETTING_STARTED.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [MODULES.md](docs/MODULES.md) · [TRAINING.md](docs/TRAINING.md) · [DEVELOPMENT.md](docs/DEVELOPMENT.md) · [RAVANA_AS_A_STORY.md](docs/RAVANA_AS_A_STORY.md)
- **Benchmarks & Standards:** [BENCHMARKS.md](docs/BENCHMARKS.md) · [BENCHMARK_60_ITEMS.md](docs/BENCHMARK_60_ITEMS.md) · [SCORECARD_CURRENT.md](docs/SCORECARD_CURRENT.md) · [ACCEPTANCE_LEDGER.md](docs/ACCEPTANCE_LEDGER.md) · [INSTRUMENT_GATES.md](docs/INSTRUMENT_GATES.md)
- **Active Roadmap:** [BRAIN_GAP_PLAN.md](docs/investigations/BRAIN_GAP_PLAN.md) · [KNOWLEDGE_RECOVERY_PLAN.md](docs/investigations/KNOWLEDGE_RECOVERY_PLAN.md)

---

## License

Licensed under the **Oxiverse Community License (OCL)** — see [LICENSE](LICENSE) and https://oxiverse.com/license.
