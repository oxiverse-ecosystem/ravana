# RAVANA Documentation

RAVANA is a **cognitive architecture research project** exploring how a system can start with a small seed vocabulary and learn continuously from conversation and the open web — **without an LLM or gradient backpropagation**. Knowledge is stored in typed declarative, episodic, and graph structures; language is produced via deterministic composition and biologically-inspired cortical/subcortical pipelines; and safety, grounding, and learning are governed by explicit epistemic gates.

---

## 1. Architecture & Engineering

| Document | Focus |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | End-to-end data flow, package boundaries, and system diagram. |
| [WHICH_ARCHITECTURE.md](WHICH_ARCHITECTURE.md) | Guide to `ravana/` (chat engine) vs. `ravana-v2/` (20-phase GRACE governor). |
| [MODULES.md](MODULES.md) | Map of `ravana`, `ravana_ml`, and `ravana_grace` packages. |
| [CONCEPTS.md](CONCEPTS.md) | Core theoretical concepts: free energy, Hebbian plasticity, VAD affect, identity, sleep consolidation, RLMv2. |
| [API_REFERENCE.md](API_REFERENCE.md) | Auto-generated class and function reference (`scripts/gen_api_ref.py`). |
| [GETTING_STARTED.md](GETTING_STARTED.md) | Setup, first run, and basic usage. |
| [TRAINING.md](TRAINING.md) | `scripts/train.py` modes (`phase2`, `full`, `test`, `linggen`), corpus ingestion, and promotion gates. |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Repo layout, path shims, determinism contract, and contributor conventions. |
| [TESTING.md](TESTING.md) | Test suites (`ci`, `unit`, `integration`, `misc`, `av-soak`) and markers. |
| [RAVANA_AS_A_STORY.md](RAVANA_AS_A_STORY.md) | Narrative walkthrough of how a turn moves through RAVANA. |
| [FAQ.md](FAQ.md) | Common installation, runtime, and development questions. |

---

## 2. Cognitive & Neuroscience Specifications

Twenty brain-grounded design specifications (`BRAIN_*.md`) and core architectural syntheses:

| Area | Documents |
|---|---|
| **Reasoning & Causal Substrate** | [BRAIN_CAUSAL_SUBSTRATE.md](BRAIN_CAUSAL_SUBSTRATE.md), [BRAIN_REASONING_DESIGN.md](BRAIN_REASONING_DESIGN.md), [BRAIN_EXPLANATION_AND_REASONING.md](BRAIN_EXPLANATION_AND_REASONING.md), [BRAIN_MECHANISM_ASSEMBLY.md](BRAIN_MECHANISM_ASSEMBLY.md) |
| **Language & Construction Grammar** | [BRAIN_LINEARIZATION_SPEC.md](BRAIN_LINEARIZATION_SPEC.md), [BRAIN_MESSAGE_PREPARATION.md](BRAIN_MESSAGE_PREPARATION.md), [BRAIN_CUE_SENSITIVE_CONSTRUCTIONS.md](BRAIN_CUE_SENSITIVE_CONSTRUCTIONS.md), [BRAIN_CROSS_FRAME_PRODUCTIVITY.md](BRAIN_CROSS_FRAME_PRODUCTIVITY.md), [BRAIN_PRODUCTIVE_VOCABULARY.md](BRAIN_PRODUCTIVE_VOCABULARY.md), [BRAIN_LEXICAL_CATEGORY.md](BRAIN_LEXICAL_CATEGORY.md), [BRAIN_RELATION_TYPING_SPEC.md](BRAIN_RELATION_TYPING_SPEC.md), [BRAIN_USAGE_BASED_SELECTION.md](BRAIN_USAGE_BASED_SELECTION.md), [NEUROLANGUAGE_PRODUCTION_MAPPING.md](NEUROLANGUAGE_PRODUCTION_MAPPING.md) |
| **Learning, Grounding & Memory** | [BRAIN_TO_RAVANA_LEARNING.md](BRAIN_TO_RAVANA_LEARNING.md), [BRAIN_LEARN5_DESIGN.md](BRAIN_LEARN5_DESIGN.md), [BRAIN_NOVEL_SUBJECT_GROUNDING.md](BRAIN_NOVEL_SUBJECT_GROUNDING.md), [BRAIN_NOVEL_TERM_LEARNING.md](BRAIN_NOVEL_TERM_LEARNING.md), [BRAIN_RETRIEVAL_AND_REPLAY.md](BRAIN_RETRIEVAL_AND_REPLAY.md), [GROUNDING_MECHANISM.md](GROUNDING_MECHANISM.md), [RETRIEVAL_VS_GENERATION.md](RETRIEVAL_VS_GENERATION.md), [TOTAL_AGENT_MEMORY_RESEARCH.md](TOTAL_AGENT_MEMORY_RESEARCH.md), [SYNTHESIS_TOTAL_AGENT_MEMORY.md](SYNTHESIS_TOTAL_AGENT_MEMORY.md) |
| **Affect, Feedback & Architecture Pivots** | [BRAIN_OPINION_FORMATION.md](BRAIN_OPINION_FORMATION.md), [BRAIN_ENVIRONMENTAL_FEEDBACK.md](BRAIN_ENVIRONMENTAL_FEEDBACK.md), [LANGUAGE_PRODUCTION_PIVOT.md](LANGUAGE_PRODUCTION_PIVOT.md), [GENERATION_STACK_DECISION.md](GENERATION_STACK_DECISION.md), [WRAPPER_CONTRACT_DECISION.md](WRAPPER_CONTRACT_DECISION.md) |

---

## 3. Benchmarks, Scorecards & Standards

| Document | Focus |
|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | Index of evaluation scripts under `scripts/` and `experiments/`. |
| [BENCHMARK_60_ITEMS.md](BENCHMARK_60_ITEMS.md) | Authoritative n=60 seven-front offline baseline and per-category breakdown. |
| [SCORECARD_CURRENT.md](SCORECARD_CURRENT.md) | Current RAVANA-LEARN-5, TRA, and TRA-K benchmark verdicts. |
| [ACCEPTANCE_LEDGER.md](ACCEPTANCE_LEDGER.md) | Contracted capability ledger and test mappings. |
| [INSTRUMENT_GATES.md](INSTRUMENT_GATES.md) | Anti-saturation, sham, and mutation controls for benchmarks. |
| [HONEST_REPORTING_STANDARD.md](HONEST_REPORTING_STANDARD.md) | Reporting rules for negative results, timeouts, and controls. |
| [BENCHMARKING_SURVEY.md](BENCHMARKING_SURVEY.md) | External benchmark survey (LoCoMo, LongMemEval, etc.). |
| [BENCHMARKING_SYSTEMS_2026.md](BENCHMARKING_SYSTEMS_2026.md) | Comparison of cognitive evaluation methodologies. |
| [LINGGEN_CE_COMPARISON.md](LINGGEN_CE_COMPARISON.md) | LingGen vs. composition cross-entropy & flag evaluation. |

---

## 4. Active Roadmap & Architectural Decisions

| Document | Focus |
|---|---|
| [investigations/BRAIN_GAP_PLAN.md](investigations/BRAIN_GAP_PLAN.md) | Active brain-gap analysis and repair roadmap. |
| [investigations/KNOWLEDGE_RECOVERY_PLAN.md](investigations/KNOWLEDGE_RECOVERY_PLAN.md) | Knowledge coverage and recovery plan. |
| [investigations/TRA_K_VERDICT.md](investigations/TRA_K_VERDICT.md) | Full-bank TRA-K benchmark verdict. |
| [investigations/DECISION_D21_COMMITMENT_PREDICATE.md](investigations/DECISION_D21_COMMITMENT_PREDICATE.md) | D21 architectural decision on commitment predicates. |
| [investigations/DECISION_D22_LEARN_NOT_HARDCODE.md](investigations/DECISION_D22_LEARN_NOT_HARDCODE.md) | D22 standing rule: learn from text/experience, never hardcode answers. |
| [investigations/STALE_BRANCH_ARCHIVE.md](investigations/STALE_BRANCH_ARCHIVE.md) | Archive log of tagged stale git branches. |
