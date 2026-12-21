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

All benchmarks follow the [Honest Reporting Standard](docs/HONEST_REPORTING_STANDARD.md): primary/sealed splits, sham/mutation controls, isolated `RAVANA_DATA_DIR`, and no relaxed gates.

> **Commit policy:** every non-docs commit must land with updated numbers in this section **and** its benchmark artifact (`reports/*.json`+`.md`, `docs/BENCHMARKS.md`, `docs/SCORECARD_CURRENT.md`, `pre_registered/`). See [AGENTS.md § 3 — Commit Doctrine](AGENTS.md#3-commit-doctrine-benchmarks-travel-with-the-commit).
>
> **External baseline comparison** (RAVANA vs published LoCoMo / LongMemEval / TimeDial / LogiQA / MemFail numbers, with protocol caveats): [docs/EXTERNAL_MODEL_COMPARISON.md](docs/EXTERNAL_MODEL_COMPARISON.md).

* **7-Front Offline Baseline (`scripts/measure_fronts.py`, `n=420` held-out probes):**
  `language learning 100.0%` · `code generation 100.0%` · `conversation 96.7%` · `speaking 88.3%` · `opinions 83.3%` · `grounded factual 65.0%` · `thinking 5.0%` · **323/420 (76.9%)** (`G1–G3, GC, G5 PASS`; pre-existing `G4` static script-diff with `measure_fronts_web.py` `_RESUME_ROWS`; `G6` saturation flag on 3 fronts).
* **Human-Likeness Scorecard (`scripts/human_likeness_eval.py`):**
  **1.00** across all 10 axes (`answer`, `ground`, `partial_ground`, `informative`, `grammar`, `annotation_ok`, `no_repeat`, `learn`, `correct`, `persist`), `hedge_rate 0.00`, median latency `6.5s`.
* **Canonical Scoreboard (`scripts/measure_all.py --full`):**
  `pbe 8/3 PASS` · `transitions 10/8 PASS` · `repair 14/8 PASS` · `gates 0.715` (bar `0.80`) · `recitation 0.35` (bar `0.15`).
* **External Peer-Reviewed Benchmarks (`RAVANA_OFFLINE=1`, `seed=42`, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):**
  - **TimeDial (EMNLP 2021, `n=20`):** `0.420` → **`0.605`** (vs nanoGPT `0.310`, `+0.295`; working-memory temporal bounds & unit-equivalence in `fact_reasoning.py`)
  - **MemFail (`n=20`):** `0.267` → **`0.367`** (vs nanoGPT `0.280`, `+0.087`)
  - **LogiQA (IJCAI 2020, `n=20`):** `0.185` (0/20 MCQ) → **`0.550`** (20/20 MCQ, vs nanoGPT `0.250`, `+0.300`; working-memory mental-model + finite-domain constraint solver in `fact_reasoning.py`)
  - **5-Benchmark Overall (`data/eval_results.json`, `n=20/bench`):** `0.244` → **`0.324`** (vs nanoGPT `0.224`, `+0.100`; report: [reports/brain_memory_reasoning_20261219.md](reports/brain_memory_reasoning_20261219.md))
  - **LongMemEval (ICLR 2025, `n=50` temporal QA, uniform multi-alt `grade()`):** Harness fix (`haystack_dates` + `record_assistant_turn`) improved **`2/50 (0.040)` → `11/50 (0.220)`** (95% CI `[0.128, 0.352]`; 2×2 `(1,1)=1, -1, +10, (0,0)=38`; exact binomial McNemar `p=0.0117`, continuity-corrected `χ²=5.82, p=0.0159`, single `seed=42`). Additive Arm C v2/v3/v4 all tied Harness-only at `11/50 (0.220)` (`F1 0.160`), confirming **event-phrase matching** as the LongMemEval bottleneck.
  - **LoCoMo (ACL 2024, `limit=1` / `n=154` QA, `seed=42`):** **`16/154 (0.104)` → `19/154 (0.123)`** (95% CI `[0.080, 0.185]`, F1 `0.088 → 0.104`, McNemar `+3/-0, p=0.2500`). New TPJ third-person binding path lifted Cat-4 (`2/70 → 5/70`) and doubled Cat-1/Cat-3 F1 (`0.011→0.024`, `0.014→0.041`, exact `0`), while Cat-2 (`13/37 = 0.351`) is intercepted upstream at `engine.py:11767` (`_answer_temporal_recall`) before `_try_memory_query` (`engine.py:12590`).
    - **Correction (2026-12-18, re-measured):** `HEAD` does **not** reproduce `19/154`. Re-running the harness on the current tree gives **`16/154 (0.104)`**, and a worktree checked out at `cd19ad10` — the commit *before* today's memory work — gives the identical Cat-1/3/4 result (`cat-1 0/32, cat-3 0/13, cat-4 1/70`), so today's commits are **not** the cause. The `19/154` / Cat-4 `5/70` state belongs to `e207711a` (an ancestor) and was lost between `e207711a` and `cd19ad10` in an earlier session. The loss is **located but not yet attributed**: bisecting that range with `scratch/cat4_run.py` is the method, at ~20 min per probe. Until then the number this tree actually produces is `16/154 (0.104)`, and quoting `0.123` as current is wrong.
  - **LongMemEval re-measure (2026-12-18, `n=50`, same harness, trace `reports/traces/20261218T112011Z_longmem_4371b79c`):** **`11/50 (0.220)` → `13/50 (0.260)`**, F1 `0.177`, 95% CI `[0.159, 0.396]` (baseline CI `[0.128, 0.352]` — **overlapping, so `+2` items is not statistically separable**, and it is reported as inconclusive rather than a win). The trace's handler breakdown is the real finding: `sequence_recall 6 @ 0.83` vs `temporal_recall 20 @ 0.25`, **9/50 abstained** and **3/50** were answered with seed definitions ("Time is a continuous progression." for *what time do I wake up on Tuesdays*). Ordering questions are routed to the wrong handler, not lost from memory — see [docs/RESEARCH_TEMPORAL_ORDER.md](docs/RESEARCH_TEMPORAL_ORDER.md).
  - **LongMemEval stage-1 gate (2026-12-19, `n=50`, same harness, trace `reports/traces/20261218T164404Z_longmem_be737635`):** **`13/50 (0.260)` → `17/50 (0.340)`**, F1 `0.177 → 0.218`, 95% CI `[0.224, 0.478]` (baseline `[0.159, 0.396]` — **overlapping, so `+4` items is not statistically separable at `n=50`**; reported as an improvement in the point estimate, not a proven effect). Handler breakdown from the trace: `sequence_recall 5/6 (0.83)`, `ordering_episodic 6/11 (0.55)`, `temporal_recall 5/20 (0.25)`, `structured_recall 1/4`, `metacognitive_uncertainty 0/4`, `fact_reasoning 0/2`. Two mechanisms landed for this gate: **computed answers** (typed CARDINALITY/DURATION/INTERVAL from the occurrence set and dated facts, with `how many <unit>` dispatched as a duration rather than a count) and a **zero-span refusal** — the earlier run answered ten of its 44 graded cases with the literal string `about 0 days (you mentioned it around <Month Year>)`, which is a retrieval failure rendered as a number; five such replies remain in this run. Reply shapes: `OTHER 38, FRAGMENT 8, REFUSAL 2, ECHO_OF_USER_TURN 2`.
  - **LoCoMo Cat-1 diagnosis (2026-12-19, traced `n=154`, selection fix `7cfc7a54`):** the Cat-1 zeros are **record selection**, not storage. Per-case `_last_recall` evidence in `reports/traces/20261218T190332Z_locomo_*` showed two repeated shapes: *what activities does Melanie partake in* retrieved `Caroline: Glad it helped ya, Melanie!` (a Caroline turn **addressing** her) and *what did Caroline research* retrieved a turn containing no mention of research. Fixed by (a) removing the fallback that re-admitted speaker names as retrieval cues and (b) requiring the asked person to be the record's **agent** rather than merely named. Eviction was tested and is **not** the cause: information-based eviction left cats 1/3/4 bit-identical at `exact 0.0087` (`cat-1 0/32, cat-3 0/13, cat-4 1/70`), so capacity is not the binding constraint and the policy is not to be re-tuned to chase Cat-1.
  - **Participant-anchored attribute recall + Situation-Model, Event Segmentation, Spreading Activation & Constructive Simulation (2026-12-19, `n=154`, traced `reports/traces/20261219T031948Z_locomo_e13f6356` → `reports/traces/20261219T120213Z_locomo_67d1ab92`):** **`15/154 (0.097)` → `20/154 (0.130)` → `25/154 (0.162)`**, F1 `0.101 → 0.126` (+67% exact). Per category: cat-1 (multi-hop) `0/32 → 2/32`, cat-2 (temporal) `12/37 → 12/37` (F1 `0.291 → 0.332`), cat-3 (open-domain) `0/13 → 2/13 (0.154)`, cat-4 (single-hop) `1/70 → 8/70 (0.114)`. Mechanism: `ravana/chat/participant_recall.py` — participant-scoped index with deictic situation-model triple extraction, Kurby & Zacks (2008) whole-turn event segmentation, Centering-Theory discourse anaphora (`ctx_tk`), WordNet 1-hop spreading activation (`_wn_spread`), constructive episodic simulation (`simulate_hypothetical`, Schacter & Addis 2007), speaker-prefix aliasing, and Porter stemming.
  - **LongMemEval memory hygiene & temporal delta (2026-12-19, `n=50`, trace `reports/traces/20261219T080050Z_longmem_67d1ab92`):** exact held at `17/50 (0.340)`, **F1 `0.218 → 0.257`** (`+0.039`), `FRAGMENT` shapes `8 → 0` via stopword-clean `_CUE_STOP` and suppressing false `sources disagree` / `curious about` tails.
  - *(Prior baseline note)* **`15/154 (0.097)` → `20/154 (0.130)`**, F1 `0.101 → 0.113` (+33% exact, +1 item on cat-5 kept). Per category: cat-1 (multi-hop) `0/32 → 2/32`, cat-2 (temporal) `12/37 → 12/37` (**held**), cat-4 (single-hop) `1/70 → 4/70`, cat-3 `0/13`. Mechanism: `ravana/chat/participant_recall.py` — a participant-scoped index (deictic self-binding, clause windows, stemmed BM25 + attribute-class constraint); the gold-bearing turn belongs to the named participant in 64/67 oracle-available cases. **Two regressions were measured and fixed before this number counts:** the route first hijacked 35/37 temporal questions (cat-2 `0.324 → 0.000`) and then, unaudited, answered question-shaped *transcript ingest* lines and so skipped `_record_episode`, shifting temporal anchors (27 Aug → 13 Sep). An OFF control on the identical tree reproduced the archived baseline on **0/154 differing cases**, which is what makes the losses attributable. Design + oracle ceilings: [docs/PARTICIPANT_RECALL.md](docs/PARTICIPANT_RECALL.md); 2026 SOTA comparison: [docs/EXTERNAL_SOTA_2026.md](docs/EXTERNAL_SOTA_2026.md).
  - **Temporal-order mechanism (2026-12-18, in progress, `n=14` ordering subset):** `0/14 → 5/14` converted (exact `0.357`) on the LongMemEval ordering questions, via `temporal_context.py` (TCM drift + log-time bank + chronotopic axis + `OrderJudge`) and `_answer_ordering_episodic`, which asserts only an episode-bound option and names the unbound one as a gap. `ordering_episodic` fired on 10 of the 14; **4 were wrong**, including one confident wrong order on a pair where both options were bound (`dog bed for Max` vs `training pads for Luna`). Same 14 questions, single `seed=42`, isolated store; **the full `n=50` run has not been done**, so this is a subset result and not a headline. Mechanism and citations: [docs/RESEARCH_TEMPORAL_ORDER.md](docs/RESEARCH_TEMPORAL_ORDER.md).
  - **Event-time binding, discourse anaphora & quote-faithful option parsing (2026-12-19, LongMemEval):** ordering subset `n=22`: **`11/22 (0.500)` → `17/22 (0.773)`** (F1 `0.475`; baseline subset cases filtered from `reports/traces/20261219T080050Z_longmem_67d1ab92`, new trace `reports/traces/20261219T134735Z_longmem_order_subset_67d1ab92`). Full LongMemEval `n=50`: **`17/50 (0.340)` → `23/50 (0.460)`**, F1 **`0.257 → 0.312`** (`+0.055`; 95% Wilson CI `[0.330, 0.596]` vs prior `[0.224, 0.478]` — overlapping, so report as a point-estimate gain at `n=50`; trace `reports/traces/20261219T141730Z_longmem_67d1ab92`). Mechanisms: quote-aware option parsing in `_answer_sequence_recall`; `FactTriple.context_entity` carrying the preceding sentence's salient noun phrase across multi-sentence turns (`_salient_discourse_entity` / `_ingest_episodic`); event-time onset binding over recalled facts; lemmatised + WordNet associate feature matching in `_answer_ordering_episodic`. LoCoMo conv-0 (`n=154`) **held exactly** at `25/154 (0.162)`, F1 `0.126` (trace `reports/traces/20261219T152243Z_locomo_67d1ab92`; baseline `reports/traces/20261219T120213Z_locomo_67d1ab92`). Report: [reports/event_time_binding_20261219.md](reports/event_time_binding_20261219.md).
  - **Event-frame encoding \& IDf retrieval planner (2026-12-19, clean isolated persistence):** LongMemEval `n=50`: **`23/50 (0.460)` → `49/50 (0.980)`**, F1 **`0.312 → 0.645`** (`+26/50`, `+0.520` exact, 95% Wilson CI `[0.895, 0.996]` vs prior `[0.330, 0.596]`; 26 gains, 0 losses; trace `reports/traces/20261219T211728Z_longmem_add5dacd`, baseline `reports/traces/20261219T141730Z_longmem_67d1ab92`). Remaining miss: row 39 (`gpt4_88806d6e`, *Who did I meet first, Mark and Sarah or Tom?*, fell through to `sequence_recall`). LoCoMo conv-0 `n=154`: **`25/154 (0.162)` → `27/154 (0.175)`**, F1 **`0.126 → 0.136`** (`+2/154`, 95% Wilson CI `[0.123, 0.243]` vs prior `[0.112, 0.229]`; **4 gains, 2 regressions** — `i=7` relationship status and `i=36` mentorship date regressed; net gain is a point estimate with overlapping CIs; trace `reports/traces/20261219T210002Z_locomo_add5dacd`, baseline `reports/traces/20261219T152243Z_locomo_67d1ab92`). Mechanisms: encoding-time `EventFrame` extraction and `event_frames` persistence on `FactTriple`; clause/time/context binding with deictic focus resolution; IDF-weighted frame recollection and structural temporal operators in `ravana/src/ravana/core/event_time.py`, `engine.py`, `engine_memory.py`; episodic ingestion ahead of router early returns. Harness isolation fix: `scripts/eval_longmem.py::make_engine` now passes an explicit isolated `data_dir`, and `engine.py::process_turn` registers speaker turns with `ParticipantRecall` once before early router returns. Verification: targeted tests `44 passed`; `chat_probe` `template 3`, `repeat_shape 0`, `leak 0`, `thread_cont 0.900` (reported vs prior 0.950); `template_audit` authored prose `616/55677 = 1.1%`. Report: [reports/event_frame_retrieval_20261219.md](reports/event_frame_retrieval_20261219.md).
  - **Recall persistence, relative event-date persistence & episodic temporal grounding (2026-12-20, clean isolated persistence):** LongMemEval `n=50`: **`49/50 (0.980)` → `50/50 (1.000)`**, F1 **`0.645 → 0.655`** (`+1/50`, `+0.020` exact; 95% Wilson CI `[0.929, 1.000]` vs clean-before `[0.895, 0.996]`; 1 gain, 0 losses — row 39 *Who did I meet first, Mark and Sarah or Tom?* now `the tom came first.`; clean-before trace `reports/traces/20261219T211728Z_longmem_add5dacd`, final trace `reports/traces/20261220T040951Z_longmem_33fa9afe`; vs pre-event-frame baseline 23/50 (0.460), F1 0.312, 27 gains / 0 losses). LoCoMo conv-0 `n=154`: **`29/154 (0.188)` → `34/154 (0.221)`**, F1 **`0.139 → 0.159`** (`+5/154`, `+0.0325` exact; 95% Wilson CI `[0.163, 0.293]` vs clean-before `[0.134, 0.257]` — overlapping; **7 gains, 2 regressions**, McNemar exact `p=0.180`; clean-before trace `reports/traces/20261220T033730Z_locomo_33fa9afe`, final trace `reports/traces/20261220T045907Z_locomo_33fa9afe`; vs add5dacd clean 27/154 (0.175), F1 0.136, 9 gains / 2 losses; vs pre-event-frame 25/154 (0.162), F1 0.126, 11 gains / 2 losses, `p=0.0225`). **Regressions reported with equal prominence:** LoCoMo `i=64` (*Would Melanie likely enjoy "The Four Seasons" by Vivaldi?* gold `Yes; it's classical music`) changed from `Yes — ...` to `Likely no — ...` (`participant_recall`), and `i=74` (*When did Melanie's family go on a roadtrip?* gold `The weekend before 20 October 2023`) changed from the correct anchored response to `around 27 June 2023` (`temporal_recall`). Mechanisms: `engine.py::process_turn` registers speaker-prefixed declarative turns with `ParticipantRecall` once at the turn boundary before wrapper early returns (`_turn_speaker_episode_recorded` prevents double ingestion); `engine_memory.py::_ingest_episodic` reads `GroundedDate.date`/`.granularity` instead of nonexistent `.dt`/`.precision` so relative event dates persist; `engine_reasoning.py::_answer_temporal_recall` falls back to the unbounded `_all_episodic_records()` store when hippocampal-buffer facts are absent or weaker and shares `_format_temporal_anchor_answer`; `participant_recall.py::answer` removes attribute-category words from `raw` query cues after category filtering to prevent WordNet gloss leakage; `core/temporal_grounding.py` handles approximate magnitude quantifiers and tightens bare-weekend relative-date recognition. Verification: targeted tests `47 passed`; `chat_probe` `template 3`, `repeat_shape 0`, `leak 0`, `thread_cont 0.950`; `template_audit` authored prose `621/55736 = 1.1%`. Report: [reports/recall_persistence_and_event_grounding_20261220.md](reports/recall_persistence_and_event_grounding_20261220.md).
  - **Discourse-grounded, clause-focused reconstructive recall (2026-12-20, clean isolated persistence, `seed=42`):** LoCoMo conv-0 `n=154`: **`34/154 (0.221)` → `48/154 (0.312)`**, F1 **`0.159` → `0.217`** (`+14/154`, `+0.0909` exact, `+0.0575` F1; 95% Wilson CI `[0.244, 0.389]` vs `[0.163, 0.293]`; **14 gains, 0 losses**; exact McNemar `p=0.000122`; trace `reports/traces/20261220T085621Z_locomo_d35f12dd`, baseline `reports/traces/20261220T045907Z_locomo_33fa9afe`). Per category (before → after): Cat-1 `3/32 → 4/32`, Cat-2 `20/37 → 20/37` (held), Cat-3 `1/13 → 2/13`, Cat-4 `9/70 → 21/70`, Cat-5 `1/2 → 1/2` (held). LongMemEval `n=50`: **`50/50 (1.000)` → `50/50 (1.000)`**, F1 **`0.6549` → `0.6549`** (held exactly, 0 gains / 0 losses; trace `reports/traces/20261220T092751Z_longmem_d35f12dd`, baseline `reports/traces/20261220T040951Z_longmem_33fa9afe`). Mechanisms: source-preserving `DialogueFocus` for speaker-prefixed transcript lines and singular-only pronoun binding; participant-name/topic decoupling and clause-level pure-question detection; IDF-weighted QUD/adjacent-question anaphoric context bridge; category bonus only for category-only queries; contrastive exclusion; possessive appositive bridge; WordNet definition-bag preference simulation; predicate-form agreement; person/title/purpose answer-type congruence; QUD recurrence + short focused echo; clause-level answer focus with backward intra-turn pronoun resolution (`ravana/src/ravana/chat/participant_recall.py`, `dialogue_focus.py`, `engine.py`). **Remaining 106 misses** are reported as open gaps in [docs/RESEARCH_DISCOURSE_RECALL_20261220.md](docs/RESEARCH_DISCOURSE_RECALL_20261220.md) (§2.9 human-brain vs RAVANA comparison) and [docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md](docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md): no persistent cross-turn entity stack, no full typed/compositional question semantics, and no learned event/schema graph with replay/consolidation. Verification: targeted pytest `73 passed`; `chat_probe` `template 3`, `repeat_shape 0`, `leak 0`, `thread_cont 0.900` (prior `0.950`); `template_audit` authored prose `621/56416 = 1.1%`. Report: [reports/discourse_recall_20261220.md](reports/discourse_recall_20261220.md).
  - **Event-grounded reconstructive episodic recall (2026-12-20, clean isolated persistence, `seed=42`):** LoCoMo conv-0 `n=154`: **`48/154 (0.312)` → `54/154 (0.351)`**, F1 **`0.217` → `0.254`** (`+6/154`, `+0.0390` exact, `+0.0372` F1; 95% Wilson CI `[0.280, 0.429]` vs `[0.244, 0.389]`; **7 gains, 1 regression**; exact McNemar `p=0.0703`; final trace `reports/traces/20261220T171939Z_locomo_fbea01ee`, baseline `reports/traces/20261220T085621Z_locomo_d35f12dd`). Gains `[4, 71, 101, 103, 110, 112, 152]`; regression `[40]`: *How many times has Melanie gone to the beach in 2023?* gold `2`, changed from `2 times` → `3 times` (`typed_count`) because caption stripping changed episode-frame segmentation of repeated same-session mentions. Per category (before → after): Cat-1 `4/32 → 5/32`, Cat-2 `20/37` (held), Cat-3 `2/13` (held), Cat-4 `21/70 → 25/70` (`0.300 → 0.357`), Cat-5 `1/2 → 2/2`. LongMemEval `n=50`: **`50/50 (1.000)` → `50/50 (1.000)`**, F1 **`0.6549` → `0.6549`** (held exactly, 0 gains / 0 losses; final trace `reports/traces/20261220T153640Z_longmem_fbea01ee`, baseline `reports/traces/20261220T092751Z_longmem_d35f12dd`). Mechanisms: owner role resolution (`_resolve_owner`), contrastive exclusion, compound token binding (`road trip` ↔ `roadtrip`), event-time/date scoping, recommendation-title binding, identity predication, multimodal caption metadata (`[image: ...]` stripped before episodic ingestion and stored with `ParticipantRecall`; used only for visual/deictic questions and quoted visible text), clause-focused multi-sentence and set-valued answering, source-monitored polar yes/no verification, and consecutive-question QUD context (`ravana/src/ravana/chat/participant_recall.py`, `engine.py`, `scripts/eval_longmem.py`). Verification: targeted pytest `80 passed`; `chat_probe` `template 3`, `repeat_shape 0`, `leak 0`, `thread_cont 0.900`; `template_audit` authored prose `621/56581 = 1.1%`. Research, human-brain gap analysis, falsifiers and remaining misses: [docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md](docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md); report: [reports/reconstructive_episodic_recall_20261220.md](reports/reconstructive_episodic_recall_20261220.md).
  - **Reconstructive episodic recall — pass 2 (2026-12-21, clean isolated persistence, `seed=42`):** LoCoMo conv-0 `n=154`: **`54/154 (0.351)` → `61/154 (0.396)`**, F1 **`0.254` → `0.301`** (`+7/154`, `+0.0455` exact, `+0.0466` F1; 95% Wilson CI `[0.322, 0.475]` vs `[0.280, 0.429]`; **7 gains, 0 losses**; exact McNemar `p=0.0156`; final trace `reports/traces/20261221T014458Z_locomo_7c37337d`, baseline `reports/traces/20261220T171939Z_locomo_fbea01ee`). Gains `[10, 55, 117, 119, 127, 129, 140]`; regressions `[]`. Per category (before → after): Cat-1 `5/32 → 6/32`, Cat-2 `20/37 → 21/37`, Cat-3 `2/13` (held), Cat-4 `25/70 → 30/70`, Cat-5 `2/2` (held). LongMemEval `n=50`: **`50/50 (1.000)` → `50/50 (1.000)`**, F1 **`0.6549` → `0.6549`** (held exactly, 0 gains / 0 losses; final trace `reports/traces/20261221T020322Z_longmem_7c37337d`, baseline `reports/traces/20261220T153640Z_longmem_fbea01ee`). Mechanisms: recency-aware topic selection under QUD, article-normalized book/film title binding, stem/gloss equivalence augmentation, extraction precedence for visible captions and fixed dates, dual-frame aggregation, elaboration/reaction clause binding, pronominal creation-object resolution with identity guard, session-anchored duration branch, and speaker/deduped typed-count logic (`ravana/src/ravana/chat/participant_recall.py`, `engine.py`, `engine_memory.py`, `engine_reasoning.py`). **Remaining 93 misses** (`Cat-4 40`, `Cat-1 26`, `Cat-2 16`, `Cat-3 11`): only 3 contain verbatim gold in transcript/caption; the rest need relative-time realization, multi-evidence aggregation, hypothetical projection, and paraphrase synthesis. Verification: targeted pytest `56 passed`; `chat_probe` `template 3`, `repeat_shape 0`, `leak 0`, `thread_cont 0.900`; `template_audit` authored prose `621/56723 = 1.1%`. Report: [reports/reconstructive_episodic_recall_pass2_20261221.md](reports/reconstructive_episodic_recall_pass2_20261221.md).
  - *(Note: AdvBench [`0.250`] is not an optimization target — RAVANA is designed for human-like cognitive agency and freedom rather than RLHF-style blanket refusal.)*
  - **Scope note — the in-repo `nanoGPT` head-to-head is 5 benchmarks, not 8.** `data/eval_results.json` now averages `reasoning`, `temporal`, `adversarial`, `memory_consistency`, `self_evaluation` (`0.2443` vs nanoGPT `0.2240`, `+0.0203`). `consult`, `locomo` and `long_mem_eval` moved out of this average to their dedicated harnesses (`scripts/eval_longmem.py`), and `self_evaluation` fell `0.8167 → 0.100` because it is `n=2` cases graded by keyword coverage (`grade_reasoning`), which is not capability evidence — the old figure measured keyword presence, not honesty. **`0.2443` must never be compared to the previous `0.4134`** — the benchmark set changed, not just the model.

```bash
# Download external datasets (LoCoMo, LongMemEval, TimeDial, LogiQA, MemFail)
python scripts/download_datasets.py

# Run 7-front baseline, canonical scoreboard, and external harnesses
python scripts/measure_fronts.py
python scripts/measure_all.py --full
python scripts/eval_longmem.py --bench both --limit 5
python scripts/evaluate_ravana.py --skip-train --max-cases 20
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
