# RAVANA vs the human brain on memory QA — mechanism-level gap

**Measured state (2026-12-18).** LoCoMo conv-0 `n=154`: RAVANA **16/154 = 0.104**
(F1 0.100). BM25 on the same grader **0.065**. ORACLE — the grader handed the gold
evidence turn itself — **0.185** (F1 0.106). A human scores **87.9** on LoCoMo's own
metric (Maharana et al. 2024, Table 2). LongMemEval `n=50`: **13/50 = 0.260**.

**Read the human number carefully.** 87.9 is scored on *generated* answers with F1
overlap, on the full 1,986-question set. Our 0.104 is containment on 154 items. At this
harness, even perfect retrieval-and-quote tops out at 0.185 because only **31/151
(20.5 %)** of gold answers appear verbatim inside their own evidence turn
(`docs/EXTERNAL_MODEL_COMPARISON.md` § 5). So the honest comparison is: **RAVANA is at
51 % of its own extraction ceiling, 1.6× BM25**, and the distance to human is mostly
*different operations*, not a smaller version of the same one.

This document names those operations, each with the human mechanism, the code that
exists today (file + function), what is missing, the mechanism to build, and a test
that would show it working.

---

## The gap table

| # | Capability the benchmark requires | Human mechanism (cited) | What RAVANA has today | What is missing | Impact |
|---|---|---|---|---|---|
| 1 | **Answer formulation** — produce a derived answer (date, count, inferred phrase) instead of quoting | Reconstructive remembering (Bartlett 1932; Bransford & Franks 1971 *Cog Psych* 2:331); retrieval as construction (Schacter & Addis 2007 *Phil Trans R Soc B* 362:773); message→sentence (Levelt 1989) | `_extract_answer_span` (`engine_memory.py:2803`) re-parses ONE stored sentence, takes theme/focus, renders via `_third_person_clause`. `proposition_composer.compose` reads a static `props.jsonl`; `generative_emitter.compose` picks a construction by `hash(query)`. **Nothing computes a value.** | A **typed answer target + operator dispatch**: `DATE_INTERVAL / COUNT / ENTITY / BOOLEAN / SET` derived from the interrogative and head noun; each type maps to an evaluator over retrieved propositions (calendar arithmetic, set cardinality, variable binding), realised through the existing construction bank. | **Highest ceiling.** 123/154 LoCoMo items cannot be answered by quoting at all. |
| 2 | **Scene/event segmentation** — the unit over which "how many", "in that episode", "which happened first" are asked | Event Segmentation Theory (Zacks et al. 2007 *Psych Bull* 133:273); situation models (Zwaan & Radvansky 1998); boundary-privileged encoding (Swallow et al. 2011; Baldassano et al. 2017 *Neuron* 95:709) | `SituationModel.observe` (`situation_model.py:116`) is a real implementation — transition table, prediction error, z-threshold, frames archived to `self.episodes`. Wired at `engine.py:15120`. | The archive is **consumed once** (goal suspension) and then discarded: no fact or transcript record carries an `episode_id`, so no query can be scoped to an event. | Enabler, not a lever: counting/ordering/multi-hop all need it. |
| 3 | **Counting / aggregation over events** | Triple-code & analogue magnitude (Dehaene 1992 *Cognition* 44:1); accumulator over enumerated individuals (Gallistel & Gelman 1992; Cordes et al. 2001) | `_structured_recall` counting block (`engine.py:5255`) counts **possessions** via `QuantityMemory`, not events. Measured failure: 120 same-shaped disclosures produced a reply with 120 clauses — no set semantics. | **Event identity**: `(episode_id, predicate lemma, sorted argument lemmas)`, so paraphrases collapse and distinct events don't; scope words (`in June`, `in total`) filter by date before counting. | Only route to the `how many days / how many months` family in LongMemEval. |
| 4 | **Temporal reasoning with relative dates and intervals** | TCM (Howard & Kahana 2002); log-time (Howard et al. 2015); reconstructed time from anchors (Friedman 1993); interval algebra (Allen 1983 *CACM* 26:832) | `temporal_context.py` (built today): `DriftContext`, `LogTimeBank`, `ChronoAxis`, `OrderJudge`. `_answer_temporal_recall` reads `absolute_date`, applies month/year scope, ranks by overlap. | **Resolution is one-directional**: the engine grounds a relative phrase into a date at *encoding*, but cannot *produce* a relative expression as an answer, and stores no `(start, end, granularity)` interval. Measured near-miss: answered `around 20 May 2023, the weekend before 25 May 2023` vs gold `The sunday before 25 May 2023`. | 2nd largest LoCoMo block (cat-2 = 37 items, already 0.351) and the whole LongMemEval slice. |
| 5 | **Episodic→semantic consolidation without interference** | Complementary Learning Systems (McClelland, McNaughton & O'Reilly 1995 *Psych Rev* 102:419; Kumaran et al. 2016); memory transformation (Winocur & Moscovitch 2011) | `get_consolidation_candidates` (`hippocampal_buffer.py:317`) + `_sleep_consolidate` (`engine.py:12929`). | The buffer is `HippocampalConfig(max_facts=50, decay_turns=50)` and `_trim_oldest` evicts by recency — so consolidation only ever sees the last 50 facts. | Measured: LoCoMo conv-0 (419 turns) has lost session 1 by question time. |
| 6 | **Cross-episode abstraction / schema** | Schema-consistent consolidation (Tse et al. 2007 *Science* 316:76); Gilboa & Marlatte 2017; van Kesteren et al. 2012 | `schema_induction.induce_schema_hypotheses` exists (`schema_induction.py:433`) but is **default-OFF** (`RAVANA_SCHEMA=1`) and reads only graph edges, never episodes; it can only *re-rank* candidates, never supply a value. | `P(filler | subject_class, relation)` with support N over episodes, licensed only when N ≥ k distinct episodes and no direct edge exists; answer names the support ("you usually …"). | Small on these slices, largest long-run lever (the only route to inference answers). |
| 7 | **Source monitoring / provenance** | SMF (Johnson, Hashtroudi & Lindsay 1993 *Psych Bull* 114:3); recollection vs familiarity (Diana, Yeloninas & Ranganath 2007) | `_attribution_mismatch` (built today, content-based); `user_fact` flag; `FactTriple.session_date`. | The fact **key has no speaker dimension** — `(subject, predicate, object)` cannot distinguish Caroline's `support group` from Melanie's, so attribution is decided after retrieval, not by the index. | Wrong-speaker answers are worse than abstentions; also blocks multi-party questions. |
| 8 | **Retrieval accept rule** | Pattern completion from an overlapping cue (Rolls 2013; Nakazawa et al. 2002) — graded, not all-or-none | `_retrieve_episodic` requires majority cue coverage AND rarity; `_extract_answer_span` needs 2+ content words in the object. | One shared stem still admits a record in places; a **margin-gated** accept (top-1 vs top-2 over the same channels) with provenance would fail closed properly. | Directly causes the wrong-record answers (`Caroline: totally agree mel.`). |
| 9 | **Working memory for multi-hop chains** | Prefrontal maintenance + hippocampal binding (Preston & Eichenbaum 2013 *Curr Biol* 23:R764) | `_hop_retrieve` (`engine_reasoning.py`), `chain_walker.py`. | No chain executor that holds intermediate bindings and verifies each hop against evidence. | Cat-3 (13 items) is 0 by construction; cat-4 partially. |
| 10 | **Uncertainty calibration** | Confidence constructed from retrieval products (Koriat 1993); failed early monitor ⇒ confabulation (Gilboa et al. 2006 *Brain* 129:1399) | `metacognitive_uncertainty` path; `OrderJudge` margin; `_last_recall` evidence now recorded per case. | Calibration is not measured anywhere: no P(correct | margin) curve, so thresholds are folk numbers. | 9/50 LongMemEval abstentions are *unnecessary* — the gate fires before memory is consulted. |

---

## What is genuinely not reachable without a generator

1. **Free-form paraphrase under an LLM judge.** LongMemEval's published 0.606 is
   GPT-4o-judge accuracy crediting a differently-phrased correct answer. A
   non-generative system can produce the right content and still lose the point. Any
   comparison to 0.606 without an LLM judge measures the grader.
2. **Open-domain world knowledge (LoCoMo cat-5).** Human 75.4 / gpt-4-turbo 38.5. A
   5.7M-parameter graph with a Wikipedia seed cannot acquire world coverage from one
   conversation. *Exception worth noting:* on the adversarial half (human 89.4,
   gpt-4-turbo 15.7) reliable abstention beats a strong LLM without generating anything
   — the one place non-generation is an advantage.
3. **Novel multi-clause composition** (e.g. "compose a recommendation"). Slot-filling a
   construction bank yields grammatical but stilted text; there is no message-to-sentence
   planner over episodic evidence.

**Estimated ceiling after the fixable rows**, stated as inference rather than result:
LoCoMo conv-0 ≈ **0.30–0.40** on our F1 metric (≈0.28–0.35 exact) versus 0.104 today and
a pure-quoting ceiling of 0.185; LongMemEval ≈ **0.45–0.55** containment versus 0.260.
Component reasoning: cat-4 (70 items, slot-structured) 0.30–0.40; cat-1 (32) 0.50–0.65;
cat-2 (37) 0.55–0.70; cat-3 (13) 0.10–0.20; cat-5 stays ~0. These are projections from
category sizes and the measured failure taxonomy — not measurements, and never to be
quoted as such.

**The blunt summary:** 0.104 is not evidence that a non-LLM architecture is 8× worse
than a person. The measured reasons it is not higher are (a) an answer layer that can
only quote, (b) eventually-consistent ingest with a 50-fact LRU, (c) a retrieval accept
rule that admits on one shared stem, (d) a fact key without a speaker dimension, and
(e) no derivation operators. Only (a) and the composition limit are fundamental; the
rest are engineering.
