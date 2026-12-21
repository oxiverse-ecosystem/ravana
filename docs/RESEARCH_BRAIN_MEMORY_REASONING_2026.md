# Brain-Grounded Mechanisms for Episodic Memory, Temporal Reconstruction, Mental-Model Deduction, and Causal Routing

**Date:** 2026-12-19
**Target Benchmarks:** LoCoMo (ACL 2024), LongMemEval (ICLR 2025), LogiQA (IJCAI 2020), TimeDial (EMNLP 2021), `thinking/reasoning` front.

---

## 1. Integrative Encoding & Multi-Hop Retrieval Fusion (LoCoMo & LongMemEval)

### Neurocognitive Basis
- **Source Memory & Deictic Binding:** Johnson, Hashtroudi, & Lindsay (1993), *"Source monitoring"*, *Psychological Bulletin*, 114(1), 3–28. Episodic traces bind *who* said/experienced an event alongside *what* happened; failing to scope retrieval by speaker produces source-confusion errors (attributing one participant's utterance to another).
- **Integrative Encoding & Associative Inference:** Shohamy & Wagner (2008), *"Integrating memories in the human brain: hippocampal-midbrain encoding of overlapping events"*, *Neuron*, 60(2), 378–389; Zeithamova, Dominick, & Preston (2012), *"Hippocampal and ventral medial prefrontal activation during retrieval-mediated learning supports novel inference"*, *Neuron*, 75(1), 168–179. The hippocampus–vmPFC circuit links overlapping events across sessions so multi-hop queries retrieve *all* relevant facets rather than a single isolated trace.
- **Pattern Separation in Cue Processing:** Yassa & Stark (2011), *"Pattern separation in the hippocampus"*, *Trends in Neurosciences*, 34(10), 515–525. High-frequency closed-class function words (stopwords, contractions like `i've`, `that's`, `and`) must be orthogonalized out of retrieval cues so sparse dentate-gyrus-like cues do not collide on filler turns.

### Computation & Update Rules
1. **Stopword-Clean Cue Extraction:** Filter closed-class function words, contractions (`i've`, `i'll`, `that's`, `don't`), and recall scaffolding (`remember`, `recall`, `mention`) before BM25 / cue scoring.
2. **Multi-Facet Episodic Fusion (Pattern Completion):** For set-valued or multi-hop queries (e.g., plural attributes `activities`, `hobbies`, `what do X's kids like`, `what fields`, or `why`/`how` over a participant's episodes), aggregate top-$k$ ($k \le 3$) non-redundant clauses from the scoped speaker above a relevance threshold $\tau = 0.55 \cdot \text{score}_{\max}$ (MMR diversity: skip clauses with Jaccard token overlap $> 0.65$ with already selected clauses) instead of returning a single truncated clause.
3. **False-Conflict & Curiosity Suppression:** Multiple distinct autobiographical episodes from the same speaker are *additive* experiences, not contradictory beliefs. Episodic, participant, temporal, and ordering recall strategies must bypass `_annotate_disagreements` (`"sources disagree — ..."`) and `Construction("cur_1")` (`"curious about X — what is it?"`).

### Falsifier
- Stripping stopwords from cue extraction and suppressing false-conflict/curiosity tails on `memory_recall` / `temporal_recall` / `ordering_episodic` must strictly improve or hold exact/F1 on LongMemEval (`n=50`) and LoCoMo (`n=154`), and eliminate `"curious about"` / `"sources disagree"` leaks in trace shape/text audits. If exact/F1 drops or cue-precision regresses, the hypothesis is falsified.

---

## 2. Reconstructive Temporal Cognition (LoCoMo Cat-2 & LongMemEval)

### Neurocognitive Basis
- **Reconstructive Temporal Memory:** Friedman (1993), *"Memory for the time of past events"*, *Psychological Bulletin*, 113(1), 44–66. Humans do not store a single raw timestamp; they reconstruct **event time** from **location-based frameworks** (anchoring relative expressions like *"last Saturday"*, *"two weeks ago"*, *"yesterday"*, *"last month"* to the session's calendar context) and **relative serial order** (*"before"*, *"after"*).
- **Constructive Episodic Simulation:** Schacter & Addis (2007), *"The cognitive neuroscience of constructive memory: remembering the past and imagining the future"*, *Philosophical Transactions of the Royal Society B*, 362(1481), 773–786.

### Computation & Update Rules
1. **Event-Time Preference in Ordering & Deltas:** When comparing two episodes $e_A, e_B$ for `is_order` (*"which happened first, A or B?"*) or `is_delta` (*"how many days between A and B?"*), compute $\text{time}(e) = \text{event\_date}(e) \text{ if available else } \text{session\_date}(e)$.
2. **General Temporal-Delta Parsing:** Parse both `"how many days (before|after) X did/was Y"` AND `"how many days did it take ... (after|since) X"` AND `"how many days (had passed|were there) between X and Y"`, computing $|\text{time}(e_B) - \text{time}(e_A)|$ in days.
3. **Distinctive-Cue Event Matching:** When matching options $A$ and $B$ in `is_order`, exclude shared tokens and stopwords so `"the purchase of the coffee maker"` vs `"the malfunction of the stand mixer"` matches on `{"purchase", "coffee", "maker"}` vs `{"malfunction", "stand", "mixer"}`, never on `"the"` or `"of"`.
4. **Preventing Definition Hijack on Temporal Queries:** Questions starting with `"how long ago"`, `"when did"`, `"how many days"` must route to temporal/participant memory rather than `internal_knowledge` dictionary lookup.

### Falsifier
- Re-running `eval_longmem.py --bench longmem` (`n=50`) and `locomo` (`n=154`) must show higher accuracy on `is_delta` and `is_order` items; if accuracy on those items stays flat or drops, the temporal-reconstruction hypothesis is falsified.

---

## 3. Working-Memory Mental Models & Prefrontal Deduction (LogiQA & TimeDial)

### Neurocognitive Basis
- **Mental Model Theory (MMT):** Johnson-Laird (1983), *Mental Models*, Harvard University Press; Johnson-Laird (2010), *"Mental models and human reasoning"*, *PNAS*, 107(43), 18243–18250. Humans solve deductive/comprehension problems not by querying autobiographical memory, but by constructing a **transient working-memory model** of the premises in the prompt and testing each candidate conclusion for consistency, entailment, or falsification.
- **Fractionated Prefrontal Reasoning Network:** Goel (2007), *"Anatomy of deductive reasoning"*, *Trends in Cognitive Sciences*, 11(10), 435–441; Baddeley (2000), *"The episodic buffer: a new component of working memory?"*, *Trends in Cognitive Sciences*, 4(11), 417–423. Left PFC parses linguistic rules/conditionals; right lateral PFC inhibits prepotent lexical lures and monitors logical conflict.

### Computation & Update Rules
1. **Unblock Multiple-Choice Working-Memory Path:** When `user_input` contains explicit `Options:` (e.g., LogiQA `Context: ... Question: ... Options: a. ... b. ...`), route directly to the working-memory `select_option` / mental-model evaluator without gating on `_is_autobiographical_recall_query` and without requiring `hippocampal_buffer.facts` to be non-empty.
2. **Premise–Option Mental-Model Scoring:**
   - Split `Context:` into premise sentences and identify the conclusion (last sentence or `therefore/thus/so/hence` clause) and question polarity (`weaken/undermine/flaw` vs `strengthen/support/infer/conclude/except`).
   - Build a working-memory graph of `(subject, predicate, object, polarity, modality)` from the premises, plus explicit conditional links (`if P then Q`, `only if`, `unless`, `not`).
   - Score each option $o_i$:
     - **Support / Infer / Strengthen:** reward premise-chain overlap, causal bridge between premise and conclusion terms, and polarity agreement; penalize contradiction of negated premises or unsupported universal quantifiers (`all`, `every`, `always`, `never`, `only`) absent from premises.
     - **Weaken / Undermine:** reward options that share conclusion/premise entities while introducing an *alternative cause* or *negated link* (breaking $P \to Q$ by affirming $P \land \neg Q$ or offering $R \to Q$), and penalize options that merely restate $P \to Q$ or are off-topic.
     - **Negated (`except` / `cannot` / `incorrect`):** invert the support score.
   - Emit the winning option's letter and text cleanly (`f"{letter}. {text}"` or option letter) so both strict letter graders and substring graders can evaluate the actual choice.
3. **TimeDial Cloze Consistency:** For TimeDial (`"..." [BLANK] "..."` with options), evaluate temporal bounds (hours $\le 24$, days/week $\le 7$, months/year $\le 12$, sequence `before/after/earlier/later` vs dialogue cues) in working memory.

### Falsifier
- Running `evaluate_ravana.py --benchmarks reasoning,temporal --max-cases 20` must move LogiQA from 0/20 real option selections to $> 0.35$ genuine option-selection accuracy (above 0.25 random chance), and TimeDial above `0.420`. If option selection stays at 0 or below chance (0.25), the mental-model scorer is falsified.

---

## 5. Discourse Anaphora & Adjacency-Pair Centering (LoCoMo Cat-1 & Cat-4)

### Neurocognitive Basis
- **Centering Theory & Discourse Coherence:** Grosz, Joshi, & Weinstein (1995), *"Centering: A framework for modeling the local coherence of discourse"*, *Computational Linguistics*, 21(2), 203–225; Arnold (2010), *"How speakers refer: the role of accessibility"*, *Language and Linguistics Compass*, 4(4), 187–203.
- In natural dialogue, answers to questions and elaborations on an entity (`"It made me realize self-care is important"`, `"They support LGBTQ+ individuals"`, `"It symbolizes love, faith, and strength"`) rely on the **backward-looking center** from the immediately preceding turn $t-1$, while questions themselves (`"Anything you're excited for in the adoption process?"`) are prompts, not factual assertions.

### Computation & Update Rules
1. **Exclude Interrogatives from Factual Answer Pool:** Clauses ending in `?` are prompts, not factual disclosures, and are filtered out of `ParticipantRecall.answer()` candidates.
2. **Preceding-Turn Center Propagation:** Each turn $t$ stores `ctx_tk` (content tokens of turn $t-1$, excluding stopwords). At retrieval time, a clause's score receives a discounted context-bridge boost ($0.35 \cdot \text{overlap}(q, \text{ctx\_tk})$) when the clause contains an anaphor (`it`, `they`, `that`, `this`, `those`, `she`, `he`) or immediately follows a question, binding adjacency-pair answers to their topic.
3. **Preserve Deictic Integrity:** Exempt `participant_recall` from `_fix_dangling_pronoun` so `"My necklace..."` is never rewritten to `"Symbolize necklace..."`.

### Falsifier
- Falsifier for `## 5` above:
- Re-running LoCoMo (`n=154`, conv-0) must eliminate interrogative echoes and pronoun-mangling in `participant_recall` and increase Cat-1/Cat-4 exact and F1 over `0.130 / 0.128`.

## 4. Hippocampal-mPFC Causal Chain Routing (`thinking / reasoning` front)


### Neurocognitive Basis
- **Spreading Activation in Semantic Networks:** Collins & Loftus (1975), *"A spreading-activation theory of semantic processing"*, *Psychological Review*, 82(6), 407–428.
- **Schema-Mediated Causal Retrieval:** van Kesteren, Ruiter, Fernández, & Henson (2012), *"How schema and novelty augment memory formation"*, *Trends in Neurosciences*, 35(4), 211–219.

### Computation & Update Rules
1. **Epistemic Route Priority for `why`/`how`:** In `_compete_epistemic_routes` / `engine.py`, when the query is a causal `why`/`how` question, do not allow a bare lexical definition (`_consult_internal_knowledge`) to pre-empt `_why_how_causal_chain`.
2. **Revive Subject-Anchored Seeding:** In `response_gen.py::_why_how_causal_chain`, remove the premature `if not _verb_ids: return None` early return so the existing subject-seeding fallback (`ctx.subject`, `_singular_candidates`, `_graph_node_id_for_label`) can enumerate causal chains when the predicate verb itself has no dedicated node.

### Falsifier
- Running `scripts/measure_fronts.py --no-web` on the `thinking` front (`n=60`) must lift the front from `3.3%–5.0%` to $\ge 15\%$ (per `ROOT_CAUSE_INVESTIGATION_2026-12-18.md` §3 falsifier: $\le 5\%$ falsifies routing+seeding as sufficient).
