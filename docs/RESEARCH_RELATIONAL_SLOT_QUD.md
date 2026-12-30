# Relational Slot Binding and QUD-Adjacent Retrieval

**Status:** pre-implementation research specification (2026-12-28).
**Target:** LoCoMo Cat-1 (multi-hop/entity) 0.3125 and Cat-4 (single-hop) 0.4714 exact, while holding Cat-2 ≥ 0.8919 and Cat-5 = 1.0.
**Evidence motivating it:** `reports/traces/20261228_v9_full_inproc/cases.jsonl` (84/154 = 0.5455 exact, F1 0.4345). Gold items are verbatim in the transcript for 72% of Cat-1 and 87% of Cat-4 questions, yet only 31% and 47% are answered exactly. Cat-2 is 5% verbatim but 89% exact because it is the only front with a typed field (`FactTriple.absolute_date`, `ravana/src/ravana/chat/engine_reasoning.py:1729`).

---

## 1. What the human brain does

Human listeners do not retrieve an answer by summing keyword overlaps over a bag of past sentences. Three interacting computations are well established:

### 1.1 Fast episodic binding, slow schema abstraction (Complementary Learning Systems)
McClelland, McNaughton & O'Reilly (1995, *Psychological Review*, 102(3):419–457) show that the hippocampus rapidly stores sparse, pattern-separated episodes (who said what to whom, in which session), while neocortex gradually extracts structured regularities across interleaved replays. O'Reilly (2011, *Cognitive Science*, 35(8):1522–1554) reviews the subsequent evidence: hippocampal conjunctive encoding binds *arbitrary* items to their context, which is exactly what lets a question cue reactivate a specific reply without theanswer words themselves overlapping the cue.

### 1.2 Encoding specificity and pattern completion
Tulving & Thomson (1973, *Psychological Review*, 80(5):352–373): the effectiveness of a retrieval cue is determined by the encoding operations performed at study, not by surface overlap with the target. A question encoded as a *question* is therefore the natural cue for the *reply* that was encoded as its second pair part. Retrieval completes the whole studied pair from the cue (Marr 1971, *Philosophical Transactions of the Royal Society B*, 272:137–172; Hopfield 1982, *PNAS*, 79(8):2554–2558).

### 1.3 Adjacency pairs, grounding, and Questions Under Discussion
Schegloff & Sacks (1973, *Semiotica*, 9(3):289–322; as summarized by Clark & Schaefer 1989) identify the question–answer adjacency pair: a first pair part makes the second pair part *conditionally relevant* as the next turn by a different speaker. Clark & Schaefer (1989, *Cognitive Science*, 13(2):259–294, "Contributing to Discourse") formalize the grounding criterion — a contribution is complete when both partners mutually believe the addressee understood the question well enough for current purposes, normally evidenced by the answer turn. Roberts (1996; published 2012, *Semantics & Pragmatics*, 5(6):1–69) models discourse as a scoreboard with a QUD stack: accepting a question adds it to QUD, and **Relevance** requires the next cooperative move to address it, where an assertion addresses `q` iff it contextually entails a (partial) answer to `q`. Ginzburg & Sag (2000, *Interrogative Investigations*, CSLI Lecture Notes 123) implement `Ask` as QUD-incrementation in a dialogue game board.

**Computational consequence:** the *question turn* and the *reply turn* are bound in memory at encoding. At retrieval, a new question that matches a stored first pair part activates its stored second pair part, even when the lexical overlap between the new question and the reply is near zero (e.g. "What other creative projects do you do with them, besides pottery?" → "We love painting together lately"; Jaccard(question, reply) ≈ 0.0). This is why a pure answer-string ranker fails on `conv0_q112` despite the gold being one turn away from a near-identical stored question.

### 1.4 Event indexing and relational argument structure
Zwaan, Langston & Graesser (1995, *Psychological Science*, 6(5):289–297) and Zwaan & Radvansky (1998, *Psychological Bulletin*, 123(2):162–185) show that incoming clauses form event representations indexed along five dimensions (time, space, entity, causation, motivation), integrated by dimensional overlap. The basic unit is an *event with participants*, not a string.

Gleitman (1990, *Language Acquisition*, 1(1):3–55), Fisher, Gleitman & Gleitman (1991, *Cognitive Psychology*, 23(3):331–392), and Fisher (1996, *Cognitive Psychology*, 31:41–81) establish **syntactic bootstrapping**: the number and arrangement of noun phrases around a verb (its subcategorization frame) constrain its semantic predicate–argument structure, and learners acquire frames distributionally across encounters. A closed-class syntactic frame therefore yields a typed slot `(owner, relation, value)` without any stored list of topic words, entity names, or canned answers.

### 1.5 Source monitoring
Johnson, Hashtroudi & Lindsay (1993, *Psychological Bulletin*, 114(1):3–28) show that memory attribution to self vs. other is a distinct evaluative process relying on contextual details (who produced the utterance, in which modality). A relational slot must retain its speaker/source so that "what did I tell you" and "what did you say" retrieve from different stores, and so an answer attributed to the wrong owner is penalized.

---

## 2. Mechanism specification and update rules

All four computations use only closed-class grammar, learned distributional categories, and turn order. **No topic/entity/relation dictionaries, no phrase lists, no per-benchmark regexes.**

### 2.1 Slot encoding (at ingestion)
For each declarative utterance `u_i` with speaker `spk_i` and session time `t_i`, parse a proposition set from its dependency frames:

```
Slots(u_i) = {
  (owner, frame, value, source=i, speaker=spk_i, time=t_i)
}
```

- `owner` = nominative subject (`nsubj`) or possessor; `frame` = (verb lemma, preposition) or copular/possessive construction; `value` = the *argument span* (object, predicate nominal, or possessum), **not the full clause**.
- Every observed `(verb, prep)` frame increments `verb_frames[frame]` and its observed value head nouns increment the frame's distributional category centroid `μ_frame = mean(e(head_noun))` in the existing GloVe/projection space. Category membership is `cos(e(n), μ_frame)`, learned from experience, not from a hand-built ontology.
- Event-index dimensions inherited from `u_i`: `(t_i, session_i, entity set, causal connectors, goal markers)`. Adjacent slots sharing entity/time/causal dimensions get an associative weight `S(s_a, s_b) = Σ_d w_d·overlap_d(s_a, s_b)` (Zwaan et al. 1995), enabling multi-hop traversal through shared entities rather than a single-turn keyword match.

### 2.2 QUD / adjacency-pair binding (at ingestion)
A turn `u_i` is a first pair part (interrogative) iff its syntax is interrogative (wh-fronting, subject–aux inversion, or final `?` with a verb). Its second pair part is the earliest following turn `u_j`, `1 ≤ j−i ≤ 2`, with `spk_j ≠ spk_i`, that is not itself a pure acknowledgment. Store:

```
A(i) = j,   q_link(i,j) = sim_q(u_i, u_j)  [conversation-internal grounding]
```

where `sim_q` is content-word Jaccard plus distributional cosine over the pair. At **query** time, retrieval matches the *stored question* `u_i` against the incoming question `q`:

```
score_QUD(q, i) = sim_q(q, u_i) · δ^(j−i) · M(spk_i, spk_j)
```

with `δ = 0.7` for a 2-turn gap and `M` a source-monitoring factor favoring replies by the question's addressee. The returned content is the *second pair part* `u_j` (its value span), not `u_i`. This is pattern completion over an encoded pair (Tulving & Thomson 1973; McClelland et al. 1995), not a lexical similarity between `q` and the answer.

### 2.3 Question-to-slot alignment (at retrieval)
Parse `q` into `(target_owner, frame_q, expected_cat)` from wh-syntax: the wh-head noun supplies a distributional category prior `μ_q = mean(e(wh_noun))` (empty for bare `what/who`), and the verb/frame supplies `frame_q`. Score candidate slots `s` and QUD replies `r` in one common pool:

```
score(s | q) = α · sim_frame(frame_s, frame_q)
             + β · cos(μ_s, μ_q)                    [distributional answer-type agreement]
             + γ · role_match(owner_s, target_owner)
             + η · score_QUD(q, s.source)
             − λ · source_conflict(s, q)
```

`sim_frame` uses learned `verb_frames` co-occurrence, not a relation name table. `source_conflict` implements Johnson et al. (1993): when `q` asks about a named owner's own state, a slot whose speaker is a different person and contains no explicit attribution to the owner is penalized; when `q` asks about the *asker's* state ("what did I tell you"), only the asker's own turns are eligible.

Set-valued questions select all non-overlapping values with `score ≥ max(θ, ρ·max_score)` and emit them in *encoding order* (discourse order), with an answer-type gate `cos(μ_value, μ_q) ≥ τ` to reject out-of-type arguments (e.g. `games` for an `instrument` wh-head). The aggregation is open-ended: all values passing the gate are retained (no fixed top-k truncation), because a plural question carries no syntactic signal for cardinality.

**Basic-level category constraint.** Distributional cosine alone underestimates concrete category members when the wh-restrictor is an abstract noun (`pottery` vs `activity`, `violin` vs `instrument`). We therefore add a conservative lexical-taxonomy signal from WordNet (Fellbaum 1998, *WordNet: An Electronic Lexical Database*, MIT Press): a value is a member of category `c` when the value's hypernym closure contains the **primary (most frequent) noun sense** of `c`, and only if that sense is not a unique beginner (`noun.Tops`: `event`, `entity`, `person`, etc.). WordNet orders senses by frequency, and Rosch et al. (1976, *Cognitive Psychology*, 8(3):382–439) and Murphy (2004, *The Big Book of Concepts*, MIT Press) show that categorization is anchored at the basic level, not at unique-beginner roots. Computing this filter is what prevents `event → growth/change/journey` (all inherit `event.n.01`, a `noun.Tops` root) from licensing abstract nouns, while preserving `activity → pottery/class/workshop` (`activity.n.01`, `noun.act`) and `instrument → violin/clarinet` (`musical_instrument.n.01`). Falsifier: if the primary-sense, non-Tops taxonomic signal does not improve type precision over distributional+eventive agreement alone, remove it.

### 2.4 Caption grounding
A caption attached to `u_i` may answer `q` only if (a) `q` is deictic/presentational and (b) the caption's head noun category agrees with `μ_q` above `τ`. Otherwise the caption is background context and cannot shadow a spoken answer. This replaces the disabled `RAVANA_CAPTION_HEAD` flag with a distributional selectional-restriction computation.

### 2.5 Clause-focus and discourse status at formulation
The answer span is chosen by a two-tier focus computation (Rooth 1992; Roberts 2012; Winocur & Moscovitch 2011) followed by discourse-status weighting (Mann & Thompson 1988 Rhetorical Structure Theory; Gernsbacher 1990 structure building; Grosz, Joshi & Weinstein 1995 centering; Zwaan & Radvansky 1998 situation-model updating):

- **Nucleus/satellite weighting.** A clause carrying the queried proposition is a nucleus; an additive or evaluative continuation (`It also showed ...`, `It was extra special 'cause ...`, trailing `... too, though`) is an RST satellite. The satellite score is reduced by `2.5` when it does not satisfy the question predicate, and a copular nominal predicate (`It was a/the X ...`) receives `+1.2` for thing queries. Update rule: `S(c) = lexical(c) + 2.5·cos(q,c) − 2.5·[additive(c) ∧ ¬pred(c)] + 1.2·[nominal_copula(c)]`.
- **Anaphoric event elaboration.** When the selected clause is an event-framing clause (attendance/motion predicate) for an experiential object question (`what did X see/hear/learn/...`) and the next same-turn clause is an anaphoric scene description (`It was ...`, `There were ...`, `So many people ...`), the scene clause is the queried content and replaces the framing clause.
- **Echo-confirmed continuation.** When the selected turn is followed by one short listener echo matching the question focus and the original speaker then continues with a manner/process clause (gerund, `each/every day`, `by/through`), the continuation is the answer span even without an anaphoric pronoun (Centering continuation; Clark 1996 grounding).
- **Prohibition on crossing a listener question.** A listener turn containing any interrogative clause (`?` anywhere, including an embedded question before a closing imperative such as "Do you ...? Create those memories!") opens a new adjacency pair rather than backchanneling the current speaker's turn (Sacks, Schegloff & Jefferson 1974). The continuation search stops at that turn, so the next speaker turn cannot be substituted as an elaboration of the earlier answer. Declarative listener echoes may license continuation only when they share the question focus and the following clause satisfies the queried predicate/manner frame.
- **Stored QUD recurrence rerank.** Under Roberts (2012), a later question that repeats the content of an earlier stored question reactivates the earlier answer as the currently relevant QUD answer. In `ParticipantRecall.answer`, after dense reranking and before final scoring, a candidate owned by the queried speaker whose stored preceding question (`ctx_qud` + `prev_question`) shares at least two content stems with `q_ctx`, lies in the top 10 candidates, and scores at least 0.65 of the current top is promoted to the front. The candidate's own answer text is then formulated by clause focus. This is a pattern-completion rerank over encoded adjacency pairs (Tulving & Thomson 1973), not a phrase table: it fires only on owner-matched candidates already in the scored pool and requires the stored question stem overlap.

---

## 3. Mapping onto RAVANA

| Brain computation | RAVANA implementation |
|---|---|
| Hippocampal fast episodic binding (CLS) | New `DialogueSlotIndex` built once at ingestion from `ParticipantRecall.records`, serialized with the replay snapshot |
| Encoding specificity / pattern completion | QUD question→reply links: match stored question, return stored reply |
| Syntactic bootstrapping / subcategorization | Dependency-based `(owner, frame, value)` extraction; `verb_frames` learned incrementally |
| Event indexing (5 dimensions) | Slot metadata carries session/time/entity/causal dimensions for multi-hop linking |
| Relevant QUD / grounding | Adjacency-pair promotion inside `ParticipantRecall.answer`, *before* additive clause scoring |
| Source monitoring | Speaker/owner check on slots and QUD pairs; strict `USER` vs `SELF` attribution |
| Levelt formulator | Return value spans (not whole turns), realize via existing `_recenter_first_person` / `distill_answer_core` |

---

## 4. Falsifiers (committed before the run)

| ID | Prediction | Falsification bar |
|---|---|---|
| **F1** | Relational/QUD candidate pool covers the genuinely answerable misses | Union of QUD replies + frame-matched slots is non-empty on ≥85% of the 70 v9 misses; if >15% of misses have an empty constrained pool, the encoding is not the missing mechanism → abandon |
| **F2** | QUD adjacency causally drives the gain | Disabling QUD links must lose ≥8 exact cases that the full model gains, and must introduce 0 regressions from spurious pairings |
| **F3** | Cat-1 and Cat-4 rise without regressions | Cat-1 ≥ 16/32, Cat-4 ≥ 40/70, Cat-2 ≥ 33/37, Cat-5 = 2/2 on the 154-case fresh full run; and on the 17 all-in-evidence misses, ≥12/17 answerable |
| **F4** | Gains come from argument spans, not loose substrings | ≥60% of newly correct replies are argument/value spans (not full turns or captions); lenient-only hits do not increase |
| **F5** | Source monitoring preserved | All `USER`/`SELF` perspective and source-attribution unit tests stay green; replacing owner attribution with bag-of-words must not be needed |

**Explicit non-goals:** no new benchmark-specific phrase/entity lists; no edits to `scripts/eval_longmem.py` grading semantics; no coefficient/cap sweeps justified only by score movement; no training a dense ranker on ~250 positives. Per `AGENTS.md` §1, if the literature implies the brain cannot do something (e.g. infer a brand-new proper name never encountered), RAVANA abstains rather than guessing with a token heuristic.

---

## 5. Prior art in this repository (and why it was insufficient)

- `docs/PLAN_LOCOMO_GAP.md`: identified the raw-string ranker and set-valued collapse; its F1–F4 falsifiers are consistent with this document.
- `docs/FAILURE_DOSSIER.md`: 33/78 misses were selection failures with the answer in the gold evidence turn.
- `docs/RESEARCH_SEM_CONSOLIDATION_AND_PCHAIN.md`: `SituationModel` and `macroplanning.py` are disconnected from default QA; `HippocampalReplay.sleep_cycle()` reweights flat string pairs, not relational `ConceptGraph` edges.
- `ravana/src/ravana/chat/entity_sem.py`: scores `(question, owner)` relational bindings but returns raw clauses at fixed confidence thresholds (≥0.55/≥0.45), with no typed argument values or QUD pairing.
- `ravana/src/ravana/chat/participant_recall.py:3247-3270`: `resolve_qud_adjacency` is a post-hoc rerank of an already-scored pool, not an encoded question→reply link used as the retrieval cue.
