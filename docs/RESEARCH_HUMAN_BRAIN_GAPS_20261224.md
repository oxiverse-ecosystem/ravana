# Human-brain mechanisms RAVANA is missing — 2026-12-24

This is the research gate for the brain-grounded workstreams of 2026-12-24.
Every mechanism implemented from it names: the cognitive operation, the
computation/update rule, and a falsifier. Numbers quoted as "current" are the
measured state in `reports/locomo_cycle14_20261224.md` and the 7-front probes
(`RAVANA_OFFLINE=1`, `seed=42`, conv-0 development split only).

## 0. Measured gap

- LoCoMo conv-0 (`n=154`): exact **83/154 = 0.5390**, mean F1 **0.4303**.
  Cat-1 multi-hop 0.3125, Cat-3 inference 0.3846, Cat-4 single-hop 0.4714;
  Cat-2 temporal 0.8919 is held as a non-regression constraint.
- 7-front offline harness: G4 parity was blocking all front scores
  (`identical=False`); repaired in the first commit of this cycle.
- The architecture still ranks raw turn strings with BM25, stores one
  overwritten string per `(speaker, attribute)`, and has no persistent
  relational map, no multi-value slot store, no constructed valuation absent
  GloVe, no learned causal graph, and no semantic feature hub.

Consequences: a question whose evidence is spread over two turns, or that
names a relation never seen in the same string as its value, cannot be
retrieved by token overlap; a topic outside the seeded value table cannot
receive a constructed stance when the conversational corpus lacks an embedding
across GloVe; and a `why` question over learned causes has no learned graph to
walk.

## 1. Relational binding, multi-hop traversal and multi-value sets

**Human mechanism.** Episodic memory binds items into relations at encoding
(HiPPOCAMPAL INDEXING: Teyler & DiScenna 1986 *Behav Neurosci* 100:147), and
retrieval is pattern completion from a partial cue (Rolls 2013 *Front Comput
Neurosci* 7:74; Nakazawa et al. 2002 *Science* 297:211). Relational binding
across episodes lets one relation's output become another relation's input
(Preston & Eichenbaum 2013 *Curr Biol* 23:R764; Shohamy & Wagner 2008 *Neuron*
60:378). Semantic roles are acquired from syntax rather than a verb list
(Gleitman 1990 *Language Acquisition* 1:3; Mintz 2003 *Cognition* 87:209;
Fillmore 1982 *Frame Semantics*), and selectional preferences constrain which
filler a relation admits (Resnik 1996 *Cognition* 60:153).

**Computation.**
1. *Relation acquisition*: a relation key is the lemmatized predicate of a
   syntactic frame. With spaCy `en_core_web_sm` available, argument roles come
   from dependency labels (`nsubj`/`nsubjpass`, `dobj`/`obj`, `attr`, `prep`+
   `pobj`, `conj`, subject-control inheritance up the head chain); without it
   the closed-class `(agent) PRON + PREDICATE + (patient)` frame is used, and
   relation clusters come from `relation_induction.RelationInduction`. No
   authored verb or attribute table.
2. *Slot store*: append-only records
   `(owner, relation, value, value_type, date, source_turn, confidence)`.
   Multiple values per `(owner, relation)` are retained; subsumed strings are
   removed by stem/containment, not by a fixed count.
3. *Frame query*: parse question into `(owner, relation_cue, requested_type,
   time_constraint)`. Candidate slots score
   `s = w_r sim(relation_cue, relation) + w_t type_match + w_s owner_match +
   w_d date_match`, with `sim` from learned filler/co-occurrence overlap.
   Accept only when `s ≥ τ_accept`; the initial threshold is the lower
   quartile of observed positive relation evidence and is refined from
   interaction feedback (`w ← w + η (r - s) φ`).
3b. *Semantic compatibility gate*: for a candidate slot, the distributed
   cosine between the question's syntactic head noun (`_question_head_noun`,
   from the WH-determiner/copular-nsubj dependency) and the candidate value must
   exceed a conservative threshold (0.30 for recall, 0.50 for early
   interception). This rejects a value that shares the relation frame but is
   about a different kind of thing (e.g. `games` for an `instrument` question).

4. *Multi-hop*: a traversal edge is any stored `(entity, relation, value)`
   with an exact value/entity binding. A path `A -R1-> B -R2-> C` is admitted
   only if both edges clear `τ_accept`; the returned evidence lists both
   source turns.
5. *Set enumeration*: rank distinct typed values by slot evidence. Stop when
   the marginal score ratio `s_{k+1}/s_k < ρ` or `s_{k+1} < τ_accept`; `ρ` is
   estimated from the observed score-gap distribution of the conversation,
   not fixed at three members.

**Falsifier.** Teach two pairs separately (`A–R1–B`, `B–R2–C`) and require
`A→C` retrieval; on the LoCoMo failed cohort, a mechanism that only fixes a
single surface string is rejected. Held-out paired-associate control: deleting
the second edge must return None (no answer from surface co-occurrence).

## 2. Constructed preference / value integration

**Human mechanism.** Subjective value is computed from attributes of the
option and integrated on a common scale in orbitofrontal/vmPFC circuits
(Padoa-Schioppa & Assad 2006 *Nature* 441:223; Rangel, Camerer & Montague
2008 *Nat Rev Neurosci* 9:545; Levy & Glimcher 2011 *J Neurosci* 31:14693).
Preferences are constructed from memory and context, not looked up as a
per-object table (Barrett 2017 *Soc Cogn Affect Neurosci* 12:1; Damasio 1994
*Descartes' Error*); uncertainty is represented with value.

**Computation.**
`V(x) = σ(b + Σ_i w_i a_i(x))`, where `a_i(x)` are concept attributes from
distributional co-occurrence in the live corpus, induced attribute classes
(`attribute_classes.py`), and — when present — the GloVe alignment of `x` to
previously valued concepts as **one** feature. Weights update from interaction
and feedback: `w_i ← w_i + η (r - V(x)) a_i(x)`, `b ← b + η (r - V(x))`, with
`r = +1` for endorsement, `-1` for rejection, and an empirically discounted
`r = V(y) - τ` when a related predecessor is observed. A stance is emitted
only when `|V(x) - 0.5| ≥ τ_v` where `τ_v` is the validated margin; otherwise
the response is an honest uncertainty statement, differentiated by the
available evidence features rather than one fixed deflection.

**Falsifier.** The 60 `OPINION` probes must receive committed substantive
stances on held-out topics with the GloVe cache absent. Evidence-control: a
flipped piece of evidence about a topic must flip the computed sign; if the
output never moves, the implementation is a lookup table, not valuation.

## 3. Learned causal graph and mental simulation

**Human mechanism.** Causal links are learned from temporal precedence and
contingency through prediction-error updating (Rescorla & Wagner 1972
*Classical Conditioning II* 64; Dickinson & Shanks 1995 *Causal Cognition*;
Holyoak & Cheng 2011 *Psych Rev* 118:135). Humans predict outcomes, represent
interventions (`do(X)`), and simulate counterfactuals comparing observed with
simulated outcomes (Pearl 2000 *Causality*; Gerstenberg et al. 2017 *Cognition*
159:1; Blaisdell et al. 2006 *Science* 311:1020).

**Computation.**
- Edges `(cause, effect, strength, evidence, source)`. On each observed
  adjacency/precedence pair `(c, e)`:
  `Δw_ce = α (λ - Σ_{c'} w_{c'e} x_{c'}) x_c`, with `λ=1` for an observed
  effect after a cause and `λ=0` for the absence control.
- Prediction: `P(e|c) = σ(w_ce)`; chain confidence = product of edge strengths.
- Intervention `do(X=x)`: remove incoming edges to `X`, clamp `X`, propagate
  forward. Counterfactual `Y_{X=x} - Y_obs` compares the clamped outcome with
  the observed outcome stored in the record.
- Answers are realised by the existing surface realizer; no authored causal
  sentence is emitted.

**Falsifier.** Separately taught `A→B` and `B→C` must answer `A causes C` and
an intervention/counterfactual probe on held-out pairs; cutting one edge must
destroy the chain. The thinking front must recover failed `why`/`how` probes
without losing passing ones.

## 4. Semantic feature hub and taxonomic generalisation

**Human mechanism.** Concepts are represented by distributed features that are
shared across a taxonomy; the anterior temporal lobe acts as a hub that
generalises from kind to member and from similar exemplars (Patterson, Nestor
& Rogers 2007 *Nat Rev Neurosci* 8:976; Lambon Ralph et al. 2010 *PNAS*
107:2717; Rogers & McClelland 2004 *Semantic Cognition*; Collins & Quillian
1969 *J Verb Learn Verb Behav* 8:240; Rosch et al. 1976 *Cogn Psychol* 8:382).

**Computation.**
- Feature vector `f(c)` per concept from its definition text, co-occurrence
  context, and induced attribute classes.
- Taxonomic propagation over hypernym edges `c → p` with learned weight
  `w_{c,p} ∝ sim(c,p)` (distributional cosine, similarity-gated):
  `f*(c) = (1-λ) f(c) + λ Σ_p w_{c,p} f(p)`.
- Salience of an inherited feature = `w_{c,p} · tf(feature in p)`.
- Answer an OOV property/description query only when the top inherited
  salience exceeds the learned confidence margin `τ_h`; otherwise abstain.
  Gold descriptions are never stored.

**Falsifier.** Held-out concepts absent from seed definitions must receive
feature-based property answers/descriptions above the OOV-abstain baseline;
ablating the feature-inheritance term must return the result to baseline.

## 5. Consolidation / integration pass

**Human mechanism.** Complementary learning systems consolidate episodic
records into a slower schema store, with conflict resolution by recency and
source reliability (McClelland, McNaughton & O'Reilly 1995 *Psych Rev*
102:419; Kumaran, Hassabis & McClelland 2016 *Trends Cogn Sci* 20:512; Tse et
al. 2007 *Science* 316:76).

**Computation.** After ingest, merge new slot/feature/value/causal records
into the persistent stores: union multi-values, sum support counts, keep
source-turn provenance, resolve conflicts by `(confidence, source_reliability,
recency)`; record per-field provenance so the raw turn remains recoverable.

**Falsifier.** A synthetic conflict with a high-confidence newer source must
override an older low-confidence value on time-dependent fields; a
non-overlapping union must preserve all members; Cat-2 temporal probes and all
passing tests must not regress.

## 6. Non-regression and measurement discipline

Every workstream is measured on the failed cohort selected from the baseline
trace first, under a pre-registered hypothesis in `pre_registered/`. A
mechanism that cannot beat the baseline without a hardcoded string rule is
reverted and its negative result recorded. Cat-2 temporal and all passing
tests are checked after each mechanism.
