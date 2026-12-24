# Research: Abstractive Concept Synthesis, Spontaneous Trait Induction, and Syntactic Core Distillation

**Date:** 2026-12-23
**Baseline Trace:** `reports/traces/20261222_full_replay_cycle6/cases.jsonl` (LoCoMo `n=154`, exact `80/154 = 0.5195`, strict `0.5000`, F1 `0.3553`)

---

## 1. Three Remaining Structural Gaps

1. **Abstractive Concept / List Synthesis (Cat 1, 22 misses):**
   - Multi-episode queries (`q16`, `q19`, `q20`, `q24`, `q25`, `q49`, `q52`, `q53`, `q61`, `q62`, `q79`) retrieve relevant episodes across sessions, but concatenate 20–40-word conversational clauses with `"; "` instead of distilling the 1–2 word queried entities/activities (`pottery, camping, painting, swimming`; `beach, mountains, forest`; `dinosaurs, nature`; `clarinet, violin`).
2. **Latent Trait & Belief Induction (Cat 3, 9 misses):**
   - Open-domain trait, political-leaning, and preference questions (`q3`, `q43`, `q51`, `q60`, `q70`) ask for properties never stated verbatim in the transcript (`Thoughtful, authentic, driven`, `Liberal`, `Psychology, counseling certification`, `National park`).
3. **Paraphrase-Invariant Realization (Cat 4, 38 misses):**
   - Many Cat 4 answers retrieve the exact gold episode (`F1 = 0.45–0.65`) but retain conversational filler, matrix-verb prefixes (`"Melanie is starting to realize that ..."`), or trailing non-restrictive relative clauses (`, which Melanie uses for ...`), reducing both precision and exact-match containment.

---

## 2. Mechanism 1: Syntactic Bootstrapping & Predicate-Argument Value Distillation (Cat 1)

### 2.1 Cognitive & Psycholinguistic Basis
- **Syntactic Bootstrapping (Gleitman 1990, *Language Acquisition* 1(1):3–55):** Learners acquire noun and activity arguments dynamically from closed-class syntactic frames (`Det + N`, `Prep + NP`, `V + NP`, gerunds `V-ing` as complements of `like/love/enjoy/go`) without an authored topic dictionary.
- **Levelt Formulator Lexical Selection (Levelt 1989, *Speaking: From Intention to Articulation*):** To answer a set-valued wh-question (`What <N> does X <V>?`), the Formulator extracts the grammatical **direct object** or **prepositional complement** of the queried predicate (and for visual-creation predicates like `paint`/`draw`, the depicted `<NP>` in `[image: a painting of <NP>]`).

### 2.2 Computational Formulation
1. **Dynamic Noun/Activity Acquisition (`noun_class.py`):** Extend `learn_noun_class()` beyond `_DET` to acquire arguments of closed-class prepositions (`of|in|at|into|for|with`) and experiential/creation predicates (`like|love|enjoy|play|paint|painted|read|bought|made`), plus gerunds (`[a-z]{3,}ing`) in complement position.
2. **Predicate-Aligned Argument Extraction:** Given `selected` episodes for a set-valued query with predicate stems $P_Q$ (expanded via WordNet `wn_spread`):
   - Extract direct-object NPs (including coordinated lists `NP_1, NP_2, and NP_3`) immediately following any $v \in P_Q$ or its morphological variants.
   - For visual predicates (`paint`, `draw`), extract `<NP>` from `[image: ... of <NP>]`.
   - For `Where` queries, extract head nouns of spatial PPs (`in|at|on <Det>? <NP>`).
   - Deduplicate in chronological order and realize as `", ".join(values)` when $\ge 2$ distinct values are extracted.

### 2.3 Falsifier
If predicate-argument value distillation lowers `set-item recall` or Cat 1 F1 on the 154-case suite, or extracts function words/junk fragments, the syntactic extraction frame is falsified.

---

## 3. Mechanism 2: Spontaneous Trait Induction (STI) & Bipolar Stance Projection (Cat 3)

### 3.1 Cognitive Neuroscience Basis
- **Spontaneous Trait Inference (Uleman, Saribay & Gonzalez 2008, *Annual Review of Psychology* 59:329–360):** Listeners automatically infer latent personality traits from behavioral episodes in the mPFC/TPJ without explicit trait labels.
- **3D Social Mind Representation & Predictive Semantic Space (Tamir & Thornton 2018, *Trends in Cognitive Sciences* 22(3):201–212; Bar 2007, *TICS* 11(7):280–289):** Traits, beliefs, and preferences occupy a continuous semantic space where recurring behaviors and partner evaluations project onto trait/ideology dimensions.
- **Bipolar Valence-Contrastive Inference (Scherer 2009):** A strong negative affective reaction (`upset`, `against`, `bad`) toward an ideological/social label $G$ (`conservatives`) activates its **WordNet antonym** pole (`liberal`).

### 3.2 Computational Formulation
1. **Behavioral & Partner-Praise Profile:** Construct participant $o^*$'s behavioral summary vector $\bar{v}_{\text{prof}}(o^*)$ from their core goal/value turns plus partner turns directly praising $o^*$ (`"your strength and courage"`, `"empathy and understanding"`).
2. **Valence-Conditioned Antonym Projection:** For stance/leaning queries (`political leaning`, etc.), search `own` for episodes matching the queried semantic domain (via GloVe similarity $> 0.35$). If the episode has negative affective valence toward a named group word $g$, emit $g$'s WordNet antonym (`conservative` $\to$ `liberal`).
3. **Open-Domain Trait Induction:** For `What <traits/fields> would/might ...` queries, rank candidate trait/discipline words (drawn from WordNet `attribute`/`trait`/`discipline` synsets and the participant's own abstract nouns/adjectives in `own + partner_praise`) by $\cos(\vec{v}(w), \bar{v}_{\text{prof}}(o^*))$ and return the top-3 distinct induced descriptors.
4. **Pure-Concept `X or Y` Disambiguation:** Strip shared words (`park`) and ambiguous modifier unigrams (`theme`, `national`), projecting only the compound WordNet definition's content tokens against `own` via `glove_max_token_sim`.

### 3.3 Falsifier
If STI or valence-contrastive projection produces false trait attributions on neutral episodes or flips any passing Cat 3 query (`q14`, `q28`, `q78`), the projection threshold is falsified.

---

## 4. Mechanism 3: Levelt Syntactic Core Distillation (Cat 4)

### 4.1 Cognitive Basis
In **Levelt's (1989) Formulator**, answering a specific wh-question strips peripheral discourse scaffolding that does not contribute to the queried proposition:
1. **Matrix Complement Unwrapping:** When a wh-question asks `"What did X <V_mental>?"` (`realize`, `notice`, `learn`, `think`, `say`) and the retrieved clause has the form `"<Subj> <V_mental> that <Complement>"`, emit `<Complement>` (`"self-care is really important"` rather than `"Melanie is starting to realize that self-care is really important"`).
2. **Non-Restrictive Relative Clause Pruning:** Strip trailing `, which ...` / `, who ...` appositives when the main clause already contains $\ge 4$ content tokens and satisfies the query predicate (`"Last month Melanie got hurt and had to take a break from pottery"`).
3. **Initial Discourse-Lead Stripping:** Strip leading interjections/hedges (`"it's tough."`, `"BTW, recently"`, `"Thankfully,"`) when a following coordinated/main clause carries the query focus.

### 4.2 Falsifier
If syntactic core distillation removes an answer-bearing clause (e.g., when the `which`-clause itself carries the answer) and reduces Cat 4 exact match or F1, the pruning rule is falsified.
