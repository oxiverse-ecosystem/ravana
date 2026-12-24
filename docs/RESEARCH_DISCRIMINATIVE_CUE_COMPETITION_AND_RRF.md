# Research Gate: Discriminative Cue Competition, Dual-Route RRF, Selectional Slot Accumulation, and Temporal Event-Order Discrimination

> **Status:** Research Gate for LoCoMo Cycle 9 (`AGENTS.md` §2 compliant — written before code).

---

## 1. Dual-Route Hippocampal–Prefrontal Reciprocal Rank Fusion & QUD Anaphor Continuity

### Cognitive Neuroscience Mechanism
Human episodic retrieval recruits two interacting routes (Preston & Eichenbaum 2013, *Current Biology*, 23(17):R764–R773; Kumaran & McClelland 2012, *Trends in Cognitive Sciences*, 16(12):557–566):
1. **Sparse Pattern-Completion Route (CA3 / Lexical-Frame Cueing):** Fast, high-precision matching on rare entities, proper nouns, and explicit syntactic `(verb, argument)` frames. However, when multiple episodes share a high-frequency topic noun (e.g., *adoption*, *accident*, *pottery*, *art*), sparse lexical matching exhibits **fan-effect interference** (Anderson 1974, *Cognitive Psychology*, 6(4):451–474), ranking a topically related distractor above the target episode even when the distractor misses the question's main predicate.
2. **Dense Semantic & Discourse-Continuity Route (mPFC / Sentence-Level & QUD Adjacency):** Evaluates sentence-level semantic alignment across both utterance clauses and visual-episodic captions (Paivio 1986 *Mental Representations*), and preserves **Question Under Discussion (QUD) continuity** across adjacent turns (Roberts 2012, *Semantics & Pragmatics*) so an answer turn (`"They were scared but we reassured them..."` or `"It taught me self-acceptance..."`) inherits the topic/entity of its immediately preceding prompt or mention (`"How did they handle the accident?"`, `"Becoming Nicole"`).

### Why Hard-Threshold Gating Fails
Gating dense sentence retrieval behind `scored[0][0] < 8.0` is biologically implausible: fan-effect distractors routinely accumulate sparse scores of `10–18` from repeated topic nouns, silencing the dense route completely. Conversely, replacing sparse retrieval unconditionally with raw sentence cosine loses rare lexical/entity specificity (e.g., `"trans people"` in `D4:13` vs. generic `"counseling and mental health"`).

### Computation (Equations)
For each candidate turn $r$ in the owner-filtered pool, let:
- $r_{\text{lex}}(r) \in \{1, 2, \dots\}$ be its rank in the sparse Stage-1 `scored` list,
- $r_{\text{dense}}(r) \in \{1, 2, \dots\}$ be its rank in sentence-level MiniLM cosine similarity (searching both utterance clauses and `caption` clauses),
- $\mathbb{1}_{\text{qud}}(r) \in \{0, 1\}$ indicate whether $r$ is an immediate response to a high-scoring preceding turn (QUD adjacency),
- $\text{m}_{\text{lex}} = s_1 - s_2$ be the Stage-1 sparse margin between rank 1 and rank 2.

When Stage-1 sparse evidence is non-decisive ($\text{m}_{\text{lex}} < \tau_{\text{margin}}$ OR top-1 sparse candidate misses a non-generic query frame cue $\mathcal{F}_q$ that a dense top-$K$ sentence covers), compute **Reciprocal Rank Fusion (RRF)** (Cormack et al. 2009, *SIGIR*):
$$
\text{RRF}(r) = \frac{1}{k + r_{\text{lex}}(r)} + \alpha \cdot \frac{1}{k + r_{\text{dense}}(r)} + \beta \cdot \mathbb{1}_{\text{qud}}(r) \cdot \max_j \text{sim}(q, r_{\text{prev}})
$$
with $k = 60$, $\alpha = 1.2$, $\beta = 0.015$, subject to the **entity-anchor guard**: if rank-1 sparse contains a rare proper noun or target-group cue from $q$ absent in the dense winner, sparse rank-1 is retained.

Within the winning turn, **clause-level focus selection** ranks each candidate sentence (including `caption` when the question probes visual/sign content) by combined dense similarity to $q$ and predicate-argument overlap, rather than defaulting to the first sentence that contains a topic noun.

### Falsifier
- **Prediction:** Removing the `< 8.0` hard gate in favor of margin/frame-gated RRF + caption-inclusive `sentence_pool_search` + QUD-adjacency boost will recover Stage-1 fan-effect misses (`q89`, `q101`, `q106`, `q109`, `q114`, `q134`, `q135`, `q137`, `q144`, `q145`, `q147`, `q148`, `q150`) **without** regressing `q97` or other entity-anchored Cat 4 passes.
- **Falsifier:** If `q97` or previously passing Cat 4 questions drop in exact/F1, or if RRF promotes off-speaker turns, the entity-anchor guard or RRF weighting is falsified.

---

## 2. Contrastive Feature Diagnosticity & Cue Competition in Constructive Simulation

### Cognitive Science Mechanism
When choosing between two contrastive alternatives $A$ and $B$ (e.g., *"national park"* vs. *"theme park"*), **Tversky's Contrast Model of Similarity** (Tversky 1977, *Psychological Review*, 84(4):327–352) and **Rescorla–Wagner Cue Competition** (Rescorla & Wagner 1972, *Classical Conditioning II*) establish that **shared features** ($A \cap B$, such as the shared head noun *"park"*) have zero diagnostic weight and are discounted, while **distinctive features** ($A \setminus B$ vs. $B \setminus A$, such as *"national"* vs. *"theme"*) govern the choice against the person's episodic preferences.

Similarly, in **spontaneous trait inference** (Uleman et al. 2008, *Annual Review of Psychology*, 59:329–360), partner-directed evaluations encode traits not only as predicate adjectives (*"you're so thoughtful"*), but also as **nominalized attributes** (*"your drive to help"* $\to$ *driven*) and **copular gerunds** (*"being real"* $\to$ *authentic*).

### Computation
1. **Shared-Head Cancellation for Option Preference:**
   Given options $A, B$ with token sets $T_A, T_B$, let $T_{\text{shared}} = T_A \cap T_B$. If $T_{\text{shared}} \neq \emptyset$ and both $T_A \setminus T_{\text{shared}}$ and $T_B \setminus T_{\text{shared}}$ are non-empty, form the distinctive cue phrases $A' = T_A \setminus T_{\text{shared}}$ and $B' = T_B \setminus T_{\text{shared}}$.
   Score each option against the speaker's affective/habitual episodes using both:
   - GloVe semantic projection of $A'$ vs. $B'$ onto the speaker's top-affirmed nouns/activities (`camping`, `nature`, `hiking`, `mountains`, `forest`, `outdoors`, ...), and
   - MiniLM contrastive score on $(A', B')$ with shared-head noise attenuated.
2. **Morphological & GloVe Trait Projection:**
   In `induce_partner_traits`, map nominalized partner praise (`your <NOUN>`) and copular gerunds (`being <ADJ>`) to canonical trait adjectives via morphological derivation (`drive` $\to$ `driven`, `passion` $\to$ `passionate`) and GloVe cosine projection onto the trait-adjective vocabulary (`real` $\to$ `authentic`).

### Falsifier
- **Prediction:** Cancelling shared head nouns resolves `q43` (*national park* over *theme park*) without hardcoding either phrase, and trait projection recovers `driven` and `authentic` in `q70`.
- **Falsifier:** If shared-head cancellation breaks non-shared `m_or` questions (`q12`, `q17`, etc.) or produces false traits not grounded in partner utterances, the mechanism is falsified.

---

## 3. Selectional-Restriction Slot Accumulation (REMERGE + Jackendoff 1990)

### Psycholinguistic Mechanism
**Jackendoff (1990, *Semantic Structures*, MIT Press)** shows that verbs impose **selectional restrictions** on their thematic arguments:
- `play` as musical performance selects instruments (`clarinet`, `violin`, `piano`, `guitar`), not generic nouns (`song`, `games`, `role`).
- `see` / `listen` as concert/artist attendance selects person/band entities, not book titles (`Charlotte's Web`) mentioned in reading contexts.
- `paint` / `draw` selects visual subjects, including **compound modifiers** (`horse` in `"horse painting"`, `sunset`, `sunrise`).

### Computation
In `remerge_integrator.py` and `participant_recall.py`:
1. Filter extracted predicate values against the question's semantic category (instrument vs. non-instrument via GloVe prototype / selectional check; musical artist vs. book/literary work; exclusion of hypernyms/products of excluded terms via GloVe similarity $\ge 0.48$, e.g., `cup` / `clay` when excluding `pottery`).
2. Lower the multi-episode recall floor from `0.48 * best_s` to `0.32 * best_s` and raise `_set_cap` from `5` to `8` when `is_multi_episode_query` is true, so earlier-session episodes (`D2:5` *violin*, `D1:18` *swimming*, `D13:8` *horse*) are not truncated.

### Falsifier
- **Prediction:** Improves Cat 1 recall (`q16`, `q24`, `q52`, `q61`, `q62`) and fixes `q112` (`besides pottery` $\to$ `painting`, rejecting `cup`) without adding spurious false-positive items.

---

## 4. Episodic Event-Order Discrimination & Temporal Anchor Inheritance (Friedman 1993)

### Cognitive Neuroscience Mechanism
**Friedman (1993, *Psychological Bulletin*, 113(1):44–66)** distinguishes **location-in-time** (anchor date) from **action/event specificity**: when two episodes share an overarching goal (e.g., *applying* to adoption agencies in August vs. *passing* adoption interviews in October), verb-level action match (*applied* $\leftrightarrow$ *applied*) must strictly outrank generic topic-noun overlap (*adoption agency*).
Furthermore, relative temporal descriptions (*"last week"*, *"this week"*) reside on the episodic transcript record (`sdt`); if the temporal answer is retrieved via `hippocampal_buffer.facts` (where `sdt` may be unpopulated), **episodic-record anchor inheritance** must match by `(speaker, session/date, stem overlap)` even when `best.event_date` is formatted differently from `rec["event_date"]`.

### Falsifier
- **Prediction:** Fixes `q54` (`applied to adoption agencies` $\to$ August 23 instead of October 20) and restores `"the week before ..."` phrasing on `q34` and `q58` without regressing any passing Cat 2 case.
