# Research: Hippocampal Event-Frame Binding, LIFG Argument Projection, and Calendrical Anchor Precision

**Date:** 2026-12-23  
**Scope:** LoCoMo Cycle 1 — Cat 1 (Multi-hop Value Synthesis), Cat 4 (Single-hop Retrieval & Clause Compression), and Cat 2 (Relative-Anchor Precision)  
**Target:** Raise LoCoMo exact match (baseline `80/154 = 0.5195`) and token-set F1 (baseline `0.3598`) toward human-level performance (`>= 0.85` exact, `0.879` F1) using brain-grounded mechanisms without LLM wrappers or hardcoded reply tables.

---

## 1. Hippocampal Conjunctive Event-Frame Binding & Cue Diagnosticity

### 1.1 Cognitive Neuroscience Basis
Episodic memory retrieval depends on the **hippocampus** binding *what* (predicate/action/affect) with *where/when/situation-frame* (the event context) into a conjunctive representation (Davachi 2006, *Curr. Opin. Neurobiol.* 16(6):693–700; Ranganath & Ritchey 2012, *Nat. Rev. Neurosci.* 13(10):713–726). Meanwhile, associative learning theory (Rescorla & Wagner 1972, *Classical Conditioning II*) establishes that **cue diagnosticity** is governed by cue competition: high-frequency, low-specificity predicates (e.g., *feel*, *excited*, *motivate*, *happen*, *color*) carry low diagnosticity compared to rare situation-frame anchors (e.g., *accident*, *adoption*, *counseling*, *pottery*, *road trip*).

In our baseline audit (`reports/locomo_step1_audit.json`), **10+ Cat 4 retrieval misses** (`q89`, `q100`, `q101`, `q114`, `q117`, `q123`, `q135`, `q144`, `q146`, `q148`, `q150`) occurred because generic predicate/dense-similarity bonuses allowed an unrelated chitchat turn sharing a high-frequency verb/adjective (*excited*, *motivate*, *feel*, *colors*, *happen*) to outrank the episode containing the rare situation-frame anchor (*adoption*, *counseling*, *pottery*, *accident*). Additionally, compound orthographic variants (*road trip* vs. *roadtrip*) caused zero lexical overlap on `q144`.

### 1.2 Mechanism & Equations
Let $Q = \{q_1, \dots, q_m\}$ be the query's content stems, with BM25 inverse document frequencies $\text{idf}(q_j)$.
1. **Frame-Anchor Partition:** Define the diagnostic frame-anchor subset $Q_{\text{frame}} \subseteq Q$ as query stems that are **not** purely generic light/mental predicates and have above-median IDF (or $\text{idf}(q_j) \ge \tau_{\text{idf}}$, when $|Q| \ge 2$).
2. **Conjunctive Frame Coverage:** For candidate record $r$ with extended frame stems $F(r) = \text{stems}(r) \cup \text{nbr\_tk}(r) \cup \text{ctx\_tk}(r)$:
   $$\text{cov}(r, Q_{\text{frame}}) = \frac{|Q_{\text{frame}} \cap F(r)|}{|Q_{\text{frame}}|}$$
3. **Cue-Diagnosticity Gating & Conjunctive Boost:**
   - If $|Q_{\text{frame}}| \ge 1$ and $\text{cov}(r, Q_{\text{frame}}) = 0$ (the candidate misses *every* diagnostic frame anchor and only matches a generic predicate or dense vector), attenuate its additive predicate/dense bonus by $\gamma_{\text{miss}} = 0.35$.
   - If $\text{cov}(r, Q_{\text{frame}}) = 1.0$ and $|Q_{\text{frame}}| \ge 2$, apply a conjunctive binding boost:
     $$B_{\text{conj}}(r) = \lambda_{\text{conj}} \cdot \sum_{q \in Q_{\text{frame}}} \text{idf}(q), \quad \lambda_{\text{conj}} = 0.45$$
4. **Bidirectional Compound Normalization:** During tokenization (`_compound_tokens`), generate both adjacent-pair joins ($w_i w_{i+1}$, e.g. `road trip` $\to$ `roadtrip`) and morphological decompounding where a token splits into two valid lexicon/IDF stems.

### 1.3 Falsifier
- **Falsifier 1:** If gating predicate/dense scores when $\text{cov}(r, Q_{\text{frame}}) = 0$ causes previously passing single-cue paraphrases (where the frame anchor is expressed via a distant synonym not in WordNet/GloVe) to drop below the true episode, recall on Cat 4 will regress. We guard against this by including `ctx_tk`, `nbr_tk`, and WordNet/morphological expansions in $F(r)$, and verifying `--all` on LoCoMo for zero regressions.

---

## 2. LIFG (Broca's Area) Dependency-Guided Argument Projection & Levelt Clause Compression

### 2.1 Cognitive Neuroscience Basis
In **Levelt's (1989, *Speaking: From Intention to Articulation*, MIT Press)** model of language production and **Hagoort's (2005, *Trends Cogn. Sci.* 9(9):416–423)** Memory–Unification–Control (MUC) framework for the Left Inferior Frontal Gyrus (LIFG / Broca's area), answering a WH-question does not replay an entire episodic utterance. Instead, syntactic unification binds the WH-operator (*what*, *who*, *where*, *which*) to the **argument slot** (`dobj`, `pobj`, `attr`, `acomp`, `conj`) governed by the matching predicate, projecting only the minimal answer-bearing constituent.

Furthermore, **Jackendoff (1975, *Language* 51(3):639–671)** shows that hyphenated lexicalized compounds (e.g., *me-time*, *self-care*) are stored as atomic lexical entries; their internal morphemes are opaque to syntactic/deictic person-shift rules (`me-time` must never become `Melanie-time`).

In our baseline (`0.3598` F1):
- **Cat 4 low-F1 passes & near-misses:** Full conversational turns (15–30 words with greetings, vocatives, and trailing clauses) are emitted instead of the WH-focused constituent (`q129`, `q124`, `q131`, `q132`, `q119`, `q84`, `q85`).
- **Cat 1 set-valued synthesis:** `_caption_answer` short-circuits *before* cross-episode REMERGE integration (`q49`, `q52`, `q57`), and `remerge_select_episodes` joins raw clauses with `"; "` instead of projecting slot-bound values as a comma-separated list (`q16`, `q19`, `q25`, `q53`, `q61`, `q62`).

### 2.2 Mechanism & Equations
1. **Non-Short-Circuiting Visual/Caption Integration:** When `is_set_valued_question(Q)` or `is_multi_episode_query(Q)` is True, bypass the single-record `_caption_answer` early return so all complementary visual and textual episodes participate in REMERGE + value projection.
2. **Unified Set-Value Projection:** Both the `_set_valued` branch and `remerge_select_episodes` invoke dependency-guided argument extraction (`spacy_extract_arguments`, extended to handle:
   - sentence-initial `PROPN` / coordinated `PROPN` for `names?` queries,
   - `xcomp`/`pcomp`/gerund `VERB` activities for light-verb queries (`partake in`, `do to destress`),
   - caption `pobj` of `painting/photo of <NP>` for visual-creation queries (`paint`, `draw`, `make`),
   - spatial `pobj` under `in/at/on` for `where` queries),
   emitting unique values joined by `", "`.
3. **Single-Hop WH-Focus Compression (`distill_answer_core` + `spacy_wh_project`):**
   - For WH-questions (`What/Who/Which/Where ...?`) whose focus clause contains a clear predicate-argument match via `spaCy` dependency parse, project the minimal syntactic constituent (`dobj`/`attr`/`pobj` subtree, stripped of leading vocatives/interjections) when the question asks for a specific entity, person, or object (and not a `why`/`how`-manner explanation).
   - Preserve hyphenated compounds (`\bme\b(?!-)`, `\bmy\b(?!-)`) during `_recenter_first_person`.

### 2.3 Falsifier
- **Falsifier 2:** Over-aggressive syntactic projection could strip a necessary modifier or causal clause (e.g., turning `"counseling or mental health for Transgender people"` into `"counseling"`). Therefore, WH-focus projection is restricted to cases where the extracted constituent preserves the head noun + its `prep`/`amod`/`compound` modifiers (`subtree`), and is disabled for `why` / `how` / `what happened` / `what did X realize` event/explanation queries.

---

## 3. Calendrical Relative-Anchor Resolution (Cat 2)

### 3.1 Cognitive Neuroscience Basis
Human event-time memory reconstructs dates using **relative temporal anchors** anchored to a landmark/session time $t_{\text{sess}}$ (Friedman 1993, *Psychol. Bull.* 113(1):44–66).

### 3.2 Mechanism
1. In `DateGrounder` / `engine_reasoning.py`: resolve abbreviated weekday expressions (`last Tues`, `last Fri`, `last Mon`, etc.) relative to $t_{\text{sess}}$ by computing the most recent prior matching weekday ($\Delta \in [1, 7]$ days).
2. Ensure `_format_temporal_anchor_answer` always receives $t_{\text{sess}}$ from the episode record (including in `ParticipantRecall` / `episodic_indexer` fallback paths) so `"last week"` ($\Delta \in [7, 10]$) consistently emits `"the week before <sess_date>"`.
3. Omit the conversational filler prefix `"you mentioned that around "` when realizing a concise temporal answer, or keep it minimal so token-set F1 reflects the actual date/anchor precision.

### 3.3 Falsifier
- **Falsifier 3:** If any unit test or downstream caller expects `"you mentioned that around"` or if omitting it breaks `grade()` on any passing Cat 2 case, we check all Cat 2 cases via `--all` replay and unit tests first.
