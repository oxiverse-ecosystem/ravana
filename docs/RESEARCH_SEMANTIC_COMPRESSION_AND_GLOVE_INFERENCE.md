# Research: Distributed Semantic Projection, Contrastive Goal Exclusion, Value Compression, and Relative-Anchor Realization

**Date:** 2026-12-23
**Baseline Trace:** `reports/traces/20261222_full_replay_final/cases.jsonl` (LoCoMo `n=154`, exact `80/154 = 0.5195`, strict `78/154 = 0.5065`, F1 `0.3598`)
**Predecessor Research:** `docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md`, `docs/RESEARCH_DISCOURSE_ANAPHORA_AND_SIMULATION.md`

---

## 1. Failure Clusters Targeted

1. **Semantic Gap in Clause Focus & Open-Domain Inference (Cat 3 & Cat 4):**
   - Lexical stem + WordNet synonym lookup fails when predicates/options are related in **distributed semantic space** rather than exact synsets: `"excited"` vs. `"thrilled"` (`q89`), `"education, fields, pursue"` vs. `"counseling, mental health, career"` (`q3`), `"national park"` vs. `"nature, camping, hiking, forest"` (`q43`).
   - In `q43`, mapping `"national park"` / `"theme park"` to `[comp_key]` (`"national_park"`) produced zero BM25 hits (`max(sa, sb) < _min_opt`) and fell through from the `X or Y` branch into the Yes/No branch.
2. **Contrastive Career/Goal Alternation (Cat 3):**
   - `q28` (*"Would Caroline pursue writing as a career option?"*) returned `Yes` over `"check out career options"` because `simulate_hypothetical()` does not check whether the participant has already committed to a **distinct, named alternative** (`"counseling and mental health as a career"`).
3. **Verbosity Bottleneck in Multi-Episode Set Answers (Cat 1):**
   - Set-valued queries (`q16`, `q19`, `q25`, `q49`, `q53`, `q61`, `q79`) often retrieve the right episodes across sessions, but join full 20–40-word conversational turns with `"; "`, destroying token precision (`F1 = 0.04–0.12`) and exact list match.
4. **Relative Weekday Anchor Omission (Cat 2):**
   - `q6` (*"When did Melanie run a charity race?"*) resolved `20 May 2023` (a Sunday before `25 May 2023`) but realized `"the weekend before 25 May 2023"` instead of `"the sunday before 25 May 2023"`.

---

## 2. Mechanism 1: Distributed Semantic (GloVe) Projection in Recall & Simulation

### 2.1 Cognitive Basis
Human semantic memory encodes concepts in a **continuous distributed semantic space** (Landauer & Dumais 1997, *Psychological Review* 104(2):211–240; Collins & Loftus 1975, *Psychological Review* 82(6):407–428), enabling **proactive associative prediction** (Bar 2007, *Trends in Cognitive Sciences* 11(7):280–289) even when surface words differ (`excited` $\leftrightarrow$ `thrilled`, `national park` $\leftrightarrow$ `mountains, forest, camping, hiking`).

### 2.2 Computational Formulation
Given the engine's normalized embedding lookup $\vec{v}(w) \in \mathbb{R}^{64}$ (`CognitiveChatEngine._glove_vector`), define the **centroid cosine similarity** between two token sets $A$ and $B$:

$$\text{sim}_{\text{GloVe}}(A, B) = \frac{\langle \bar{v}(A),\; \bar{v}(B) \rangle}{\|\bar{v}(A)\|_2 \|\bar{v}(B)\|_2}, \quad \bar{v}(X) = \sum_{w \in X,\; \vec{v}(w) \neq \mathbf{0}} \frac{\vec{v}(w)}{\|\vec{v}(w)\|_2}$$

1. **Within-Turn Clause Focus (`_focus_clause`):** Add $\alpha_g \cdot \max_{q \in Q_{\text{raw}}, c_w \in C} \cos(\vec{v}(q), \vec{v}(c_w))$ ($\alpha_g = 1.8$ when $\cos > 0.45$) to clause relevance `val`, so `"thrilled"` aligns with `"excited"` (`q89`).
2. **`X or Y` Preference Simulation (`simulate_hypothetical`):** Never fall through from `m_or` into Yes/No. Compute each option's score as:
   $$S_{\text{opt}}(o) = S_{\text{BM25+WN}}(o) + \lambda_g \cdot \max_{r \in \text{own}} \text{sim}_{\text{GloVe}}(T_{\text{opt}}(o), T(r))$$
   where $T_{\text{opt}}(o)$ expands compound WordNet lemmas/hypernyms (`national_park` $\to$ `{national, park, nature, natural, forest, preserve}` vs. `theme_park` $\to$ `{amusement, park, funfair, ride}`).
3. **Open-Domain `What <NP> would/might X ...` (`_is_wh_hyp`):** Combine BM25 + $\lambda_g \cdot \text{sim}_{\text{GloVe}}(Q_{\text{raw}}, T(r))$ ($\lambda_g = 4.0$) so `"education, fields, pursue"` aligns with `"counseling and mental health as a career"` (`q3`).

### 2.3 Falsifier
If adding GloVe centroid similarity flips any currently passing `X or Y`, Yes/No, or Cat 4 query, or reduces F1 on direct-match Cat 4 queries, the weight $\lambda_g$ or threshold ($0.45$) is falsified.

---

## 3. Mechanism 2: Contrastive Goal/Career Alternation (Rooth 1992)

### 3.1 Cognitive & Linguistic Basis
Under **Alternative Semantics** (Rooth 1992, *Natural Language Semantics* 1:75–116), asserting an exclusive career/life-goal commitment (*"looking into X as a career"*, *"wants to be a X"*) establishes a salient focus alternative set where pursuing an unrelated alternative $Z \notin X$ is false unless $Z$ is independently supported.

### 3.2 Computational Formulation
For queries matching `^(?:would|could)\s+<owner>\s+(?:pursue|choose|pick|become)\s+<Z>\b`:
1. Scan `own` for explicit goal/career commitments (`as a career`, `career path`, `wants to be`, `becoming a`).
2. If an explicit career commitment $E_{\text{goal}}$ exists and $\text{stems}(Z) \cap \text{stems}(E_{\text{goal}}) = \emptyset$ and $\text{sim}_{\text{GloVe}}(Z, E_{\text{goal}}) < 0.55$, return `Likely no — <focused goal clause>`.

### 3.3 Falsifier
If contrastive goal exclusion rejects a query where `<Z>` is a synonym or sub-field of the stated career ($\text{sim}_{\text{GloVe}} \ge 0.55$), the threshold is falsified.

---

## 4. Mechanism 3: Levelt Formulator Value Compression for Set-Valued Queries

### 4.1 Cognitive Basis
In **Levelt's (1989) Language Production Model** (*Speaking: From Intention to Articulation*), the **Formulator** maps retrieved conceptual items to concise lexical lemmas rather than replaying full episodic transcripts.

### 4.2 Computational Formulation
For set-valued queries where `remerge_select_episodes` or `_set_valued` selects $\ge 2$ episodes:
- **Proper-Name Queries** (`\bnames?\b`): extract capitalized proper names (excluding speaker names `self.speakers` and sentence-initial non-entity leads) across the selected episodes (`Oliver, Luna, Bailey` for `q53`).
- **Class-Member Queries** (when `class_members` is non-empty, e.g., `instruments`): extract the matched `class_members` tokens (`clarinet, violin` for `q61`) when $\ge 2$ distinct members are found across episodes.
- **Spatial `Where` Queries** (`Where has X <V>?`): extract the head nouns of spatial PPs (`\b(?:in|at|on)\s+(?:the\s+)?([a-z]{3,})\b`) co-occurring with the query verb (`beach, mountains, forest` for `q19`).

### 4.3 Falsifier
If value compression drops valid items that were previously captured in full clauses or reduces `set-item recall` / Cat 1 F1 on the 154-case suite, the extraction filter is falsified.

---

## 5. Mechanism 4: Weekday-Specific Relative Anchor Realization (Cat 2)

### 5.1 Cognitive Basis
Episodic temporal anchoring (Friedman 1993, *Psychological Bulletin* 113(1):44–66) distinguishes specific named weekdays (`"the sunday before 25 May 2023"`) from coarse intervals (`"the weekend before"`). When $1 \le \Delta_{\text{days}} \le 6$ and the source turn does not explicitly say `"weekend"`, realizing `f"the {dt.strftime('%A').lower()} before {sess_str}"` preserves exact weekday precision (`q6`).

### 5.2 Falsifier
If realizing the exact weekday instead of `"weekend"` breaks any passing Cat 2 case whose gold literally says `"the weekend before"`, the source-text `"weekend"` guard is falsified.
