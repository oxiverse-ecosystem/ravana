# Research: Intra-Session Temporal Context, Discourse Anaphora, Multimodal Gating, and Somatic/Prospective Simulation

**Date:** 2026-12-22
**Target Benchmark:** LoCoMo (`n=154`; baseline trace `reports/traces/20261221T185916Z_locomo_d9778126`, failed-query replay `reports/traces/20261222_failed_replay_cat1_guarded`)
**Predecessor Research:** `docs/RESEARCH_EPISODIC_INTEGRATION_AND_SIMULATION.md`

---

## 1. Remaining Failure Clusters After Initial REMERGE / QUD / Causal-ToM Wiring

Inspecting all 73 remaining exact-match misses in `reports/traces/20261222_failed_replay_cat1_guarded/cases.jsonl` against `data/benchmarks/locomo/locomo10.json` reveals five distinct structural gaps:

1. **Intra-Session Temporal Context & Anaphoric Binding (Cat 4):**
   - Queries whose target episode uses a bare discourse anaphor (`"This has been great for my mental health"` in D7:24 referring to `"running"` in D7:21; `"Yup, we just did it yesterday!"` in D18:17 referring to `"nature walk / hike"` in the preceding turns; `"I chose them 'cause..."` in D2:12 referring to `"adoption agency"` in D2:10).
   - `ParticipantRecall.why_answer()` ignores session context completely, and `ParticipantRecall.answer()` only inspects `ctx_tk` for immediate (`t-1`) turns, missing 2–3-turn intra-session context drift (`q109`) and failing to resolve bare anaphors (`it`, `this`) in the returned clause (`q152`, `q88`).
2. **Within-Turn Clause Focus & Multimodal Caption Gating (Cat 4 & Cat 1):**
   - Interjection/greeting prefixes (`"Thanks!"` before `"They were scared..."` in D18:7) block `_initial_pronominal_center()`, causing `q147` to still return `"They're tough kids."`.
   - `_caption_answer()` fires without checking whether the question's wh-head noun is actually depicted (`RAVANA_CAPTION_HEAD` defaulted to `"0"`), causing `q135` (*"What advice..."*) and `q53` (*"What are Melanie's pets' names?"*) to return raw image captions (`"a sign with a picture of a guinea pig"`, `"a black dog laying in the grass"`).
   - In `_focus_clause()`, lexical stem matching misses synonymic affective/predicative alignment (`"excited"` vs `"thrilled"` in `q89`).
3. **Count Routing & Unified REMERGE Set Synthesis (Cat 1):**
   - `engine.py` defers all `how many` queries to temporal recall, causing non-temporal entity-count queries (`"How many children does Melanie have?"`, `q76`) to fall through to `definition_response`.
   - `ParticipantRecall.answer()`'s `_set_valued` branch returns early before `remerge_select_episodes()` runs, caps at 3 episodes (`RAVANA_SET_CAP=3`), and joins full multi-sentence turns with `"; "` rather than extracting concise predicate/value spans across up to 6 diverse sessions (`q16`, `q19`, `q20`, `q24`, `q39`, `q61`).
4. **Somatic Markers, Prospective Goal Conflict, & Schema Affordances (Cat 3):**
   - Non-yes/no hypotheticals (`"What fields would Caroline be likely to pursue..."` `q3`, `"What would Caroline's political leaning..."` `q51`, `"What personality traits..."` `q70`) bypass `simulate_hypothetical()`.
   - Future-action simulation (`"Would Melanie go on another roadtrip soon?"` `q78`) lacks **affective valence / somatic marker** evaluation (`accident`, `scary`).
   - Relocation/life-change simulation (`"Would Caroline want to move back to her home country soon?"` `q82`) lacks **prospective goal-plan conflict** detection (active adoption commitment).
   - Contrastive `X or Y` simulation (`q43`) and membership vs. ally distinction (`q31`) lack distributed semantic/hypernym affordance projection and supportive-stance vs. self-identity separation.
5. **Orthographic Noise & Relative Temporal Anchors (Cat 2):**
   - Minor query typos (`"fesetival"` in `q50`) break exact stem lookup, and relative-to-session phrases (`"the week before <session_date>"` in `q34`, `q58`) are omitted when only the resolved calendar date is emitted.

---

## 2. Mechanism A: Hippocampal Temporal Context Model (TCM) & Discourse Anaphora Resolution

### 2.1 Cognitive Neuroscience & Psycholinguistic Basis
- **Temporal Context Model (TCM; Howard & Kahana 2002, *Journal of Mathematical Psychology* 46(3):269–299):** Episodic memory binds each event $r_t$ to a slowly drifting context state $\mathbf{t}_t$ that decays exponentially over preceding items and resets at event boundaries (**Event Segmentation Theory**, Zacks et al. 2007, *Psychological Bulletin* 133(2):273–293).
- **Centering Theory & Anaphor Resolution (Grosz, Joshi & Weinstein 1995, *Computational Linguistics* 21(2):203–225; Garrod & Sanford 1994, *Handbook of Psycholinguistics*):** Pronominal/demonstrative expressions (`this`, `that`, `it`, `they`, `them`) in a focal clause bind to the highest-ranked forward-looking center ($C_f$) from the immediately preceding turns of the same discourse segment.

### 2.2 Computational Formulation
For any record $r_t$ in session $s_t$, define the **intra-session decaying context score** for query stems $Q$ over lookback window $\Delta \in \{1, \dots, W\}$ ($W = 4$, same session $s_{t-\Delta} = s_t$):

$$S_{\text{TCM}}(r_t \mid Q) = \sum_{\Delta=1}^{W} \rho^{\Delta} \sum_{w \in (Q \cup Q_{\text{exp}}) \cap T(r_{t-\Delta})} \text{IDF}(w), \quad \rho = 0.60$$

When $r_t$ contains an unresolved discourse anaphor ($\text{anaphor}(r_t) = 1$, e.g. `\b(this|that|it|they|them)\b`), $S_{\text{TCM}}(r_t \mid Q)$ contributes to both `answer()` and `why_answer()` retrieval so anaphoric answers (`"This has been great for my mental health"`, `"I chose them 'cause..."`) are retrieved alongside their antecedent context.

At **answer realization** time, if the winning focused clause $c$ contains a bare object/subject anaphor (`did it`, `do it`, `this has been`, `chose them`) and lacks the query's specific target NP, resolve the anaphor by extracting the salient non-stopword, non-interrogative NP/VP antecedent from $r_{t-1}, \dots, r_{t-2}$ in the same session and binding it into the returned answer.

### 2.3 Falsifier
If intra-session TCM bridging ($\rho = 0.60, W = 4$) promotes off-topic turns from earlier in a session above direct-match turns, reducing Cat 4 exact match or F1 on non-anaphoric queries, or if anaphor binding injects unrelated NPs into already-complete clauses, the mechanism is falsified.

---

## 3. Mechanism B: Discourse-Lead Stripping, Multimodal Head Gating, & Semantic Clause Alignment

### 3.1 Cognitive & Psycholinguistic Basis
- **Illocutionary vs. Propositional Layering (Levinson 1983, *Pragmatics*; Schegloff 2007):** Interactional greetings and thanks (`"Thanks!"`, `"Hey Caroline,"`) are external to the propositional clause's grammatical subject center. Stripping discourse leads prior to centering checks exposes the true subject center (`They` in `"Thanks! They were scared..."`).
- **Dual-Coding & Visual-Query Gating (Paivio 1991, *Canadian Journal of Psychology* 45(3):255–287; Zwaan & Radvansky 1998):** Perceptual image captions (`[image: ...]`) are bound to episodic traces, but caption-only readout must be gated by **wh-head alignment**: a caption answers a question only when the queried entity/head noun is depicted or explicitly visual (`picture`, `photo`, `painting`, `sign`, `say/read`), preventing captions from hijacking abstract queries (`advice`, `names`).
- **Distributional Predicate Alignment (Rodd et al. 2004; Landauer & Dumais 1997):** Within-turn clause scoring uses both WordNet synset expansion and distributed lexical similarity (`q_exp_stems` + morphological forms) so affective/predicative synonyms (`excited` $\leftrightarrow$ `thrilled`) align the correct sentence within a multi-sentence turn.

### 3.2 Falsifier
If enabling wh-head caption gating (`RAVANA_CAPTION_HEAD` default-on) drops accuracy on genuine visual-caption questions, or if stripping discourse leads before centering alters non-manner `how`-questions, the gating rule is falsified.

---

## 4. Mechanism C: Entity-Count Routing & Unified REMERGE Multi-Episode Synthesis

### 4.1 Cognitive Neuroscience Basis
- **Numerical Magnitude vs. Temporal Duration Separation (Dehaene 1997, *The Number Sense*):** `How many <plural-NP>` without a temporal unit (`children`, `pets`, `books`) queries **set cardinality** over episodic memory, distinct from temporal duration (`how many years/days`).
- **REMERGE + Session IOR (Kumaran & McClelland 2012, *Psychological Review* 119(3):573–616; Klein 2000, *TICS*):** Multi-episode queries must not return early on a rigid 3-item cap or a high $0.55 \cdot S_{\text{seed}}$ threshold before recurrent cross-session spreading runs. Instead, REMERGE selects up to $K \le 6$ session-diverse episodes above $\tau_{\text{floor}} = 0.35 \cdot S_{\text{seed}}$ (with IOR $\alpha_{\text{sess}} = 0.55$, $\alpha_{\text{lex}} = 0.40$).

### 4.2 Falsifier
If routing non-temporal `how many` to `ParticipantRecall` steals any temporal duration query, or if raising REMERGE $K$ to 6 with $\tau_{\text{floor}} = 0.35$ lowers Cat 1 F1 by pulling noisy sessions, the routing guard or floor is falsified.

---

## 5. Mechanism D: Somatic Marker, Prospective Goal-Conflict, & Schema Affordance Simulation

### 5.1 Cognitive Neuroscience Basis
- **Somatic Marker Hypothesis (Damasio 1994, *Descartes' Error*; Bechara et al. 1994, *Cognition* 50(1–3):7–15):** Simulating a repeated future action (*"Would X do Y again soon?"*) activates the **affective valence** $V(E_Y)$ of the most recent episode involving $Y$. Strong negative/aversive somatic markers (`accident`, `scary`, `hurt`, `bad`, `terrible`, `upset`) bias the vmPFC simulation toward avoidance (`Likely no`).
- **Prospective Memory & Goal-Plan Coherence (Einstein & McDaniel 2005, *Current Directions in Psychological Science* 14(6):286–291):** Simulating a major relocation/reversal (*"move back"*, *"quit"*) checks recent episodes for **active prospective commitments** (`adoption`, `interview`, `new job`, `building a family`). An active incompatible commitment produces `No` with the commitment as warrant.
- **Self-Identity vs. Supportive-Stance Distinction (Johnson 1993; Saxe & Kanwisher 2003):** For group-membership queries (*"Would X be considered a member of..."*), supportive/ally predicates (`support`, `love`, `ally`, `proud`) without first-person identity predicates (`am`, `my transition`, `as a <group>`) indicate allyship rather than membership (`Likely no`).
- **Distributed Schema Affordance Projection (Bar 2007, *Trends in Cognitive Sciences* 11(7):280–289):** For `X or Y` preference queries and `What <category> would X ...` queries, each option's semantic neighborhood (compound WordNet synsets + hypernyms + GloVe/distributional neighbors) is projected against the participant's full episodic profile so `"national park"` activates `{nature, camping, hiking, mountains, forest}` and `"education"` + `"fields"` activates `{counseling, psychology, mental health}` while suppressing `"fields"` in `"horseback riding through the fields"`.

### 5.2 Falsifier
If somatic-marker inhibition triggers on positive/neutral events, or if prospective-goal or membership-vs-ally checks invert any currently passing Cat 3 query, the valence/commitment thresholds are falsified.

---

## 6. Mechanism E: Orthographic Edit-Distance Tolerance & Relative-Anchor Co-Expression (Cat 2)

### 6.1 Cognitive Basis
- **Orthographic Neighborhood / Local Combination Detectors (Dehaene et al. 2005, *Trends in Cognitive Sciences* 9(7):335–341):** Query tokens of length $\ge 6$ with zero exact corpus hits fall back to bounded Damerau–Levenshtein distance ($\le 1$ edit) against corpus vocabulary (`fesetival` $\to$ `festival`).
- **Relative Temporal Anchoring (Friedman 1993, *Psychological Bulletin* 113(1):44–66):** When an episode's date is inferred from a relative expression (`"last week"`, `"yesterday"`) anchored to a session date $D_{\text{sess}}$, co-expressing the relative anchor phrase alongside the resolved calendar date preserves both absolute and relative temporal frames.

### 6.2 Falsifier
If bounded edit-distance ($\le 1$, length $\ge 6$, zero exact hits) introduces false-positive lexical matches on well-spelled queries, or if relative-anchor co-expression degrades strict/lenient Cat 2 accuracy, the mechanism is falsified.
