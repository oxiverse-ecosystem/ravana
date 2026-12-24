# Research: Episodic Integration, Discourse Adjacency, and Counterfactual / ToM Simulation

**Date:** 2026-12-22
**Baseline Trace:** `reports/traces/20261221T185916Z_locomo_d9778126` (LoCoMo `n=154`, exact `0.4935` [76/154], F1 `0.3311`; 78 failing queries)
**Target Subsystems:**
1. `ravana/src/ravana/chat/qud_resolver.py` — QUD Discourse Adjacency Resolution (Cat 4)
2. `ravana/src/ravana/chat/remerge_integrator.py` — REMERGE Recurrent Cross-Episode Integration with Session IOR (Cat 1)
3. `ravana/src/ravana/chat/causal_tom_simulator.py` — Counterfactual Causal Intervention, SMF/ToM Attribution, & Contextual Sense Disambiguation (Cat 3)

---

## 1. Baseline Failure Taxonomy (78 / 154 Misses)

Auditing `reports/traces/20261221T185916Z_locomo_d9778126/cases.jsonl` yields four failure clusters:

| Category | Failing / Total | Exact | Primary Cognitive Gap in RAVANA | Representative Misses |
|---|---:|---:|---|---|
| **Cat 4** (Single-hop / Discourse) | 36 / 70 | 0.4857 | Echoing interlocutor prompt turns outrank the target participant's adjacent answer turn; participant-scoped `why`-questions occasionally fall through to `memory_recall`. | `q84` ("How does Melanie prioritize self-care?"), `q87` ("Why did Caroline choose the adoption agency?") |
| **Cat 1** (Multi-hop) | 24 / 32 | 0.2500 | Single-pass BM25 saturates on one salient session/episode (e.g., camping) instead of integrating complementary episodes across sessions. | `q15` ("What activities does Melanie partake in?"), `q18` ("Where has Melanie camped?"), `q24` ("What does Melanie do to destress?"), `q32` ("What LGBTQ+ events has Caroline participated in?") |
| **Cat 3** (Open-domain / Inference) | 11 / 13 | 0.1538 | `simulate_hypothetical()` uses bag-of-words overlap with (a) no counterfactual causal negation, (b) no 1st-vs-3rd-person source/ToM binding, and (c) no contextual polysemy disambiguation. | `q14` (counterfactual `if she hadn't...`), `q30` (3rd-person praise misattributed as self-membership), `q2` (`fields` in education matched to horseback-riding fields) |
| **Cat 2** (Temporal) | 7 / 37 | 0.8108 | Minor relative-date/duration edge cases (out of scope for this cycle; LongMemEval temporal is already 50/50 = 1.00). | — |

---

## 2. Mechanism 1: QUD Discourse Adjacency Resolution (Cat 4)

### 2.1 Cognitive & Psycholinguistic Basis
Human conversation is organized around **adjacency pairs** (Schegloff & Sacks 1973, *Semiotica*) and an implicit **Question Under Discussion (QUD)** stack (Roberts 2012, *Semantics and Pragmatics* 5(6):1–69). When Speaker A asks a question or echoes a topic prompt, Speaker B's immediately following turn is interpreted as an elliptical or direct resolution of A's QUD via **interactive alignment** (Garrod & Pickering 2004, *Trends in Cognitive Sciences* 8(1):8–11). Critically, the *prompt* turn often contains the highest lexical overlap with a later recall query (e.g., `"How do you prioritize self-care?"`), while the *answer* turn uses anaphora or novel content words without repeating the prompt's keywords.

### 2.2 Computational Formulation
Let $R = (r_0, r_1, \dots, r_{T-1})$ be the chronological sequence of dialogue records, where each record $r_t$ has speaker `owner` $o_t$, session index $s_t$, interrogative flag $q_t \in \{0, 1\}$, and base lexical/BM25 relevance score $S_0(r_t \mid Q)$ to user query $Q$ about target participant $o^*$.

A record $r_t$ is detected as an **interlocutor QUD prompt** for $o^*$ when:
1. $o_t \neq o^*$ (spoken by the *other* participant), and
2. $r_t$ is interrogative ($q_t = 1$ or ends with `?` or starts with a closed-class wh/aux interrogative) OR has high lexical echo with $Q$ ($\text{echo}(r_t, Q) \ge \tau_{\text{echo}}$).

When $r_t$ is a QUD prompt, activation propagates forward across the adjacency boundary to the next non-acknowledgment, non-question turn $r_{t + \Delta}$ ($\Delta \in \{1, 2\}$) in the same session ($s_{t+\Delta} = s_t$) spoken by the target participant ($o_{t+\Delta} = o^*$):

$$S_{\text{QUD}}(r_{t+\Delta} \mid Q) = S_0(r_{t+\Delta} \mid Q) + \lambda_{\text{QUD}} \cdot \gamma^{\Delta - 1} \cdot S_0(r_t \mid Q)$$

where $\lambda_{\text{QUD}} \in (0, 1]$ is the adjacency transfer gain (default $0.85$) and $\gamma \in (0, 1)$ is the turn-distance decay (default $0.75$). Simultaneously, the echoing prompt turn $r_t$ itself is suppressed as a direct answer candidate for $o^*$.

Additionally, for participant-scoped `why`-queries (`^why\b` mentioning a known speaker $o^*$), `CognitiveChatEngine._participant_recall_answer()` must route to `ParticipantRecall.why_answer()` before falling back to generic `memory_recall`, ensuring causal-clause extraction operates over the participant's episodic stream.

### 2.3 Falsifier
If propagating activation from interlocutor QUD prompts to adjacent `owner` turns causes non-adjacent or unrelated replies to outrank genuine direct self-statements — reducing Cat 4 exact/F1 on direct-statement queries or failing to recover `q84`/`q87` — the adjacency transfer gain $\lambda_{\text{QUD}}$ or prompt-detection criterion is falsified.

### 2.4 Within-Turn QUD Focus and Centering (confirmed q147 focus miss)
QUD semantics identifies what proposition resolves the current question, rather than merely what is topically related (Roberts 2012, *Semantics and Pragmatics* 5(6):1–69; Rooth 1992, *Natural Language Semantics* 1:75–116). Centering theory models local coherence through the continuity of discourse entities across adjacent clauses (Grosz, Joshi & Weinstein 1995, *Computational Linguistics* 21(2):203–225). Together these motivate selecting an answer-bearing local proposition over a trailing, co-referential evaluation when a manner question asks for an event response.

The trace for `q147` (“How did Melanie's children handle the accident?”) shows the correct retrieved turn contains a response chain (“They were scared but we reassured them and explained their brother would be OK.”) followed by the evaluative clause “They're tough kids.” The current lexical/topical clause scorer selects only the latter because it repeats the child topic, losing the response. The trace for `q89` instead retrieves a conference episode, and `q145` retrieves Melanie's own reaction; these are retrieval errors and are explicitly not predicted to be fixed by clause focus.

For a syntactically manner-seeking `how + do-support` question, let $S_0(c \mid Q)$ be the existing clause relevance score, $\operatorname{center}(c)$ the initial personal-pronoun subject when present, $\operatorname{coord}(c)$ indicate coordination in a clause, and $\operatorname{cop}(c)$ indicate a standalone pronominal copular evaluation. If the highest-scoring clause $c$ is such a copular evaluation and its immediately preceding clause $p$ has the same initial pronominal center plus an explicit coordinator, treat the pair as one locally coherent response chain and focus $p$:

$$F(c,p \mid Q) = \mathbb{I}[Q_{\text{manner}}] \cdot \mathbb{I}[\operatorname{cop}(c)] \cdot \mathbb{I}[\operatorname{center}(p)=\operatorname{center}(c)] \cdot \mathbb{I}[\operatorname{coord}(p)]$$

When $F=1$, return the stored response clause $p$ rather than the topical evaluation $c$; otherwise retain the current clause ranking and fallback. The rule uses question form, clause syntax, adjacency, and pronominal continuity, not benchmark wording or a topic dictionary.

**Falsifier:** The rule is falsified if it replaces a genuine standalone copular answer with an adjacent but unrelated coordinated clause, selects across a pronoun-center change, alters single-clause replies, or fails to recover the event-response content in `q147` without reducing F1 on matched negative cases.

---

## 3. Mechanism 2: REMERGE Recurrent Cross-Episode Integration with IOR (Cat 1)

### 3.1 Cognitive Neuroscience Basis
In the **REMERGE** (Recurrency and Episodic Memory Results in Generalization) model of hippocampal–neocortical interaction (Kumaran & McClelland 2012, *Psychological Review* 119(3):573–616), big-loop recurrence circulates activation from retrieved hippocampal conjunctive traces back to neocortical feature/relational layers and back into the hippocampus, enabling **cross-episode integration** across temporally separated events (Schlichting & Preston 2015, *Current Opinion in Behavioral Sciences* 1:1–8).

To prevent recurrent retrieval from collapsing back onto the single most salient episode (the "camping saturation" observed in `q15` and `q18`), visual and memory search systems employ **Inhibition of Return (IOR)** (Posner & Cohen 1984; Klein 2000, *Trends in Cognitive Sciences* 4(4):138–147): once a spatial or episodic-temporal cluster (session $s$ and its dominant lexical tokens) has been retrieved, its activation is transiently suppressed so subsequent recurrent cycles sample complementary episodes from other sessions.

### 3.2 Computational Formulation
For structurally multi-item or open-set queries (detected via closed-class plural wh-syntax such as `what <plural-N>`, `where has X <V>`, `which <plural-N>`, or an induced attribute class with multiple members in `attribute_classes.py`):

1. **Step 1 (Seed Retrieval):** Compute initial episode activations $a^{(1)}_i = S_0(r_i \mid Q)$ for all candidate records $r_i$ of target participant $o^*$. Select the top seed episode $i^* = \arg\max_i a^{(1)}_i$ with session $s(i^*)$ and content stem set $T(i^*)$.
2. **Step 2 (Recurrent Spreading + Session IOR):** For cycle $k = 2, \dots, K$ (with $K \le 4$):
   - **Inhibition of Return:** Let $\mathcal{S}_{<k}$ be the set of already-selected sessions and $\mathcal{T}_{<k}$ be the union of content stems of already-selected episodes. Define the IOR penalty for candidate $r_i$:
     $$\text{IOR}_k(r_i) = \alpha_{\text{sess}} \cdot \mathbb{I}[s(r_i) \in \mathcal{S}_{<k}] + \alpha_{\text{lex}} \cdot \frac{|T(r_i) \cap \mathcal{T}_{<k}|}{|T(r_i)| + 1}$$
   - **Neocortical Relational Spread:** Let $c(Q)$ be the induced attribute class / predicate frame from `attribute_classes.py` and `relation_induction.py`. Candidates sharing the query's induced class members or predicate-argument relation with the seed receive recurrent support $R_{\text{rel}}(r_i \mid Q, \mathcal{E}_{<k})$.
   - **Updated Activation:**
     $$a^{(k)}_i = \big(a^{(1)}_i + \beta_{\text{rec}} \cdot R_{\text{rel}}(r_i \mid Q, \mathcal{E}_{<k})\big) \cdot \max\big(0.1,\; 1 - \text{IOR}_k(r_i)\big)$$
   - Select $i_k^* = \arg\max_{i \notin \mathcal{E}_{<k}} a^{(k)}_i$ if $a^{(k)}_{i_k^*} \ge \tau_{\text{floor}} \cdot a^{(1)}_{i^*}$; otherwise terminate early (preserving precision on genuinely single-episode queries).

The resulting session-diverse evidence set $\mathcal{E} = \{r_{i^*}, r_{i_2^*}, \dots\}$ is passed to `composer.py` for multi-item synthesis.

### 3.3 Falsifier
If Step 2 IOR spreading pulls irrelevant sessions that drop F1 on single-episode Cat 4 queries, or fails to increase `item_recall` and exact match on multi-episode Cat 1 queries (`q15`, `q18`, `q24`, `q32`), the IOR decay or relational gating floor $\tau_{\text{floor}}$ is falsified.

---

## 4. Mechanism 3: Counterfactual Causal Intervention, SMF/ToM Attribution, and Contextual Sense Disambiguation (Cat 3)

### 4.1 Cognitive Neuroscience Basis
1. **Constructive Episodic Simulation & Counterfactual Thinking:** Answering hypothetical questions engages the core default-mode network (hippocampus, mPFC, PCC) to recombine episodic details into novel scenarios (Schacter & Addis 2007, *Phil. Trans. R. Soc. B* 362:773–786). Counterfactual conditionals (*"Would X still have done Y if X hadn't done Z?"*) require **mental mutation** of the antecedent (Byrne 2005, *The Rational Imagination*; Byrne 2016, *Annual Review of Psychology* 67:135–157) — formally equivalent to a causal intervention $\text{do}(Z = 0)$ (Pearl 2000, *Causality*): if the episodic evidence supporting $Y$ depends causally on $Z$, mutating $Z \to \neg Z$ inverts the simulated outcome polarity.
2. **Source Monitoring Framework (SMF) & Theory of Mind (ToM):** Attributing a trait or group membership to an agent requires binding the predicate to the correct **agentive source** — distinguishing first-person self-ascription (*"I am part of..."*) from third-person praise or mention of another person (*"Wow, Caroline, you're so brave for..."*) (Johnson, Hashtroudi & Lindsay 1993, *Psychological Bulletin* 114(1):3–28; Saxe & Kanwisher 2003, *NeuroImage* 19(4):1835–1842).
3. **Contextual Sense Disambiguation:** Lexical ambiguity resolution in human comprehension is not unigram matching; the **full sentential context** rapidly suppresses contextually inappropriate senses of polysemous words (e.g., *fields* + *education* activates academic domains and inhibits *horseback riding through the fields*) (Rodd, Gaskell & Marslen-Wilson 2004, *Cognitive Science* 28(1):89–104).

### 4.2 Computational Formulation
1. **Counterfactual Causal Intervention:**
   - Detect structural counterfactual mood via closed-class syntax: `if <subj> (hadn't|had not|didn't|did not|weren't|were not|never) <antecedent>` or `without <antecedent>`.
   - Extract antecedent content stems $A$ and consequent content stems $C$.
   - Retrieve episodic evidence $E_C$ supporting $C$ for participant $o^*$.
   - Compute causal dependence overlap between $E_C$ and $A$:
     $$\text{dep}(E_C, A) = \frac{|(\text{stems}(E_C) \cup \text{wn}(E_C)) \cap (A \cup \text{wn}(A))|}{|A| + 1}$$
   - If $\text{dep}(E_C, A) \ge \tau_{\text{cf}}$ (the retrieved reason for $C$ depends on the negated antecedent $A$), invert the default affirmative simulation polarity (`Likely yes` $\to$ `Likely no`). If $\text{dep}(E_C, A) < \tau_{\text{cf}}$, preserve default polarity or abstain.
2. **SMF / ToM Self-Attribution Filter:**
   - For trait/membership queries about $o^*$ (`Is X a ...`, `Would X be considered ...`, `Does X belong to ...`), score each candidate record $r$ of $o^*$ for **agentive binding**:
     - First-person self-ascription (`\b(i|i'm|i've|my|we|our)\b` within the same clause as the predicate) $\to$ weight $w_{\text{self}} = 1.0$.
     - Third-person / vocative mention of *another* participant $o' \neq o^*$ (`\b(you|you're|your|<other_name>)\b` bound to the predicate, without first-person self-ascription) $\to$ weight $w_{\text{other}} = 0.15$ (insufficient to assert self-membership for $o^*$).
3. **Contextual Sense Disambiguation:**
   - For a query $Q$ with content stems $\{q_1, \dots, q_m\}$ and a candidate record $r$, down-weight isolated single-token matches whose surrounding record tokens have low distributional co-occurrence with the *remaining* query context $Q \setminus \{q_j\}$:
     $$\text{ctx\_weight}(q_j, r \mid Q) = \sigma\Big(\text{sim}\big(\vec{v}(r \setminus \{q_j\}),\; \vec{v}(Q \setminus \{q_j\})\big)\Big)$$
   - When a polysemous token (e.g., `fields`) matches $r$ but $\text{ctx\_weight} < \tau_{\text{sense}}$, its BM25 contribution is attenuated so contextually coherent episodes win.

### 4.3 Falsifier
- **Counterfactual:** If polarity inversion triggers on non-causal `if`-clauses (false negatives on valid `Likely yes` hypotheticals), the dependence threshold $\tau_{\text{cf}}$ is falsified.
- **SMF/ToM:** If valid self-reports mentioning another person are rejected, the clause-local pronoun binding rule is falsified.
- **Sense disambiguation:** If attenuating low-context unigram matches hurts legitimate single-keyword Cat 4 queries, the attenuation floor is falsified.
