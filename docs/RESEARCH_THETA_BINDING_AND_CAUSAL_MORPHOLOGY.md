# Research: Theta-Role Agentive Binding, Global Contextual Sense Disambiguation, and Causal-Morphological Why-Recall

**Date:** 2026-12-22
**Baseline Trace:** `reports/traces/20261222_failed_replay_subsystems` (77 remaining failed LoCoMo queries from `20261221T185916Z_locomo_d9778126`)
**Target Modules:**
1. `ravana/src/ravana/chat/causal_tom_simulator.py` — Interrogative exclusion & object-NP vs. subject-NP theta-role binding (`q30`, `q59`).
2. `ravana/src/ravana/chat/participant_recall.py` — Global contextual sense disambiguation in `answer()` (`q2`, `q50`), morphological verb-family + causal-connective prioritization in `why_answer()` (`q87`), and REMERGE-first multi-episode selection ahead of legacy `set_fusion` (`q15`, `q18`, `q23`, `q38`).

---

## 1. Mechanism 1: Theta-Role Agentive Binding & Interrogative Exclusion (Cat 3)

### 1.1 Cognitive & Psycholinguistic Basis
1. **Thematic Role (Theta-Role) Assignment:** Human sentence comprehension binds predicates to syntactic arguments via thematic roles (Agent, Experiencer, Theme) in left inferior frontal and superior temporal cortex (Jackendoff 1990, *Semantic Structures*; Friederici 2011, *Physiological Reviews* 91(4):1357–1392). When Speaker $X$ says *"I ran into a group of religious conservatives"*, the adjective *religious* modifies the Theme/Object NP (*a group of religious conservatives*), not the Agent/Subject (*I*).
2. **Speech-Act & Source Monitoring:** An interrogative utterance (*"Any other exciting LGBTQ advocacy stuff coming up?"*) is an information-seeking speech act directed at the interlocutor, not a declarative self-ascription of group membership (Searle 1969, *Speech Acts*; Johnson, Hashtroudi & Lindsay 1993, *Psychological Bulletin* 114(1):3–28).

### 1.2 Computational Formulation
For a candidate clause $c$ spoken by participant $o^*$ and query content stems $Q$:
- **Interrogative Exclusion:** If $c$ ends with `?` or begins with a closed-class interrogative auxiliary/wh-word, its agentive self-attribution weight is $w_{\text{attr}}(c) = 0.10$.
- **Object-NP Theta-Role Check:** If a query trait stem $q \in Q$ appears inside a prepositional/object NP governed by an encounter/perception/communication verb (e.g., `met`, `saw`, `ran into`, `group of`, `friends who`, `people who`) without copular self-predication (`I am`, `I'm`, `I consider myself`), its agentive self-attribution weight is attenuated to $w_{\text{attr}}(c) = 0.25$.

### 1.3 Falsifier
If excluding interrogative clauses or object-NP predicates rejects valid declarative self-ascriptions (`"I am a member of..."`, `"I've always been..."`), the theta-role/speech-act filter is falsified.

---

## 2. Mechanism 2: Global Contextual Sense Disambiguation in Episodic Recall (Cat 3 / Cat 4)

### 2.1 Cognitive Neuroscience Basis
Under the **Memory, Unification, and Control (MUC)** model (Hagoort 2005, *Trends in Cognitive Sciences* 9(9):416–423) and distributed lexical ambiguity resolution (Rodd, Gaskell & Marslen-Wilson 2004, *Cognitive Science* 28(1):89–104), polysemous words (*fields* = academic domain vs. open meadow; *leaning* = political orientation vs. physical/emotional support) are disambiguated by **unifying** the token with the full sentential context across *all* comprehension routes, not only modal hypotheticals.

### 2.2 Computational Formulation
In `ParticipantRecall.answer()`, when a query has $|Q| \ge 3$ content stems, each candidate record $r$ with stem set $T(r)$ is multiplied by `contextual_sense_attenuation(T(r), Q, Q_exp)`:
$$S_{\text{sense}}(r \mid Q) = S_0(r \mid Q) \cdot \text{ctx\_attenuation}(T(r), Q, Q_{\text{exp}})$$
Records that match only a single isolated stem of a multi-stem query with zero expanded contextual overlap are attenuated by $0.45$, preventing polysemous false bridges (`fields` $\to$ horseback riding in `q2`; `lean` $\to$ `"lean on"` in `q50`).

### 2.3 Falsifier
If applying contextual sense attenuation in `ParticipantRecall.answer()` degrades Cat 4 single-keyword recall where only 1 stem is expected to match, the $|Q| \ge 3$ gate or attenuation factor $0.45$ is falsified.

---

## 3. Mechanism 3: Morphological Verb-Family & Causal-Connective Why-Recall + REMERGE-First Selection (Cat 4 & Cat 1)

### 3.1 Cognitive Neuroscience Basis
1. **Morphological Decomposition in the Mental Lexicon:** Irregular and inflected verb forms (`choose` / `chose` / `chosen`) activate a shared lexical root representation during comprehension (Marslen-Wilson, Tyler, Waksler & Older 1994, *Psychological Review* 101(1):3–33).
2. **Causal Network Theory of Discourse:** Answering a `why`-question retrieves the **causal antecedent** linked by explicit causal connectives (`because`, `'cause`, `since`, `so that`) rather than a non-causal mention or imperative containing the same noun phrase (Trabasso & van den Broek 1985, *Journal of Memory and Language* 24(5):612–630).
3. **REMERGE-First Multi-Episode Selection:** In `ParticipantRecall.answer()`, routing structurally multi-episode queries through `remerge_select_episodes()` *before* the legacy `set_fusion` loop ensures session-level Inhibition of Return (IOR) (Kumaran & McClelland 2012, *Psychological Review* 119(3):573–616) prevents single-session saturation.

### 3.2 Computational Formulation
In `ParticipantRecall.why_answer()`:
- Expand `q_stems` with morphological verb forms via `_word_forms(w)` so `choose` matches `chose`.
- Rank candidate turns by `(1 if _causal else 0, len(rare_shared), len(shared), session)` so an explicit causal explanation (`"I chose them 'cause they help LGBTQ+ folks with adoption"`) outranks a non-causal mention (`"Do your research and find an adoption agency or lawyer"`).

### 3.3 Falsifier
If prioritizing causal connectives in `why_answer()` promotes an off-topic causal turn over an on-topic rare-term explanation, the causal-first tuple ordering is falsified.
