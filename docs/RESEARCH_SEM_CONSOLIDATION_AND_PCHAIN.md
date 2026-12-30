# Research Gate: Dynamic Entity-Centric Situation Models, TEM/REMERGE Consolidation, and P-Chain Synthesis

**Date:** 2026-12-27  
**Status:** Research Gate (Required before Phase 1–3 implementation per `AGENTS.md` §2)  
**Target:** Replace query-time string/BM25 turn-matching in `participant_recall.py` and extractive clause-echoing with dynamic, learning-based cognitive mechanisms.

---

## 1. Root Cause of Current Bottleneck

Empirical traces (`reports/traces/20261223_cycle13_full/cases.jsonl`, `reports/traces/20261224_cycle14_inproc/cases.jsonl`) show why temporal QA is near ceiling (`LongMemEval` 50/50 = 100%, `LoCoMo Cat 2` 33/37 = 89.2%) while non-temporal QA stalls (`LoCoMo Cat 1` 31.2%, `Cat 3` 38.5%, `Cat 4` 47.1%, `7-Front thinking` 5.0%):

1. **Time has a structured representation** (`event_time.py`, `temporal_context.py`); **entities, relations, and events do not** in the default QA path (`participant_recall.py` indexes raw turn text + embeddings and runs BM25 + dense cosine + regex/WordNet heuristics at query time).
2. **`SituationModel` (`core/situation_model.py`) and `macroplanning.py` (`learn/macroplanning.py`) exist but are disconnected** from the default QA generation path (`BRAIN_GAP_PLAN.md`), forcing `ParticipantRecall` to emit edited snippets of raw user turns instead of synthesizing role-bound propositions.
3. **`HippocampalReplay.sleep_cycle()` (`learn/consolidation.py`)** only reweights a flat string-pair dictionary rather than consolidating overlapping episodic bindings into a relational graph (`ConceptGraph`) for multi-hop traversal.

---

## 2. Mechanism 1: Structured Event Memory (SEM) & Entity-Centric Situation Models

### Citations
- **Zwaan, R. A., & Radvansky, G. A. (1998).** Situation models in language comprehension and memory. *Psychological Bulletin*, 123(2), 162–185.
- **Franklin, N. T., Norman, K. A., Ranganath, C., Zacks, J. M., & Gershman, S. J. (2020).** Structured Event Memory: A neuro-symbolic model of event cognition. *Psychological Review*, 127(3), 327–361.
- **Kurby, C. A., & Zacks, J. M. (2008).** Segmentation in the perception and memory of events. *Trends in Cognitive Sciences*, 12(2), 72–79.

### Computation & Update Rules
1. **Prediction-Error Event Segmentation:**
   Given the current situation vector $\mathbf{s}_t \in \mathbb{R}^d$ and the active event schema's transition prediction $\hat{\mathbf{s}}_t = f_{c_{t-1}}(\mathbf{s}_{t-1})$, an **event boundary** is inferred when surprise exceeds an adaptive threshold:
   $$e_t = \|\mathbf{s}_t - \hat{\mathbf{s}}_t\|_2 > \mu_e + \kappa \sigma_e$$
   where $\mu_e, \sigma_e$ are running exponential moving statistics of prediction error (no hardcoded topic/boundary keywords).
2. **Bayesian Nonparametric Schema Assignment (CRP):**
   An event $E_m$ is assigned to latent schema $c_k$ with probability:
   $$P(c_m = k \mid E_m, c_{1:m-1}) \propto \begin{cases} N_k \cdot \mathcal{L}(E_m \mid \theta_k) & \text{if } k \le K \text{ (existing schema)} \\ \alpha \cdot \mathcal{L}(E_m \mid \theta_0) & \text{if } k = K + 1 \text{ (new schema)} \end{cases}$$
   where $N_k$ is the count of prior events in schema $k$ and $\alpha > 0$ is the CRP concentration parameter. Schemas emerge dynamically from distributional similarity of event embeddings and relation signatures.
3. **Entity-Centric Slot Binding (Zero Hardcoded Attribute Lists):**
   Within each event $E_m$, dependency-parsed arguments (via `spacy` / syntactic bootstrapping) are resolved to canonical **entity IDs** $u \in \mathcal{E}$ (distinguishing `Melanie` from possessive/nested entities like `Melanie::kids` or `Caroline::grandma`) and stored as provenance-stamped bindings:
   $$b = (u_{\text{subj}},\; r_{\text{pred}},\; v_{\text{obj}},\; E_m,\; t_{\text{session}},\; \text{speaker},\; \mathbf{z}_b)$$
   where $\mathbf{z}_b$ is the dense vector of the predicate-argument pair. Retrieval queries resolve the target entity $u^*$ first, then score bindings **owned by $u^*$** via continuous semantic similarity $\cos(\mathbf{z}_q, \mathbf{z}_b)$ + structural role congruence, eliminating flat-turn word-overlap hijacks (e.g., `"playing"` matching `"instruments"`).

### Falsifier
- **Entity-Binding Ablation:** Shuffling or flattening nested entity IDs (`Melanie::kids` → `Melanie`) or replacing dependency-extracted `(subj, rel, obj)` bindings with raw turn tokens must degrade nested-entity and attribute-specific accuracy (`conv0_q20`, `conv0_q61`, `conv0_q125`) back to the raw-turn BM25 baseline.

---

## 3. Mechanism 2: Tolman–Eichenbaum Machine (TEM) & Hippocampal–mPFC Relational Consolidation

### Citations
- **Whittington, J. C. R., Muller, T. H., Mark, S., Chen, G., Caswell, C., Burgess, N., & Behrens, T. E. J. (2020).** The Tolman-Eichenbaum Machine: Unifying space and relational memory through generalization in the hippocampal formation. *Cell*, 183(5), 1249–1263.
- **Kumaran, D., & McClelland, J. L. (2012).** Generalization through the recurrent interaction of episodic memories: A model of the hippocampal system. *Psychological Review*, 119(3), 573–616.
- **Schlichting, M. L., & Preston, A. R. (2015).** Memory integration: neural mechanisms and implications for behavior. *Current Opinion in Behavioral Sciences*, 1, 1–8.
- **Tse, D., et al. (2007).** Schemas and memory consolidation. *Science*, 316(5821), 76–82.

### Computation & Update Rules
1. **Factorized Structural vs. Sensory Binding (TEM):**
   - **Structural/Relational role state** $\mathbf{g}_t$ (entorhinal/mPFC) tracks relation transitions $\mathbf{g}_t = W_r \mathbf{g}_{t-1}$ independent of specific entity names.
   - **Hippocampal conjunctive memory** binds structural role $\mathbf{g}_t$ to entity/content $\mathbf{x}_t$ via Hebbian outer-product / circular convolution:
     $$M_t = \lambda M_{t-1} + \eta\, (\mathbf{g}_t \otimes \mathbf{x}_t)$$
2. **Interleaved Sleep Consolidation (`HippocampalReplay` → `ConceptGraph`):**
   During NREM/interleaved replay (`consolidation.py`), co-occurring bindings sharing an entity $u$ and compatible relation $r$ across distinct sessions $t_1 \neq t_2$ are consolidated into persistent **schema-level edges** in `ConceptGraph`:
   $$w_{u, r, v}^{(t+1)} = (1 - \gamma) w_{u, r, v}^{(t)} + \gamma \cdot \text{priority}(b)$$
   with **set-accumulation** preserved for multi-valued relations (e.g., `Melanie --partakes_in--> {pottery, camping, painting, swimming}`) rather than overwriting or returning a single turn.
3. **2-Hop Recurrent Graph Traversal (True REMERGE):**
   Multi-hop queries (`Cat 1`) spread activation over consolidated entity-relation edges in `ConceptGraph` rather than re-ranking raw dialogue turns:
   $$a^{(k+1)}(v) = (1 - \delta) a^{(k)}(v) + \sum_{(u, r, v)} \text{sim}(\mathbf{q}_r, \mathbf{r})\, a^{(k)}(u)$$

### Falsifier
- **Consolidation-Off Control:** Disabling cross-session consolidation from `EntitySEM` into `ConceptGraph` must reduce multi-hop (`Cat 1`) set-item recall back to single-episode retrieval; enabling consolidation must raise multi-hop recall without query-specific regexes.

---

## 4. Mechanism 3: Levelt Conceptualizer → P-Chain Predictive Formulator

### Citations
- **Levelt, W. J. M. (1989).** *Speaking: From Intention to Articulation*. MIT Press.
- **Chang, F., Dell, G. S., & Bock, K. (2006).** Becoming syntactic. *Psychological Review*, 113(2), 234–272.
- **Dell, G. S., & Chang, F. (2014).** The P-chain: relating sentence production and its disorders to comprehension and acquisition. *Philosophical Transactions of the Royal Society B*, 369(1634), 20120394.

### Computation & Update Rules
1. **Macroplanning (`macroplanning.py`):**
   Given query entity $u^*$ and retrieved graph bindings $\{(u^*, r, v)\}$, select the winning thematic-role `Message` $(\text{agent}, \text{relation}, \text{theme}, \text{ground})$ via spreading activation + **Luce-ratio competition**:
   $$P(i) = \frac{a_i}{\sum_j a_j}$$
2. **P-Chain Prediction-Error Formulator Learning:**
   Instead of frozen conditioning (`freeze_core=True` or collapsed `W_sm`), the sequence formulator (`LingGen` / GRU) predicts token $y_t$ given `(h_{t-1}, c_msg)` where `c_msg` concatenates role-bound entity embeddings (not pooled bag-of-words). During both comprehension (hearing user turns) and production, prediction error:
   $$\mathcal{L}_t = -\log P(y_t \mid \mathbf{h}_{t-1}, \mathbf{c}_{\text{msg}})$$
   updates weights $\theta$ via SGD/Adam ($\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}_t$), replacing hardcoded `successful=True` reinforcement.

### Falsifier
- **Role-Swap Probe:** Swapping `agent` and `theme` inside `Message` must invert the generated grammatical subject and object; `measure_linggen_ce.py` must show both cross-entropy and coherence deltas excluding zero in the decoder's favor before default activation.

---

## 5. Mechanism 4: Constructive Episodic Simulation & Mental-Model Inference

### Citations
- **Schacter, D. L., & Addis, D. R. (2007).** The cognitive neuroscience of constructive memory: remembering the past and imagining the future. *Philosophical Transactions of the Royal Society B*, 362(1481), 773–786.
- **Byrne, R. M. J. (2005).** *The Rational Imagination: How People Create Alternatives to Reality*. MIT Press.
- **Pearl, J. (2000).** *Causality: Models, Reasoning, and Inference*. Cambridge University Press.

### Computation & Update Rules
For hypothetical (`Cat 3`) and causal (`why`/`how`) queries:
1. Retrieve entity $u^*$'s consolidated trait/preference/causal subgraph $\mathcal{G}_{u^*}$ from `ConceptGraph` / `EntitySEM`.
2. For option comparison ($O_1$ vs. $O_2$), compute expected utility / semantic alignment over consolidated traits $\mathcal{T}_{u^*}$:
   $$S(O_j \mid \mathcal{G}_{u^*}) = \max_{b \in \mathcal{G}_{u^*}} \text{polarity}(b) \cdot \cos(\mathbf{z}_{O_j}, \mathbf{z}_b)$$
3. **Honest Abstention Gate:** If $\max_j |S(O_j)| < \tau_{\text{sim}}$ or margin $|S(O_1) - S(O_2)| < \tau_{\text{margin}}$, abstain (`I don't have enough evidence`) rather than guessing from surface word overlap.

### Falsifier
- **Causal Edge Removal:** Deleting the supporting trait/causal edge from $\mathcal{G}_{u^*}$ must flip the output to abstention, proving inference depends on learned graph structure rather than surface lexical overlap.
