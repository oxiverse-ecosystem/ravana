# Research Gate (Cycle 15): Extended Centering Anaphora, Kind-of-Category Guard, and Taxonomic Set Filtering

## 1. Problem Statement
In `reports/traces/20261224_cycle14_inproc/cases.jsonl` (83/154 exact, 0.4303 F1):
1. **Multi-Turn Intra-Session Anaphora (`q150`, `q151`, `q145`, `q147`)**:
   - In Session 18 (`D18`), Melanie introduces `"Family"` in `D18:5`, then refers to them anaphorically as `"they"` / `"them"` in `D18:9` (*"But they give me the strength to keep going"*) and `D18:13` (*"They're a real support. Appreciate them a lot."*). Because `D18:9` and `D18:13` lack the explicit noun `"family"`, they lose to turns from other sessions that mention `"family"` lexically without the queried predicate (`give`, `support`, `appreciate`).
2. **Taxonomic `kind of` Hijacked by Visual Captions (`q44`)**:
   - *"What kind of art does Caroline make?"* (`gold='abstract art'`) is answered with a photo caption (*"a painting on a easel with a red and blue background"*) because `_caption_answer` treats `"art"` + `"make"` as a visual creation query, bypassing the `What kind/type/sort of` taxonomic restriction.
3. **Verb-Lexical Pollution in Strict Taxonomic Set Fusion (`q61`)**:
   - *"What instruments does Melanie play?"* (`gold='clarinet and violin'`) fuses `"Yesterday Melanie took the kids to the museum..."` and `"They had fun exploring and playing"` into `selected` because `"play"` matches `"playing"` even when `category_only` and `class_members` (`instruments`) are active.
4. **Vocative Exclamation Discourse Leads (`q25`, `q96`)**:
   - Leading speaker vocatives (*"Caroline! "* or *"It was an awesome time, Caroline! "*) consume the opening of the reply before the propositional clause.

---

## 2. Cognitive Mechanisms & Citations

### 2.1 Extended Centering & Temporal Context Persistence (Grosz, Joshi & Weinstein 1995; Howard & Kahana 2002)
- **Citations:**
  - Grosz, B. J., Joshi, A. K., & Weinstein, S. (1995). *Centering: A framework for modeling the local coherence of discourse.* Computational Linguistics, 21(2), 203–225.
  - Howard, M. W., & Kahana, M. J. (2002). *A distributed representation of temporal context.* Journal of Mathematical Psychology, 46(3), 269–299.
- **Mechanism:** The backward-looking center ($C_b$) of a discourse segment (`family` / `kids`) persists across multiple intra-session utterances by the same speaker as long as subsequent utterances contain unstressed third-person pronouns (`they`, `them`, `their`). When a query specifies both an owner-entity and a predicate (`give`, `support`, `appreciate`), an owner utterance containing a predicate match and a third-person anaphor inherits decaying contextual activation from prior same-session turns (window $W=6$, decay $\rho=0.65$).
- **Computation:**
  $$C_{\text{tcm}}(r_i) = \sum_{d=1}^{6} \rho^{d-1} \cdot \text{stems}(r_{i-d}) \cdot \mathbf{1}[\text{session}(r_{i-d}) = \text{session}(r_i)]$$
  For an owner-matching record $r_i$ containing a discourse anaphor (`_disc_anaphor_re`) and at least one direct query predicate/stem match, add $\lambda_{\text{tcm}} \cdot \sum_{t \in Q \cap C_{\text{tcm}}(r_i)} \text{idf}(t)$.
- **Falsifier:** On `conv0_q150` (*"What do Melanie's family give her?"*) and `conv0_q151` (*"How did Melanie feel about her family supporting her?"*), `D18:9` and `D18:13` must outrank cross-session distractors without hardcoding `"family"` or `"strength"`.

### 2.2 Taxonomic `kind/type/sort of` Restriction over Visual Captions (Rosch et al. 1976; Levelt 1989)
- **Citations:**
  - Rosch, E., Mervis, C. B., Gray, W. D., Johnson, D. M., & Boyes-Braem, P. (1976). *Basic objects in natural categories.* Cognitive Psychology, 8(3), 382–439.
  - Levelt, W. J. M. (1989). *Speaking: From Intention to Articulation.* MIT Press.
- **Mechanism:** A wh-phrase headed by a taxonomic classifier (`what kind/type/sort of X`) queries a superordinate/subordinate category label (e.g., `abstract art`), whereas a concrete photo caption (`a painting on an easel...`) describes an individual token/scene unless the queried head itself is a visual artifact (`painting`, `photo`, `sign`).
- **Computation:** In `_caption_answer`, when `_m_kind` (`what kind/type/sort of`) matches and the queried head is not a concrete visual artifact (`painting`, `photo`, `picture`, `drawing`, `sign`, `poster`), do not bypass `_wh_head_nouns` via `_visual_creation_q`.
- **Falsifier:** On `conv0_q44` (*"What kind of art does Caroline make?"*), `_caption_answer` returns `""`, allowing the verbal proposition (`"abstract art"`) to answer.

### 2.3 Taxonomic Class Membership Gate in Set Fusion (Kumaran & McClelland 2012)
- **Citation:** Kumaran, D., & McClelland, J. L. (2012). *Generalization through the recurrent interaction of episodic memories: A model of the hippocampal system.* Psychological Review, 119(3), 573–616.
- **Mechanism:** When REMERGE integrates episodes for a strict taxonomic class (`category_only` with non-empty `class_members`, e.g., `instruments`), neocortical class inhibition suppresses episodes that match only the matrix verb (`play` $\rightarrow$ `playing at the museum`) without activating any member of the queried taxonomic class.
- **Computation:** In `set_fusion`, if `category_only` and `class_members` are non-empty, admit `rec_i` only when `tk_i & class_members` (or WordNet spread of `q_head`) is non-empty.
- **Falsifier:** On `conv0_q61` (*"What instruments does Melanie play?"*), museum/concert-playing episodes are excluded from `selected`.

### 2.4 Vocative Exclamation Pruning in Levelt's Formulator (Schegloff 2007)
- **Citation:** Schegloff, E. A. (2007). *Sequence Organization in Interaction.* Cambridge University Press.
- **Mechanism:** Turn-initial addressee vocatives and short evaluative exclamations (`"Caroline! "`, `"It was an awesome time, Caroline! "`) mark interpersonal footing and are pruned before clause realization when a propositional sentence follows.
- **Falsifier:** `_strip_discourse_lead("Caroline! These are for running.")` yields `"These are for running."` when a following sentence exists.
