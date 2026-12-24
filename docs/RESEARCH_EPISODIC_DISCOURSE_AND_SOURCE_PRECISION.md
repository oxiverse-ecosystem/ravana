# Research Gate: Episodic Discourse Compression, Dual-Coding Caption Indexing, and Source-Date Precision

## 1. Problem Statement
In `reports/traces/20261223_cycle13_full/cases.jsonl` (82/154 exact, 0.4199 F1), several high-evidence LoCoMo failures share structural cognitive causes rather than missing vocabulary:
1. **Compound & Visual-Caption Indexing Gaps (`q144`, `q138`)**:
   - `q144` (*"What happened to Melanie's son on their road trip?"*): `D18:1` uses the unspaced compound `"roadtrip"` alongside `"son"` and `"accident"`, yet a later turn (`D18:17`, `"relax after the road trip"`) outranks it.
   - `q138` (*"What painting did Melanie show to Caroline on October 13, 2023?"*): `D17:12` (`owner=melanie`, `date=13 October, 2023`) contains `"painting"` in its visual caption (`"a painting of a sunset with a pink sky"`) and `"inspired by the sunsets"` in text, yet loses to a turn containing `"painting"` in text.
2. **Phatic Discourse-Lead Truncation (`q96`, `q152`, `q25`)**:
   - Conversational turns begin with phatic/vocative acknowledgments (*"It was an awesome time, Caroline!"*) before the propositional answer (*"We explored nature, roasted marshmallows around the campfire and even went on a hike."*). Retaining the phatic lead causes fixed-budget truncation to cut off the final predicate (`"hike"`).
3. **Spelled-Out Numeral Normalization in Duration Recall (`q133`)**:
   - `D16:8` answers *"How long have you been into art?"* with *"Seven years now..."*, but duration extraction only parses digit strings (`\d+`), missing lexical cardinals (`seven` $\rightarrow$ `7`).
4. **Title Subsumption in Multi-Episode Set Fusion (`q24`, `q61`)**:
   - `q24` emits `"Charlotte's Web, Web"` because a shorter token/phrase (`"Web"`) is not suppressed by the already-extracted full title (`"Charlotte's Web"`).

---

## 2. Cognitive Neuroscience & Psycholinguistic Mechanisms

### 2.1 Dual-Route Morphological Decomposition in Lexical Access (Taft & Forster 1975)
- **Citation:** Taft, M., & Forster, K. I. (1975). *Lexical storage and retrieval of prefixed words.* Journal of Verbal Learning and Verbal Behavior, 14(6), 638–647.
- **Mechanism:** Closed-compound words (`roadtrip`) are decomposed during lexical access into constituent morphemes (`road`, `trip`) when both constituents are attested in the lexicon/corpus, allowing compositional cues (`road trip`) to activate the compound episode alongside whole-word matching.
- **Computation:** For every stored token $w$ with $|w| \ge 6$ in `r["tk"]`, if there exists a split $w = u \cdot v$ with $|u| \ge 3, |v| \ge 3$ and $u, v \in \mathcal{V}_{\text{corpus}}$, add $\text{stem}(u), \text{stem}(v)$ to the BM25 index and per-record stem set $S(r)$ (with whole-word $w$ retained).
- **Falsifier:** On `conv0_q144`, `rec[380]` (*"roadtrip ... son got into an accident"*) must achieve a higher BM25 + lexical score than `rec[396]` (*"relax after the road trip"*) without hardcoding `"roadtrip"`.

### 2.2 Dual-Coding Episodic Indexing & Source-Date Binding (Paivio 1986; Johnson et al. 1993; Friedman 1993)
- **Citations:**
  - Paivio, A. (1986). *Mental Representations: A Dual Coding Approach.* Oxford University Press.
  - Johnson, M. K., Hashtroudi, S., & Lindsay, D. S. (1993). *Source monitoring.* Psychological Bulletin, 114(1), 3–28.
  - Friedman, W. J. (1993). *Memory for the time of past events.* Psychological Bulletin, 113(1), 44–66.
- **Mechanism:** Verbal utterances and visual scene percepts (`caption`) are bound into a single episodic trace; furthermore, when a retrieval cue specifies both an agent source (`owner`) and a calendar date (`date`), source-temporal binding suppresses competing episodes from other dates and admits visual-caption stems (`cap_tk`) as valid evidence for visual-artifact queries (`painting`, `photo`, `picture`, `drawing`, `poster`, `sign`).
- **Computation:**
  - Let $D(q)$ be the explicit calendar date extracted from $q$ (e.g., `13 october 2023`). If $D(q)$ is present and matches `rec["date"]`, apply a multiplicative/additive source-date congruence bonus:
    $$\text{score}(r, q) \mathrel{+}= \beta_{\text{date}} \cdot \mathbf{1}[\text{date}(r) = D(q)] + \beta_{\text{cap}} \cdot \mathbf{1}[\text{visual}(q)] \cdot |S(q) \cap \text{cap\_tk}(r)|$$
  - When a winning visual-artifact record has both propositional text and a caption, fuse them cleanly rather than dropping the caption's visual detail.
- **Falsifier:** On `conv0_q138`, `rec[365]` (*"inspired by the sunsets"*, `cap="a painting of a sunset with a pink sky"`) outranks `rec[369]` (*"blue streaks"*), and `conv0_q139` remains unaffected or improves.

### 2.3 Levelt's Formulator: Phatic Discourse-Lead Pruning (Levelt 1989; Schegloff 2007)
- **Citations:**
  - Levelt, W. J. M. (1989). *Speaking: From Intention to Articulation.* MIT Press.
  - Schegloff, E. A. (2007). *Sequence Organization in Interaction.* Cambridge University Press.
- **Mechanism:** In dialogue, turn-initial phatic assessments/greetings addressed to the interlocutor (*"It was an awesome time, Caroline!"*, *"Thanks, Caroline!"*) serve interpersonal alignment (pre-sequences/assessments) rather than the Question Under Discussion (QUD). During Levelt's Formulator linearization under a finite working-memory/utterance budget, non-topical phatic opening sentences are pruned when followed by contentful propositional clauses.
- **Computation:** Before truncating or realizing a multi-sentence candidate reply, strip leading short assessment/greeting sentences (e.g. $\le 8$ words ending in `!` or addressing a known speaker name without containing query content stems) provided at least one propositional sentence remains.
- **Falsifier:** On `conv0_q96`, stripping *"It was an awesome time, Caroline!"* preserves *"they explored nature, roasted marshmallows around the campfire and even went on a hike."* within the reply budget without harming any passing case.

### 2.4 Lexical Cardinal Normalization in Temporal Duration Recall (Dehaene 1992)
- **Citation:** Dehaene, S. (1992). *Varieties of numerical abilities.* Cognition, 44(1–2), 1–42.
- **Mechanism:** Human magnitude representation maps both Arabic digits (`7`) and verbal number words (`seven`) to a shared abstract quantity before pairing with temporal units (`years`, `months`, `weeks`, `days`).
- **Computation:** Map English cardinal number words (`one`..`ninety`) to their integer string equivalents prior to duration pattern matching in `_answer_temporal_recall`, and weight QUD-adjacent turns (`prev_question` / `ctx_tk`) when the duration utterance (`"Seven years now..."`) anaphorically omits the predicate (`"into art"`).
- **Falsifier:** On `conv0_q133` (*"How long has Melanie been creating art?"*), `"Seven years now"` normalizes to `"7 years"` and outranks `"2 days"`.

### 2.5 Subsumption Filtering in Multi-Episode Set Fusion (Collins & Loftus 1975)
- **Citation:** Collins, A. M., & Loftus, E. F. (1975). *A spreading-activation theory of semantic processing.* Psychological Review, 82(6), 407–428.
- **Mechanism:** When multiple candidate spans are retrieved for a set-valued query, a more specific multi-word entity (`"Charlotte's Web"`) inhibits redundant partial activations (`"Web"`) that are proper token substrings of an already-admitted item.
- **Computation:** In `set_fusion` / `remerge_order_scored_candidates`, after sorting by score/specificity, drop any candidate $c$ whose normalized token set is a strict subset of an already-selected multi-word candidate $c'$.
- **Falsifier:** `"Web"` is suppressed whenever `"Charlotte's Web"` is present, while distinct items (`"clarinet"`, `"violin"`) are retained.
