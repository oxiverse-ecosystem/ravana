# Research: Dense Semantic Episodic Encoding & Dependency-Guided Syntactic Realization

**Date:** 2026-12-23
**Baseline Trace:** `reports/traces/20261223_full_replay_cycle10/cases.jsonl` (LoCoMo `n=154`, exact `80/154 = 0.5195`, strict `0.5000`, F1 `0.3613`)

---

## 1. Why Sparse BM25 + Regex Clause Focus Hit a 52% Ceiling

Auditing the remaining 74 misses in `reports/traces/20261223_full_replay_cycle10/cases.jsonl` shows two remaining architectural bottlenecks:
1. **Sparse Lexical Collisions in Retrieval & Clause Focus:** Bag-of-words BM25 cannot distinguish compositional meaning (`"What happened to Melanie's son on their road trip?"` colliding with `"Sorry that happened to you"` instead of `"my son got into an accident"`; `"What kind of place does Caroline want to create?"` colliding with `"Connected LGBTQ Activists is made of all kinds of people"` instead of `"creating a safe, inviting place for people to grow"`). Similarly, within a multi-sentence turn (`q89`), sparse stem matching cannot align `"excited"` with `"thrilled to make a family"`.
2. **Regex-Limited Argument Extraction:** Regex pattern matching misses nested/coordinated dependency arguments (`dobj`, `pobj`, `conj`, `acomp`, `ccomp`) needed to distill concise Cat 1 concept lists and Cat 4 core propositions.

---

## 2. Mechanism 1: Hybrid Sparse–Dense Hippocampal Retrieval & Clause Focus

### 2.1 Cognitive Neuroscience Basis
Human episodic memory combines **pattern separation** of specific lexical cues (dentate gyrus; sparse) with **distributed semantic gist** (neocortical / anterior temporal lobe; dense) (Kumaran & McClelland 2012, *Psychological Review* 119(3):573–616; McClelland, McNaughton & O'Reilly 1995, *Psychological Review* 102(3):419–457; Landauer & Dumais 1997).

### 2.2 Computational Formulation
Using the local cached 384-D sentence encoder $\phi(\cdot)$ (`sentence-transformers/all-MiniLM-L6-v2`, `local_files_only=True`):
1. **Lazy Episode Embedding Cache:** For each pool record $r_i$, compute its normalized 384-D vector $\vec{e}_i = \phi(\text{caption}_i + \text{text}_i)$ once in batch (cached by `id(r)` / text hash on `ParticipantRecall`).
2. **Hybrid Episode Score:** For query $Q$ with normalized embedding $\vec{q} = \phi(Q)$, combine sparse BM25+QUD score $S_{\text{BM25}}(r_i \mid Q)$ with dense cosine similarity:
   $$S_{\text{hybrid}}(r_i \mid Q) = S_{\text{BM25}}(r_i \mid Q) + \lambda_{\text{dense}} \cdot \max\big(0,\; \langle \vec{q},\; \vec{e}_i \rangle\big), \quad \lambda_{\text{dense}} = 12.0$$
3. **Dense Clause Focus (`_focus_clause`):** When a retrieved turn has multiple declarative clauses $\{c_1, \dots, c_m\}$ and `val` is tied or close, add $\lambda_{\text{cl}} \cdot \langle \vec{q},\; \phi(c_k) \rangle$ ($\lambda_{\text{cl}} = 6.0$) so the clause semantically answering $Q$ (`"I'm thrilled to make a family for kids who need one"` for `"excited"`) wins over trailing concessions (`"It'll be tough..."`).

### 2.3 Falsifier
If adding dense MiniLM similarity ($\lambda_{\text{dense}} = 12.0$) promotes topically similar wrong-speaker or wrong-event turns above exact-match episodes and reduces LoCoMo exact match or F1, $\lambda_{\text{dense}}$ is falsified.

---

## 3. Mechanism 2: Dependency-Guided Argument & Clause Extraction (`spacy`)

### 3.1 Cognitive & Psycholinguistic Basis
In **Broca's area / LIFG syntactic unification** (Hagoort 2005, *Trends in Cognitive Sciences* 9(9):416–423; Levelt 1989), syntactic dependency parsing binds verbs (`like`, `play`, `paint`, `make`, `bought`) to their **direct objects (`dobj`)**, **prepositional objects (`pobj`)**, and **coordinated conjuncts (`conj`)**, enabling clean extraction of canonical entity/activity lists without authored topic dictionaries.

### 3.2 Computational Formulation
Using `spacy` (`en_core_web_sm`):
- Extract `dobj` / `pobj` / `attr` noun chunks (stripping determiners/possessives) governed by any verb matching the query's `pred_forms` (or WordNet synonyms) across REMERGE-selected episodes.
- For `What kind of <X>` / `What <X>` queries, extract the `ROOT` or `ccomp`/`dobj` NP chunk directly.

### 3.3 Falsifier
If dependency-guided extraction degrades Cat 1 `set-item recall` or Cat 4 exact match on the 154-case suite, the syntactic filter is falsified.
