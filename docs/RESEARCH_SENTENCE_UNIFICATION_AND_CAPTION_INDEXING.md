# Research: Multimodal Caption-Text Binding and Two-Stage Hippocampal–LIFG Sentence Unification

**Date:** 2026-12-23  
**Scope:** LoCoMo Cycle 3 — Cat 4 (Single-Hop Retrieval & Multi-Clause Realization) & Cat 1 (Cross-Session Visual/Set Integration)  
**Baseline:** `reports/traces/20261223_cycle2_failed/cases.jsonl` (`3/74` recovered on failed subset; `q19`, `q28`, `q51`; mean F1 `0.1851`)

---

## 1. Multimodal Caption-Text Episodic Binding (Dual Coding)

### 1.1 Cognitive Basis
According to **Dual Coding Theory (Paivio 1986, *Mental Representations: A Dual Coding Approach*, Oxford University Press)** and **episodic synecdoche/encoding specificity (Tulving 1983, *Elements of Episodic Memory*)**, visual percepts shared in conversation (e.g., a photo of a *sunset painting*, a *cup with a dog face*, a *bowl with a flower design*, or an *abstract painting with blue streaks*) are bound into the same episodic memory trace as the accompanying utterance.

In our read-only audit of `ParticipantRecall.add_turn` (`participant_recall.py:1953`), `cap_tk` (image caption tokens) was stored as a separate field and **omitted** from `r["tk"]`, `BM25`, `r_stems`, and `_frame_stems`. Consequently, any visual-episodic query whose distinguishing cue appeared in the image caption (`q44`, `q49`, `q52`, `q57`, `q138`, `q139`, `q152`) received zero lexical BM25 or frame-anchor credit for its caption.

### 1.2 Mechanism & Equations
For every episodic record $r$, define its unified lexical token set as:
$$T_{\text{uni}}(r) = \text{tk}(r) \cup \text{cap\_tk}(r)$$
and its unified stem set as $S_{\text{uni}}(r) = \{\text{stem}(w) \mid w \in T_{\text{uni}}(r)\}$.
- `BM25` is indexed over $S_{\text{uni}}(r)$, and `_frame_stems(r)` includes $S_{\text{uni}}(r)$.
- `r["words"]` includes content words from `r["caption"]` so predicate/GloVe checks also see caption vocabulary.

### 1.3 Falsifier
If including `cap_tk` in `BM25` causes incidental caption objects (e.g., background objects in unrelated photos) to outrank direct textual answers on non-visual Cat 4 queries, Cat 4 precision will drop. We verify via `--all` replay.

---

## 2. Two-Stage Hippocampal–LIFG Sentence-Level Unification & Reranking

### 2.1 Cognitive Basis
Human episodic retrieval operates in two stages (**Kumaran & McClelland 2012**, *Psychol. Rev.* 119:573–616; **Hagoort 2005**, *Trends Cogn. Sci.* 9:416–423; **Moscovitch 1992**, *J. Cogn. Neurosci.*):
1. **Hippocampal Pattern Completion (Coarse Turn Retrieval):** Rapidly retrieves a small set of candidate episodes ($K = 12$) using sparse lexical cues + dense gist.
2. **LIFG / Prefrontal Unification (Fine Sentence-Level Selection):** Segments each candidate episode into its constituent propositions (sentences + caption), optionally contextualized by the immediately preceding Question Under Discussion (**Roberts 2012**) when scoring, and selects the specific proposition whose semantic vector best unifies with the query.

In our Cycle 2 audit, multi-sentence turns (40–80 words, e.g., `D4:15` for `q101`, `D8:9` for `q114`, `D18:1` for `q144`, `D17:7` for `q135`) diluted the dense `all-MiniLM-L6-v2` similarity of the single answer-bearing sentence across 4–5 unrelated sentences in the same turn, allowing a short distractor turn to win.

### 2.2 Mechanism & Equations
Given the top-$K$ ($K=12$) candidate records $\{r_1, \dots, r_K\}$ from Stage 1 (with normalized Stage-1 score $\tilde{S}_1(r_j) = S_1(r_j) / \max_m S_1(r_m)$):
1. For each candidate $r_j$, extract its declarative sentences $\{c_{j,1}, \dots, c_{j,m}\}$ (plus its `caption` if present).
2. For scoring only, if $r_j$ is a QUD reply (`ctx_qud=True`) and `ctx_texts` has a preceding turn $p_j$, form the contextualized probe $c'_{j,l} = p_j + \text{" "} + c_{j,l}$ alongside $c_{j,l}$, taking $\max(\cos(\vec{q}, \vec{c}_{j,l}), 0.90 \cdot \cos(\vec{q}, \vec{c}'_{j,l}))$.
3. Compute the Stage-2 sentence-unified score for record $r_j$:
   $$S_2(r_j) = \tilde{S}_1(r_j) + \lambda_{\text{sent}} \cdot \max_{l} \cos(\vec{q}, \vec{c}_{j,l}) \cdot \mathbb{I}[\text{owner\_match}(r_j)], \quad \lambda_{\text{sent}} = 0.65$$
4. Re-rank the top-$K$ records by $S_2(r_j)$ (only for single-winner non-set-valued queries, and preserving `_recency_pick` / `_present_desc` / `_dc` date-constrained pools).

### 2.3 Falsifier
If Stage-2 sentence reranking promotes a short out-of-context sentence from a lower-ranked turn over a valid Stage-1 winner, previously passing Cat 4 cases will regress. Guarded by requiring $\tilde{S}_1(r_j) \ge 0.45$ and `owner_match` attenuation (`0.70`) for non-owner turns, and verified on `--all`.

---

## 3. Widened REMERGE Slot Accumulation (Cat 1)

### 3.1 Mechanism
For set-valued / multi-episode queries (`_set_valued` or `is_multi_episode_query`), widen `max_episodes` from `5` to `8` and `_min_keep` from `0.48 * best_s` to `0.32 * best_s` (while keeping `IOR` high), so lower-BM25 but novel-value episodes (e.g., `violin` in `D2:5`, `swimming` in `D1:18`, `Luna and Oliver` in `D7:18`) are included in value projection.
