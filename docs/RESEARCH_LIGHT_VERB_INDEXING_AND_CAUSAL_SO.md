# Research: Closed-Class Light-Verb Attenuation in Hippocampal Indexing & Discourse-Causal `so`

**Date:** 2026-12-23
**Baseline Trace:** `reports/traces/20261222_full_replay_cycle6/cases.jsonl` (LoCoMo `n=154`, exact `80/154 = 0.5195`, strict `0.5000`, F1 `0.3553`)

---

## 1. Failure Root Cause

Auditing Cat 4 retrieval misses (`q101`, `q114`, `q123`, `q144`, `q146`, `q148`) against `data/benchmarks/locomo/locomo10.json` reveals a single systematic indexing failure:
- Questions frequently frame an episodic query with a **light or mental-state verb** (`happen`, `feel`, `see`, `give`, `make`, `think`, `say`) alongside **contentful entity/event nouns** (`roadtrip`, `son`, `accident`, `family`, `council`, `meeting`, `adoption`).
- Standard BM25 treats `"happen"`, `"feel"`, `"see"`, `"give"` as high-IDF topic keywords, allowing unrelated turns (`"Sorry that happened to you"`, `"express my feelings"`, `"Seeing how excited they get"`) to outscore the exact gold episode (`"my son got into an accident"`, `"Family's super important... after the accident"`, `"council meeting for adoption"`).
- Additionally, in `why_answer()`, result-clause causal `", so ..."` (`"I'm obsessed with those, so I made something to catch the eye"`, D12:6) is missed because `_causal` only checks `"so that"`.

---

## 2. Cognitive Neuroscience & Psycholinguistic Basis

1. **Dual-Stream Lexical vs. Relational Separation (Hickok & Poeppel 2007, *Nature Reviews Neuroscience* 8:393–402; Jackendoff 1990):** In human memory retrieval, **referential entity/event nouns** (`accident`, `council`, `adoption`) drive hippocampal content-addressable pattern completion, whereas **light/pro-verbs** (`happen`, `do`, `make`, `give`, `feel`, `see`, `say`, `think`) are bleached of specific encyclopedic content and serve primarily to bind the **predicative focus** within the retrieved episode rather than to select the episode itself.
2. **Causal Coherence Relations (Trabasso & van den Broek 1985, *Journal of Memory and Language* 24(5):612–630; Sanders et al. 1992):** In conversational discourse, `, so <consequence/action>` marks a forward causal-intentional link between a mental state (`"I'm obsessed with those"`) and an action (`"I made something to catch the eye"`).

---

## 3. Computational Formulation

Let $\mathcal{L}_{\text{light}}$ be the closed-class set of bleached light/frame stems (`happen`, `feel`, `think`, `say`, `see`, `give`, `make`, `take`, `get`, `want`, `need`, `know`, `seem`, `find`, `use`, `try`, `keep`, `show`, `tell`, `ask`, `mean`).

In `ParticipantRecall.answer()`, partition query stems $Q$ into $Q_{\text{core}} = Q \setminus \mathcal{L}_{\text{light}}$ and $Q_{\text{light}} = Q \cap \mathcal{L}_{\text{light}}$. When $Q_{\text{core}} \neq \emptyset$:

$$S_{\text{BM25}}(r_i \mid Q) = \text{BM25}(Q_{\text{core}}, r_i) + \lambda_{\text{light}} \cdot \text{BM25}(Q_{\text{light}}, r_i), \quad \lambda_{\text{light}} = 0.20$$

Meanwhile, $\mathcal{L}_{\text{light}}$ retains full `pred_forms` weight inside `_focus_clause()` so once the right episode is retrieved, the queried predicate still selects the right clause within that episode.

In `ParticipantRecall.why_answer()`, recognize `, so ` (`r",\s+so\s+"`) as a causal-intentional connective alongside `because`, `'cause`, `since` (non-temporal), `so that`, and `in order to`.

---

## 4. Falsifier
If attenuating $\mathcal{L}_{\text{light}}$ to $\lambda_{\text{light}} = 0.20$ during BM25 episode retrieval causes any currently passing Cat 4 query (whose only lexical overlap is a light verb) to regress, or fails to lift `q114`, `q144`, `q146`, `q148`, the light-verb weight $\lambda_{\text{light}}$ is falsified.
