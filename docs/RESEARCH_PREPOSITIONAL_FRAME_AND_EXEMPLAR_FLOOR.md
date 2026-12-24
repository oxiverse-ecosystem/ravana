# Research Gate: Prepositional-Frame Specificity & Selectional-Filtered Exemplar Admission

> **Status:** Research Gate for LoCoMo Cycle 13 (`AGENTS.md` §2 compliant — written before code).

---

## 1. Closed-Class Prepositional-Frame Specificity (Gleitman 1990; Hickok & Poeppel 2007)

### Psycholinguistic Mechanism
**Gleitman (1990, *Language Acquisition*, 1(1):3–55)** (Syntactic Bootstrapping) and **Hickok & Poeppel (2007, *Nature Reviews Neuroscience*)** show that a predicate's thematic role structure is specified not by its bare lexical stem alone (*"great"*), but by its **subcategorized prepositional frame** (*"great for [mental health]"* vs. *"a great way to [destress]"*).

### Computation
In `participant_recall.py`:
- Extract closed-class `(content_word, preposition)` bigrams from the query (`_q_prep_frames`, e.g., `("great", "for")`, `("excited", "about")`, `("inspired", "by")`, using only closed-class prepositions `for/about/by/from/with/to/into/at/on`).
- When a candidate record contains the exact adjacent bigram `f"{w} {p}"`, add `+5.0` (`prep_frame_match`).

### Falsifier
- **Prediction:** Distinguishes *"great for my mental health"* (`D7:24`, `q109`) from *"a great way to destress"* (`D7:22`) without harming non-prepositional queries.

---

## 2. Selectional-Filtered Exemplar Admission Floor (Jackendoff 1990; REMERGE)

### Mechanism
In multi-episode set fusion (`set_fusion`), when a query specifies a tight semantic head (`instruments`, `books`, `bands`, `artists`, `musicians`) that enforces selectional restrictions via GloVe/PROPN filtering, earlier-session episodes (`D2:5` *"playing my violin"*) often score between `0.32 * best_s` and `0.48 * best_s`. Lowering `_min_keep` to `0.32 * best_s` ONLY for those selectionally constrained heads recovers dropped valid exemplars (`violin` in `q61`) while the selectional filter rejects false positives (`song`, `games`).

### Falsifier
- **Prediction:** Recovers `q61` (*"clarinet and violin"*) without regressing `q131` (*"Bach and Mozart"*) or `q130` (*"Brave"*).
