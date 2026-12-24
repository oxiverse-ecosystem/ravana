# Research Gate: Compound Decompounding, Centering-Theory Anaphor Bridging, Caption-Prefix Attenuation, and Same-Week Temporal Anchoring

> **Status:** Research Gate for LoCoMo Cycle 10 (`AGENTS.md` §2 compliant — written before code).

---

## 1. Compound & Morpheme Expansion in Lexical Retrieval (Taft & Forster 1975)

### Psycholinguistic Mechanism
**Taft & Forster (1975, *Journal of Verbal Learning and Verbal Behavior*, 14(6):638–647)** demonstrated that the mental lexicon decomposes polymorphemic and compound words into constituent morphemes during recognition, while also storing whole-word compound forms. In spontaneous dialogue, speakers freely alternate between closed compounds (`"roadtrip"`) and open two-word compounds (`"road trip"`).

### Computation
At query time in `participant_recall.py` and `engine_reasoning.py`:
- For consecutive alphabetic query tokens $(w_i, w_{i+1})$, add the joined compound stem $\text{stem}(w_i + w_{i+1})$ to `q_exp` (`"road trip"` $\to$ `"roadtrip"`).
- For any single query token $w$ of length $\ge 6$ that is absent or rare in memory, split $w = u + v$ ($|u|, |v| \ge 3$) whenever both $u$ and $v$ exist in the corpus vocabulary (`bm.idf`), adding $\text{stem}(u)$ and $\text{stem}(v)$ to `q_exp` (`"roadtrip"` $\to$ `"road"`, `"trip"`).

### Falsifier
- **Prediction:** Recovers compound-split mismatches (`q144` *"road trip"* $\leftrightarrow$ `D18:1` *"roadtrip"*; `q77` *"roadtrip"* $\leftrightarrow$ `D18:17` *"road trip"*) without false-positive drift on non-compound words.

---

## 2. Centering-Theory Anaphor Bridging Across Adjacent Turns (Grosz, Joshi & Weinstein 1995)

### Psycholinguistic Mechanism
**Grosz, Joshi & Weinstein (1995, *Computational Linguistics*, 21(2):203–225)** (Centering Theory) formalize how an utterance $U_{n+1}$ with a backward-looking center realized as a bare pronoun or demonstrative (`"It taught me..."`, `"This has been great..."`) inherits its referent from the forward-looking centers of the immediately preceding utterance $U_n$ (`"Becoming Nicole"`, `"running"`).

### Computation
In `dense_semantic.py` (`sentence_pool_search`):
- When building sentence probes for a record $r$, if a declarative clause `cl` begins with an anaphoric subject (`^(?:it|this|that|they)\b`) and `r["ctx_texts"]` contains an immediately preceding turn `prev_t` (not already a `ctx_qud` question), encode an additional centering-bridged probe `f"{prev_t} {cl}"` with `disp = cl` (weighted by `0.96`).

### Falsifier
- **Prediction:** Bridges `"It taught me self-acceptance and how to find support."` (`D7:13`) to `"Becoming Nicole"` (`D7:12`, `q106`) and `"This has been great for my mental health."` (`D7:24`) to `"running"` (`D7:22`, `q109`) without losing clause-level precision.

---

## 3. Visual-Caption Modality Prefix Attenuation & Taxonomic Guard (Paivio 1986)

### Mechanism
Visual captions stored with a modality frame (`"a photo of a sign posted on a door..."`) suffer cosine dilution in sentence encoders when compared against content queries (`"What precautionary sign did Melanie see?"`, `q134`). Stripping the leading modality frame (`_CAPTION_LEAD_RE`) before encoding caption probes restores true semantic alignment. Conversely, for taxonomic `"What kind of <X>"` questions (`q44`), raw object-level caption short-circuiting must yield to explicit taxonomic-modifier turns (`"abstract painting"`).

---

## 4. Same-Week Relative Anchor Preservation (Friedman 1993)

### Mechanism
When an episodic utterance anchors an event to the current conversational week (`"Guess what I did this week?"` on `23 August 2023`, `q54`), its relative temporal frame is `"the week of <session_date>"` even though `dt == sdt`. In `engine_reasoning.py` (`_format_temporal_anchor_answer`), preserve `"the week of <anchor>"` when `dt == sdt` and the source text contains `"this week"`.
