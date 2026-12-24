# Research Gate: Multi-Sentence Situation-Model Windows, Visual-Caption Object Salience, and Hyponym Activation

> **Status:** Research Gate for LoCoMo Cycle 11 (`AGENTS.md` §2 compliant — written before code).

---

## 1. Multi-Sentence Situation-Model Window Encoding (Zwaan & Radvansky 1998)

### Cognitive Science Mechanism
**Zwaan & Radvansky (1998, *Psychological Bulletin*, 123(2):162–185)** demonstrate that readers construct integrated **situation models** across adjacent clauses within an episode, binding protagonist, event, and causal outcome even when the setting (`"that roadtrip this past weekend"`, `"Especially after the accident"`) appears in Sentence $i$ and the outcome (`"my son got into an accident"`, `"I'm so thankful to have them"`, `"they give me the strength to keep going"`) appears in Sentence $i+1$.

### Computation
In `dense_semantic.py` (`sentence_pool_search`):
- Alongside individual declarative clauses `cl`, when a turn has $2 \le |\text{sents}| \le 5$ declarative clauses, also encode adjacent 2-sentence windows `f"{sents[i]} {sents[i+1]}"` (with `disp = f"{sents[i]} {sents[i+1]}"`), weighted at `0.98` relative to exact single-sentence matches so single-sentence precision is preserved when a single sentence suffices.

### Falsifier
- **Prediction:** Recovers multi-sentence situation-model questions (`q144`, `q148`, `q150`, `q151`) without regressing single-sentence precision (`check_regressions.py` 17/17).

---

## 2. Visual-Caption Object Salience (Paivio 1986)

### Mechanism
When a query explicitly asks about a depicted visual object $o$ (`sign`, `photo`, `picture`, `painting`, `drawing`) and a record $r$ carries a visual caption whose tokens contain $o$, Dual-Coding Theory (**Paivio 1986**) predicts direct visual-episodic salience over non-captioned conversational mentions (`q134` *"What precautionary sign did Melanie see at the café?"* $\to$ `D16:16` caption vs. `D16:18` non-captioned mention).

### Computation
In `participant_recall.py`, when `q_raw` contains a visual-object noun present in `r["cap_tk"]`, add a bounded caption-salience bonus (`+6.0`) to `s` during Stage-1 scoring.

---

## 3. WordNet Hypernym-to-Hyponym Multi-Instance Activation (Collins & Loftus 1975)

### Mechanism
**Collins & Loftus (1975, *Psychological Review*, 82(6):407–428)** show that activating a superordinate category node (*pets*) spreads activation to its subordinate exemplars (*cat*, *dog*). An episode mentioning $\ge 2$ distinct hyponyms of a queried category noun (`"two cats ... and a dog"` in `D13:4` / `D7:18`) provides stronger extensional evidence for *"What `<category>` does X have?"* than a generic mention of the category label (*"pets are awesome"*).

### Computation
In `participant_recall.py`, for `What <noun> do/does/did ... have` queries, collect WordNet hyponym stems for `<noun>` and add `+3.0 * min(hits, 3)` when a record contains $\ge 2$ distinct hyponym stems.

### Falsifier
- **Prediction:** Promotes `D13:4` / `D7:18` (`Two cats and a dog`) above generic `"pets are awesome"` (`q125`) without harming non-hypernym queries.
