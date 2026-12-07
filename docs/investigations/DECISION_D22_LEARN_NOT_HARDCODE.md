# D22 — hardcode the mechanisms, learn the content

**Decision.** RAVANA's hand-authored *content* (322 concept labels, authored
syntactic frames, a hand-labelled POS lexicon) is the wrong thing to hardcode and
should be replaced by learning. RAVANA's *mechanisms* should stay hardcoded — and
that is what human development actually does.

This is a design decision, not an implementation: nothing in the package changed.

## 1. The objection, taken seriously

> "Humans are not hardcoded — we learn everything."

Half right, and the half that is wrong matters.

## 2. Humans are not blank slates — but what is innate is *architecture*, not content

> "we believe that humans are endowed with a small number of separable systems of
> core knowledge"
> — Spelke & Kinzler (2007), *Developmental Science* 10:89

Four systems: objects, agents/goal-directed action, number, space — possibly a
fifth for social partners. Critically:

> "The human mind is not a single, general-purpose device that adapts itself to
> whatever structures and challenges the environment affords. Humans learn some
> things readily, and others with greater difficulty, by exercising more specific
> cognitive systems with signature properties and limits."
> — same source

So nobody is born with a list of concepts. Everybody is born with a small number
of domain systems plus learning machinery. A list of 322 authored concepts is
**exactly the thing infants do not have** — it is authored content wearing the
costume of knowledge.

## 3. The mechanism that closes referential ambiguity

> "a cross-situational learning strategy based on computing distributional
> statistics across words, across referents, and, most important, across the
> co-occurrences of words and referents at multiple moments"
> — Yu & Smith (2007), *Psychological Science* 18:414

The result, from adults given trials with 2, 3 or 4 unknown words and objects at
once and **no within-trial cue** as to which goes with which:

- 2×2: more than **16 of 18** pairs learned
- 3×3: more than **13 of 18**
- 4×4: about **10 of 18**
- 6 exposures per pair, under 6 minutes

And 12–14-month-olds do it too (Smith & Yu 2008, *Cognition* 106:1558). What it
requires is architectural — remember prior pairings, register co-occurrences *and
non-co-occurrences*, compute the statistics. None of it is authored content.

## 4. Implemented and tested

`scratch/cross_situational.py` — a probe, not package code.

### 4a. Ideal observer: are the statistics sufficient?

| condition | learned |
|---|---|
| 2×2 | 18/18 |
| 3×3 | 18/18 |
| 4×4 | 18/18 |

Perfect. That does **not** replicate human behaviour and should not be read as
doing so — it shows the task is *informationally solvable* by co-occurrence
counting alone, with no prior knowledge.

### 4b. Capacity-limited learner: does the gradient appear?

| noise | 2×2 | 3×3 | 4×4 |
|---|---|---|---|
| 0.20 | 18/18 | 13/18 | 13/18 |
| 0.35 | 14/18 | 13/18 | 9/18 |

At noise 0.35 the ordering and rough magnitudes track Yu & Smith's 16/13/10. The
human deficit is a **noise/memory term**, not an information deficit — which is
precisely what Spelke's "signature limits" describes.

### 4c. On real text

Run over `docs/LANGUAGE_PRODUCTION_PIVOT.md`: 1,717 words learned, 1,717 context
slots, **no authored lexicon**. Induced associations:

```
response  -> gen(0.95), decoder(0.28), generate(0.28)
evidence  -> adopt(0.53), verdict(0.47), sketch(0.44)
language  -> production(0.27), ravana(0.23)
model     -> forward(0.55), check(0.45), production(0.21)
```

These are learned, not authored, and they are recognisable as the document's own
vocabulary structure.

## 5. The honest gap

Cross-situational learning needs **grounded co-occurrence** — a word paired with a
referent across ambiguous situations. A child gets word-plus-scene. RAVANA's web
path gets word-plus-text. Window co-occurrence is a weaker signal, and §4c is a
demonstration on a single document, not a lexicon.

This is the same distinction as the earlier finding that the decoder loses to
templates: text-only evidence may be sufficient for *association structure* and
insufficient for *reference*. Stating it now prevents the next over-claim.

## 6. What stays authored, what becomes learned

| component | today | D22 |
|---|---|---|
| core domains (object/agent/number/space) | implicit | **authored** — Spelke's four systems |
| learning mechanisms (cross-situational, statistical segmentation, fast mapping) | partial | **authored** — these are the endowment |
| concept inventory | **322 authored labels** | **learned** |
| syntactic frames | authored + feedback on selection | **learned** (induction), feedback stays |
| POS lexicon | hand-labelled, and wrong (`form`/`detect`/`detect` tagged noun) | **learned** from distribution |
| entailment/graph edges | seeded 27 causal + learned | learned, seeds as priors only |

## 7. Migration, in order

1. **Isolation first** (`MEASUREMENT_HYGIENE_LEARNING_STATE.md`). Nothing else is
   measurable until runs stop inheriting each other's learning.
2. **Replace the POS lexicon with a distributional inducer** — it is small, it is
   demonstrably wrong today, and everything downstream reads it.
3. **Grow concepts from co-occurrence** instead of seeding labels, keeping the
   four core domains as architectural priors.
4. **Only then** revisit composition gating: P1 needs a subject that exists, and
   subjects will exist once concepts are learned rather than authored.

## 8. Falsifiers

- If, after learning replaces the authored seed, subject resolvability does not
  improve, then coverage was not the constraint and this decision is wrong.
- If distributional induction reproduces the current POS errors (`form` → noun),
  the inducer is being fed the wrong corpus, not the wrong method.
- If cross-situational learning on text produces associations that do not improve
  retrieval on held-out queries, the text-only signal was insufficient (§5) and
  grounding must be added before scale.
