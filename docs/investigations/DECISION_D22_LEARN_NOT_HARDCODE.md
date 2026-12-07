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

So nobody is born with a list of concepts. Everybody is born with a small number of
domain systems plus learning machinery. A list of 322 authored concepts is
**exactly the thing infants do not have** — it is authored content wearing the
costume of knowledge.

**Refinement (added after further review).** "Architecture, not content" is too
clean. Spelke's systems are each "a set of principles that serves to individuate
the entities in its domain and to support inferences about the entities'
behavior" — that is a *little* content: representational primitives and
inference principles. And Elman et al. (1996), *Rethinking Innateness*, state the
architectural reading explicitly:

> "constraints may operate at three different levels: representations,
> architectures, and timing… it is much more likely that such constraints operate
> at the level of architectures."
> "almost all connectionist models assume innate architectural constraints, and
> very few assume innate representations."

So the accurate formulation is: **architecture plus a handful of domain
principles, and no fact database.** RAVANA's 322 labels are a fact database;
that is the part being rejected, not the existence of priors.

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

## 9. Evidence added after the decision was drafted

Three literature reviews were run to stress-test D22. They strengthened it and
produced one result that bears directly on the POS lexicon.

### 9a. The word inventory itself is learnable — before any meaning

> "this word segmentation was based on statistical learning from only 2 minutes of
> exposure"
> — Saffran, Aslin & Newport (1996), *Science* 274:1926

Eight-month-olds segmented an unsegmented nonsense stream using only transitional
probabilities (within-word 1.0 vs between-word 0.33). So the system does not need
to be *given* a word list either — that is learnable before meaning is attached.

### 9b. Hand-annotated parts of speech buy almost nothing

> "adding expert-annotated parts of speech to the induction procedure had little
> effect on coverage, with the exception of the category of noun."
> — Bannard, Lieven & Tomasello (2009), *PNAS* 106:17284

This is the empirical case against RAVANA's hand-labelled POS lexicon, and it is
stronger than the argument from first principles. Distributional clustering
(Redington, Chater & Finch 1998, *Cognitive Science* 22:425) and frequent frames
(Mintz 2003, *Cognition* 90:91) recover categories from child-directed speech
without annotation. RAVANA's lexicon is both hand-made **and** wrong (`form`,
`detect`, `determine` tagged noun) — and the literature says the hand part was
never needed.

### 9c. Syntax is inducible, with two caveats

Induction works: Elman (1990, *Cognitive Science* 14:179) showed categories emerge
from next-item prediction with no syntactic prior, and Elman (1993) showed
recursion is learned only when the network "starts small":

> "Training fails in the case of networks which are fully formed and 'adultlike' in
> their capacity. Training succeeds only when networks begin with limited working
> memory and gradually 'mature' to the adult state."

Perfors, Tenenbaum & Regier (2011, *Cognition* 118:306) induced hierarchical phrase
structure from "a few hours" of child-directed speech; Abend et al. (2017,
*Cognition* 164:116) learned lexicon and grammar jointly.

Two caveats that matter for RAVANA:

1. **Bare next-word prediction underlearns long-distance syntax** — "the language
   modeling signal is insufficient for capturing syntax-sensitive dependencies"
   (Linzen, Dupoux & Goldberg 2016, *TACL* 4:521). A distributional learner needs a
   syntactic objective or a structure-biased architecture, not just next-token loss.
2. **Induced syntax constrains but does not constitute meaning.** Gleitman's
   argument is that observation alone underdetermines verb meaning; the seed that
   closes it is the syntax–meaning correlation, i.e. *paired meaning context*.

### 9d. Children do not learn words from definitions

> "Certainly they do not do it by memorizing dictionary entries."
> — Miller & Gildea (1987), *Scientific American* 257(3):94

Children apply a substitution rule to definitions and produce errors. Bloom (2000)
notes "at most a few words a week" come from explicit teaching while thousands per
year come from context. **Implication for RAVANA:** the web-reading path is the
right analogue; ingesting definitions is not, and a design that grows vocabulary
from glossary entries would be running the mechanism humans demonstrably do not
use.

### 9e. Input volume is a real constraint

A several-thousand-word lexicon is acquired from roughly 10⁶–10⁷ word tokens in the
first 2–4 years (Gilkerson et al. 2017, *AJSLP* 26:248, measured ~12,300 adult words
per 12-hour day). RAVANA's current input is orders of magnitude below this. Any
plan that expects the learner to close a 322-label graph to useful coverage from a
handful of documents is off by a large factor, and should be sized honestly.

### Revised smallest seed

From the three reviews, learning needs: (a) a stream of raw utterances; (b) a
segmentation mechanism (prosodic or transitional-probability); (c) a distributional
objective with structural bias; (d) a hierarchy-capable representation; (e) a
starting-small schedule or explicit hypothesis space; and for semantics, (f) paired
meaning context. Everything RAVANA currently authors sits inside (d)–(f) and could
be learned; (a)–(c) are the genuinely architectural part.
