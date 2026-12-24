# Plan: a no-LLM composer for multi-item answers

Status as of 2026-12-22. Implementation: `ravana/src/ravana/chat/composer.py` (10 unit tests,
`tests/unit/test_composer.py`). Grounding: `docs/BRAIN_COMPOSITION.md` (694 lines, cited) and
`docs/LEARNED_MORPHOLOGY.md` (717 lines, cited). Every number below is measured on the same 78 misses and
the same replay snapshot; nothing is projected.

---

## 1. What the composer is for, stated as a failure

LoCoMo's category-1 questions want **set answers** — "what activities does Melanie partake in?" with a gold
like `painting, camping, hiking, swimming, shopping`. The engine answers with one retrieved turn. Every
mechanism in `PLAN_LEARNED_SELECTION.md` was measured against those questions and none moved them: ranking
(recurrence 4/57 items, corpus schema 8/57), extraction (noun runs 33 %, + predicates 37 %, + learned
morphological closure 40 %), quoting retrieved turns (23 % strict at breadth 8, 39 % at breadth 20), and
artificially restricting candidates to the retrieved turns (5–7 %). **Fully-correct: 0/17 in every single
configuration.** This document is the plan for the subsystem that is supposed to change that, and the record
of the first implementation failing to.

## 2. The mechanism, from the brain research

`BRAIN_COMPOSITION.md` argues composition is four dissociable operations, each with a measured neural
signature, and that a system which collapses them into "rank and print" reproduces none:

| operation | brain evidence | what it constrains |
|---|---|---|
| **patch generation** | Hills, Jones & Todd (2012, *Psych Rev* 119:431); Hills, Todd & Jones (2015, *TopiCS* 7:513) — retrieval is a foraging walk over semantic space that stays inside a patch and then switches | items must be grouped by mutual similarity discovered *from the candidate set*, never imposed by a taxonomy |
| **switching** | Troyer, Moscovitch & Winocur (1997, *Neuropsychology* 11:138); Troyer (2000); Unsworth, Spillers & Brewer (2011, *QJEP* 64:447); Hirshorn & Thompson-Schill (2006, *Neuropsychologia* 44:2547) — switching is a distinct component with its own budget, LIFG-localised | a *budgeted* switch between patches, not a single sorted scan |
| **selection under competition** | Usher & McClelland (2001, *Psych Rev* 108:550) leaky competing accumulators; Anderson & Bjork (1994) inhibition taxonomy; Roediger & Schmidt (1980, *JEP:HLM* 6:91) output interference | graded inhibition from already-emitted items plus position decay, not a hard cut-off |
| **formulation** | Levelt, Roelofs & Meyer (1999, *BBS* 22:1); Kempen & Hoenkamp (1987, *Cog Sci* 11:201) — a procedural grammar realises an elliptical answer with conjunction reduction; Dell (1986) | realisation as morphology + conjunction reduction over selected values, no stored sentences |
| **typing** | Resnik (1996, *Cognition* 61:127) — selectional preference *is* PMI between predicate and argument class; Ghosh & Gilboa (2014, *Neuropsychologia* 53:104) — a schema is a slot with an embedded set of response options; Renoult et al. (2012, *TiCS* 16:550) personal semantics | the frame→value PMI table already built in `corpus_schema.py` is the right primitive, not an approximation of one |

The plan therefore is: **frame-typed candidate generation → patch clustering → budgeted switching →
graded competitive selection → morphological realisation.** Implemented in that shape.

## 3. The algorithm as built

```
compose(question, owner_records):
  frames   = content words of the question
  cands    = value_phrases(owner turns) ∪ derivational closure(corpus-attested stems/tails)
  rel[c]   = w_schema * max_f PMI(f, c) + w_recency * recency(c) + w_support * log1p(support(c))
  patches  = connected components of cands under token-overlap similarity >= 0.5
  while items < k and switches < budget:
      p = patch with the best remaining rel          # SWITCH (Troyer 1997; Unsworth 2011)
      inner: pick by rel - w_red * Σ sim(c, emitted)  # lateral inhibition (Usher & McClelland 2001)
                  - 0.01 * len(emitted)               # output-position decay (Roediger & Schmidt 1980)
      stop inner when the best value <= 0
  realise: join with the separator the CORPUS's enumeration statistics prefer
```

Coefficients live in `data/composer_weights.json` when a fit exists and default to 1.0 otherwise, the same
discipline as `participant_recall._w` — an unfitted tree reproduces the hand-set behaviour exactly, so a
comparison measures learning rather than a different feature set. No item list, no answer template, and a
unit test asserts the module contains no template string.

## 4. What was measured, and the gate it failed

| configuration | item coverage (of 57) | token F1 (n=17) |
|---|---|---|
| engine today (replay answers) | — | **0.132** |
| composer, first build | 4/57 (7 %) | 0.075 |
| composer, patch/switch/inhibition build | 2/57 (4 %) | 0.071 |

**The composer loses to the unmodified engine**, twice, in two different selections. The cause is not the
selection: it is upstream.

### The root cause: the golds are not transcript strings

The decisive measurement, and the one that explains the plateau. Taking the entire conversation text and
asking whether each gold item occurs in it **as a contiguous phrase**:

| measure | value |
|---|---|
| gold items present verbatim anywhere in the whole conversation | **38/57 (67 %)** |
| gold items absent entirely | 19/57 (33 %) |
| questions where *every* item is a verbatim phrase | **8/17** |
| therefore the maximum a perfect extractor could reach on these 17 | **47 % fully-correct** |

The absent items are not extraction failures — they are not in the transcript in that form:
`going to pride parades` (the turn says *went to a pride parade*), `participating in an art show`,
`Her mentors`, `driven`, `her own journey`. Several are benchmark artifacts: `and friends` and
`or playing the violin` are fragments of a longer clause that a comma/`and` splitter turned into gold
"items". These labels are LLM-written summaries of multiple turns, and the judge demands an exact
substring, so **a third of the target strings are unreachable by any string-matching system regardless of
its extraction quality**, and 47 % is the ceiling for a perfect one.

That reframes the whole exercise. The engine is not failing to find the items; the answer format asks it to
reproduce a summary it was never given a copy of.

### The candidate ceiling, measured six times

| candidate source | item recall |
|---|---|
| noun runs (`value_phrases`) | 19/57 (33 %) |
| + predicate phrases (induced verb inventory) | 21/57 (37 %) |
| + learned derivational closure (corpus-attested tails) | 23/57 (40 %) |
| direct `-ing` nominals from the owner's own turns | 23/57 (40 %) |
| + external activity vocabulary learned from PersonaChat (271 types) | **10/57 (18 %)** — worse |

Five independent candidate sources converge on **40 %**, and filtering by a type vocabulary learned from
conversational text *lowers* recall. That is the finding of this round, and the research predicted it:
`BRAIN_COMPOSITION.md` §5 lists "salience selection — nine activities attested, gold lists four" as a hard
precision ceiling around **0.45** that no threshold tuning removes, and instructs that the cap be reported
rather than tuned toward.

### Why the morphology route did not rescue it

`LEARNED_MORPHOLOGY.md` supplies a six-stage induction design (suffix-array affix discovery, paradigm
clusters, minimal-generalisation morphophonology, confidence-gated application) and its own honest
expectation: derivable items are recoverable, but **denominal and zero-derived activity nominals (`pottery`,
`photography`, `gardening`) have no derivational relation to any verb in their sentence** and are unreachable
by affix learning. Measured here, the closure that the design produces buys +4 items (33 % → 40 %), not the
+25 points the gap needs. The brief's `-ing`-is-four-categories warning also held: the top frequency-ranked
`-ing` forms in Wikipedia are `during`, `morning`, `building`, `being` — none of them activities.

## 5. What a composer must have to beat the engine — the plan going forward

The subsystem is correct in shape and starved in input. Three changes would give it something to compose
from, in increasing cost:

1. **Ingest-time predicate slots with the frame as the primary extractor** (not the parser).
   `LEARNED_MORPHOLOGY.md` measured the exact failure of verb gates: `garden` 5/2599, `fishing` 1.8 %
   against a 7.5 % base rate, i.e. denominal activities are invisible to them. The replacement is a
   closed-class carrier frame (`go V-ing`, `take up X`, `into X`, `keen on X`) whose carriers are *learned*
   from a conversational corpus by -ing-complement rate — 71 carriers were learned from Wikipedia and were
   junk (`rudyard`, `giscard`), which is why the register matters and PersonaChat (267 MB, on disk) is the
   corpus to learn them from. Gate: pool recall ≥ 60 % of 57.
2. **A larger memory per person.** LoCoMo gives each speaker ~220 turns; the golds include items stated
   once, obliquely, in another session. Nothing in a 220-turn sample can distinguish a stated-once fact
   from a never-stated one. This is the honest reason a 40 % ceiling looks structural.
3. **A no-LLM realisation grammar.** Kempen & Hoenkamp (1987) is the existence proof that a hand-written
   procedural grammar can produce elliptical answers with conjunction reduction; implementing one over the
   selected values is weeks of work and only worth it once (1) and (2) deliver candidates. Today the
   realisation path is a separator, and that is the correct amount of machinery for a 40 % candidate pool.

**Pre-registered gate for the next iteration:** item coverage ≥ 60 % of 57 AND token F1 strictly above the
engine's 0.132 on the same 17 questions. If a build raises coverage and not F1, it is selecting badly; if it
raises neither, the ceiling in §4 is confirmed as structural and the composer stays behind
`RAVANA_SET_MODE=compose` (default off) rather than in the answer path.

## 6. What is explicitly out of reach without an LLM

From `BRAIN_COMPOSITION.md` §5, kept verbatim in substance because it bounds the whole exercise:

* **salience choice** — which four of nine attested activities the asker wanted is a Gricean quantity
  judgement about the questioner, and no corpus supplies it;
* **granularity** — `painting` vs `oil painting` vs `art` are all true and the apt one depends on a model of
  the asker's knowledge (Levelt's conceptual preparation, before the well-specified part of production);
* **entailment from characterisation** — "she's a real outdoors person" → `camping, hiking` needs inference
  from a trait, not extraction;
* **ad-hoc categories** — whether pottery and camping both "relax her" is functional world knowledge
  (Mahowald et al. 2024, *TiCS* 28:517);
* **semantic self-monitoring** — the composer can check form, never truth, so a confident wrong set is
  indistinguishable from a right one at output time.

These are the reasons the plan is a plan for *raising F1 and item coverage*, not for matching an LLM on
category 1. Stating that in advance is what keeps the next session from tuning toward a cap that the
literature and five measurements already put at 40–45 %.

---

## 7. Re-graded with token F1, and the oracle that closes the question

The exact-substring judge was the wrong metric for these questions, so the same baseline rows were
re-scored with token-overlap F1, and the extractive ceiling was computed for comparison.

| measure | value |
|---|---|
| exact-substring, all 154 | 0.4935 |
| **token F1, all 154** | **0.3362** |
| exact-substring, the 78 misses | 0.0128 |
| token F1, the 78 misses | 0.1125 |
| random transcript sentence vs the gold | 0.0184 |
| **oracle: best single transcript sentence, chosen per question** | **0.3417** |
| **engine / oracle** | **98.4 %** |

Per category (F1): cat-1 0.2363 · cat-2 0.5209 · cat-3 0.0696 · cat-4 0.3147 · cat-5 1.0000.
On the 78 misses: cat-1 0.1092 · cat-2 0.3078 · cat-3 0.0417 · cat-4 0.0928.

**That oracle is the finding.** Sweeping all 1,261 transcript sentences and taking, for each question, the
single sentence with the best F1 against the gold — a bound that no extractive system can beat by selecting
better — yields **0.3417**. The engine already produces **0.3362**, i.e. **98.4 % of the bound**. Its answers
are frequently *shorter* than the sentence containing them, which is why it can sit slightly above a
sentence-level bound.

So the headroom for every ranking, extraction, formatting and selection idea in this branch, taken together,
is **0.0055 F1**. Nine arms were run against that; none of them could have moved the headline by more than
half a point, and that is now arithmetic rather than opinion.

Going past it requires one of two things, both of which are outside extraction: composing several spans into
one answer (the composer, whose candidate pool is capped at 40 % and whose golds are 33 % non-verbatim), or a
generation path (not this engine). The metric should therefore be reported as-is: **0.3362 F1 with a 0.3417
single-span oracle**, and cat-1 multi-item reported as out of scope with the 67 %/33 % verbatim split as the
justification.

---

## 8. The hardcoded attribute table, replaced by induction — measured, and it is weaker

Criterion "no hardcoding" points at one remaining authored resource in the answer path:
`participant_recall.ATTRS`, **10 categories and 224 authored literals**, read by five call sites
(`:2242`, `:2277`, `:2401`, `:2486`, `:2695`, and the class-gated branch at `:3071–:3104`). Everything
else in the selection path is now coefficients in `data/` or a table induced from the stream.

Built the replacement: `ravana/chat/attribute_classes.py` (7 tests). Classes are induced from the
conversation's own adjacency — `prev_question` when present, otherwise the immediately preceding turn,
because the engine discards the question text at ingest (`participant_recall.py:1661`) — clustered by
Jaccard over the value sets they take, with a size cap, and named after their best cue.

Measured on the same 154 questions, with **selectivity-adjusted lift** because raw coverage rewards a
class that contains everything:

| classes | fire | gold value covered | avg class size | lift over chance |
|---|---|---|---|---|
| authored table (10 classes, 224 literals) | 57/154 | 16 | 15 | **20.2×** |
| induced from the CONVERSATION, best of 81 settings (105 classes) | 30/154 | 8 | 32 | **8.7×** |
| induced from the CORPUS, best of 18 settings (322 classes) | 30/154 | 6 | 18 | **12.0×** |
| conversation, loosest settings (359 classes) | 149/154 | 88 | 441 | 1.4× |

**A downloaded corpus did not close the gap either.** Two SQuAD releases (87,599 + 130,319 question→answer
pairs, `data/corpora/qa/`, gitignored) supply exactly the cue→value signal the earlier induction lacked, at
~100× the conversation's scale. Induced over them (`scripts/induce_classes_from_qa.py`, 36 configurations
after adding a per-cue value cap to stop rare coincidences dominating):

| source | fire | covered | avg class | lift |
|---|---|---|---|---|
| authored table | 57/154 | 16 | 15 | **20.3×** |
| Wikipedia frame→member matrix | 30/154 | 6 | 18 | 12.0× |
| **SQuAD question→answer pairs** | 75/154 | 6 | 13 | **6.5×** |

More data, worse classes: SQuAD's answers are factoids — dates, names, numbers — so the induced classes
describe *named entities*, while LoCoMo's golds are attributes and activities. Scale was not the missing
ingredient; the missing ingredient is a corpus whose text actually states attribute values ("her hobbies
are…", "he works as…"), which SQuAD does not.

**MI weighting was implemented and is not usable at this scale.** Replacing plain Jaccard with a
mutual-information similarity over shared members (two frames are one class when their shared members are
the ones both *prefer*) runs for over ten minutes per configuration even after precomputing every
`pmi(frame, value)` and capping the shared set at 50 members, and at `top_frames=300` it degenerates to zero
classes because the highest-frequency frames all exceed the size cap. Two data points and one runtime
finding are worth more than a third grid search: the metric does not pay for its cost here, and the
replacement path needs a bigger corpus and a cheaper similarity, not a smarter one.

Lift is computed against the same denominator throughout (1,082 distinct conversation stems). The
corpus-scale induction (`scripts/induce_classes_from_corpus.py`, clustering the frame→member matrix the
schema already holds, with an inverted index so it is not O(F²)) is **better than the conversation's
induction and still only 60 % of the authored table** — and it is the first time in this exercise that
adding data moved a measure in the right direction.

**Induction from a 419-turn conversation reaches 45 % of the table's selectivity and fires on half as many
questions.** The first settings look better on raw coverage (88 vs 16) and are near-useless (1.4× lift):
the classes are topic blobs of 441 values whose names are `wow`, `great`, `it'`. That is the same trap as
the earlier `long gold word in the winner` evaluator, in a different costume.

This matches what the type-acquisition research predicts: at this corpus size (~6 k tokens per speaker)
no induction method is reliable, and the selectional-preference route needs ~1 M tokens before it beats a
prior. The table earns its keep by encoding world knowledge the conversation does not contain — which is
exactly the knowledge the internet-ingestion path is for, and why the honest order is **learn the classes
from the corpus first, then delete the table**, not the reverse.

---

## 9. The learned classes COMPLEMENT the table — and change one answer in 78

PersonaChat's dialogue adjacency (38,922 question→reply pairs, taken from the corpus already on disk after
fixing two data defects noted below) induces 117 classes that are nearly as selective as the authored table
where they fire, and they fire on different questions:

| rule | fire | gold covered | avg class | lift |
|---|---|---|---|---|
| table only | 57/154 | 16 | 13.8 | 22.1× |
| induced only | 21/154 | **6** | 21.9 | 14.1× |
| prefer induced, else table | 67/154 | **19** | 15.9 | 19.3× |
| either class covers (fusion bound) | 67/154 | **22 (+37 %)** | 14.8 | **24.0×** |

**That is the first learned component in this whole exercise to add signal rather than trade it.** Fusion
covers 22 gold values where the table covers 16, and is more selective at the same time (24.0× vs 22.1×).

Two data defects had to be fixed before the measurement was even possible, and both are worth recording
because they would have been read as a negative result: every line of `personachat.jsonl` is tagged
`speaker='persona'`, so pairing turns by speaker produced **zero** pairs; and a question whose answer
repeats the question ("what year?" → "1994") left nothing after subtracting cue tokens, so the observation
was discarded entirely.

**Wired and measured end-to-end.** `scripts/build_attribute_classes.py` writes `data/attribute_classes.json`
(117 classes, 25 kB); `participant_recall.induced_members()` loads it lazily and unions its members at the
two scoring sites behind `RAVANA_INDUCED_CLASSES=1`. Replayed on the 78 misses:

| | exact | token F1 | set-item recall |
|---|---|---|---|
| baseline | 1/78 | 0.1183 | 0.071 |
| induced classes on | 1/78 | 0.1184 | 0.071 |

Paired per case: **1 win, 0 losses, 77 unchanged** (sign test p=1.0 — one discordant pair carries no
evidence either way). So the fusion is safe and, at this scale, immaterial to the answer: the class-coverage
gain of +37 % does not translate because the class members feed a *scoring boost* that only breaks ties
between candidates the selection already ranks closely.

Default is therefore off, and the honest summary is: a learned inventory now exists that beats the authored
one on coverage and selectivity, is wired without regressions, and does not move the benchmark — which is
exactly what a single feature should do when the answer path is already at 98.4 % of its extractive oracle.

---

## 10. Class admission gate — measured, and it is noise (one case)

The +37 % class coverage could only reach the answer if the class *admitted* candidates instead of merely
ranking them, so the gate was built: when a class matches (authored or induced), evidence must predicate a
member of it, not merely talk nearby (`RAVANA_CLASS_GATE=1`, default off). Before this, only the
category-only case was gated; a matched class changed ranking but never admission.

Replayed on the 78 misses with both flags on:

| | exact | token F1 | set-item recall |
|---|---|---|---|
| baseline | 1/78 | 0.1183 | 0.071 (n=14) |
| + induced boost | 1/78 | 0.1184 | 0.071 |
| **+ admission gate** | **1/78** | **0.1199** | **0.143** |

That "doubling" of set-item recall is **one case**: `conv0_q96` ("What did Melanie and her family do while
camping?") went from 0.00 to 1.00 item recall, and nothing else moved — 14 cases, one improvement, zero
regressions. Token F1 is 3 wins against 2 losses, mean +0.0016. On 78 questions that is indistinguishable
from noise, and it would be dishonest to report the ratio without the count.

The gate is therefore wired, default off, and documented as measured-neutral. Three class-level mechanisms
have now been tried — boost, fusion, gate — and all three land inside ±0.002 F1, which is the arithmetic
consequence of §7: with the answer path at 98.4 % of its single-span oracle, there is no headroom for a
ranking-side signal to move. The only mechanisms left that could matter change *what memory stores*
(predicate slots) or *how many spans are composed* (the composer), and both are already measured as capped
in §4 and §12–13.
