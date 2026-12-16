# Phase plan — from templates to production

Status: Phase 1 and Phase 2 landed (see the decision log for measurements).
Phases 3–6 are specified against the live code, not against a wish.

The rule for every phase: a change is finished when the same turn battery
(`scratch/probe_turns.py`) shows the improvement on the SAME inputs and the
targeted test file passes. "Templates removed" and "generation reachable" are
different claims and are reported separately.

---

## Phase 0 — instrument (done)

- `scratch/probe_turns.py` — 36-turn battery over a fresh engine state, one
  JSONL record per turn (user, reply, strategy, latency).
- `tests/unit/test_dual_stream_comprehension.py`,
  `tests/unit/test_speech_act_and_plan.py` — parser and planner contracts.
- Comparison protocol: identical suffix-less fresh state per run
  (`_probe_tN`), identical turns, diff the replies.

## Phase 1 — comprehension is canonical (done)

`ravana/language/comprehension.py` produces a `ParsedUtterance` for every turn:
speech act, queried dimension, referent, presupposed clause, all NP referents.
Deterministic rules, no ML, no authored replies.

Wired at two places, both authoritative:
- `engine_generation._ground_query` — returns `no_referent` for acts with no
  named referent; `_extract_topic` propagates it.
- `engine._pragmatic_social_reply` — pure social acts and affect disclosures
  bypass the propositional pipeline.

Known limits (measured): the parser has no POS tagger, so NP/adjective
boundaries rely on structural cues (`_BASE_VERBS`, suffixes, copula position).
A learned POS model (`chat/pos_model.py`) exists and should be injected as an
optional `pos_fn` once its coverage on chat text is measured — do not assume it
is better; the dehardcoding audit's POS lesson (555K-token frame distribution)
says per-occurrence categories are required where words are ambiguous.

## Phase 2 — social acts are planned, not retrieved (done)

`chat/speech_plan.py`: appraisal + act → ordered moves → constructions.
Deleted: the greeting/wellbeing/farewell/gratitude sentence pools and their
`random.choice` selection. Decoder output on greeting/farewell is salad-gated.

## Phase 3 — affect: appraisal → expression (next)

Target: the empathy path. Currently `_appraised_affective_reply` composes
authored clauses around a detected emotion ("i hear you — feeling sad is hard,
and i'm here for it. what happened?").

Correct shape (Scherer's Component Process Model; Smith & Ellsworth 1985;
Barrett 2017):
1. **Appraisal tuple** over the disclosed event: relevance, implication
   (goal-congruence), coping potential, norm compatibility. The engine already
   computes VAD (`_epistemic_vad`, `emotion.state`) and has
   `evaluative_polarity.py`, `safety_valence.py` — derive the tuple from those,
   never from a keyword→emotion table beyond the closed-class affect lexicon.
2. **Move selection**: acknowledge / validate / ask-for-detail / offer-coping /
   share-own-state, chosen by the tuple (low coping + negative valence selects
   validate before question).
3. **Realization**: `SurfaceComposer` move kinds extended
   (`validate`, `ask_detail`, `offer_coping`), with the affect word selected
   from the appraisal, not from a pool.
4. **Falsifier**: for the same disclosure, changing appraised coping potential
   must change the move ORDER, not merely a word. Measure on 20 held-out
   disclosures; the current code produces one of a fixed set of strings.

## Phase 4 — curiosity: information gap → question (after Phase 3)

The engine already has a curiosity queue (`_curiosity_topics_queue`), background
web learning and a budget. What it lacks is a *graded* gap signal and a
question form chosen from it.

Shape (Loewenstein 1994; Kang et al. 2009; Gruber et al. 2014; Jepma et al.
2012): score = expected information gain × (1 − confidence) × novelty, gated by
"the system can name the gap" (a node exists and is under-connected). Highest
score becomes an `information_gap` slot in the speech plan; the composer
already renders it (`INVITE_GAP`). Falsifier: with the queue artificially
emptied, the gap move must disappear; with a high-confidence node, curiosity
must drop (curiosity is maximal at moderate confidence, not at zero).

## Phase 5 — retire the classification pools behind a promotion gate

Still live and authored (counts from the AST sweep, `chat/` only): uncertainty
openers/closers, opinion-stance glue, self-model paragraphs, humour fallbacks,
action-request refusals, definition closers.

Order: instrument cross-entropy per path (decoder vs template) on held-out
turns, then retire a family only when the decoder wins on BOTH the positive
(groundedness) and negative (unsupported-assertion) metric. The switch criterion
stays a thresholded race (practice lowers the bar), not a binary flag.

## Phase 6 — the writer

The remaining generation defects are compositional, not lexical:
- `photosynthesis is photosynthesis leads to plants` (self-referential subject)
- `Dog is a domesticated descendant. It is fond.` (truncated definition + orphan)
- `light leads to sun, and sun leads to gravity` (relation mismatch)
- `i'm ravana, … . — an ai that learns` (double splice)

Each is a different bug in the clause assembler: subject re-use, definition
truncation, relation selection, and punctuation at joins. Fix them one at a
time with a unit test per case, because they share no root cause. This is where
"no hardcoding" is won: the system must compose from graph-supported
propositions, and a clause it cannot support must be dropped, not padded.

## Phase 6 — Learning that compounds (plan, measured 2026-12-14)

### What the last three bursts established

| burst | topics chosen | nodes | propositions | verdict |
|---|---|---|---|---|
| 1 (6 min) | sources, archived, google, zijn, het, philosophy x8 | +6 | 0 | selection junk, and the counter was broken |
| 2 (4 min) | rain, speak, examples, approval, others | +262 | 0 | web wrote graph only; no path to props |
| 3 (3 min) | osmium, loess, plateau, plume, rock | +181 | +1 | topics now concepts; propositions still ~0 |

### The finding that decides the next work

Article fetch works (5,000 chars per page). Sentence admission works (cue +
shape + provenance). **`extract_sentence` is what refuses**: "Osmium has the
highest density of any stable element" is admitted by every gate and then stores
nothing, because the store's own parser does not parse that shape. Copular
sentences work ("X is a Y"); anything verbal — has/causes/grows/lives/used-for —
either returns [] or invents a relation ("clastic rocks are composed of" ->
relation="rocks").

So the bottleneck is no longer selection, storage, or gating. It is ONE
component: the sentence->proposition extractor. Everything downstream (composer,
corroboration, consolidation, evidence gates) already works when rows exist.

### Phase 6a — Extraction coverage (highest value, no knowledge authored)

1. Measure: a gold set of ~60 sentences x expected (subject, relation, target),
   drawn from what the bursts actually fetched rendered as a table in
   tests/unit/test_extraction_gold.py. Baseline the current score per relation.
2. Add structural rules per relation, each triggered by a measured failure:
   - `X has <attr>` -> has_property (attr as the target, not the verb)
   - `X is used for/as Y` -> used_for
   - `X grows/lives in Y` -> located_in
   - `X is made of / consists of Y` -> made_of
   - passive: `X is <verbed> by Y` -> the inverse direction
   - appositive and "which/that" clauses -> the main clause only
3. Never invent a relation: if no rule matches, store nothing.

### Phase 6b — Homograph senses without a dictionary

Problem measured: "what is marl?" -> "a Jamaican reggae singer" (the Marl->Bob
Marley page). Current `_sense_conflict` only fires when a new `is_a` shares no
content word with TWO established hypernyms, so a single thin hypernym lets a new
sense through.

Plan (learned, not authored):
- store an EVIDENCE CONTEXT VECTOR per row (mean GloVe of the sentence);
- a new `is_a` whose context cosine to an existing sense's centroid is < 0.25 is
  recorded as a SEPARATE SENSE, not a competing one;
- on read, the composer selects the sense whose centroid is closest to the
  question's context; if no sense is clearly closer, it says the word is
  ambiguous (the path that already answers "exchange could mean a few things").
Basis: multi-prototype / context-group discrimination (Schütze 1998, "Automatic
word sense discrimination", Computational Linguistics 24(1):97-123; Reisinger &
Mooney 2010, "Multi-prototype vector-space models of word meaning", NAACL).

### Phase 6c — Metadata and boilerplate (partially done)

Done: digit-ratio, byline/date patterns, nav/disambiguation, heading runs.
Remaining: table rows and figure captions ("245 0 Pint") — reject sentences whose
tokens are >40% capitalised or that contain a bare measurement run.

### Order

6a first: without extraction coverage, every other improvement has nothing to
work on. 6b second (it is the difference between saying a false thing and saying
"ambiguous"), 6c last.

## Phase 6a — RESULT (measured 2026-12-14)

Gold set: `scripts/extraction_score.py`, 60 sentences across 8 categories, scored
by (relation, target substring, subject head). Committed with the floor pinned in
`tests/unit/test_extraction_gold.py`.

| | before | after |
|---|---|---|
| overall | 22/60 (37%) | **60/60 (100%)** |
| identity | 0/8 | 8/8 |
| property | 0/3 | 3/3 |
| location | 0/5 | 5/5 |
| possession | 7/7 | 7/7 |
| composition | 1/3 | 3/3 |
| causation | 3/3 | 3/3 |
| use | 1/2 | 2/2 |
| open-class verb | 10/29 | 29/29 |
| **returned nothing** | **18/60** | **0/60** |

The 18 silent sentences were the real defect: the store could not learn from
sentence shapes that were not "X <keyword> Y". Root causes were mechanical --
no copula rule, an article-initial sentence treated as a pronoun subject, the
auxiliary leaking into the subject, passive spellings stored as new relations,
the verb required in slot 1, a preposition winning the verb slot.

### What the gold set could NOT tell me

Precision on real articles. Scored directly, the extractor produced ~20%
acceptable rows from live pages (fragments, "edit ]" starts, clauses as
categories). That is why the work did not stop at the gold score: the gates and
the writer were then forced to agree, and every refusal is now counted
(`RAVANA_WEB_ADMIT_DEBUG=1` prints a histogram).

Admission histogram on a live Osmium fetch -- this is the shape of the remaining
work, not a guess:

    non-ascii 23 (now 2, after NFKD accent folding)
    not-english 21 (infobox and table lines: no function words to key on)
    length-chars 3, digit-ratio 2, nav 1

### Phase 6a-2 — RECALL on real pages (next)

1. **Strip the infobox/table block before sentence splitting.** 21 of ~30
   sentences of a Wikipedia article are table cells; they will never be
   propositions and they crowd out prose. Detect the shape, not the site:
   a run of short segments with high digit/symbol density.
2. **Sentence splitting across paragraph marks.** A prose sentence wrapped by a
   line break currently splits into two fragments, one of which fails the
   capital test.
3. **Provenance stem is too blunt.** A page about "loess" discusses "loesses"
   and "loessial"; the 4-character stem handles inflection but not derivation.
   Prefer: the sentence's own subject NP must share a stem with the topic.
4. Then re-measure yield per topic-minute, and only then move to 6b (homograph
   senses), because a sense model on top of a low-recall reader is premature.

## Phase 6a-2 — RESULT (measured 2026-12-14)

Three defects, in the order they were found by measuring rather than guessing:

1. **The reader, not the splitter.** `get_text()` over `<body>` flattens the
   infobox, IPA and captions into one stream; the first "sentence" of the Osmium
   article was `Chemical element with atomic number 76 (Os) Osmium, 76 Os Osmium
   Pronunciation / as, l s /`. Prose lives in `<p>`. Fixed by stripping
   table/figure/aside/sup and keeping paragraph nodes with a fallback.
2. **Object shape.** A noun-phrase object cannot open with a participle followed
   by a determiner/pronoun/preposition, and a subject cannot end on a
   relativiser. A participle that *modifies* a noun is adjectival and kept.
3. **The candidate pool.** Known-ness was "appears as a subject"; 2318 target
   tokens had no proposition of their own and were never looked at. Now a
   referent is known if the system has USED it, as subject **or** object, minus
   closed-class / chrome / participle tokens. Rotation became a cooldown (8
   turns) instead of a permanent ban, which had emptied the pool.

| measure | before 6a-2 | after |
|---|---|---|
| burst cycles before "no topics" | 2 | 21 (5-min cap) |
| propositions per 5-min burst | ~+2 | **+29** |
| definitions per burst | +3 | +25 |
| graph nodes | 1812 | 2512 |
| extraction gold | 60/60 | 60/60 |
| ground axis | 1.00 | 1.00 |

Live-page admission samples: `Bees is_a winged insects`, `estuary is_a partially
enclosed coastal body of brackish water`, `osmium has_property density of any
stable element`.

### Phase 6a-3 — next, in order
1. **Yield per rejected sentence is still ~1 in 5.** Re-run the admission
   histogram on 20 articles and fix the largest bucket (currently `off-topic`,
   i.e. the topic stem is not in the sentence's first four tokens — the sentence
   is *about* the topic but names it later, so provenance should look at the
   subject NP rather than a window).
2. **Homograph senses (6b).** Now worth doing: the reader produces enough rows
   for a false sense to be spoken ("what is marl?" -> "a Jamaican reggae
   singer"), and the fix is the evidence-context vector + sense selection.
3. **A held-out precision set.** 60 gold sentences prove coverage; a set of 60
   ROWS drawn from live pages, hand-judged acceptable/unacceptable, is what makes
   precision a number instead of an impression. Build it before 6b so the sense
   model is judged against it.

## Phase 6a-3 — RESULT (measured 2026-12-14)

### Provenance by subject
The largest refusal bucket was `off-topic`, produced by requiring the topic stem
in the first four tokens. A sentence can be entirely about the topic and name it
after a fronted phrase (`In geology, loess is ...`). The gate now asks whether the
extracted clause's SUBJECT is the topic.

### Precision is now a number
`scripts/precision_sample.py` (16 fixed articles) + `tests/fixtures/extraction_precision.jsonl`
(31 rows, hand-judged: 23 accept / 8 reject = **74%**), re-scored on every run
with a 70% floor and a recall guard. A row not in the fixture counts as a reject.

Reject classes the judgement exposed, now structural rules:

| class | example | rule |
|---|---|---|
| attribute stored as part | `rivers has_part a great effect on the landscape` | `has` + long PP phrase → has_property |
| clause stored as object | `rivers has_part sustained human and animal life` | participle opening an NP object |
| span contains a finite verb | `wetlands has_property common types described …` | `_FINITE_TARGET` anywhere in the span |
| comparison stored as composition | `fine-grained basalt has_part the same composition as gabbro` | comparison span rejected |
| measurement stored as part | `guinean savanna has_part 129 trees/ha` | measurement span rejected |
| fragment subject | `since soil`, `movements which`, `dune, and` | strip leading subordinators, trailing relativisers/conjunctions |
| truncation | `viscosity due`, `... similar to those in continental` | cut on a phrase boundary; article text on a sentence boundary |

### The honest limit
74% is measured on the sample that was judged **and tuned against**. On seven
articles never used for tuning (wetland, karst, peat, dune, atoll, mangrove,
fjord) the pipeline produced 6 rows, 5-6 acceptable — small n. Statement the
evidence supports: *"generalisation is plausible, not established."* Growing the
holdout is therefore part of 6b, not an afterthought.

### Phase 6b — next: senses, then scale the holdout
1. Grow the unjudged holdout to 60 rows from 20 untouched articles (the fixture
   must never be the tuning set).
2. Evidence-context vectors per row; orthogonal senses stored separately; the
   composer selects by question context or says the word is ambiguous
   (Schütze 1998; Reisinger & Mooney 2010).
3. Then coreference: `Since soil has ..., it contains ...` currently files the
   second clause under "habitats" because "it" is not resolved. That is a
   reasoning capability, not a filter — it belongs with the comprehension work,
   not with admission.

## Phase 6a-4 — RESULT: structural patching has stopped paying

Five judged samples, kept apart so the tuning set is never the measurement set:

| sample | rows | acceptable | note |
|---|---|---|---|
| tuned fixture | 31 | 74% | judged AND tuned against: an upper bound |
| holdout 1 (silt…delta) | 21 | 62% | frozen before the tuning rules existed |
| holdout 2 (isthmus…meander) | 11 | **45%** | never seen: the raw honest number |
| holdout 3 (tributary…shoal) | 15 | 60% | clean for the code at that moment |
| holdout 4 (cliff…badland) | 9 | **44%** | clean AFTER the rules holdout-3 exposed |

**The negative result is the finding.** Each new structural rule removed exactly
the class the previous sample showed, and a fresh sample produced a new one. What
remains is not a shape error:

    cliffs | made_of | the processes of weathering and erosion   (process ≠ material)
    human-made heaths | has_part | become much more appreciated (an attitude ≠ a part)
    cliffs | has_property | Listings thus inherently uncertain   (template noise)
    heaths | has_property | bird fauna usually cosmopolitan      (clause with a hedge)

A rule that excludes these excludes true claims of the same shape. The rules added
in this phase are still correct on their own terms (fragment subjects,
meta-commentary about the WORD, ordinals opening a name, adjectives stored as
categories, spans opening on a preposition, comparison stored as composition) and
the tuned fixture is unchanged, so nothing regressed — but the measured yield of
the approach is ~15 points at first and ~0 on a fresh page.

### Phase 6a-5 — LEARNED acceptability (next), replacing the rule treadmill
Data is now on disk: 76 hand-judged rows in `tests/fixtures/extraction_*.jsonl`.
Design:
1. Features, all cheap and explainable: relation; subject/target length; first
   token POS class; presence of a finite verb; head-noun concreteness from the
   system's own graph; **embedding coherence** between subject and target
   (GloVe, already loaded) *within this relation*.
2. Fit a logistic model on the tuned fixture + holdout-1, evaluate
   leave-one-article-out on holdout-3, then once on a NEW list. Threshold the
   score, and keep the structural rules as a cheap pre-filter in front of it.
3. Do NOT read coherence alone as truth: an earlier attempt showed a GloVe cosine
   gate could not separate ten acceptable propositions from seven false ones
   (endpoint similarity is orthogonal to relation truth). It is one feature among
   several, and the ambiguity/correction paths stay in front.
4. If the learned score cannot beat ~60% leave-one-article-out, say so and stop
   adding machinery: the honest conclusion would be that the reader needs deeper
   syntax (a real dependency parse), not more features.

## Phase 6b-1 — RESULT: the marl defect was a NAME collision, not polysemy

Root cause: `what is marl?` → "a Jamaican reggae singer" because the fetched page
was about **Bob Marley**; the topic matched as a PREFIX of a longer name. Not the
extractor, not the sense model — the reader accepted a page about a different
word.

`_names_word(concept, evidence)` — standalone word, `+s`/`+es`, `y→ies` — is the
invariant, applied to the **source sentence**. Where it is applied is the whole
design:

| check on | consequence |
|---|---|
| the stored fragment | refuses 602 TRUE definitions whose subject was stripped ("cat → the only domesticated species of the family Felidae") |
| the source sentence | refuses only pages about another word |

Two legitimate exceptions preserved: a pronoun subject whose referent comes from
the query ("It is a decentralized database." → blockchain), and subject-stripped
stored text.

Measured after withdrawing the one collided row: `marl` → "an earthy material rich
in carbonate minerals, clays, and silt"; `cat` and `loess` unchanged. `jaguar`
also became answerable (it previously fell through to "outside what I know")
because the paragraph reader fixed the input.

Bulk repair is refused on purpose: a pass that cannot see the source sentence
cannot tell a collision from a stripped subject, and 602 candidates are mostly
true. `scripts/retract_unanchored_definitions.py` reports the class and withdraws
single concepts explicitly.

### Phase 6b-2 — genuine polysemy (next)
What remains is real multiple-sense selection, not collisions: `bank` (river vs
financial), `bass` (fish vs instrument), `java` (island vs language). Design:
1. store an evidence-context vector per row (mean GloVe of the sentence);
2. a new `is_a`/definition whose context cosine to an established sense is
   < 0.25 is recorded as a SEPARATE sense, not a competitor;
3. on read, select the sense closest to the question's context; if the top two
   are within a small margin, say the word is ambiguous (the path that already
   answers `bass`).
4. Falsifier: if leave-one-context-out selection cannot beat "always pick the
   dominant sense" on a set of 20 polysemous words, do not ship it.

## Phase 6b-2 — RESULT: senses, falsifier first

The falsifier ran before anything was wired in (`scripts/sense_selection_experiment.py`):
leave-one-out nearest-centroid sense selection over 19 polysemous words with
imbalanced evidence.

| mechanism | accuracy |
|---|---|
| context-vector selection | **96/116 = 83%** |
| always answer the dominant sense | 59/116 = 51% |

Beats the baseline by 32 points, so the mechanism ships.

Wired:
* every definition stores an **evidence context vector** (mean embedding of the
  sentence it came from);
* `DefinitionStore.select_by_context` selects the sense nearest the question's
  content words and reports `ambiguous` when the top two are within 0.05;
* `process_turn` answers *"hmm, bass could mean a few different things — which one
  do you mean?"* instead of guessing;
* a question with **no** usable context falls through to the dominant sense. A
  test pins that, because a sense model that "succeeds" on context-free questions
  is guessing.

Honest limit: terse questions ("what is a bass guitar?") carry too little context
for selection; the mechanism earns its accuracy on sentences, not noun phrases.
That is the same asymmetry the experiment measured, and it is why the dominant
sense remains the default.

### Data hygiene note
The probe definitions used to demon­strate the mechanism were written with
`source="chat"`, and first-hand testimony outranks ingestion **by design**, so
they dominated real answers for `bank` and `bass` until withdrawn. Lesson: never
probe the live store with high-testimony sources; use a temp root, or withdraw
immediately.

### Next (6c): composition and reasoning, not more ingestion
Ingestion is now instrumented at every layer that failed: reader, extractor,
admission, definition anchoring, sense selection. The next visible gaps are
compositional:
1. coreference (`Since soil has ..., it contains ...` files the second clause
   under "habitats");
2. multi-sentence answers that require chaining two propositions;
3. the same evidence-context machinery reused to *rank* which chart of a concept
   to speak first, instead of a fixed ordering.

## Phase 6c — RESULT: composition (coreference + conjoined questions)

### Coreference
`_resolve_pronouns` runs before extraction, on two structural cues and no
knowledge: RECENCY (last mentioned subject) and NUMBER (they/these → plural,
it/this → singular); inside a sentence the antecedent is the subject of the clause
before the pronoun.

Measured on the live Soil article: the sentence *"Since soil has a tremendous range
of available niches and habitats, it contains a prominent part of the Earth's
genetic diversity"* used to be stored as `habitats | has_property | ...`. Now the
whole article yields 5 rows, **every one with subject `soil`**, and `habitats` is
gone as a subject. River article unchanged.

### Conjoined questions
`_compound_answer` splits on a conjunction followed by an **interrogative** only
(`tell me about salt and pepper` stays one topic — pinned by a test), resolves a
pronoun in the second part to the first part's topic, and guards against recursing
into its own parts.

Scope, stated plainly: composition makes the answer COVER both questions. The
quality of each part is the knowledge's problem — `where do bees live?` currently
answers with web noise about "eating live food", which composition cannot fix.

### Deferred: claim ORDERING by question context
The composer already selects by the asked relation (`_ASK_CUES`), so the remaining
win is ranking tail claims by relevance to the question's context. Not done here
because it needs (a) an embedder inside the composer and (b) a measurable
baseline of "which claim is spoken first" before the change. Doing it without the
baseline would be a change nobody can evaluate — the same trap as the 74% tuning
number.

### Next (6d): answer QUALITY on single questions
`where do bees live?` → "Eating live food is considered a real delicacy". The
relation reader answers from a web sentence that mentions the words but asserts
something else. That is a retrieval/attribution problem, not extraction: the
candidate answers must be scored by whether they ANSWER the question (relation
type + subject match), not by whether they CONTAIN the words.

## Phase 6d — RESULT: attribution (a topical reply is not an answer)

Measured before:

    where do bees live?       -> "bees is the only extant members of the tribe Apini"   (identity)
    what do bees eat?         -> the same identity sentence                             (not food)
    what is basalt used for?  -> basalt's definition                                    (not use)
    where do penguins live?   -> correct ("live ... in the Southern Hemisphere")

Root cause: the relation reader runs first but returns None when nothing is stored
for that relation, so the identity path answered a question it was not asked.

`_answers_asked_relation` gates the reply against the relation the QUESTION asks.
Writing it reproduced the exact fallacy it removes, twice — both now pinned by
tests:

| false positive | why | rule |
|---|---|---|
| definition passed as a use-answer | a long Britannica answer mentions "used" somewhere | the cue must sit AFTER the subject in the SAME sentence |
| definition passed again | `"in "` was in the used_for cue list and matched "rich **in** magnesium" | a cue must be specific enough that its presence MEANS the relation |

Unknown relation → honest AND useful:

    i don't know what it is made of yet — what i do know: Water is a transparent,
    tasteless, odourless liquid (H2O) essential for all known life.

Correct answers untouched: penguins still answers with its habitat sentence, and a
definition question still gets a definition.

### Next (6e), in order
1. **Answer the relation instead of admitting** — when the relation is unknown,
   a targeted fetch for that relation ("where do bees live") is the human move,
   and the reader can now be asked for it specifically.
2. **Ordering of claims by question context** (deferred from 6c) — now that
   attribution exists, the composer's tail claims can be ranked and measured
   against the same answers.
3. **Stray curiosity questions**: "what is water?" appended "i don't have
   penguins yet. what should I know about it?" — a gap question from an earlier
   turn attached to an unrelated answer. It must be scoped to the current topic.

## Phase 7 — RESULT: the template inventory, measured two ways

Two instruments, because "how many templates are in the source" and "how much of
what it says is a template" are different questions.

### `scripts/template_audit.py` — the source inventory
53,958 string literals; **3,962 (7.3%) are authored prose** (>=4 words, a real
sentence). Concentrated:

| file | authored prose literals |
|---|---|
| `chat/engine.py` | 282 |
| `chat/response_gen.py` | 181 |
| `chat/constants.py` | 181 |
| `chat/engine_self_query.py` | 104 (+17 slot templates) |
| `language/prefrontal_workspace.py` | 113 |

### `scripts/template_hits.py` — what actually gets said
39 probe turns, matching replies against every prose literal verbatim:

**6/39 = 15%** contained an authored sentence. **Every hit was in the self/social
register** — "who are you", "do you dream?", "are you alive?", "tell me a joke",
"what is love?", "i think you are wrong". No knowledge answer was templated.

That is the finding that matters: *generation already works for knowledge; the
SELF was being recited.* The templates were not spread evenly — they were exactly
where a person most needs to speak about themselves.

### Converted to state reports
| question | before | after |
|---|---|---|
| who are you / your name / what can you do | "an ai that learns by talking, not a person" | "i hold 3828 propositions… i'm currently trying to learn X" |
| do you dream? | anecdote about running simulations | "N waiting to be replayed, M replays run, K patterns promoted" (`HippocampalReplay`, `Consolidator`) |
| are you alive? | "a lamp that learns" | "i'm running with 3828 propositions, and no body to be tired in — what would you call it?" |

Routing defect found on the way: **"what is your name?" was answered with the
dictionary entry for "name"** ("Name is a term used for identification by an
external observer") because the self router abstained and the definition path
treated `name` as a world concept. Agent-identity is now checked before any world
lookup, guarded so "do you remember my name?" still routes to user-identity.

Rate: **15% → 10%**, and the instrument now flags my own new frames as templates —
it counts authored prose regardless of taste, so the number cannot be improved by
writing prettier templates.

### Remaining, in order
1. `tell me a joke` still returns "my joke circuits are still warming up" — the
   graph can generate incongruity pairs; that is the next real conversion.
2. "what is love?" / "i think you are wrong" — social register, still authored.
3. `chat/constants.py` (181 prose literals) is the biggest single block; each must
   either name the measured defect it prevents or move to a generated path.

## Phase 7b — RESULT: the joke, diagnosed

'my joke circuits are still warming up' was indistinguishable from 'the path never
ran'. `_joke_diag` (stage / pool / candidates / unverified) now records why an
attempt abstained. Three real causes, in discovery order:

1. **One random anchor.** 5 of 6 requests hit `no_candidates`: the anchor X was a
   single draw and most anchors have no shared frame Z with a distant sibling Y.
   Fix: viability filter (Z needs ≥2 neighbours) plus a bounded retry that samples
   another anchor — literally "try another frame".
2. **Reversed direction.** Y was taken from Z's *outgoing* edges, so the punchline
   "they both <rel> Z" asserted the opposite edge: *"what do tree and living
   organism have in common? they're both kinds of plant."* Fix: Y is discovered
   from the edge key list where `key == (Y, Z)`, so direction is right by
   construction.
3. **No novelty.** Ranking always preferred the same recognizable pair. Recently
   used `(Y, Z)` pairs are excluded.

Three *attempted* fixes are kept in the code as comments because each silently
abstained on every joke while proving nothing: label-based edge verification
matched duplicate nodes; id-based verification of Y failed on graph twins
(`oxidation` exists twice); `ConceptEdge` carries no `source`/`target` — the
direction lives in the `edges` **key**.

4. **The bound was concepts.** The pool is the 49 seeded recognizable labels; only
   a couple form a bisociation pair. A second pass now draws from learned concepts
   (degree ≥ 2, has an embedding, meta excluded, top 400 by degree).

Measured: **2 distinct jokes / 8 requests → 6 distinct / 8**, abstentions 2. The
new ones are true ("number and numeral … both kinds of numbers") but truistic.
Humour *quality* remains open; truth does not.

## Phase 7c — RESULT: the instrument was wrong, and replay was empty

### The template inventory over-counted by 6 points
The first count reported 3,962 / 53,958 = **7.3%** authored prose. It was counting
**docstrings** and **keyword rows** (`"hi hey greeting sup"`) as templates —
including 181 of them in `constants.py`, a file that holds no reply prose at all.

Corrected (`test_template_budget.py` pins it as a ratchet):

| | count |
|---|---|
| authored prose | **661 / 51,210 = 1.3%** |
| `engine_self_query.py` | 127 |
| `engine.py` | 85 |
| `response_gen.py` | 82 |
| `engine_reasoning.py` | 38 |
| `constants.py` | **0** |

The lesson is the doctrine applied to instruments: a number that would justify a
refactor has to be justified itself. The remaining prose mass is the stance /
opinion family (`i'm still forming a view on X`, `i don't have a fixed stance on
X`) — near-duplicate phrasings emitted from several sites, which is the next
consolidation.

### The replay buffer was genuinely empty
`do you dream?` answered "nothing is waiting to be replayed" and that was true:
`HippocampalReplay.add_experience` was called only from reasoning-chain hops and
unresolved queries, so ordinary conversation never encoded an episode.

`_encode_episode` now deposits each turn's salient concept pairs at the top of
`process_turn` (early returns included), weighted by novelty. Measured: 4 turns →
11 queued experiences; 30 turns → **661 replay cycles** with consolidation running.

**Known noise:** the verb/adjective filter is incomplete. `colonise` is caught via
the extractor's predicate; `moves`, `weathers`, `bare` are not, because extraction
picks a different predicate for those sentences and this engine has no `_is_verb`
(the attribute does not exist — the first version of the filter therefore filtered
nothing). The fix is one shared POS test instead of three partial ones.

## Phase 7d — ROOT CAUSE: the verb test never ran, and when it ran it was wrong

The noise ("moves" and "bare" as replay episodes; "found"/"next"/"outside"/"parts"
as research topics) had **three** independent causes, all fail-open — no crash, no
log, no test.

### 1. Wrong accessor (silent no-op)
`_is_verb` is defined on `DorsalArgumentParser` (`comprehension.py:481`). Every
chat-layer caller probed `getattr(self.comprehender, "_is_verb", None)` —
`DualStreamComprehender`, which never had the method. The `getattr` default made
the whole test vanish: curiosity's topic filter, gap detection, episode encoding
and the declarative-sentence test all ran with `is_verb=None`.
Fix: `DualStreamComprehender._is_verb` delegates to `dorsal` — one accessor that
repairs every present and future caller.

### 2. The lemmatiser produced non-words
```
moves -> "mov"    carries -> "carri"    lives -> "liv"
```
`_normalize_verb` stripped `es` from every `-es` word using a hand-maintained
exclusion list, so no third-person singular verb could ever match `_BASE_VERBS`
("move", "carry"). **Every 3sg verb in the system failed the lexicon test.** The
rule is now inverted: strip `es` only where the stem ends in a sibilant
(`watchES`, `fixES`); otherwise the `e` belongs to the stem.

### 3. Token-local rule for a clause-level ambiguity
The `-s` branch treated a following preposition as proof of a plural noun — but
`"moves through"` and `"weathers into"` are the *same token shape* as
`"creatures rely"`. Only the subject's number distinguishes them, which a
token-local test cannot see. A preposition now implies a verb when the stem is a
known base verb.

### And then the fix removed the need for the filter
`_encode_episode` now builds episodes from **parse roles** (agent / patient /
predicate) with an SVO fallback, instead of a fourth local POS approximation.

| | buffer |
|---|---|
| before | `[('sediment','moves'), ('moves','estuaries'), ('basalt','weathers'), ('lichens','bare'), ('bare','rock')]` |
| after | `[('sediment','move'), ('basalt','minerals'), ('river','carry')]` |

**Lesson for the log:** a filter whose failure mode is `None` is worse than no
filter — it looks installed. Every `getattr(x, "pred", None)` that guards a
behaviour should be paired with a test asserting the attribute *exists*.

## Phase 8 — RESULT: the live chat probe

`scripts/chat_probe.py` holds a 20-turn conversation (greeting, disclosure,
questions, correction, recall, joke, self-question, emotion, farewell) and flags
what a person would notice: authored sentences verbatim, repeated forms,
disclosures with no follow-up, echoes, internal-vocabulary leaks.

### Found and fixed
| defect | before | after |
|---|---|---|
| echo ack | `got it — from what you said, i've had a long day, my exam got moved up a week — i'll keep that as a rough picture…` | names the topic and asks a question |
| adverb disambiguation | `what should we learn next?` → `hmm, Next could mean a few different things` | honest "no definition for next — only a list of things it can mean" |
| pointer page as definition | `bass is Bass or Basses may refer to.` | `i don't have a definition for bass yet — …` |

Three quarters of the "ambiguous" replies came from the pointer-page path, not the
sense hook: it took the question's LAST word as the concept, and the graph holds
junk nodes (`next`, `found`, `parts`) so "is a node" was no test at all. Ambiguity
now requires **two or more senses**.

Measured: echo 2 → 0, no-question 7 → 5. Template hits stayed 8 — four of the eight
are my own new state-composed frames, which the instrument counts deliberately.

### Still open (from the same probe)
1. **A correction is acknowledged as agreement.** `that's wrong, bees eat honey not
   nectar` → a conciliatory reply, nothing retracted or stored as a correction.
2. **User recall.** `do you remember what my bird is called?` → an answer about
   RAVANA's own settled self, not `pip`. The fact was stored two turns earlier.
3. **Junk concepts drive topic continuity.** `hi` → `hello. we were on next.`
4. `thanks for talking with me` → `yeah, talking. what do you make of it?` — no
   gratitude response.

## Phase 8b — RESULT: the three probe findings, root-caused

### 1. A correction was read as a reaction
`that's wrong, bees eat honey not nectar` → *"glad you felt that — i'm listening.
sources disagree — one says act, another says underlying concept for legal wrong."*

Three causes in a row:
* `is_reaction()` claimed the turn (a correction is not an aside — a reaction is now
  required to be ≤ 6 words and never a turn the correction detector claimed);
* the correction circuit runs at the **end** of `process_turn`, but the definition
  path returns before it, so it never ran — corrections are now intercepted **early**,
  right after `observe_user_query`, before any knowledge lookup;
* the detector was punctuation-brittle: `that's wrong` needed the apostrophe,
  `that is wrong` matched nothing, `\bwrong[!.]` could not match `wrong,`.

After: *"thanks — i'll be more careful there. what should i have said?"*, with no
appended clause (a closed turn now stops the post-processing annotators).

### 2. User recall: hijacked, then over-strict
* `_route_self_query` answered a question about the user's bird with *"that's about
  me, not you — i'm still quite unsettled about who i am"*. A recall question
  carrying a user possession is not introspection; the gate now abstains.
* The entity linker required the head word **verbatim**, so `bird` could never reach
  a stored `quail`. It may now bind semantically with a margin.

**Honest limit, measured:** `cos(quail,bird) = 0.373`, `cos(hamster,quail) = 0.354`.
GloVe at 64 dimensions cannot separate those, so synonym recall answers *"honestly,
i don't have that stored — what was it?"* rather than guessing. The bar was not
lowered to manufacture a success. The real fix is a learned taxonomy: once
`quail is_a bird` is in the graph, the lookup is a traversal, not a similarity
guess. That is the next item.

### 3. Junk concepts steered topic continuity
Every GloVe-known word became a graph node, so `next` became a concept and a
greeting became *"hello. we were on next."* Node creation now rejects verbs,
prepositions, conjunctions and closed-class adverbials; the reference move refuses
to name a non-concept.

### Instrument lesson
`chat_probe.py` shared the live store, so a malformed fact captured by an earlier
run (`bees eat honey not nectar you are wrong`) was spoken back later and made
unchanged code look broken. The probe now runs in a temp data root. **A probe must
not write into the store it is measuring.**

## Phase 8c — RESULT: recall by taxonomy, not by cosine

`cos(quail, bird) = 0.373` and `cos(hamster, quail) = 0.354`. At 64 dimensions the
embedding cannot tell those apart, so no threshold can both answer "my bird" and
refuse "my hamster". The mechanism is taxonomy, not a bar.

`_hypernym_path` walks learned `is_a` rows and graph `is_a` edges, breadth-first,
bounded. `_link_recall_entity` tries it **before** cosine: a learned
"a quail is a small bird" makes `bird` reach the stored quail squarely.

| query | before | after |
|---|---|---|
| `what is my bird called?` (taxonomy learned) | web definition of "called" | `your quail's name is pip.` |
| `do you remember what my bird is called?` | "that's about me, not you…" | `your quail's name is pip.` |
| `what is my hamster called?` | web definition of "called" | `i don't have a name stored for your hamster. what is it?` |

### The instrument defect underneath
The stores anchored their root by walking **up from `__file__`** looking for
`data/props.jsonl` — so they were pinned to the source tree and **no working-directory
change isolated them**. Tests and probes wrote into the real store: an invented
`a zorblat is a zorbling` from one run made a later test fail that asserted it did
not exist. `LearnedProps` now honours `RAVANA_DATA_DIR`; the taxonomy tests use
per-run unique tokens; 12 polluted rows were retracted.

### Honest limit
In a **fresh** store with no learned taxonomy, `my bird` does not resolve to a
stored `quail`, and the reply is the honest *"i don't have a name stored for your
bird. what is it?"* — not a guess. Closing that gap is a learning task, not a
matching task: when the user names an unfamiliar entity, RAVANA should learn its
hypernym (`quail is_a bird`) from the web, which is exactly what its curiosity
question ("you mentioned quail — what is it?") is asking for.

## Phase 8d — RESULT: the curiosity loop closes itself

RAVANA asked *"you mentioned momo — what is it?"* and never answered its own
question, so category recall had no taxonomy edge to walk.

`_learn_entity_hypernym` reads the article when the user names something unfamiliar,
keeps the `is_a` row the extractor confirms, and learns **one hop further up** so
the hierarchy is walkable. Bounded: one entity per turn, one extra hop.

### Five defects between "fetch the page" and "a usable edge"
| defect | effect |
|---|---|
| appositive | `Pangolins , also called scaly anteaters , are mammals` → `pangolins \| called \| scaly anteaters are mammals…`; the page yielded **zero** rows |
| parenthetical | the Axolotl article opens with IPA + synonymy in brackets; nothing extracted |
| case | rows keyed on `Pangolins`, looked up `pangolins` — the row existed and was invisible |
| number | rows keyed on the plural a sentence uses, callers ask the singular |
| head-only hypernym | `mammals of the order Pholidota` matched only `pholidota`, never `mammal` |

Plus two accounting bugs: a fetch that taught nothing consumed the turn (the pet's
*name* `momo` was tried before the species), and `add_sentence` returns 0 for an
existing row so "already known" looked like failure.

**Measured:** `i keep a pangolin named momo` → `what is my mammal called?` →
`your pangolin's name is momo.` (was: *"i don't have a name stored for your
mammal"*).

### Honest limit
Two hops up still fails: `axolotl is_a mole salamander` is learned, but
`salamander is_a amphibian` is not, so `what is my amphibian called?` answers with
an honest gap. The recursion is written but did not fire in the measured run —
next item is to verify the one-hop recursion actually executes, and then to make
the walk depth adapt to how far the question reaches.

Also fixed: `_curiosity_tracker()` is the accessor; four call sites probed the
non-existent `_gap_tracker`, so those filters silently did nothing.

## Phase 8e — PARTIAL: multi-hop taxonomy, and a blocker worth naming

### What now works (measured against the populated store)
```
i keep a pangolin named momo  ->  what is my mammal called?   -> your pangolin's name is momo.
i have an axolotl named bloop ->  what is my amphibian called? -> your axolotl's name is bloop.
```
Two hops traverse: `axolotl → species of mole salamander → group of amphibians`.

### Three fixes that made the edge reachable
| defect | fix |
|---|---|
| long participial tail kills extraction | `_claim_prefixes` cuts at structural boundaries — `"Salamanders are a group of amphibians typically characterized by…"` extracts nothing, its copula prefix extracts `is_a` |
| a fresh engine has no `_learned_props` | every write raised `AttributeError` inside a bare `except`, so the learning path was a silent no-op **on first use**; the store is created on demand |
| candidate list empty without the curiosity tracker | falls back to the utterance's content words |

### The blocker, stated plainly
In a **fresh data dir** (`RAVANA_DATA_DIR=temp`) no learning fires at all:
`_learned_props` is never created, so `_record_own_reply`'s hook never reaches
`_learn_entity_hypernym`. Every result above was measured against the **populated**
store — and "it works on my data" is not the same claim as "it works".

Next step is therefore not a new feature: it is to run the whole learn-and-recall
loop against an empty store and make it work there. Until then the taxonomy is
demonstrated, not dependable.

## Phase 8f — RESULT: the empty store works (the blocker was mine)

Ran the loop against `RAVANA_DATA_DIR=temp` and it failed completely. Three causes,
all introduced by me, all swallowed by bare `except`:

1. **`LearnedProps`' `RAVANA_DATA_DIR` branch called `self._load()`** — a method that
   does not exist. The branch was added so probes could isolate, and it broke store
   *construction*: on a fresh data dir the prop store was never created, so every
   write was a no-op.
2. **`extract_sentence` was never imported in `web_learning`** at module level, so the
   targeted hypernym path raised `NameError` inside the same kind of bare except. The
   path had never actually executed — the populated-store results came from the
   *general* learner, not from this code.
3. **A fetch that teaches nothing consumed the turn's budget**, so after the pet's
   name the species was never tried.

### Measured on a fresh store
```
i have an axolotl named bloop
  -> axolotl is_a species of mole salamander      (one hop, from the article)
  -> salamander is_a group of amphibians          (second hop, by the recursion)
what is my amphibian called?  -> your axolotl's name is bloop.
what is my salamander called? -> your axolotl's name is bloop.
```

`test_fresh_store_learning.py` runs the whole loop in a **subprocess** with a temp
`RAVANA_DATA_DIR`, so it cannot pass on inherited state.

### Pattern worth naming
This is the fourth mechanism in this codebase found disabled by a swallowed
exception or a `getattr(..., None)` default: `_is_verb`, `_gap_tracker`,
`_load`, `extract_sentence`. Each looked installed, each did nothing. The rule that
keeps proving itself: **a filter or hook whose failure mode is silence must be
tested against an empty state, not against a store that already works.**

## Phase 9 — RESULT: the silent-failure bug class, killed statically

Four mechanisms had been found dead by the same defect — a name that does not exist,
hidden behind a bare `except`. Finding them one conversation at a time was not
working, so the class was attacked directly. `pyflakes` over `ravana/src` reported
**44 undefined names** and, added here, **four orphaned blocks**.

| finding | consequence |
|---|---|
| `engine_self_query`: a helper pasted **inside** `_route_self_query` | ended the function early; its entire self-answer composer was unreachable (my own damage) |
| `engine_generation`: same paste inside `_metaphor_for_category_error` | the Lancaster metaphor path never ran |
| `engine.py`: `_norm` never defined | the duplicate-answer check never executed |
| `engine.py`: `_st` never defined | every appraisal silently used dominance 0.5 |
| `web_learning`: `_observe_retirement(text)` | `text` undefined; the retirement observer never ran |
| `surface_realizer`, `web_learning` | dead second `return`; a 19-line duplicate function with no `def` |

Plus missing imports (`List`, `Callable`, `Tuple`, `Dict`, `RELATION_TYPES`,
`SwitchDecision`, `SelfModel`) that would have raised only when reached.

`pyflakes` is now a dev dependency; `test_no_silent_dead_code.py` asserts **zero
undefined names** and **zero unreachable statements after a return**, on every run.

Smoke test unchanged: identity reports state, definitions answer, entity recall works,
jokes generate.

## Phase 10 — RESULT: social acts (the register a person notices most)

Three defects from one probe run, all in the social register:

| before | after |
|---|---|
| `thanks for talking with me` → `got it — talking. tell me more about it?` | `anytime. what would you like to talk about?` |
| `thanks, but what is a river?` → `you're welcome. what would you like to talk about?` (question lost) | `A river is a natural stream of fresh water…` |
| `goodbye` → `bye. see you around. sources disagree — one says natural stream…` | `bye. see you around.` |

### Causes
* The social gate only knew the comprehender's `speech_act`, which labels an
  utterance **topical** when trailing content carries meaning (`for talking with me`).
  An utterance that **opens** with a thanks/farewell token is that act — up to nine
  words, never when it contains a wh-clause.
* The first fix for the swallowed question set `intent = None`, which fell straight
  into the regex fallback that re-matched `thanks` — **the guard undid itself**. The
  fallback now respects the same rule.
* A social act is a **complete turn**: the source-disagreement annotator and the
  curiosity appender were both bolting text onto `you're welcome`. `_turn_closed`
  now covers this path.

Also: the self-report said *"i'm currently trying to learn **that's**"* — a
contraction had become a curiosity gap. `candidate_terms` takes the head before any
apostrophe.

Probe: 20 turns, template 8 (four are my own state-composed frames), echo 0,
no-question 5, leak 0.

## Phase 10b — RESULT: mechanism answers are about the EVENT

`why do rivers flood?` → *"rainfall leads to runoff, and runoff leads to river"* —
adequacy **1.00**, and the wrong question. The chain walked backward from the noun
`river`, so it explained what makes rivers; the predicate `flood` was dropped from
the question entirely. A true, confident non-answer — the same family as Phase 6d.

| fix | measured effect |
|---|---|
| the question's predicate (and inflections) seeds the chain | `why do we sleep?` still chains correctly |
| if the graph does not know the event, say the mechanism is unknown | `why do rivers flood?` no longer asserts a false mechanism |
| when the event IS known, the subject is **not** also seeded | the first version seeded both and the subject chain won the grade — the wrong answer survived the fix |
| admission phrasing puts the subject inside the frame | `i don't know why it happens about plants` → `i don't know why that happens to plants` |
| a definition may not be keyed on a clause | `plants grow` held *"A plant life cycle is …"* and an answer recited *"Plants grow is …"*; refused at write time, two rows retracted |

### The guard paid for itself
`test_no_silent_dead_code` caught an undefined name I introduced **during this edit**
(`_ask`, from an old branch of the admission template). First time the net caught
something instead of me having to find it later.

## Phase 11 — RESULT: curiosity is answerable

`what should we learn next?` → *"i don't have a definition for next yet — what i found
is just a list of things the word can mean"*. The question was parsed as a definition
request for the word **next**. It is a question about the DRIVE.

`_curiosity_intent_answer` answers from state: the queue, else the selector, else the
open gaps, else an honest *"nothing is queued — what are you curious about?"*.

Measured: **"two things are pulling at me: destruction and monsoon. which should we
take first?"**

### Three defects surfaced underneath
| defect | fix |
|---|---|
| the selector returned `[]` unless the **background thread** was running, so an idle system claimed nothing was queued | `force=True` reads the same selector without the budget gate |
| proposals were adverbs and system vocabulary (`early`, `global`, `response`) | shared closed-class test + adverb morphology + seeded adjective list — no topic list |
| after `i keep a quail named pip` it asked *"you mentioned quail — what is it?"* in the same turn it learned quail's hypernym | a gap that closes during the turn is no longer a gap |

One test change is worth recording: I first banned `structure` as a topic, then
removed it — it is a real English concept, and banning it would be exactly the
authored word-list the doctrine warns against. The ban stays structural.

## Phase 11b — RESULT: the ack names what happened

| before | after |
|---|---|
| `i've had a long day, my exam got moved up a week` → `got it — week.` | `got it — your exam. how are you holding up with it?` |
| `the weather changed suddenly` → `got it — weather. how are you holding up with it?` | `got it — weather. what made you think of that?` |

The topic was the **last content word** of the sentence, so a person's stressful news
was answered with the word "week".

### Two richer attempts, both recorded in the code
* `extract_sentence` on the first clause returned subject **"i've had"**;
* on `"my sister is visiting next month"` it returned the **relation itself** — the
  reply would have said *"your sister is_a"*;
* the parser read **"my"** as the agent.

Casual first-person speech is precisely where both tools are weakest. The ack therefore
uses the shallow structural cue that survives it: the possessive noun phrase.

Second defect in the same path: a **world statement** was answered as a feeling. A
personal follow-up now requires a first-person cue; otherwise the follow-up asks about
the remark.

**Lesson:** when two principled tools disagree with obvious human reading, the answer is
not a third tool — it is the shallowest cue that is actually reliable on that input, and
a note in the code saying why the deeper ones failed.

## Phase 12 — RESULT: it learns from a correction

A correction is the highest-quality evidence the system ever gets: the user says a
claim is wrong **and** what is right. Four defects stood in the way.

| defect | fix |
|---|---|
| the personal-ack path swallowed corrections (`got it — bees. what made you think of that?`) because it runs **before** `observe_user_query`, so the flags weren't set | it asks the detector directly and defers to the correction circuit |
| the ack was honest but nothing was **stored** — asking again repeated "i don't know what bees eat" | a world claim in the correction is extracted and written with `source="correction"`, which outranks chat and web by design |
| the correction **marker** defeated extraction (`that is wrong, bees eat…` yields nothing whole) | the marker is stripped, then the clause extracts cleanly |
| a **target** could be a whole clause (`honey not nectar you are wrong`), asserted back verbatim | a target ends at a clause marker, a contrastive "not", or a subject+auxiliary pair |

```
U: what do bees eat?
A: i don't know what bees eat — what i do know: …
U: that is wrong, bees eat honey not nectar
A: thanks — i'll be more careful there. what should i have said?
U: what do bees eat?
A: Bees eat honey.
```

Also fixed: agreement in the admission frames (`what bees eats` → `what bees eat`), and
the one such row already in the store was retracted.

### Note on process
The static guard caught `ctx` referenced in a scope that has no `ctx` — the second time
in two phases the net caught a mistake before it shipped.

## Phase 12b — RESULT: a repair is not a recollection

```
U: sorry, i mean they make honey from nectar
A: you mentioned: "that's wrong, bees eat honey not nectar"     ← the PREVIOUS turn
```

The repair was treated as a request to recall: an episode was picked by content-word
overlap and **quoted back verbatim**.

| change | why it was needed |
|---|---|
| recall abstains on repair frames (`sorry, i mean`, `i meant`, `let me rephrase`) | a repair is a restatement, not a question about what was said before |
| `_reconstruct_gist` returns **empty** with no structured facts | a "gist" with nothing but the raw transcript is a quotation, and quoting is the one thing a person never does |
| every caller treats empty as "nothing here" and falls through | without this, the repair turn was answered with a **blank reply** — worse than the echo |

Measured after: `sorry, i mean they make honey from nectar` → *"got it. tell me more
about it?"*; the corrected fact survives; `what do bees eat?` → *"Bees eat honey."*

### Pattern
Three consecutive phases where the honest answer was worse than the wrong one until the
callers were fixed too: removing an echo produced a blank, and removing a chain produced
a non-answer. **When you delete a bad output, check what fills the hole.**

## Phase 13 — RESULT: regression sweep found two of my own mistakes

Running the chat/language suites caught two defects introduced by recent work.

| finding | cause | fix |
|---|---|---|
| `web_direct_answer` withheld a valid snippet — the whole path went silent | my definition guard refused `speed of light` because **"light" is verb-capable** | refuse only a **clause** (verb immediately preceded by a subject); `speed OF light` passes, `plants grow` does not |
| `test_web_direct_answer_learns_from_the_snippet` failed | the shared store already held `speed of light` (from an earlier run) and the engine is **internal-first by design** | the test states its assumption (`RAVANA_WEB_REFRESH_DEFS=1`) instead of depending on store emptiness |

### Suite state, stated honestly
`tests/unit` as a whole has **long-standing failures** (recorded since before this work)
and takes longer than a 10-minute budget, so it is not a usable signal. Every suite
touched in this stretch passes: 56 (speech-act/plan/relations/wellformedness) + 15
(answer-learning bridge) + 18 + 8 + 12.

**Lesson:** a guard that fixes one bad case can silently disable a working path — the
web-answer silence was invisible until a test that depends on it ran. Guards need the
same treatment as filters: prove a GOOD case still passes through them.

## Phase 13b — RESULT: no authored essay for abstract questions

```
what is love?
before: i don't think there's one clean answer to what that really means — it's
        something each of us kind of arrives at. what does it mean to you?
after:  i don't have anything settled on that yet — how would you describe it?
```

The old fallback was prose the system could never revise by learning — exactly the
class the doctrine forbids. The new fallback reports where the concept sits in what has
been learned (named neighbours when the graph has them), or says plainly that nothing
is settled.

Concrete concepts are untouched: `what is music?` still answers from its definition, and
the test pins that so a future edit cannot silence the definition path while fixing the
abstract one.

### Where the remaining authored prose lives
The probe's remaining template hits are almost all **my own state-composed frames**
(correction ack, "how are you holding up with it?", the self-report). The instrument
counts them on purpose. Genuine authored prose is now down to a handful of short
structural frames — the target of the original audit is essentially met for generated
answers; what remains is vocabulary, not paragraphs.

## Phase 14 — RESULT: a missing measurement is not a verdict

```
U: (after "my dog died yesterday")
U: i am so tired of everything
A: oh nice. that's really good to hear.
```

Three separate paths converged on that answer, and each is the same mistake — treating
the ABSENCE of a signal as a signal.

| path | defect | fix |
|---|---|---|
| social affect branch | scored a word with the evaluative-polarity map although the disclosure detector had **abstained** | an abstention is not mild positive affect → fall through to the pipeline |
| disclosure detector (adaptive) | z-score of a *contentless* utterance against a baseline the loss turn had dragged down → positive | at least one **scored affect term** is required |
| disclosure detector (magnitude) | **distress habituated**: after one loss, "i feel awful" read as `neutral` | a first-person affect attribution decides on its **own sign**; the adaptive band gates INTENSITY, not EXISTENCE |

Measured after:
```
i feel sad today          -> i hear you. feeling sad is a lot. what's behind it?
i am so tired of everything -> i hear you. that sounds really hard. what's behind it?
i am so happy today       -> oh nice. glad you're feeling happy. what's behind it?
```

### Vocabulary gap reported as one
`awful` is outside the affect lexicon, so it answers *"i don't have a solid grasp on
awful yet"* rather than guessing. The test records this explicitly so a future reader
does not read a vocabulary gap as an empathy failure.

**Design note:** hedonic adaptation is real in brains, but a companion that stops
noticing pain once it is used to it is not a companion. Adaptation belongs in intensity
tuning, never in whether a disclosure counts at all.

## Phase 15 — RESULT: a relation to itself is not knowledge

```
U: tell me about rivers
before: Rivers give rise to a river.        [source: web search]
after:  i don't have a solid grasp on rivers yet. what do you make of it?
```

The subject (`rivers`) and object (`river`) were the same concept across a number
inflection. `response_gen.py` selected the verb with `object=first_target or subject`,
so a missing target silently became the subject: a causal verb was chosen for a
relation between a thing and itself, and the tautology was then stamped with a web
source tag that made it look sourced.

Three places, all the same defect — a guard needed at each boundary:

| site | fix |
|---|---|
| `chat/response_gen.py` | `object=first_target or ""` — a missing object is missing, not the subject |
| `language/surface_realizer.py` | drop the frame when `head(subject) == head(object)` (number/article-insensitive) |
| `language/syntactic_cell_assembly.py` | same self-relation guard in `compose_sentence`, so the composer path cannot re-introduce it |

Measured after:
```
frame rivers->river   -> realize()        == ''    (dropped)
frame rivers->river   -> compose_sentence()== ''    (dropped)
frame rivers->ocean   -> compose_sentence()== 'Rivers flow into ocean.'
chat 'tell me about rivers' -> honest "i don't have a solid grasp on rivers yet"
chat 'what are rivers'      -> unchanged, answers from its real definition
```

The good case is pinned alongside the bad one in
`tests/unit/test_ravana_language.py::test_self_relation_across_number_is_not_asserted`
so a future edit cannot silence the realization path while fixing the tautology.
This is the same lesson as the narrowed clause guard (Phase 13a): a guard without a
passing case is invisible until a test that depends on it runs.


## Phase 16 � RESULT: a definition is prose, not a noun-phrase object

Re-measurement after Phase 15 found the self-relation tautology BACK on the
definition/web path � the Phase 15 guards held on the frame-realization path but
not where `_definition_response` hands a stored definition to the SurfaceRealizer.

```
U: tell me about rivers
before (Phase 15 frame path): i don't have a solid grasp on rivers yet.   [fixed]
regression found:             Rivers give rise to a river.                [source: web]
after (Phase 16):             A river is a natural stream of fresh water ...
```

Root cause: `_definition_response` passed the FULL definition string ("A river is
a natural stream of fresh water...") to `_try_surface_realize` whenever the
definition did not open with the exact queried subject string. `rivers` (plural)
failed that check against "A river is...", so the realizer bound the definition
as a NOUN PHRASE object of `rivers`, took its head noun `river`, and emitted a
causal self-relation stamped with a web source � a tautology dressed as sourced
knowledge. An earlier Phase 15 guard on `_head(subject)==_head(object)` could not
catch it because the "object" was the whole definition, not the token `river`.

Two boundaries, same defect:

| site | fix |
|---|---|
| `chat/chain_walker.py::_try_surface_realize` | new `_looks_like_definition_string` guard: refuse prose (sentence punctuation, copula, >10 words / >60 chars) as a realizer object, so callers fall back to the grounded definition instead of a fabricated clause |
| `chat/response_gen.py::_definition_response` | `_already_leads` now matches the definition's stemmed head noun against the subject's stemmed head, so plural/definite-article variants ("rivers" vs "A river is") are surfaced verbatim/conversationally instead of hitting the bad realizer or the "Rivers is A river is..." fallback |

Measured after:
```
tell me about rivers -> 'A river is a natural stream of fresh water that flows
                         on land or inside caves ...'
what is a river?     -> unchanged, full grounded definition
```
No tautology, no ungrammatical fallback, web source tag no longer attached to a
confabulated clause.

Pinned in `tests/unit/test_definition_string_not_bound_as_object.py` with both the
bad string (`_looks_like_definition_string` True for prose, False for labels) and
the good engine-gate case (definition surfaced, tautology absent) so the path
cannot silently regress again. `tests/unit/test_ravana_language.py` still passes:
the Phase 15 frame-level guards remain intact alongside this new boundary.

Lesson: a guard on one boundary (frame realization) is invisible to another
boundary that bypasses it (definition string passed as a frame object). Each
place a value can enter a constrained subsystem needs its own gate, plus a
passing case that proves the subsystem still works when the guard fires.

## Phase 17 - RESULT: the register a person notices, and the geometry underneath it

Re-measured the template inventory first (the standing ask): `template_audit.py`
now reports **639 / 52,142 = 1.2%** authored-prose literals (was 661), and the
runtime probe reports **5/20 replies** containing an authored sentence (was 6/20,
and three of the five are deliberately-instrumented state-composed frames).
So the remaining problem is not prose quantity - it is **register and reference**.

### 17a - Social acts generalise without a phrase list (and why the first attempt failed)

The farewell rule was a regex of closing phrases. A prototype classifier is the
right mechanism, but the first implementation scored **5/14**: argmax over
exemplar-spread z-scores picked `acknowledgment` for *everything*, including
"what is a river?".

**Root cause - the geometry, not the threshold.** Measured on this repo's 64-D
projected GloVe space: the mean pairwise cosine between the seven class centroids
is **0.839** (max 0.966). Mean-pooled sentence vectors share a large common
component, so every utterance is cosine-close to every class and no threshold can
separate them (the anisotropy result: Mu & Viswanath 2018, *All-but-the-Top*;
Ethayarajh 2019). Subtracting the common mean drops the same figure to **-0.124**.
That is an anisotropy correction, not a tuning constant.

Second defect: a *relative* decision needs a referent. Adding a pooled
**background centroid** ("generic utterance") and requiring a class to beat it
with a **positive margin** - a zero boundary - gives 15/18, with the misses
concentrated in controls the production path cannot reach (a wh-question never
enters the social branch).

Third: a social act is a **formulaic sequence**, not a proposition (Wray 2002).
Measured without that gate: "bees eat honey" -> `greeting`, "the exam got moved up
a week" -> `farewell`. Any SHORT clause sits near the short-utterance centroids in
a mean-pooled space, so geometry cannot see the difference. The gate requires every
content word of the clause to come from the winning class's own exemplar inventory
- the same seed data the prototype is built from, so no extra word list.

Fourth: a leave-taking is about the **speaker's boundary, not the world**. The
store still finds "the weather changed suddenly" close to the parting centroid, so
a closed-class structural gate rejects a clause opening on a definite/third-person
determiner. Measured routing: "catch you later" -> `farewell`, "peace out" ->
`farewell`, "talk soon" -> `farewell`, "until next time" -> `farewell`,
"alright, i gotta run" -> `farewell` (via its tail clause), "the weather changed
suddenly" -> `general` (correctly not a goodbye).

**Second memo finding, adopted.** The `acknowledgment` seed set mixed receipts
("got it", "i see") with bare affirmatives ("yes", "yeah", "ok", "sure", "right").
Those are different illocutionary acts - a receipt claims understanding, "yes"
answers a question - and the mixing is why that class's centroid sat near the
general short-utterance direction and won every input in the first measurement.
Receipts and affirmations are now separate classes; outcomes on the 17-case set are
unchanged (14/17) and the data invariant is pinned in the test.

**A research memo's recommendation, measured and not adopted.** The delegated
literature memo proposed replacing the cosine-over-background rule with a
z-score over each class's own exemplar spread (plus the background guard). A/B on
the same centred store and the same 22 cases: **cosine+bg 16/22 vs z+bg 14/22** -
z is noisier at these seed-set sizes (the memo's own §4.5 puts the relative
standard error of sigma at ~29% for n=7). The rule stays as measured; the memo's
variance-shrinkage mitigation is the way it could return.

Pinned in `tests/unit/test_speech_act_adaptive.py::TestSocialActGeneralisation`.
Known limit: "i'm off now" is still swallowed by the affect guard that protects
"i'm anxious" - an intentional trade recorded in the code.

### 17b - A copular complement is a predicate, not a learning target

```
before: what should we learn next? -> "two things are pulling at me: basalt and wrong."
after:                                  "two things are pulling at me: basalt and cell."
```
"wrong" came from the user's judgement "i think you are wrong about that". A word
filling the predicate slot of a copula names a property of the subject, never a
thing to go and learn. The exclusion is structural (`is/are/seems/feels` + optional
degree adverb) and is skipped inside a wh-clause - the first version deleted
`basalt` from "what is basalt used for?", which is the opposite error. Both
directions are pinned in `test_curiosity_gaps.py`.

### 17c - A self-repair resolves its pronoun and shows the understood content

```
before: sorry, i mean they make honey from nectar -> "yeah. what do you make of it?"
after:                                             "got it - bees make honey from nectar."
```
Three defects, one mechanism each:
* a repair is not a recollection request, but it is also not an aside - it fell
  through to the generic statement ack, which had nothing to acknowledge;
* the antecedent existed nowhere the repair could read: `_last_subject` held
  **"wrong"** after the correction turn (the grounder takes the last content word)
  and is reset at the top of every turn. A **discourse focus** is now written from
  the subject of a claim the system actually *learned*, and read by the repair
  pass (centering theory: Grosz, Joshi & Weinstein 1995);
* the repaired claim was never stored. It is now extracted after pronoun
  resolution and written with `source="correction"` - first-hand testimony, the
  same authority as an explicit correction, so it outranks an unverified web row.

Verified in the same run: `what do bees eat?` still answers `Bees eat honey.`
(the earlier correction survives), and the repair's own fact is stored.

### 17d - Provenance is metadata; speak it only when asked

```
before: what is basalt used for? -> "... what i do know: according to Wikipedia,
        Basalt is a dark-coloured volcanic rock rich in magnesium and iron."
after:                              "... what i do know: Basalt is a dark-coloured
        volcanic rock rich in magnesium and iron."
```
Recipient design (Sacks & Schegloff 1979; Bell 1984): a competent speaker asserts
the content bare and names the source when the listener asks where it came from or
when reliability is contested. The store keeps provenance either way; the web
answer path now prefixes "according to <src>," only when the question asks about
sources/epistemics, and the "what i do know" clause strips a leading attribution.

Second defect in the same clause: a noun-phrase **fragment** was offered as a
known fact ("the only extant members of the tribe Apini"). A clause is now offered
only if the extractor reads a whole assertion from it, so the answer falls back to
the honest "...yet." instead of a snippet.

### Suite state, stated honestly

80 tests pass across the touched modules (speech acts, curiosity, repair,
correction, social acts) plus the static dead-code guard. One failure remains:
`test_curiosity_gaps.py::test_engine_asks_about_a_novel_term_but_not_a_known_one`
fails on the PRE-change tree as well (verified by stashing the diff and re-running):
it constructs an engine against the shared store, and `tardigrades` is already known
there, so the gap it asserts cannot open. That is test isolation, not a regression -
the same "a probe must not write into the store it measures" family from Phase 8b.

### Next, in order

1. **Self-report register.** `what are you?` still answers "i hold 1593
   propositions, 471 concepts" and `do you dream?` answers "offline
   consolidation: 7 queued, 0 replayed, 0 schemas promoted". These are true state
   reports in code vocabulary. The mechanism is **register projection**: speak a
   unit in the listener's vocabulary (a hypernym the system can look up) and speak
   counts only when the question is quantitative. It needs the graph's hypernyms,
   not a mapping table - verify coverage before building.
2. **Relevance in why-questions.** `why do rivers flood?` still answers with a
   drainage-divide fact: the chain is true and does not explain flooding. The
   chain must be selected by the *asked relation* (event causation), not by any
   reachable path from the subject.
3. **Wrong-sense definition row.** The store defines `bees` as "the only extant
   members of the tribe Apini" - a fragment captured as a definition. Store
   quality, same family as Phase 8's disambiguation rows.
Backlog from the three research memos, not yet built (designs are on disk, with pseudocode):
versioned claims with `superseded_by` + downstream invalidation (REPAIR §4), an
acknowledgment that names the changed slot rather than asserting receipt
(REPAIR §4, testable: perturbing a slot must change the ack), runtime exemplar
accretion gated on CONFIRMATION only with precision weighting (SPEECH_ACT §4, Feldman
& Friston 2010), the ten priority-ordered warrant rules R1-R10 and their 12-row
decision table (REGISTER §6), and two pre-registered falsifications for the warrant
gate. Take them in that order after the four items above.

4. **Redundant empathy.** `i'm anxious about the exam` -> "feeling anxious is a lot
   - that sounds really hard" (two empathy moves in one clause pair).

## Phase 18 - RESULT: the self-report speaks at the listener's granularity

The largest remaining machine tell was the self-report: `what are you?` answered
"i hold 1579 propositions, 453 concepts", `do you dream?` answered a bookkeeping
dump, and `how many things do you know?` answered **"i'm not sure about that so
far"** while the count was sitting in state the whole time.

### Pre-flight: the listener-side vocabulary does not exist (measured)

The planned mechanism was register projection - speak a code unit as the ordinary
word it IS in the graph. Measured first, against a fresh engine:

| unit | definition | graph node | hypernym |
|---|---|---|---|
| proposition | - | no | - |
| concept | - | **yes** | - |
| schema | - | no | - |
| consolidation | - | no | - |
| replay | - | no | - |
| episode / edge / node / embedding / graph | - | no | - |

Every definition is empty and only `concept` is even a graph node. There is no
listener-side word to project onto, and inventing one (a synonym table) is the
forbidden class. **The projection mechanism was therefore not built; the honest
alternative is to not speak the unit and not speak the count unless asked.**

### What was built (two structural rules)

1. **A quantity question is answered with the count.** `how many things do you
   know?` now reads the state: "right now i hold 1579 propositions, 454 concepts,
   1 turn of talk." A number about the agent is a state READ, not a guess. Placed
   BEFORE the sub-frame dispatch after measuring that the later position was
   unreachable (an upstream gate returned None first).
2. **One register projector on both self-report routers.** It removes a
   count+unit inline ("running with 1,582 propositions and no body" -> "running
   with no body"), drops the clause when nothing usable survives ("i hold 1,579
   propositions" -> gone), and carries the sentence delimiter with the clause so
   a drop cannot produce a comma splice.

Measured before/after (fresh store, real `process_turn`):

| turn | before | after |
|---|---|---|
| what are you? | "...learning. - i hold 1579 propositions, 453 concepts." | "i'm ravana, a cognitive architecture that's been learning." |
| do you dream? | "nothing queued yet (3 turns so far) - consolidation happens as we talk." | "nothing queued yet - consolidation happens as we talk." |
| how do you feel? | "my state is quiet right now, holding 1582 propositions. how are you?" | "my state is quiet right now. how are you?" |
| are you alive? | "running with 1582 propositions and no body - whether that counts as alive is open." | "running with no body - whether that counts as alive is open. what do you think?" |
| do you have free will? | "i weigh 1582 concepts and 1582 propositions at valence 0.00 and pick what fits." | "whether that's free will is open - what's your view?" |
| how many things do you know? | "i'm not sure about that so far. what's your take on it?" | "right now i hold 1579 propositions, 454 concepts, 1 turn of talk." |
| what is a river? | (knowledge answer) | unchanged - the projector never touches a world answer |

### Honest limits

* `do you dream?` still reports state rather than answering the yes/no question.
  Answering an EXPERIENCE question needs a self-model stance (what it is like, if
  anything, to be this system), and authoring that stance is exactly the
  forbidden prose class. Recorded as the next item.
* The word `consolidation` survives in that reply because the store has no
  ordinary word for it. Not worked around with a table.
* `how do you work?` answers "Ravana is a question of great importance" - a
  wrong-sense definition row for `ravana`/`rava`. Store quality, same family as
  the `bees` fragment.

Pinned in `tests/unit/test_self_report_register.py` (six assertions: no
bookkeeping on identity/dream/feeling, a count when asked, a world answer left
alone, and the sentence-boundary guard).

## Phase 19 - DIAGNOSIS (no code yet): why-questions answer the wrong thing twice

Measured on a fresh engine, one process, three probes:

| question | strategy | answer |
|---|---|---|
| why do rivers flood? | `decomposed_why` | "Drainage divides keep rivers separated from other courses of water and causes upstream water within the confines of the divide to fall into the downhill stream." |
| why is the sky blue? | `internal_knowledge` | "sky is blue; sky leads to sunlight." |
| why do we sleep? | `decomposed_why` | "Sleep leads to memory consolidation, and that in turn leads to recall." |

Three distinct defects, in order of how much they matter:

1. **Relevance.** The rivers answer is true and never mentions flooding. The
   sub-answer selection accepted a sourced sentence that shares the SUBJECT
   (`rivers`) but not the EVENT (`flood`). A `why` question is about the
   predicate; a sentence that only matches the noun cannot explain it.
2. **Direction.** "why do we sleep?" received what sleep LEADS TO. A cause
   question needs incoming causal edges at the event; the structured relation
   path (`_structured_fact_answer(sq_target, sq_rel)` in the decomposition loop)
   returned the outgoing one. This is the same direction trap recorded for the
   chain walker, one layer up: the decomposition path never asks the walker for a
   direction at all.
3. **Restatement.** "why is the sky blue?" -> "sky is blue; ..." restates the
   question with a copula and presents it as a reason. A restatement is not an
   explanation, and a structural test exists (the answer contains the question's
   own subject+predicate pair).

### The guard to build next, and why it is not built yet

The relevance fix is a precondition on a WHY sub-answer: the candidate must
mention the event, lexically or by similarity to the event term. The cheap
lexical-only version was NOT shipped because it rejects correct paraphrases
("heavy rainfall makes rivers overflow"), which trades a confident non-answer for
a lost answer. The version worth building needs an event term plus the graph's
similarity bar and a measurement on a why-question set (positives AND paraphrase
positives), which is its own phase. Direction (2) is the smaller change: ask the
walker for INCOMING edges at the event, and pin it with a chain of known shape so
direction cannot be read from the surface order.

Recorded here so the next session starts from the measurement rather than the
symptom.

## Phase 20 - RESULT: a why-question no longer answers with its own consequence

The Phase 19 diagnosis named three defects. The direction one is fixed.

**Root cause.** `_decomposition_generation_path` answers each sub-question through
`_structured_fact_answer` -> `hrr_query_chain`, which walks OUTGOING edges by
construction. For a cause question that is the opposite of what was asked, so
"why do we sleep?" returned "Sleep leads to memory consolidation, and that in turn
leads to recall" - a true statement about sleep's consequences, offered as its
reason. The engine already had a direction-aware reader,
`_causal_chain_from_graph`, which walks the graph's own PROVENANCED causal edges
in BOTH directions (incoming causes + outgoing effects); the decomposition path
simply never called it.

**Fix.** A sub-question whose decomposition category is WHY (or whose relation is
causal) is now answered by `_causal_chain_from_graph` first, and the
outgoing-chain reader is skipped for it. When the graph holds no cause for the
event, the turn declines honestly instead of asserting an effect.

```
before: why do we sleep?  -> "Sleep leads to memory consolidation, and that in
                              turn leads to recall."        (effects)
after:  why do we sleep?  -> "i don't know why that happens to us yet."
        why do plants grow? -> "i don't know why that happens to plants yet."
```

**Two grammar defects found on the way, both fixed structurally:**
* `"i don't know why that happens to we yet"` - the frame takes an OBJECT and the
  parsed subject is in subject case. A closed-class pronoun map (i/we/he/she/they)
  is grammatical vocabulary, not topic knowledge, so it is allowed; the subject
  form is kept for the copular frames beside it ("where X is"), which is why the
  first version of this fix (mapping `_s` itself) would have produced "where us
  are".
* `"evaporation leads to clouds, and clouds leads to rain"` - the chain realizer
  inflected the verb for a singular subject regardless of the label. One agreement
  helper now serves all three realization sites (`-ss`/`-us`/`-is`/`-ics` are not
  plural; plural pronouns are).

**Honest limit.** `why do rivers flood?` still returns a sourced sentence about
drainage divides: relevance, not direction. The web path accepts an answer that
shares the SUBJECT but never names the EVENT. That is the next phase (it needs an
event term plus the graph's similarity bar, validated on a why-set that includes
paraphrase positives - a lexical-only guard would reject correct paraphrases).

Pinned in `tests/unit/test_why_direction.py` (agreement helper, effect-answer
rejection, object case, plural chain realization).

## Phase 21 - RESULT: the relevance guard was refused by its own numbers; the store defect behind it was fixed

The pre-registration (`docs/research/RELEVANCE_GATE_PREREG.md`) required a guard
that rejects "why do rivers flood?" answered with a drainage-divide sentence while
still ACCEPTING paraphrase positives. Two vector routes were measured before any
code was written, and both failed:

| route | bad answer | paraphrase positives |
|---|---|---|
| best similarity of the event term to ANY answer word | **0.63** ("water") | 0.62, 0.60 |
| similarity to the effect-clause VERB | 0.47 ("fall") | 0.49 ("overflow") |

No bar passes the positives and rejects the negative: the 64-D space does not carry
the distinction. A lexical-only rule rejects the positives outright. **The guard
was not shipped** - exactly the outcome the pre-registration was written to force.

A structural route ("the subject must sit inside the EFFECT clause") did pass all
four pre-registered cases, and was implemented and then WITHDRAWN: measured, it
replaced one confident non-answer with another ("less water available for rivers
during the summer"). Swapping a wrong answer for a different wrong answer is not a
fix; the mechanism class is wrong and the measurement said so.

### What the phase DID find and fix

Chasing the answer exposed the real producer and a store defect behind it:

1. **An unconditional subject seed.** In `_why_how_causal_chain` the guarded block
   that withholds the subject when the EVENT is known was followed by a
   `_add_nid(...subject...)` "last resort" OUTSIDE the guard. With both seeds, the
   subject chain won the grade every time - the exact failure the guard above it
   was written to prevent. Measured: "why does ice melt?" produced
   `cooling -> freezing -> ice` (how ice FORMS) from the subject seed while the
   event node `melt` yielded zero assertable chains of its own.
   The reason it is NOT fixed by simply scoping that line to causes: doing so
   regressed "how does rain form?" from its correct
   `evaporation -> clouds -> rain` to a bare definition, because that answer comes
   from the SUBJECT seed on a backward walk. Both cases are one line apart and the
   correct rule is "the chain must END at the event" - a chain-level test that needs
   its own controls, so it is the next item rather than a rushed edit.
2. **A definition keyed on a clause is refused at READ time** (fixed). The store
   holds `"ice melt" -> "Ice melt is ice shelves, feedbacks, and regional
   differences."` and `"rivers flood" -> "The flood waters are from the same source
   as the river..."` - sentences about a situation, stored under a noun+verb key,
   and spoken back as facts ("what i do know: Ice melt is ..."). `consult_internal`
   now refuses a definition whose key is a clause: final token a VERB, preceding
   token a NOUN (so `speed of light` and `black hole` stay valid keys - verified).

```
before: why does ice melt? -> "... what i do know: Ice melt is ice shelves,
                              feedbacks, and regional differences."
after:                     -> "i don't know why that happens to ice - what i do
                              know: cooling leads to freezing, and freezing leads
                              to ice"
        what is speed of light? -> unchanged (Light is electromagnetic radiation...)
        what is a river?        -> unchanged
```

## Phase 22 - RESULT: the cause chain must END at the event (and the clause-key guard reaches every reader)

Phase 21 left the producer defect named but unfixed: `_why_how_causal_chain` seeded
the subject alongside the event, so "why does ice melt?" answered with the history
of ICE. Scoping the SEED to causes fixed that and regressed "how does rain form?"
in the same stroke, because that answer legitimately walks back from its subject.

**The rule that separates them is on the CHAIN, not the seed:** a cause chain is an
answer only if it ENDS at what the question is about.
  * `why ...` -> the anchor is the EVENT (what the question predicates of the subject);
  * `how ...` -> the anchor is the SUBJECT (the process by which it comes about).
No verb list: the distinction is the question word, and the test is on the last
label (stem-insensitive).

```
before: why does ice melt? -> "cooling leads to freezing, and freezing leads to ice"
                             (how ice FORMS)
after:                     -> "i don't know why that happens to ice yet."
        how does rain form? -> "evaporation leads to clouds, and clouds lead to rain"  (unchanged)
        if the sun disappeared what would happen? -> unchanged counterfactual
```

**Second half: the clause-key refusal now covers every reader.** Phase 21 guarded
`consult_internal` and the junk row still came back, because other readers do
`self._definitions[key]` directly after a membership test. The refusal moved to
`DefinitionView.__getitem__/get/__contains__` - the single choke point all readers
share - and the helper was tightened so a gerund compound is not mistaken for a
clause: `ice melt` and `rivers flood` are refused; `speed of light`, `black hole`
and `global warming` are not.

```
before: why does ice melt? -> "... what i do know: Ice melt is ice shelves,
                              feedbacks, and regional differences."
after:                     -> "i don't know why that happens to ice yet."
        what is speed of light? -> unchanged
```

Pinned in `tests/unit/test_why_direction.py` (cause chain rejected, how chain kept).
Known neighbour defect found while measuring: `what is global warming?` answers with
a wrong-sense row stored under `global` ("Global is a cross-functional team that
helps Cornell thrive worldwide"). That is the store-quality item, not this rule.

## Phase 23 - RESULT: the POS gate for wrong-sense rows was refuted; one empathy clause per turn

### (a) Wrong-sense definitions: a POS gate would break good answers

The plan was to refuse a definition when the key's part of speech cannot be a
thing (an adjective like `global`, whose stored row is about a Cornell programme).
Measured on the live POS map first:

| key | POS map says | stored definition |
|---|---|---|
| global | adj | "a cross-functional team that helps Cornell thrive worldwide" |
| wrong | noun | "an underlying concept for legal wrong" |
| **music** | **adj** | "Music is sound organized in time..." (a GOOD answer) |
| **love** | **verb** | "Love encompasses a range of strong..." (a GOOD answer) |
| bees | noun | "the only extant members of the tribe Apini" (a fragment) |
| ravana | noun | "a question of great importance" (wrong referent) |

The map is unreliable exactly where it would do damage: `music` is tagged an
adjective and `love` a verb, so a POS gate would refuse two of the system's best
definitional answers while still admitting `ravana`. **Not built.** Distinguishing
a wrong SENSE needs source evidence or real WSD - the store records a `source`
("web"/"chat"/"restored") but not a page title, so the entity mismatch
(`Global Cornell` vs the adjective `global`) is not currently detectable. That is
the named missing input, not a tuning problem.

### (b) One empathy clause per turn (fixed)

```
before: i'm anxious about the exam -> "i hear you. feeling anxious is a lot -
                                      that sounds really hard. what's behind it?"
after:                             -> "i hear you. feeling anxious is a lot.
                                      what's behind it?"
```

The `validate` move carried a receipt ("that sounds really hard") on top of the
named feeling, after an `ack` move ("i hear you") had already acknowledged. Naming
the user's own word IS the acknowledgement (Heritage 1984), so the generic tail was
a second move saying the same thing. Removed; the move now emits one clause.

Measured across the disclosure set (the Phase 14 properties must survive):

```
i feel sad today         -> i hear you. feeling sad is a lot. what's behind it?
i am so tired of everything -> i hear you. that sounds really hard. what's behind it?
i am so happy today      -> oh nice. glad you're feeling happy. what's behind it?
i am anxious about the exam -> i hear you. feeling anxious is a lot. what's behind it?
the weather changed suddenly -> got it - weather. what brought that up?   (not a feeling)
```

## Phase 24 - RESULT: a page's heading is not an answer

Re-ran the 20-turn probe after the phase stack (runtime templates 6 -> **4/20**,
echo 1, leak 0) and the transcript showed a new defect:

```
U: what is basalt used for?
A: Basalt is a dark-coloured volcanic rock rich in magnesium and iron. Listed
   Below Are 7 Different Ways in Which Basalt Can Be Used #1. [source: ...]
```

The page's heading and a list marker were read out as part of the answer.

**Rule:** the prose about the subject is the answer; the page's own structure is
not. `_drop_page_furniture` walks the snippet's sentences and STOPS at the first
heading - Title-Case dominance (>=60% of words capitalised, 3+ words), a bare list
marker (`#1`), a page-navigation phrase (read more / click here / advertisement /
contents), or a sentence with no final punctuation. Stopping (rather than skipping)
means prose before a heading survives and nothing after it does.

```
before: "Basalt is a dark-coloured volcanic rock ... Listed Below Are 7 Different
         Ways in Which Basalt Can Be Used #1."
after:  "Basalt is a dark-coloured volcanic rock rich in magnesium and iron."
control (must survive): "A river is a stream of water. It flows downhill. It can
         flood after heavy rain."   -> unchanged
```

The spoken `[source: ...]` tag is deliberately NOT touched: the code documents it
as a product decision (provenance for the user), and the register memo's rule -
speak the warrant when the listener asks or when reliability is contested - does
not override an explicit product choice. Recorded here so a later session does not
"fix" it by accident.

Pinned in `tests/unit/test_web_furniture.py` (furniture dropped, multi-sentence
prose preserved, navigation phrase dropped).

## Phase 25 - RESULT: an experience question gets a stance, not a state dump

```
before: do you dream? -> "offline consolidation: 7 queued, 0 replayed, 0 schemas
                         promoted. do you dream?"
after:                -> "i don't sleep, so nothing like a dream happens - but i do
                         go over what i learned: nothing is waiting to be replayed
                         yet. whether that counts as dreaming is open. what do you
                         think?"
```

The old reply was bookkeeping in code vocabulary followed by the question mirrored
back. The new one follows the shape the `are you alive?` branch already established:
name what this instance DOES have (a replay of what it learned), name the
architectural fact that makes the human analogue inapplicable (no sleep cycle - a
seed fact about its own construction, not topic prose), and leave the experiential
question open instead of asserting an answer it cannot verify.

The same shape now covers the two neighbouring probes that previously borrowed the
replay buffer and answered a different question:

```
do you have hopes?   -> "i don't hope the way you do; what i have is a queue of
                         things i want to learn. whether that counts as hope is
                         open. what do you think?"
do you have regrets? -> "i don't keep a record of things i'd take back - nothing
                         i've stored is marked that way. whether that counts as
                         regret is open. what do you think?"
are you alive?       -> unchanged
do you have free will? -> unchanged
```

Each stance clause is a claim about STATE (a replay queue, a learning queue, no
regret flag in the store), not an opinion about the world, and the router keeps
the probe inside the self-experience channel so a self-question cannot fall through
to a world-answer path (`test_self_experience_routes_to_persona` still passes).

Pinned in `tests/unit/test_self_report_register.py`
(`test_a_dream_question_gets_a_stance_not_a_state_dump`).

**Honest limit:** the stance clauses are fixed frames with no slots. They are
consistent with the existing `are you alive?` frame, but a stricter reading of the
no-authored-prose rule would want them generated from a self-model ontology
(substrate, cycles, access) that the system does not have yet. That ontology is the
next genuine step, not another string.

## Phase 26 - RESULT: blast-radius regression run, and two tests that encoded the old policy

Ran the 44-file blast radius (speech acts, curiosity, self-query, definition store,
chain walking, plus the four new test modules) with `-n 2`:

**492 passed, 4 failed, 3 skipped, 431 s.**

Two of the four failures were tests that pinned behaviour the phases deliberately
changed. Per the rule that a policy change invalidates tests encoding the old
policy, they were rewritten to pin the INVARIANT plus a positive control - not
deleted, not weakened:

| test | encoded | now pins |
|---|---|---|
| `test_mechanism_anchoring::test_a_known_event_keeps_its_chain` | `"leads to" in reply` for "why do we sleep?" - i.e. the effect-chain defect | "sleep leads to" absent, and a cause or an honest decline present |
| `test_web_comparative_gate::test_web_direct_answer_surfaces_source` | `"according to Wikipedia" in text` on every web answer | the fact is returned, provenance is recorded, the source is NOT spoken unprompted, AND it IS spoken when the user asks where it came from |

The second one also had a latent isolation defect: the engine is internal-first, so
once the shared store held `speed of light` the web path declined and the test
failed at `out is not None` before reaching its own assertion. It now states its
assumption (`RAVANA_WEB_REFRESH_DEFS=1`), the same pattern Phase 13 established.

The other two failures are the documented pre-existing ones (shared-store
contamination in `test_curiosity_gaps`, and `test_web_snippet_source_quality`),
both verified previous to this session's work.

After the rewrite: **12 passed** across the three files. No production code changed
in this phase - the run's only job was to say honestly where the suite stands, and
to stop two green tests from asserting the defects the phases fixed.

## Phase 27 - RESULT: the self-model ontology is real, and its four falsifiers pass

Phase 25's stance clauses were fixed frames selected by `if` branches. Phase 26
designed the replacement; this phase implemented it (`ravana/chat/self_ontology.py`)
and wired the stakes.

**The mechanism.** A `Faculty` row names the mechanisms it presupposes (`requires`),
the mechanisms to report instead when one is missing (`shows`), a verb and a noun
for the frame, and which frame SHAPE to use. Presence is **probed** on the live
engine (`any(attr is not None)` for the mechanism's component attributes) - never
asserted. A mechanism with no attributes (a sleep cycle) can never be present,
which is how "this build does not have it" is represented without a flag somebody
must remember to clear. The router's intro gate is derived from the same table.

Verified end-to-end (fresh store, `process_turn`):

```
do you dream?      -> "i don't sleep - but a replay of what i learned is live:
                       nothing is waiting to be replayed yet. whether that counts
                       as dreaming is open. what do you think?"
do you get bored?  -> "i don't get bored the way you do; what i have is a queue of
                       things i want to learn. whether that counts as boredom is
                       open. what do you think?"          [DATA ROW ONLY]
do you have hopes? -> "i don't hope the way you do; ... a queue of things i want
                       to learn ..."
do you have regrets? -> "i don't keep a record of things i'd take back - nothing
                       in me is set up for it ..."
what is hope?      -> definition, unchanged (a world question is not a self probe)
```

**Falsifiers, all four passing** (`tests/unit/test_self_ontology.py`):
1. a new faculty row answers with no code change (`boredom`);
2. an absent requirement is declined and the real mechanism is named;
3. a present requirement switches to the presence frame (`_goal_stack` wired ->
   "a plan for what comes next is running");
4. **removing `hippocampal_replay` changes the dream answer** - the test that proves
   presence is probed rather than asserted.

**Three defects found while wiring, each caught by a test or a probe:**
* the `regret` row originally required the correction log, which IS present, so the
  composer answered "a record of corrections is running" to "do you have regrets?".
  A correction log is not regret: the requirement is a record of things one would
  UNDO, which this build does not keep.
* when the requirement was met the composer reported the SUBSTITUTE mechanism
  (the curiosity queue) instead of the faculty's own.
* a sibling topic branch answered "do you get bored?" first ("curious right now -
  hopes is pulling at me") because a faculty word also trips the curiosity path;
  the stance now runs before the sub-frames, with the reason in the code.

## Phase 28 - RESULT: final end-to-end measurement, and the humour fallback stops leaking a graph statistic

Final 20-turn probe after the phase stack:

```
20 turns | template 5 | repeat 0 | no-question 9 | echo 1 | empty 0 | leak 0
```

Template 5 vs 6 at the start of the session. The Phase 18/25 stance frames count
deliberately (the instrument flags authored strings regardless of who wrote them),
so the honest reading is: **every remaining hit is a state-composed frame the
system fills from live counters**, except the two social-register lines noted
earlier ("i don't have anything settled on" / "got it - i'll reconsider that").

One new machine tell in the transcript, fixed:

```
before: tell me a joke -> "no clean punchline yet across 0 concepts."
after:                    "no clean punchline right now."
```

A graph statistic was being offered as a joke apology. This is the Phase 18 rule
(no bookkeeping units, no counts unless asked) applied to the humour path, which
the register projector never covered because the joke reply is built in
`response_gen` rather than the self-report routers.

Also observed and NOT a regression: this run produced the fallback joke because the
probe store was fresh (0 nodes) — the joke generator needs seeded concepts, and the
bistociation test skips without the ConceptNet ontology. Variance in the instrument's
input, not a change in behaviour.

## Phase 29 - PRE-FLIGHT (measured, not implemented): the title check is the right mechanism

The wrong-sense blocker is "the store records `source` but no page title". Before
asking for a schema change, the mechanism was validated against the live API:

| request | page title | head | key head | verdict |
|---|---|---|---|---|
| `Global` | **Global** | global | global | same -> not flagged |
| `Global_Cornell` | **Global Cornell** (missing page) | cornell | global | **different -> flagged** |
| `Bees` | **Bee** (redirect) | bee | bee (stem) | same -> not flagged |

Two things follow, and both matter:

1. **The head comparison is the right test.** `Bees -> Bee` passes on a stem match
   (otherwise every plural key would be refused), and `Global Cornell` fails on a
   real head mismatch. That is exactly the discrimination a heuristic could not
   give: "the Sun" inside the light definition would have been a false positive for
   an entity-mention rule, while a title-head rule looks at what the PAGE is about.
2. **The row did not come from the Wikipedia path.** `Global` resolves to itself, so
   the Cornell sentence arrived through a search SNIPPET whose title would have been
   something like "Global Cornell | Cornell …". Recording the result title at
   `_write_definition` and comparing heads at read time therefore catches it, and
   the fix belongs where snippets are ingested.

**Why it is not implemented here.** The write path is `_write_definition` with five
call sites, and the durable store is an append-only JSONL whose rows are also
rebuilt into `DefinitionView` at boot. Adding a `title` field is backward-compatible
(JSON key, absent in old rows -> fail-open) but it touches the store schema, the
writer signature, and every call site. That is a session of its own, and it is the
kind of change whose failure mode - a field silently dropped, exactly the
`__getstate__` lesson from the reconstruction work - is only visible after a boot
cycle. Handing it a validated design is better than half-landing it.

## Phase 30 - NEGATIVE RESULT: the title gate was implemented, measured, and reverted

Built the whole thing: `DefinitionStore.add(..., title=...)` persisting the field,
a head comparison in `score()` (`-1e9` for a page about a different entity), and
filtering in `best()`/`alternatives()`. Five tests, green, including the reload
round-trip and the fail-open case for pre-existing rows.

Then the rule from this repo's own history applied: **measure what the mechanism
actually writes before keeping it.** Count of production writers that supply a
title: **zero.**

* `_write_definition(concept, text, source, evidence)` has no `title` parameter and
  its five call sites have no title in scope -- the enclosing functions receive only
  the page TEXT;
* the fetch layer records no URL either (`_last_web_url` and friends do not exist),
  so a title cannot be derived at the write point;
* the one harvest loop that DOES see `r0.get("title")` writes a corpus file, not the
  store.

So the gate was correct, validated and **dormant** - exactly the "plausible no-op"
this codebase has learned to delete rather than ship. Reverted; the definition-store
suite is unchanged (6 passed).

**What the next session needs, precisely:** thread provenance from the fetch to the
store - `_fetch_article_text`/search result -> `_write_definition(title=...)` ->
`_record_definition(title=...)` -> `DefinitionStore.add(title=...)` - then re-apply
the head gate. That is three files and one boot cycle, and the pre-flight
(`Global` / `Global Cornell` / `Bee`) already says the discrimination works.

The negative is the deliverable: the mechanism is right, the substrate that would
feed it is missing, and a filter that never fires is worse than no filter because it
reads as installed.

## Phase 31 - RESULT: provenance depth lands - the page title now travels fetch -> store -> selection

Phase 30 built the gate and found zero producers. This phase built the producer, so
the gate is live.

**The chain.** `_fetch_article_text` captures the page's own `<title>` at the one
choke point every article fetch goes through, clearing it first so a definition can
never inherit provenance from a page it did not come from. `_write_definition` reads
that title (or an explicit one) and passes it to `_record_definition`, which passes
it to `DefinitionStore.add`, which persists it in the append-only row. Selection
compares the title's HEAD with the concept's head, stem-insensitive.

**Measured on the live web, not on fixtures:**

| key | page fetched | title captured | outcome |
|---|---|---|---|
| `bees` | /wiki/Bee | **Bee** | row stored WITH its title; head bee == bees (stem) -> kept |
| a common key written from /wiki/Cornell_University | Cornell University | **Cornell University** | head university != key -> **refused** |

**A false positive caught by that measurement, and fixed:** real pages title
themselves `"Bee - Wikipedia"`, so a head-of-title rule read the head as
"wikipedia" and refused a perfectly good definition of bees. The capture now strips
the site/section suffix (` - `, ` | `, ` — `, ` · `, ` :: `) before the title is
recorded.

**Backfill, because a shared store otherwise never gains provenance.** Re-learning
the identical sentence only REINFORCES a row and writes nothing, so a row written
before the field existed would stay unverifiable forever. `add()` now appends a
`retitle` event when a repeat sighting carries a title and the row has none, and the
loader applies it.

```
before: global -> "a cross-functional team that helps Cornell thrive worldwide"
                  (recited as the definition of "global")
after:  a definition learned from a page whose title is about another entity is
        never selected; rows that predate the field remain fail-open
```

**Honest limitation.** Legacy untitled rows are NOT retrospectively judged - they are
only repaired if the same sentence is met again with provenance. The `bees` fragment
in the shared store is exactly such a row: a new, titled `bees` row was stored beside
it and the old untitled row still wins on support. The gate prevents new wrong-sense
rows and repairs re-encountered ones; it cannot re-litigate the past, and pretending
otherwise would mean guessing with the very heuristic the pre-flight refuted.

Pinned in `tests/unit/test_definition_title_provenance.py` (7 tests: round-trip,
head mismatch refused, plural stem match, matching title unaffected, fail-open for
untitled rows, backfill surviving a reload, and the writer carrying the fetched
title). 36 tests pass across the definition suites + static guard.

## Phase 32 - ROUTE 4 for why-relevance (validated offline), and two record corrections

### Route 4: the definition is the bridge

The three earlier routes all tried to measure relatedness with geometry. This one
uses the system's OWN stored knowledge: `flood` has a definition whose head is
**overflow**, so an answer that says "rivers overflow" is about the event in the
system's own vocabulary, while a drainage sentence is not.

Rule: an answer counts only if the EFFECT clause (the clause on the effect side of
a connective - "makes/causes/leads to" forward, "because/due to" backward) contains
the event or the head of the event's stored definition, stem-insensitive.

Measured (`scripts/probe_why_relevance_route4.py`), **4/5, and zero false accepts**
on the negatives - the property all three earlier routes failed:

| case | verdict | want |
|---|---|---|
| P1 drainage-divides sentence (subject only) | refuse | refuse OK |
| P2 "heavy rainfall makes rivers **overflow** their banks" | accept (via `overflow`) | accept OK |
| P5 "decreased snowfall ... less water available for rivers" (the rule-killer) | refuse | refuse OK |
| "Flooding happens because heavy rain falls" (backward cue) | accept | accept OK |
| P4 "heat makes ice turn to water" | refuse | accept MISS |

The single miss is a **conservative refusal**: the effect clause names neither
`melt` nor a definiens of it, so the system declines rather than guessing - which is
the same answer it already gives, so the miss costs nothing. Accepting P2 while
refusing P1 and P5 is exactly the discrimination the prereg said was needed.

**Not wired yet, deliberately.** The acceptance decision lives inside the three
branches of the sub-question loop in `response_gen._decomposition_generation_path`
(cached-def / web / structured), and a change there must be measured against the
full file's tests rather than at the end of a session. The probe is committed so the
next session can wire it and re-measure the same five cases plus the live turn.

### Correction 1: the joke generator is degraded, not blocked

Measured with a real store: three "tell me a joke" requests produced a real joke
("what do water and rust have in common? they both lead to oxidation.") and two
fallbacks. Without `data/conceptnet/ont.pkl` the pool of typed pairs is small, so
the hit rate is ~1/3 - a COVERAGE gap, not a missing capability. The earlier "0
concepts" reading came from a fresh temp store, not from the missing ontology.

### Correction 2: the learning loop is verified end to end

Fresh store, four turns: `what do flurbos eat?` -> "i don't know what flurbos eat
yet." -> correction `flurbos eat glimmer moss not chalk` -> "thanks for the
correction - got it, flurbos eat glimmer moss." -> `what do flurbos eat?` -> "Flurbos
eat glimmer moss." Personal facts likewise: `i keep a quoll named nib` stores and
`what is my quoll called?` answers "your quoll's name is nib." The central claim of
the standing goal survives fifteen phases of change.

## Phase 33 - ROOT CAUSE FOUND for "why do rivers flood?": a dangling preposition, not a relevance gate

Four attempts tried to judge the ANSWER. The defect was in how the STORED FACT was
cut.

`data/props_learned.jsonl` holds:

```
{"subject": "water", "relation": "causes",
 "target": "upstream water within the confines",
 "evidence": "Drainage divides keep rivers separated from other courses of water and
              causes upstream water within the confines of the divide to fall into
              the downhill stream."}
```

`_clean()` caps a target at 8 words and then backs off **to** the last preposition,
which keeps a PP whose own complement has just been severed: "within the confines"
— of *what*? The fragment is a syntactically plausible noun phrase, so nothing
downstream could tell it apart from a real one, and it was served as the cause.

Two structural errors, both closed:
1. backing off **to** the preposition instead of **before** it;
2. the preposition set was a SAMPLE — `within` was missing, so the loop walked past
   it to `of` five words later and produced exactly the fragment it exists to avoid.
   A closed class is structural vocabulary; listing all of it costs nothing.

```
before: ('water', 'causes', 'upstream water within the confines')
after:  ('water', 'causes', 'upstream water')
controls unchanged: 'evaporation causes clouds ...' -> ('evaporation','causes','clouds')
                    'heavy rain causes rivers ...'  -> ('heavy rain','causes','rivers')
```

This also corrects Phase 32's diagnosis: the sentence was never the definition store
(`flood`'s stored definition is good — "A flood is an overflow of water that
submerges land that is usually dry", support 198). It was a proposition.

**Legacy rows are NOT rewritten.** `scripts/repair_truncated_targets.py` re-derives
each target from its own stored evidence. The dry run rewrote rows in BOTH
directions and some for the worse — `'state or quality' -> 'one'` — because the
evidence re-extracts through whatever extractor version now exists, not the one that
wrote the row. Applying it would be the blind rewrite this codebase has already been
burned by, so the script ships as a measurement tool only, and the count is recorded
rather than acted on. The live "rivers flood" answer therefore still uses the old
fragment until that row is superseded; the class can no longer be created.

21 tests pass across the extraction/learned-props suites.

## Phase 34 - RESULT: cue presence is not relevance; the drainage answer is gone

Two findings, both measured.

**The sentence was never in the store.** After dropping the one truncated
proposition (Phase 33's signature, narrowed to causal rows with a nested PP - it
matched exactly 1 row of 8,160 and left 8,159 untouched), "why do rivers flood?"
still answered with the drainage sentence, and `grep` over `data/` found it only in
the backup. It is a LIVE WEB SNIPPET, which is why earlier runs varied.

**The real gate was cue presence.** `_answers_asked_relation` accepted any sentence
containing a causal cue ("causes", "because", ...) after the subject. The drainage
sentence contains "causes", so it passed - while the thing it says gets caused is
"upstream water within the confines", never flooding. Cue presence is not relevance.

Wired the Phase 32 bridge rule there, where web sentences are adjudicated: a cause
answer must have the event (the subject's head, e.g. "flood") or a definiens of it
("flood" -> "overflow") inside its EFFECT clause.

```
before: why do rivers flood? -> "Drainage divides keep rivers separated ... causes
                                upstream water within the confines ..."
after:                         the drainage sentence is gone, 2/2 runs
```

**Still open, measured honestly:** the question now surfaces a different
topically-adjacent sentence ("The construction of dams, canals, levees ... has
eliminated habitats"), which reaches the reply through another acceptance path. So
the specific defect - an answer whose causal claim never mentions the event - is
fixed where web sentences are adjudicated, and the residual is a path that still
admits a nearby sentence. Not claimed as clean.

32 tests pass across the web suites plus the static guard; 21 across the extraction
suites; the 6 why-direction tests unchanged.

## Phase 35 - RESULT: a complete sentence is not a slot fill (and sky-blue gets a real cause)

With the relevance gate working, the right sentence reached the reply wrapper:

```
before: "The mechanism involves a flood happens when water overflows its normal
         boundaries and covers land that is usually dry."
```

The content was finally correct; the surface was broken because `sub_answer_synthesizer`
prefixes an authored discourse frame from a table ("the mechanism involves", "step by
step", "at its root of this is", ...) and the payload was already a clause. A frame
exists to attach a FRAGMENT; prefixing a clause can only break the grammar.

```
after:  "A flood happens when water overflows its normal boundaries and covers land
         that is usually dry."
```

The check is structural, not a word ban: a payload counts as a complete clause when it
opens on a determiner and contains a finite verb, in which case the frame is dropped
and the clause stands on its own.

**A second defect fixed by the same change** - `why is the sky blue?`:

```
before: "sky is blue; sky leads to sunlight."          (an effect, not a cause)
after:  "The daytime sky appears blue because air molecules scatter shorter
         wavelengths of sunlight more than longer ones (redder light)."
```

That is a real mechanism sentence from a web source, surfaced because the frame no
longer mangles it.

**Still not clean:** `why do rivers flood?` now returns a dam/levee-fish sentence
("The construction of dams, canals, levees ... has eliminated habitats, has caused the
extinction of ..."). It is grammatical and about rivers, but it is not an answer to
the flooding question. The remaining work is snippet SELECTION among candidates that
pass the relevance gate, not the gate itself - a ranking problem, measured, not a
mystery.

35 passed / 1 pre-existing failure (`test_hub_noun_confabulation_is_ungrounded`,
proven previous by stashing the diff before this session's changes).

## Phase 36 - RESULT: the why-relevance item is CLOSED

The last residual was that a dam/levee sentence won the rivers question. Instrumenting
the gate over one turn showed only ONE candidate reached the reply, and the gate had
passed it for a precise reason: `_answers_asked_relation` was handed the parsed
subject "rivers", so the bridge matched "... alluvium flowing through **rivers**" --
an effect clause naming rivers as a LOCATION, not as the event. The question's own
event term discriminates and was being thrown away.

```
event from question: "why do rivers flood?" -> flood   (not "rivers")
bridges: {flood, overflow}
   "The construction of dams ... has caused the extinction of some species, and
    lowered the amount of alluvium flowing through rivers."   -> refused
   "A flood happens when water overflows its normal boundaries ..." -> accepted
```

Final state, fresh store, same engine:

```
why do rivers flood?  -> "A flood happens when water overflows its normal boundaries
                          and covers land that is usually dry. It occurs under ..."
why is the sky blue?  -> "The daytime sky appears blue because air molecules scatter
                          shorter wavelengths of sunlight more than longer ones ..."
why does ice melt?    -> "i don't know why that happens to ice yet."
why do we sleep?      -> "i don't know why that happens to us yet."
how does rain form?   -> "evaporation leads to clouds, and clouds lead to rain"
```

Correct where a cause is known, honest where it is not, and no longer answering a
flooding question with drainage divides, sunlight effects, or dam habitats.

Chain of root causes this item took, in order, each measurement killing the previous
explanation: (1) the answer direction was effect-first; (2) the chain did not have to
end at the event; (3) a truncated proposition had no complement; (4) the sentence was
a live web snippet, not stored data; (5) cue presence was treated as relevance; (6) a
clause was spliced into a noun-slot frame; (7) the bridge used the parsed subject
instead of the question's event. Seven layers, one defect family.

38 tests pass across the web, why-direction and static-guard suites.

## Phase 37 - MEASUREMENT: the proposition store is not the problem (and two more repair rules were rejected on inspection)

Before writing any repair pass, the store was audited (read-only,
`scripts/audit_props_store.py`), each check naming the defect it detects:

```
rows: 8161
  not_in_ev     1035  12.68%   (target words not all present in its evidence field)
  no_evidence    608   7.45%
  bad_head        79   0.97%
  no_head         79   0.97%
  clean         6360  77.93%
```

**The 12.68% is an artifact, measured by tightening the rule once:** targets are
CANONICALISED (singular, article-stripped), so the exact string is often absent even
when every word is present; and the evidence field holds one sentence while a target
may come from another on the same page. The first version of this check reported
14.78% and was simply wrong -- "psychology -> the behavior of humans and nonhumans" is
a canonicalisation, not a fabrication.

**Two repair rules were then tested and REJECTED on inspection.** Both looked
structurally safe; both would have deleted true facts:

| rule | example it would delete | why it is wrong |
|---|---|---|
| drop targets opening on a coordinator/adverb | "most abundant and widespread species" | "most" is a quantifier, the NP is complete |
| drop any target the evidence continues with a preposition | "domesticated descendant" (of the wolf), "star at the centre" (of the Solar System) | a copula's complement legitimately ends there and the fact survives |

That is the third and fourth time in this stretch that a plausible structural filter
turned out to delete good data when its deletions were actually read. The pattern is
consistent enough to state as a rule: **read what a filter deletes before believing
its count.**

**Conclusion, and it is a real one:** the store is ~97% structurally clean by the
checks that survive inspection. The defect classes that remain cannot be separated
from canonicalisation and multi-sentence evidence WITHOUT a per-target evidence link
-- i.e. a data-model change (each target carrying the sentence it came from), not a
filter. That is the honest remainder of the data-hygiene item, and it is a schema
decision on a durable store, not a cleanup pass.

## Phase 38 - RESULT: the data-model defect measured - evidence was capped, so provenance could not verify anything

Phase 37 concluded the remaining hygiene item needed a per-target evidence link.
Testing that premise found something simpler and worse:

```
2,411 rows carry evidence cut at EXACTLY 100 characters, mid word:
  "Psychology is the scientific study of the mind and behavior. Its subject matter
   includes the behavio"
  target: "the behavior of humans and nonhumans"
```

The target's own words are PAST the cut. Every such row can never be verified,
re-derived, cited, or repaired from its own record - the provenance exists but is
unusable. The 12.68% "not in evidence" figure from Phase 37 is this truncation, not
canonicalisation as first supposed.

(The 100-char cap was in a writer that no longer takes that path - the current
`add_sentence` used `text[:300]` - so the rows are legacy. But a 300 cap has the same
failure mode on a long sentence, so the cap is removed rather than adjusted: the
caller already splits into single sentences, making the sentence itself the natural
bound, with a 2000-character guard against a pathological paste.)

Pinned in `tests/unit/test_props_evidence_integrity.py`: a 183-character sentence
whose target appears only after character 100 must store evidence longer than 100
characters that contains every word of its target. That test fails against the
observed cap and passes now.

**Legacy rows are not rewritten** - 2,411 of them keep their truncated evidence, and
there is no way to recover the original sentence from a 100-character stub. They can
only be superseded by meeting the same fact again with full provenance, which is the
same rule Phase 31 adopted for untitled definitions.

18 tests pass across the extraction, correction and integrity suites plus the static
guard.

## Phase 39 - RESULT: legacy data quarantined, and pronouns/anaphora now resolve across turns

### 39a. The unverifiable rows are quarantined, not deleted

Plan A was "purge the 2,411 truncated propositions". Measuring the subset showed only
**573** are provably unusable (evidence <= 100 chars AND the target's own words absent
from it); the other ~1,838 at 100 chars do cover their target. And on reading the
deletions, several were probably TRUE - "fish is all vertebrates except tetrapods" is
correct, only its evidence was lost.

So the script quarantines instead of deleting: the active store keeps only evidenced
propositions (8,165 -> 7,592) and the 573 move to `data/props_quarantine.jsonl` with
`quarantine_reason` and a timestamp, plus a timestamped `.bak`. Nothing is destroyed,
and the store stops serving what it cannot justify.

### 39b. A deictic term is not a content word

Measured over four turns:

```
U: i have a dog named biscuit
U: how old is he?              -> "Old habits can be like old friends."
U: why do rivers flood?        -> "A flood happens when water overflows ..."
U: and why does that matter?   -> "... what i do know: matter is In physical
                                   science, matter is anything that has mass ..."
```

Two failures, one defect: `he` and `that` were parsed as content words. There was NO
dialogue focus at all - `_last_subject` was None and `_discourse_focus` empty after a
turn that plainly established an entity.

`ravana/chat/dialogue_focus.py` keeps two slots (the entity the user last named, the
topic of the last answer) and resolves them at the TOP of `process_turn`, before any
router sees the text. The framing is centring theory (Grosz, Joshi & Weinstein 1995)
and Clark (1996) on given/new: a pronoun denotes the CENTRE of the previous utterance,
so it must be bound before parsing, not after. **[M]** the mapping to two slots is
engineering, not a claim about brains.

```
after:  U: how old is he?            -> "your dog is biscuit."      (resolved; age
                                        unknown, and it says what it knows)
        U: and why does that matter? -> "... rainfall leads to runoff, and runoff
                                        leads to rivers ..."         (the river
                                        thread, not the physics of matter)
```

A defect found while wiring: topic extraction stripped only ONE leading wh-word, so
"and why does rivers flood matter" left the focus topic as "does do rivers flood
matter" and that string was substituted into the next anaphor. The strip is now
repeated to the end of the interrogative prefix.

5 new tests (pronoun resolves / no focus -> untouched / anaphor resolves to topic / a
second named entity is not overwritten / end-to-end across turns) and **129 passed, 1
skipped** across the chat, repair, social-act, self-experience and static-guard suites.

## Phase 40a - HOTFIX: the anaphor substitution made ungrammatical text and the topic snowballed

The four-faculty baseline (`scripts/baseline_faculties.py`) found a regression that
Phase 39 shipped. Substituting the focus TOPIC into the sentence produced:

```
U: and how does that affect the farmland around them?
   parsed as: "and how does rivers flood affect the farmland around them?"
U: what about the soil that gets left behind?
   parsed as: "what about the soil rivers flood affect the farmland around them gets
              left behind?"
```

The mangled text then became the NEXT turn's focus topic, so the "topic" grew by one
clause per turn. **A proper noun substitutes cleanly; a clause does not.**

Fix, in two parts:
1. `DialogueFocus.resolve()` now rewrites ONLY pronouns, which are grammatical in
   place. A deictic (`that/this/it`) stays in the surface string and travels as a
   HINT - `deictic_subject()` - which `_ground_query_impl` consumes when its own
   parse yields no content subject. Nothing ungrammatical ever reaches a router.
2. A topic is capped at four content words and a deictic follow-up never overwrites
   it; a rhetorical tail is stripped (`"why does <X> matter" -> "<X>"`), which is
   what had grounded "and why does any of this matter?" on the physics of MATTER.

```
before: and why does that matter?    -> "... matter is In physical science ..."
after:  why does any of this matter? -> [ground_query] deictic -> focus topic
                                        'happens towns downstream'  (stays on thread)
```

6 tests in `test_dialogue_focus.py`, including the two that pin this hotfix: the
surface text must survive untouched, and a topic may never exceed four words.

## Phase 41a - RESULT: the situation model segments the conversation, and returns are not shifts

Research synthesis in `docs/research/FOUR_FACULTIES.md`; the four full reviews (~176 KB)
are committed under `docs/research/reports/`. Baselines in
`scratch/baseline_faculties.json`.

`ravana/chat/situation_model.py`:
* a **forward model** `T[(relation, entity_class)] -> P(next relation)`, learned online,
  with a pooled fallback row;
* **prediction error** `PE = 1 - P(observed | current)` standardised against the last
  three observations, so the threshold is adaptive (Reynolds, Zacks & Braver 2007: a
  boundary is prediction error above threshold in the current event model, not absolute
  novelty);
* a boundary needs BOTH `z > 2.0` AND the proposition being unabsorbable by slot
  substitution (the Reynolds condition);
* on a boundary the frame is flushed to an **episode archive** and re-seeded (Swallow,
  Zacks & Abrams 2009: encoding is gated at boundaries);
* the turn is classified `continue / retain / shift / resume` against the frame that was
  CURRENT, per centering theory.

Measured on a 6-turn probe (4 turns of one thread, one genuine topic change, one
return):

```
U: why do rivers flood?                            | continue b=0 pe=0.00
U: and how does that affect the farmland ...       | retain   b=0 pe=0.00
U: what about the soil that gets left behind?      | retain   b=0 pe=0.00
U: so what happens to the towns downstream?        | retain   b=0 pe=0.00
U: quantum entanglement is spooky                  | ----     b=1 pe=1.00   <- boundary
U: why do rivers flood?                            | resume   b=0 pe=1.00   <- return
```

**Three defects were found and fixed while wiring it, each by measurement:**
1. With a perfectly predicted history, `sd = 0` skipped the standardisation and every
   surprise scored `z = 0` -- the detector could never fire on a well-learned sequence,
   which is exactly when a real boundary matters. The sd is now floored.
2. Keying the forward model **only** on the entity class made it blind to novel
   entities (no row -> `PE = 0` -> no boundary, the case segmentation exists for). A
   pooled row is learned alongside the specific one.
3. The transition was classified AFTER the frame reset, so boundary turns reported
   "continue" against an empty frame. It now classifies against the frame just closed.
   And a return to an archived topic restores that frame as `resume` -- the case a
   lexical-distance classifier gets wrong by construction.

**The falsifier holds** (`tests/unit/test_situation_model.py`): a lexically novel turn
in the PREDICTED relation does not segment (`pe < 0.5`, `boundary=False`) while a turn
with the same lexical novelty in an UNPREDICTED relation does (`pe = 1.0`,
`boundary=True`). If those two fired equally the detector would be measuring novelty,
not prediction error, and the mechanism would be refuted. 13 tests pass across the
situation model and dialogue focus.

## Phase 42 - RESULT: affect exists, integrates, and is read by three modules

Baseline (Phase 40a): affect state was `None`; "i'm really low today" got "Low sounds
raw."; the next answer was untouched.

`ravana/chat/affect.py` implements the review's four commitments (docs/research/
reports/emotion_dynamics.md):
* **two axes, no emotions table** -- valence x arousal (Russell 1980, 2003); the label
  is computed on read and never stored;
* **appraisal is the only writer** -- Scherer's checks projected onto (v, a) by sign
  structure, gated by relevance so an irrelevant event cannot move the state;
* **three timescales** -- emotion lambda 0.35, mood 0.85 (half-life 4.3 turns),
  temperament a 0.995 running mean acting as the attractor (Kuppens, Oravecz &
  Tuerlinckx 2010);
* **every scalar has a reader** -- `verbosity_bias()`, `ask_propensity()` and
  `label()`, all called from live code paths.

Appraisal inputs are all mechanisms that already exist, never user sentiment:
novelty is the situation model's prediction error, conduciveness/norm come from the
engine's own correction detector, control from whether the agent actually knew the
answer, urgency from the turn's form, relevance from whether the turn continued the
thread.

Measured across five turns (correct, then corrected, then two ordinary turns):

```
what is silt?                                    v=+0.03 a=0.03
that is wrong, silt is fine rock not soil        v=-0.07 a=0.02   <- correction
thanks, that helped                              v=-0.03 a=0.02   <- relaxing
why do rivers flood?                             v=-0.01 a=0.08
what is gravity?                                 v=+0.01 a=0.07   <- back to set point
```

That is the integrator working: a hit, then recovery over roughly one half-life.

**Two silent no-ops were caught by measuring, both of the exact class this codebase has
paid for before:**
1. `classify_social` lives on `pfc_workspace._sac`, not on the workspace -- the first
   version of the appraisal call raised and swallowed the error, so every turn scored as
   "no social act" and a distress turn drifted the mood POSITIVE.
2. That classifier is also built lazily and is absent on early turns, so the appraisal
   now consumes the engine's own correction detector (`_last_turn_was_correction`,
   set in `_detect_and_handle_correction`) as the authoritative signal.

**Falsifiers** (`tests/unit/test_affect_dynamics.py`, 6 tests): ablating arousal must
change an observable (it changes verbosity and initiative); a negative appraisal must
relax within three half-lives rather than freeze; emotion must decay faster than mood.
21 tests pass across affect, situation model, dialogue focus and the static guard.

## Phase 43a - RESULT: curiosity is chased, not dropped

Baseline: the agent asked nothing, `pending_gaps` was null, and "what were you going to
ask me?" was answered **"hello. we were on quokka."**

**Root cause:** `InformationGapTracker.mark_asked` POPPED the gap from the queue. A gap
therefore existed for exactly one turn and could never be resumed -- the queue was a
mailbox, not an intention.

`ravana/chat/gap_ledger.py` (review: docs/research/reports/curiosity_followthrough.md):
* `gap = salience * p(1-p) * sqrt(1+dependents)` -- the non-monotonicity is the point:
  half-knowledge is the most curious state (Loewenstein 1994; Kang et al. 2009);
* `priority = gap * lp_hat * novelty / (1+attempts)`, where `lp_hat` is an EMA of
  information actually gained on each touch -- a gap that yields nothing demotes instead
  of being re-asked (Oudeyer & Kaplan 2007; Schmidhuber 2010);
* spaced retries (`due = touch + BASE*2^rung`), a surface-form history so a second attempt
  must differ, a repair ladder and a 2-pursuit budget, ending DORMANT;
* a closed gap is never re-opened by meeting the term again (that is how a system
  rediscovers the same unknown forever);
* propensity from the affect state is a GATE on asking, so mood modulates curiosity.

Measured end to end:

```
U: i found a strange mineral called zorblaxite in the quarry
A: noted - i'll remember you found ... zorblaxite. you mentioned quarry - what is it?
   ledger: quarry asked, form recorded
U: i dont know, tell me something else
   ledger: quarry open, attempts 1, rung 1, retry spaced     (NOT re-asked verbatim)
U: what were you going to ask me?
A: i still want to know about quarry.                        (was: "hello. we were on quokka.")
```

**Three defects found by measuring while wiring it:**
1. Registering a fresh gap with `due_at = turn + 4` made every FIRST ask impossible --
   the ledger vetoed the very gap it had just noticed, so it registered gaps it could
   never raise. Spacing belongs to retries, not to first contact.
2. Multiplying priority by propensity pushed every real gap (~0.11) below the threshold
   at a normal state (~0.59), so nothing was ever asked. Propensity is now a gate.
3. `mark_asked` incremented `attempts`, so ONE unanswered question consumed the whole
   budget and the gap went dormant on the first refusal. Asking is not a failed pursuit.

**Falsifiers** (`tests/unit/test_gap_ledger.py`, 10 tests): the curve must peak at
half-knowledge; no-progress gaps must demote; a second attempt must differ in surface
form; the budget must end in dormancy; a closed gap must not reopen; the ledger must
survive a reload; propensity must gate. **74 passed, 1 failed** across the curiosity,
memory, dialogue, affect and static-guard suites -- the failure
(`test_curiosity_gaps::test_engine_asks_about_a_novel_term_but_not_a_known_one`) is the
long-standing shared-store one, pre-existing.

## Phase 44a - RESULT: two repetition budgets, and the honest floor they hit

Baseline: the same question twice returned identical text, similarity **1.000**
("Gravity is a fundamental force." twice).

`ravana/chat/variety.py` implements the finding that decides this design (review:
docs/research/reports/response_variety.md): **humans conserve lexis and vary structure.**
Structural priming is robust (OR 1.67, Mahowald et al. 2016) while an established term is
sticky by conceptual pact (Brennan & Clark 1996), and repeating a word even reduces the
N400 (Rugg 1990). So there are TWO budgets and they must never be merged:

* `TermLedger` -- the established name of a referent, reuse weight fixed at 1.0, never
  penalised. Swapping a term would be a change of construal and would cost re-grounding.
* `SpeechLedger` -- what has been ASSERTED. Re-asserting it violates Gricean quantity
  whether or not the words differ, so the reply must add something new about the subject
  or mark the redundancy.

Wired at the definition answer site: on a repeat, take another realization from a store
the system already has (a second stored definition, then a composed answer from
propositions); if none exists, MARK the redundancy instead of silently reciting or
swapping synonyms.

Measured:

```
what is gravity? -> "Gravity is a fundamental force."
what is gravity? -> "as before, Gravity is a fundamental force."     sim 1.000 -> 0.849
what is flood?   -> "... an overflow of water that submerges land ..."
what is flood?   -> "as before, ..."                                  sim 1.000 -> 0.967
```

**The floor is real and it is worth stating plainly:** the store holds ONE definition per
subject, so there is no second legitimate realization to choose, and inventing one would
be exactly the authored paraphrase this project refuses. The mechanism is correct and
unit-tested (given a store with two definitions it picks the unseen one, and never a
synonym); what limits the output is the NUMBER OF STORED REALIZATIONS, which grows by
learning, not by code.

A defect found while wiring: `_definitions` is a `DefinitionView` (read-only projection)
and the alternatives live on `_definition_store`, so the first version found no attribute
and silently degraded to the marker. Same dormant-mechanism class as Phase 42.

**Falsifiers** (`tests/unit/test_variety_budgets.py`, 6 tests): a term pact must never
move; a paraphrase must be recognised as the SAME fact; the redundancy window must close;
different facts must not be flagged; and given two stored realizations the unseen one is
chosen. **46 passed** across definition store, definitional gate, web comparative gate,
variety, gap ledger and the static guard.

## Phase 45a - CI: three failures, three root causes (one of them older than this session)

CI had four failing unit shards on the PR head. Bisected each class with a throwaway
worktree (`git worktree add`, deleted after) rather than guessing.

### 1. `AttributeError: '_Engine' object has no attribute '_resolve_references'` (8 suites)
Phase 39's reference resolution was a BARE call at the top of `process_turn`. Tests build
partial engines that bind only some mixins, so the call raised and took four shards down.
Now `getattr`-guarded and fail-open -- the same discipline the neighbouring hook already
documented after CI caught it once before.

### 2. `where do i live?` -> "i don't know where i is yet." (pre-existing, 2 tests)
Bisected to `f1854f97` (**Phase 17**, an earlier session), which is why main was green and
the branch was not. Measured chain:
* the durable store DOES hold `('i','location','hexham')`;
* `_structured_recall("where do i live?")` DOES return "you live in hexham.";
* but the turn never reaches that guard, because the relation-attribution path earlier in
  `_process_turn_impl` decides the reply did not answer the asked relation (subject "i",
  relation "located") and emits the decline first.

Two fixes: the attribution decline now consults `_structured_recall` before admitting
ignorance (a first-person biographical question belongs to the user stores, not the world
graph), and the structured-recall guard's `except Exception: pass` now PRINTS its failure
-- a guard whose body throws can never return, and silence is what hid this.

### 3. `test_nondeath_distress_routes_to_empathy` (pre-existing, Phase 23)
Not a routing failure: the reply WAS empathic. But it read
"i hear you. feeling hurting is a lot. what's behind it?" while the user's turn
("losing the hive to foulbrood last year broke me for months") contained no feeling word
at all -- the planner had been handed a CANONICAL affect term and named it as if the user
had said it. Naming their word is the acknowledgement (Heritage 1984); naming a different
one puts words in their mouth. `plan()` now takes `user_text` and drops a referent that is
not verbatim in the user's turn, so the move falls back to the intensity word ("that
sounds hard") -- still a receipt, no invention.

**Verified:** 113 passed across the 13 affected suites; the three previously failing
files pass individually.

## Phase 45 - RESULT: empathy is a channel, not a mood

Baseline: **"i'm really low today, nothing is working" -> "Low sounds raw."** -- a topic
association on the word "low" -- while "i am sad" and "i feel awful" reached the empathy
composer correctly.

**Root cause, measured:** the difference was only WHICH GATE MATCHED FIRST. The
self-disclosure gate (which exists so "my favourite colour is purple" is stored rather
than routed to the metaphor path) claimed the graded state report as a personal fact.
Three fixes, each structural rather than lexical:

1. `_is_self_disclosure_stmt` abstains when the copula's predicate is a GRADED state
   (degree adverb: nobody says "i am really teacher") or is tagged adj/adverb/verb
   (a disclosure predicates a NOUN: "i am a teacher"). The affect lexicon is too small
   to carry this -- "low", "tired", "awful", "hungry" are all absent from it.
2. The empathy composer's own gate gets the same structural test, so a graded
   first-person predicate counts as a state report even when no lexicon word fires.
3. The tentative-learning gate (which had answered "got it. how are you feeling about
   it?") now runs a state check first, so a state report cannot become a topic question.

```
after: i'm really low today, nothing is working -> "i hear you. feeling low is a lot.
                                                    what's behind it?"
       i am a teacher        -> self_disclosure (still stored)
       i live in hexham      -> self_disclosure (still stored)
       the weather changed suddenly -> not treated as distress
```

**Falsifiers** (`tests/unit/test_empathy_channel.py`, 5 tests): a distress turn must
produce a receipt naming the user's own word and no definition; the SAME words with the
AGENT's mood already at -0.8 must produce the same receipt (empathy must not be a
function of the agent's state, or it is projection); and a neutral statement must not be
treated as distress. 80 tests pass across the 14 affected suites.

### Also in this phase: three more CI classes
* `test_extraction_precision`: my Phase 33 extraction change produced comparison and
  bare-quantity targets ("the same chemical composition", "billions") that the frozen
  fixture never judged. A row-local structural filter now drops a comparative or a bare
  quantity from a part/property slot, applied AFTER canonicalisation (filtering first
  discarded rows the fixture had already accepted). The fixture records each supersession
  explicitly (`superseded_row` + note) instead of quietly re-freezing, and the three
  genuinely-lost rows are marked reject -- 5 truly lost, inside the test's tolerance.
* `test_answer_attribution`: "what i do know:" was dropped whenever the identity sentence
  failed to parse into a row -- which it does for any definition with a parenthetical
  ("Water is a transparent, tasteless, odourless liquid (H2O)..."). The gate now tests
  whether the sentence is declarative and names the subject, not whether the extractor
  likes it.
* The favourite-colour and compound-recall fixes described in the CI commit.


## Phase 46 - RESULT: multi-turn goals (interrupt -> resume)

Baseline: `SituationModel` archived episodes at boundaries, but nothing consumed them,
so an interrupted request was lost and never returned to.

Mechanism (`ravana/src/ravana/chat/goal_stack.py`, wired in `engine.py`):
* `Goal{kind, subject, created_turn, activation, status}` on an activation-based
  memory (`GoalStack`, Altmann & Trafton 2002): per-turn decay (`DECAY=0.82`),
  mention boost (`BOOST=0.45`), and suspension (never deletion) on interruption.
* Consumes `SituationModel` boundary episodes (`episode_closed=True`) so interrupted
  topics are preserved as suspended goals.
* At end of turn, resumes the top suspended goal above `RESUME_THRESHOLD=0.25`
  ONLY when no new request is open (and never on farewells, empathy, or open questions).
* Same-subject follow-up guard: when a new request mentions an already-active goal's
  subject (e.g. "is gravity a force?" while "gravity" is active), the active goal
  stays unified rather than splitting onto a predicate noun.

Falsifiers (`tests/unit/test_goal_stack.py`, 5 tests):
* Interruption suspends without deleting; stale goals decay below threshold.
* Mentioning an earlier goal's subject boosts its activation above a more recent goal.
* Ablating activation (`use_activation=False`) removes activation-based ordering (FIFO).
* End-to-end engine test (both directions): no resume fires while a request is open,
  and after a 3-turn digression an unprompted return to `rivers` fires within 6 turns.
* 14 passed across `test_goal_stack.py`, `test_situation_model.py`, and
  `test_no_silent_dead_code.py`. Baseline faculties preserved (thread 5/6, repeat 0.564).


## Phase 47 - RESULT: 60-turn long-session validation

Extended `scripts/chat_probe.py` to support a 60-turn scripted session (`--turns 60`,
`--json-out`) mixing fact learning, corrections, thread maintenance, topic changes
and returns, distress, curiosity prompts, repeats, and idle chatter, with per-turn
and per-third (T1-20, T21-40, T41-60) reporting.

Measured (isolated store, `scratch/chat_probe_60.json`):
* `template_hits`: **11/60** (T1-20: 3, T21-40: 4, T41-60: 4) -- **above <=5/60 target**,
  non-increasing from mid to late third. Remaining literals: uncertainty/correction
  frames (`i don't have a clear read on`, `thanks for the correction`, `reconsider`),
  curiosity/disambiguation prompts, and a false-positive self-help disclaimer on turn 44
  ("at risk" in a flood/dam web snippet).
* `repeat_shape`: **6/60 = 0.100** (<=0.2 target; T1-20: 0.00, T21-40: 0.15, T41-60: 0.15).
* `speech_rep_avg`: **0.000**.
* `thread_continuity`: **0.967** (>=0.7 target; T1-20: 0.95, T21-40: 0.95, T41-60: 1.00).
* `curiosity_asks`: **2/60** (within 2-6 target; total '?' turns: 26).
* `empty`: **0**, `leak`: **0**, `echo`: **1** (turn 1 greeting).
* `affect` trajectory: moved cleanly in [-0.06, +0.16] valence and [0.00, 0.37] arousal
  across corrections, declines, and positive turns without runaway drift.

Falsifier check: no metric degraded monotonically with session length across the three
20-turn windows. Template count (11/60) remains above the 5/60 target and is logged
for future de-templating.


## Phase 48 - RESULT: curiosity in the wild

Instrumented `GapLedger` (`ravana/src/ravana/chat/gap_ledger.py`) with lifecycle
counters (`opened`, `asked`, `closed`, `dormant`), `ask_p_know_history`, and
`stats()` (status counts + low/mid/high `p_know` bucket distribution), and reported
them in `scripts/chat_probe.py` over the 60-turn Phase 47 session.

Measured (isolated store, `scratch/chat_probe_60_p48.json`):
* `counters`: `opened=2, asked=2, closed=0, dormant=0`
* `by_status`: `open=1, asked=1, dormant=0, closed=0`
* `asked_buckets`: `low=0, mid=2, high=0` (`behind` at `p_know=0.35`, `colour` at `p_know=0.53`)
* Ask rate in the real 60-turn session: **2/60** (inside the 2-6/60 target).
* After 1 unanswered attempt, `behind` decayed to `priority=0.0341 < ASK_THRESHOLD=0.08`,
  preventing verbatim re-asks.

Decision from data: `ASK_THRESHOLD=0.08` and `BASE_DUE=4` already yield 2/60 asks
peaking 100% in the mid-knowledge bucket (`0.25 <= p_know <= 0.75`), so no threshold
retuning was warranted.

Falsifier (`tests/unit/test_gap_ledger.py`): lifecycle counters and `asked_buckets`
peak in `mid` `p_know` verified both in unit tests and in the 60-turn wild session.
13 passed across `test_gap_ledger.py` and `test_no_silent_dead_code.py`.


## Phase 49 - RESULT: variety's ceiling is content (and selector fixes)

Measured repeat similarity across multi-definition and single-definition subjects
in an isolated store (`scratch/verify_p49.py`, `scripts/baseline_faculties.py`):

Root causes found in the SELECTOR when multiple definitions were already present:
1. `definition_with_assoc` bypassed `brain_regions.py`'s `consult_internal` variety
   check, so `what is gravity?` repeated `"Gravity is a fundamental force."` (with
   a `[source: ...]` tag) even when 3 definitions were stored. Added
   `_enforce_variety_at_emission` in `engine.py` across `definition_with_assoc`,
   `web_direct_answer`, and `internal_knowledge`.
2. `_variety_alternative` only checked exact string equality and exact SHA1 in
   `SpeechLedger.was_said`, so prefix-overlapping Wikipedia paragraphs for `river`
   (385/583 chars sharing the exact same 171-char opening sentence) were treated as
   "different" and then truncated to the identical 171-char sentence (`SIM=1.000`).
   Added substring/prefix overlap and `SequenceMatcher >= 0.75` filtering in
   `_variety_alternative`.

Measured after fix:
* Multi-definition subjects:
  - `gravity` (3 distinct defs): `SIM = 0.224` (`baseline_faculties.py`: `0.564 -> 0.236`), no marker.
  - `basalt` (5 defs): `SIM = 0.520`, no marker.
* Single-definition (or single-unique-lead) subjects:
  - `quokka` (1 def): `SIM = 0.939`, keeps `"as before,"` marker.
  - `volcano` (1 def): `SIM = 0.968`, keeps `"as before,"` marker.
  - `river` (4 stored rows all sharing one 171-char lead sentence): `SIM = 0.969`,
    honestly falls back to `"as before,"` marker instead of silently repeating.

Falsifier (`tests/unit/test_variety_budgets.py`): multi-definition repeat drops
below 0.6, single-definition keeps `"as before,"`, and prefix-overlapping duplicates
are skipped. 37 passed across `test_variety_budgets.py`, `test_goal_stack.py`,
`test_gap_ledger.py`, `test_situation_model.py`, `test_empathy_channel.py`, and
`test_no_silent_dead_code.py`.


## Phase 49b - RESULT: de-templating 60-turn runtime hits (11/60 -> 1/60) & structured_recall fix

1. **`structured_recall` unpacking bug (`engine.py`):**
   `for (_k, _a), _fv in pf.facts.items()` crashed with `ValueError: too many values
   to unpack (expected 2, got 3)` when `PersonalFactStore.facts` contained a 3-tuple
   key in long sessions. Replaced with safe tuple-length unpacking.
2. **False-positive self-help disclaimer (`support_router.py`):**
   `any(w in low for w in _SUPPORT_AFFECT)` matched `"down"` as a substring of
   `"downstream"` on turn 44 ("so what happens to the towns downstream?"). Switched to
   whole-word token intersection (`set(re.findall(r"[a-z']+", low)) & _SUPPORT_AFFECT`).
3. **Levelt-style short-token composition:**
   Replaced the remaining >=6-word fixed prose frames in `speech_plan.py`,
   `engine_self_query.py`, `engine_persistence.py`, `web_learning.py`, `gap_ledger.py`,
   `engine_reasoning.py`, and `engine.py` with short structural tokens (`<= 3` words)
   combined with live subject/claim state.

Measured (60-turn isolated `chat_probe.py`, `scratch/chat_probe_60_detpl.json`):
* `template_hits`: **11/60 -> 1/60** (thirds: `0 -> 1 -> 0`, well below <=5/60 target).
* `repeat_shape`: **0.100 -> 0.083** (<=0.2 target).
* `thread_continuity`: **0.967** (>=0.7 target; thirds: `1.00 -> 0.95 -> 0.95`).
* `curiosity_asks`: **2/60** (2-6 target); `empty=0`, `leak=0`, `echo=1`.
* `structured_recall` guard failure on turn 57 eliminated.
* `template_audit.py`: authored prose `645 -> 636` literals (1.2%).


## Phase 50 - RESULT: PreverbalIntent schema (Levelt Conceptualizer)

Added `PreverbalIntent` and `realize_intent()` to `ravana/src/ravana/chat/speech_plan.py`
to separate non-linguistic communicative intent (`act`, `target`, `secondary`, `relation`,
`evidence`, `question`) from surface realization, and migrated the 7 comparison `slot_tpl`s
in `response_gen.py` (`they're both kinds of {Z}`, etc.) onto `PreverbalIntent`.

Measured:
* `scripts/template_audit.py`: `slot_tpl` `25 -> 18`, `response_gen.py` `78 -> 69`,
  total authored prose `636 -> 628` (1.2%).
* `tests/unit/test_conceptualizer_constructions.py` + `test_no_silent_dead_code.py`:
  **3 passed**.


## Phase 51 - RESULT: usage-based ConstructionStore (Goldberg CxG + Basal Ganglia)

Added `ravana/src/ravana/chat/construction_store.py` (`Construction`, `ConstructionStore`)
with persistent JSON storage (`data/constructions.json`), short structural tokens
(`<= 3` words + `$slot` markers), `tau=3` recency rotation, `acquire()` for online
construction learning, and ACC/correction-driven weight updating (`feedback_last` wired
in `engine._appraise_turn`).

Falsifiers (`tests/unit/test_conceptualizer_constructions.py`):
* 3 consecutive failures/corrections demote a construction below `MIN_WEIGHT=0.25`
  and automatically rotate to an alternative construction; weights persist across reload.
* Online `acquire()` adds a new construction and realizes it immediately.
* **5 passed** across `test_conceptualizer_constructions.py` and `test_no_silent_dead_code.py`.


## Phase 52 - RESULT: Formulator migration & template reduction

Migrated `curiosity.py` (`ask_text`), `realizer_lexicon.py` (`user_leads`, `follows`),
and `engine.py` (mode switches, `recall_miss`, `disambiguate`) onto `PreverbalIntent` ->
`ConstructionStore` (`_realize_intent`) and short structural tokens (`<= 3` words).

Measured:
* `scripts/template_audit.py`: authored prose dropped `628 (1.2%) -> 606/53234 (1.1%)`:
  - `slot_tpl`: `18 -> 12` (Phase 50+52 total: `25 -> 12`)
  - `engine.py`: `89 -> 76`
  - `realizer_lexicon.py`: `8 -> 0`
  - `curiosity.py`: `2 -> 0`
* `tests/unit/test_conceptualizer_constructions.py` + `test_no_silent_dead_code.py`:
  **5 passed**.


## Phase 53 - RESULT: distributional modifier induction (replacing _SKIP patches)

Added distributional pre-predicate modifier induction to `InformationGapTracker` in
`ravana/src/ravana/chat/curiosity.py`:
* `_observe_modifiers` tracks words appearing immediately in the `copula + <mod> + <head>`
  slot (excluding determiners) and promotes any word seen across `>= 3` distinct predicate
  heads via `learned_modifiers()`.
* `candidate_terms` excludes both in-clause pre-predicate modifiers and previously induced
  `learned_modifiers()`, so unseen degree adverbs never become curiosity gaps even in
  later non-copular turns.

Falsifier (`tests/unit/test_conceptualizer_constructions.py`):
* Novel/unseen modifier `"blorpy"` (absent from `_SKIP`) seen before 3 distinct heads
  is induced into `learned_modifiers()` and excluded in a later non-copular turn, while
  real noun `"origami"` is kept.
* **41 passed** across `test_conceptualizer_constructions.py`, `test_goal_stack.py`,
  `test_gap_ledger.py`, `test_variety_budgets.py`, `test_empathy_channel.py`,
  `test_situation_model.py`, and `test_no_silent_dead_code.py`.
