# Participant-anchored attribute recall (LoCoMo / LongMemEval diagnosis)

Status: implemented and **default ON** (`RAVANA_PARTICIPANT_RECALL=1`), wired above
every other branch in `_process_turn_impl`. Measured on the LoCoMo conv-0 slice
(n=154): **exact 0.097 → 0.130, F1 0.101 → 0.113** (trace
`reports/traces/20261219T031948Z_locomo_e13f6356`; artifact
`reports/locomo_participant_recall_20261219.json`).

Final per-category result, after both regressions were found and fixed:

| front | baseline | shipped |
|---|---|---|
| cat-1 multi-hop | 0/32 | **2/32** |
| cat-2 temporal | 12/37 | **12/37 (held)** |
| cat-3 open-domain | 0/13 | 0/13 |
| cat-4 single-hop | 1/70 | **4/70** |
| cat-5 adversarial | 2/2 | 2/2 |
| **total exact** | **15/154 (0.097)** | **20/154 (0.130)** |

## 1. What the evidence actually said

Traced run `reports/traces/20261218T190332Z_locomo_7cfc7a54` (LoCoMo conv-0, n=154,
`exact 0.0974`, `F1 0.1008`):

| measurement | value | what it rules out |
|---|---|---|
| cases whose reply contains the gold anywhere | **15/154 (0.097)** | equals the exact score, so **the answer text is never produced** — articulation is not the bottleneck |
| replies carrying the `sources disagree — …` tail | 46/154 | stripping it moves exact 0.0974 → 0.0909 (F1 0.1008 → 0.1077): a cosmetic defect, not the cause |
| replies with a `curious about X — what is it?` tail | 14/154 | same class |
| ORACLE ceiling (gold occurs verbatim in one turn) conv-0 | cat-1 **10/32**, cat-3 **0/13**, cat-4 **25/70** | a quote-only path can reach 0.36 on single-hop |
| ORACLE ceiling, all 10 dialogues | cat-1 64/282 (0.227), cat-4 448/841 (0.533) | multi-hop rarely has the answer inside one turn |
| mean evidence turns per question, from the dataset's own `evidence` field | cat-1 **3.13**, cat-2 1.17, cat-3 2.08, cat-4 **1.07** | **cat-1 is MULTI-hop, cat-4 is SINGLE-hop** (this reverses an earlier wrong assumption) |
| cases whose gold-bearing turn belongs to the person the question names | **64/67** | participant scoping is the correct constraint |
| `OpenIEExtractor` on 7 first-person disclosures | **0 facts** | the semantic encoder only handles an explicit third-person subject |

The encoder census (from the earlier diagnosis) explains both: every turn is stored
with the single predicate `is_about` and the whole utterance as its object, and the
`(pred, obj, sent)` speaker binding inherits a parser that returns `subject=''` for
every probe sentence and an auxiliary (`have`, `be`) as the predicate. So the store
is a **turn log**, and no `(owner, attribute, value)` index exists to query.

Symptoms of the resulting mis-binding, straight from the trace:

```
Q What is Caroline's identity?      A Caroline embraces identity.      (pred='embrac', obj='identity')
Q What do Melanie's kids like?      A Melanie is kids work.            (from "I'm swamped with the kids & work")
Q Where did Caroline move from?     A playing acoustic guitar about five years ago   (matched on {years, ago})
```

## 2. The mechanism

`ravana/chat/participant_recall.py` — a per-dialogue index with three properties:

1. **Deictic self-binding / owner scoping.** Every utterance is a record owned by
   its speaker. A question that names a participant is answered **only from that
   person's records**. A bare mention of a name in someone else's turn is not
   evidence about them (this is the "vocative is not a proposition" rule).
2. **Clause-sized windows.** Turns are split on sentence/clause boundaries so an
   informative clause is not diluted by the rest of the speech act, and the answer
   is a span rather than a paragraph.
3. **Stemmed BM25 + categorical-attribute constraint.** Tokens are stemmed on both
   sides (`researching` ↔ `research` — an unstemmed index scored the gold clause at
   *0.0*), acknowledgements are excluded at encode time, and a seeded attribute
   taxonomy maps the question word to a category whose members are matched in the
   record (`identity` → `transgender woman`, `relationship status` → `single`).
   A question that names the ACTION keeps that verb as a lexical term; only bare
   category nouns are dropped from the lexical query.

Fail-closed: no participant named, no stored utterance, or a score below the floor
returns `None` and the existing pipeline runs unchanged.

### Why this shape is the brain's shape

* **Source memory** — the speaker is stored as part of the memory record, so WHO
  said it is retrievable independently of WHAT was said (Johnson, Hashtroudi &
  Lindsay 1993, *Psychological Bulletin* 114:3–28). Failing to bind this produces
  exactly the observed class of error: a quoted title or a passing opinion becomes
  a "fact about Caroline".
* **Event models / role-filler binding** — comprehension binds agent, predicate and
  patient into a situation model, and that model rather than the sentence is what is
  stored (Zwaan & Radvansky 1998, *Psychological Bulletin* 123:162–185; Kurby &
  Zacks 2008, *Trends in Cognitive Sciences* 12:72–79).
* **Pattern separation / completion** — retrieval is cue-driven reinstatement into a
  sparse, participant-indexed trace (Yassa & Stark 2011, *TINS* 34:515–525;
  Eichenbaum 2004, *Neuron* 44:109–122).
* **Semantic hub** — the category word of a question routes to category members with
  no lexical overlap (`identity` → `transgender woman`) (Patterson, Nestor &
  Rogers 2007, *Nature Reviews Neuroscience* 8:976–987). The seeded taxonomy is the
  minimal, no-LLM stand-in; see the missing-input list below.

## 3. Measured comparison (offline prototype, no engine, same `grade()`)

`scratch/eab_bm25.py`, 10 dialogues (1219 graded cases), `b=0.6`:

| front | RAVANA (engine, conv-0) | prototype (conv-0) | prototype (10 dialogues) |
|---|---|---|---|
| cat-1 exact | 0/32 | 1/32 | 2/282 (0.007) |
| cat-3 exact | 0/13 | 0/13 | 1/96 (0.010) |
| cat-4 exact | 1/70 (0.014) | 6/70 (0.086) | **156/841 (0.185)** |

The cat-4 gain is the mechanism: 0.185 vs 0.014 is a **13×** improvement on the
front where the answer is a verbatim span in the store. Cat-4 is LoCoMo's
**single-hop** category (`evidence` has one turn in 795/841 cases), which is exactly
the front a participant-scoped retriever can serve.

Cat-1 is the **multi-hop** category (mean 3.13 evidence turns), so no single clause
can contain the answer and a quote-only path caps at 0.227. That is why cat-1 stays
near the floor: it needs fusion across its 2-5 evidence turns, not better selection
inside one.

Ablations that were measured and rejected:

| change | result |
|---|---|
| semantic (GloVe) term added to the score | cat-1 1/32 → 0/32, no cat-4 gain — generic-word similarity is noise |
| dumping every same-class value into the answer | exact collapses (a 4-value recital buries the gold) |
| returning the value span for *every* question | loses exact on cases where the value is a fragment; use the value only when the question names the predicate |
| removing category nouns AND action verbs from the query | cat-1 1/32 → 0/32 (the action verb is real evidence) |
| `b` sweep 0.3 / 0.5 / 0.75 | 0.114 / 0.100 / 0.071 on cat-4; 0.6 chosen |
| set-valued fusion (join up to 4 same-class values for activity/possession/family/plan) | cat-4 6/70 → 7/70 on conv-0, cat-1 unchanged — **not shipped**: one item is inside noise for n=70, and the join needs a gold-list-shape test before it can be trusted |

## 4. Wiring

* `ravana/chat/participant_recall.py` — the index (no engine dependencies).
* `engine.py::_process_turn_impl` — hook at the **top**, because definition,
  temporal and memory handlers each pre-empt it otherwise (traced: *where did
  Caroline move from 4 years ago* was answered by `internal_knowledge` before any
  memory path ran).
* `engine.py::_mine_user_facts_if_first_person` — every `Name:`-prefixed turn is
  added to the index beside the legacy triple extraction.
* `engine_memory.py` — a participant answer is a **finished answer**, so the
  `curious about X — what is it?` tail is suppressed for the strategy (same rule as
  the existing `typed_` exemption).
* `tests/unit/test_participant_recall.py` — owner scoping, stem matching, ack
  rejection, fail-closed on empty/unnamed store, possessive-name tokenisation.

Smoke result (fresh engine, 4 taught turns, flag ON):

```
Q What did Caroline research?              -> "Researching adoption agencies"        strat=participant_recall
Q What is Caroline's relationship status?  -> "I'm single and I moved from Sweden 4 years ago."  strat=participant_recall
Q What do Melanie's kids like?             -> "My kids love dinosaurs and nature."    strat=participant_recall
Q What is the capital of France?           -> "france's capital is paris."            strat=None (route did not fire)
```

## 4b. First production run: a measured regression, and the rule it teaches

Trace `reports/traces/20261219T015919Z_locomo_e13f6356` (flag ON, n=154, 975.8 s):

| front | baseline | run 1 | delta |
|---|---|---|---|
| exact overall | 0.0974 | **0.0520** | −0.045 |
| cat-1 (multi-hop) | 0/32 | 2/32 | +2 |
| cat-2 (temporal) | 12/37 (0.324) | **0/37** | **−12** |
| cat-3 (open-domain) | 0/13 | 0/13 | 0 |
| cat-4 (single-hop) | 1/70 | 4/70 | +3 |

The handler table from the trace is unambiguous: `cat 2 {'participant_recall': 35, 'temporal_recall': 2}`.
The route sat at the TOP of the dispatcher — correct for out-ranking a definition
handler, wrong for a question class whose mechanism already exists — so it answered
`when did Caroline go to the support group` with a clause where a DATE was asked,
and 12 previously-correct temporal answers became wrong.

**Rule:** placing a route above every other branch is how you stop being pre-empted,
but it also makes it the first claimant of question classes it cannot serve. The
route must DEFER by question shape, not merely fail closed on a low score: a high
BM25 score on a temporal question is not evidence that a span answers it.

Fix shipped (`_participant_recall_answer`): defer whenever the question's leading
wh-phrase is temporal (`when`, `what/which date|year|day`, `how long`, `how many`,
`how often`, `how soon`) or the question is a hypothetical/causal (`would`, `should`,
`could`, `will`, `why`, `is it likely`). Measured coverage of the gate on the item
bank: cat-2 274/321 deferred, cat-1 31/282, cat-3 20/96, cat-4 69/841.

Second fix from the same trace: the recalled clause was emitted as
`Researching adoption agencies sources disagree — one says "becoming nicole", …`.
`_annotate_disagreements` runs in the `process_turn` WRAPPER, after every
`_process_turn_impl` return, so the top-of-dispatcher return did not escape it. A
finished participant answer now skips the annotator, the same rule already applied to
`_turn_closed`.

### The second regression: an answer hook deletes ingest turns

After the deferral fix, cat-2 recovered only to 0.216 (8/37) against a 0.324
baseline, while **no cat-2 case was answered by the new route** — so the route was
not the visible claimant. The cause was structural: the harness feeds a multi-party
transcript through the SAME `process_turn` entry point, so transcript lines shaped
like questions (`Melanie: What's it done for you?`) reached the hook. Answering one
returns before `_record_episode`, so that turn never entered episodic memory, and the
temporal path later anchored on a different episode:

```
when did Melanie go to the park?
  flag OFF : you mentioned that around 27 August 2023 — the weekend before …   (correct)
  flag ON  : you mentioned that around 13 September 2023.                       (wrong)
```

An OFF control on the identical tree reproduced the archived baseline on **0 of 154
differing cases**, which is what made these losses attributable rather than noise.

**Rule:** a hook at the top of `process_turn` changes more than the answer — it can
change what the turn RECORDS. Any route that returns early must first establish that
the turn is a question to the assistant, not a record to ingest (here: a
`Name:`-prefixed line never answers).

### Known cosmetic defect (not chased)

A recalled clause that opens on a pronoun is rewritten by a wrapper-level deictic
resolution before the user sees it: the stored `It'll be tough as a single parent`
was emitted as `Caroline's relationship status 'll be tough as a single parent`.
The fact still matched gold, so this is an articulation defect, not a retrieval one;
it is recorded here rather than hunted while a benchmark owns the store.

## 4c. Structure ablations — measured on THIS system, not borrowed

The published claim that "structure pays as an index over text, not as a replacement
for text" was reproduced here with our own extractors rather than cited. All arms use
the same split (LoCoMo conv-0, cat-4 n=70, cat-1 n=32), the same grader, and the same
ingestion.

| variant | cat-4 exact | cat-1 exact |
|---|---|---|
| participant-scoped clause BM25 (shipped) | **6/70** | 1/32 |
| explicit `(owner, attribute, value)` slot table, answer = the VALUE | 1/70 | 0/32 |
| slot table used as an INDEX, verbatim clause returned | 5/70 | 0/32 |
| + GloVe semantic term in the score | 6/70 (cat-1 1 → 0) | 0/32 |
| + query expansion against the store's own predicate inventory | 4/70 | 1/32 |
| + set-valued fusion for activity/possession/family/plan | 7/70 | 1/32 |

Reading: every step that replaces or filters the verbatim span loses. The slot table
is not useless — it is exactly what makes the question answerable at all — but its
value is as a SELECTION key, and its extraction is only as good as the surface parser.
Two consequences worth stating plainly:

* **The binding constraint is semantic extraction, not schema.** A slot table filled
  by a surface parser fires on the wrong filler (that is why it answers 1/70: it
  returns `keen on counseling` for `identity`). Schema cannot fix a filler it never
  extracted correctly.
* **The 380/841 cat-4 golds that are not verbatim anywhere are the real target.**
  417 are in the participant's own turn (we convert ~19% of the whole set), 31 only in
  the other speaker's turn, and 380 require composition or paraphrase. No amount of
  index structure touches that third group; it needs a semantic layer over the value
  slots.

Concrete next step implied by the table, in order: (1) per-owner IDF + other-speaker
evidence (measured next), (2) a learned attribute inventory induced from the stored
values instead of the seeded taxonomy, (3) slot-level paraphrase matching.

## 4d. The ranker, the span, and the ceiling (all measured, held out)

### A learned reranker gains — then the gain disappears under a length control

Features (all computable without a model): bm25, IDF-weighted question coverage, asked
verb at clause head, attribute-class membership, value overlap, recency, clause
length, is-owner, entity mention. Logistic regression fit on dialogues 0-4,
evaluated on dialogues **5-9, never fit**.

| candidate pool | answerable | BM25 top-1 | learned rerank top-1 |
|---|---|---|---|
| uncapped | 175/560 | 82 | **97** |
| <= 18 tokens | 161/560 | 81 | 90 |
| <= 12 tokens | 143/560 | 71 | **72** |

The fitted `log_len` weight was +1.85 (and +2.63 on the capped arm). The apparent
+15 items is the model preferring LONG clauses, because a longer clause is more
likely to CONTAIN the gold substring and our grader pays for containment. At a
12-token cap the gain is +1. **Ranking was never the lever here; the metric was.**

### Minimal-span assembly

Answering with the extracted filler instead of the clause, same selected evidence,
10 dialogues (n=1098, cats 1+4):

| answer form | exact | F1 |
|---|---|---|
| clause | **0.134** | 0.099 |
| minimal span | 0.060 | **0.101** |

Halves exact, moves F1 by 0.002. A surface span rule is not a parser: it produced
`th birthday ten years ago` for a location question, because when selection is wrong
the span is wrong too.

### The ceiling that matters

On held-out dialogues (5-9, n=560, cats 1+4), **only 175 questions (31%) have ANY
clause containing the gold verbatim**. 380 of 841 cat-4 golds are not verbatim
anywhere. So:

* a perfect selector over retrieved clauses caps at **31% exact**;
* we convert 82/175 (47%) with BM25 and 97/175 (55%) with the (length-inflated)
  reranker — i.e. we are at 15-17% of the 31% ceiling;
* **going past 31% requires matching a question to a value that shares no surface
  words** — a semantic layer over the slots, not a richer schema, not a better ranker.

The flat results that must not be re-tried: per-owner IDF + other-speaker evidence
(identical 0.130 on the benchmark), GloVe max-cosine term, store-restricted query
expansion, slot-table-returning-value, slot-table-as-index, set-valued fusion.

## 4e. Semantic layers, held out: both flat

The ceiling analysis says the remaining questions need a match on MEANING, not
surface form. Two implementations were built and both were measured on held-out
dialogues 5-9 (n=560, cats 1+4, both arms capped at 12 tokens so no length effect
can leak in):

| semantic layer | weight 0 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|
| vectors INDUCED from the dialogue (PPMI + SVD, phrase centroids) | 73 | 73 | 73 | 72 |
| pretrained GloVe, PHRASE centroids (not max word pair) | 73 | 73 | 73 | 72 |

Neither moves the top-1 selection count by a single item. The reason is visible in
the numbers rather than mysterious: with ~400 turns the words that must be linked
(`identity` and `transgender`) never co-occur, so induced statistics have nothing to
estimate, and pretrained similarity at phrase level is too coarse to prefer
`transgender woman` over `painting helps me explore my identity`.

**This is an information deficit, not a ranking defect.** A human answers these
because they bring a lifetime of language and world statistics to a four-hundred-turn
conversation; RAVANA brings only the conversation. The correct fix is therefore the
capability RAVANA is specified to have — LEARNING the attribute inventory from
ingested text (chat and internet) instead of a seeded taxonomy — not another scoring
term. Anything else is re-tuning a saturated ranker.

## 4f. Type equality and definitional bridging: also flat

Two further typing mechanisms, both learned from text rather than authored, both
measured on held-out dialogues 5-9 with the same 12-token cap:

| mechanism | weight 0 | 0.5 | 1.0 | 2.0 | 4.0 |
|---|---|---|---|---|---|
| question frame -> expected answer frame (copula/event form filter) | 73 | 73 (`bm25+frame`) | - | - | - |
| discrete TYPE EQUALITY via GloVe k-means (k=60) | 72 | 72 | 71 | 71 | 72 |
| discrete TYPE EQUALITY (k=200) | 72 | 72 | 72 | 69 | 74 |
| DEFINITIONAL BRIDGE from `data/definitions.jsonl` | 72 | 71 | 71 | 62 | 54 |

The definitional bridge was the strongest prior: the corpus really does state the
links (`single` is defined as "an individual not in a romantic relationship…",
`hobby` as "a regular activity…"). It still loses, because the store holds only
**2,576 distinct concepts** (595,937 records after dedup), so the bridge fires on the
noisy majority of clauses and drowns the signal.

**Every retrieval-side semantic mechanism available in this repo is now measured
flat.** The binding constraint is the knowledge base, not the scoring function: two
and a half thousand concepts cannot type a conversation about adoption, pottery,
camping and counselling. The plan that follows is therefore about ACQUISITION, with
this table as its justification.

## 5. What is still missing (ranked, falsifiable)

1. **An attribute index built at encode time, not at query time.** The taxonomy is
   seeded; the brain learns the category from usage. Until `(owner, attribute, value)`
   triples are written *while reading*, cat-1 selection stays lexical.
2. **Multi-value answers.** cat-1 golds are often lists (`pottery, camping, painting,
   swimming`). The mechanism returns one clause; a set-valued answer needs an
   occurrence set per (owner, attribute) with a merge criterion.
3. **Cat-3 is open-domain and has no retrieval path at all** (ORACLE 0/13): the golds
   are judgements/hypotheticals (`Would Caroline likely…` → `Likely no, because…`)
   that need world knowledge plus inference over stored facts. No amount of search
   fixes this; it is a reasoning mechanism.
4. **Multi-hop evidence fusion (cat-1).** 218/282 cat-1 golds never appear in one
   turn: the answer must be composed from 2-5 retrieved turns for the same
   participant. This is a different mechanism from selection — it needs an
   occurrence set per `(owner, attribute)` and a join, and it is the largest single
   front still at zero.
5. **Temporal scoping.** 214/282 cat-1 golds are not verbatim anywhere; many are
   paraphrases produced by re-telling and must be reconstructed from the event
   record with its session date.
6. **Speaker identity beyond the display name** (`Caroline` vs `she` vs `my friend`)
   — coreference into the participant index is currently a bare-name match.

## 6. Where the 2026 leaderboards actually sit (and why this number is not comparable)

Published LoCoMo figures in 2026 are **LLM-judge accuracy with an LLM answering over
retrieved context**: Mem0 92.5 self-reported, Mem0 v3 91.6, Membase 93.1, Cognee 91.3,
Supermemory 93.0, Zep 75.14 after re-run, GPT-4o full-context 72.90, human ceiling
87.9 token-F1 (`docs/EXTERNAL_SOTA_2026.md`, sources beside each figure). The
in-repo harness reports **exact-substring-of-gold**, which is a strictly harder and
different scale: an LLM judge accepts a correct paraphrase, an exact-substring grader
does not.

The honest comparison set is therefore:

| reference | metric | value |
|---|---|---|
| this repo before the change | exact-substring | 0.0974 (154 cases) |
| quote-only ORACLE on the same cases | exact-substring | 0.31 cat-1 / 0.36 cat-4 |
| prototype participant index, cat-4 (single-hop) | exact-substring | 0.185 (841 cases) |
| best published non-LLM readers | LLM-judge | 60.97 (naive dense RAG) – 72.90 (full context) |
| published top systems | LLM-judge | 91.3 – 93.1 |
| human ceiling | token-F1 | 87.9 |

Two structural facts that follow, stated plainly rather than buried:

* **The extractor, not the structure, carries most of the published gap.** A controlled
  ablation holding model, retriever, reranker and judge fixed measured *verbatim
  chunks* 43.9 vs *extracted typed artifacts* 28.0 on LoCoMo and 67.4 vs 45.4 on
  LongMemEval-S — structure pays off as an index over text, not as a replacement for
  it (`docs/EXTERNAL_SOTA_2026.md` §3f).
* **Category IDs in `locomo10.json` are 1=multi-hop, 2=temporal, 3=open-domain,
  4=single-hop, 5=adversarial** — not the paper's ordinal ordering. Any earlier
  statement in this repo that treated cat-1 as single-hop is wrong and is corrected
  here.
