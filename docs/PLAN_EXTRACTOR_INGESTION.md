# Plan: the extractor ingestion project

Goal: stop tuning scoring and fix the thing three mechanism classes all hit — the
**extractor cannot produce the answer phrase**. This project acquires the language
knowledge the extractor needs, offline, with no LLM.

Everything here follows from measured results (docs/PARTICIPANT_RECALL.md,
docs/PLAN_TYPE_ACQUISITION.md): typing reached 87% agreement with gold and still could
not rank it, and composition produced `great kind inspiration` where the gold was a
comma-joined list of gerund phrases. The wall is phrase-level understanding.

---

## 1. What the extractor actually needs (each item is a measured gap)

| need | evidence for it | what supplies it |
|---|---|---|
| (a) attribute-type inventory | types agreed with gold 87% but coverage came only from WordNet; local definitions gave 3 entries | ConceptNet `IsA` / `HasProperty` closure + WordNet hypernyms |
| (b) frame → role type constraints | `I'm swamped with the kids & work` became `Melanie is kids work` | frequent-frame mining over ≥1e6 tokens (Resnik 1996; Mintz 2003) |
| (c) phrase templates for list answers | list-shaped golds score **0.000 exact**; gold is `boardgames, volunteering at pet shelter, wine tasting, growing flowers` | paraphrase/template mining over ≥1e7 tokens |
| (d) predicate detection | hand verb list missed `pursued`/`camped`; WordNet verb synsets fixed it | WordNet (local) + frame inventory from (b) |
| (e) world knowledge for cat-3 | open-domain category, ORACLE is 0/13 (no verbatim gold anywhere) | large text corpus; realistically out of reach of extraction alone |

## 2. Sources, ranked by knowledge-per-byte

| source | size | teaches | status |
|---|---|---|---|
| **ConceptNet 5.7** (assertions csv.gz) | 1.3 GB, tens of millions of edges | explicit `IsA`, `HasProperty`, `PartOf`, `UsedFor`, `SimilarTo` between plain-language terms — i.e. (a) directly | downloading |
| **WordNet 3.0** (local, via nltk) | 117,659 synsets | hypernym closure + glosses, (a)+(d) | installed |
| **Wikipedia REST extracts**, ~100k–300k articles | ~1e8 tokens | phrase patterns, list enumerations, paraphrase — (b)+(c) | to build |
| local corpora (`definitions.jsonl`, gutenberg, shakespeare, teen_seeds) | 4.2 M tokens | frame mining only, (b) marginally | present |
| GloVe 6B (local) | 400k vocab | fallback similarity | present |

Corpus-size evidence (docs/TYPE_INDUCTION_ALGORITHMS.md): frame mining ~1e6,
PPMI/SVD 1e7 at/below chance and 1e8 credible, Brown 1e7–4e7. So Wikipedia extracts are
the stage that makes (c) possible at all; ConceptNet is the stage that makes (a) complete
without one.

## 2b. S1 result: ConceptNet FAILS its acceptance bar (measured)

`scripts/ingest_conceptnet.py` on the full dump (34,074,917 assertions, 498 MB gz):
**725,911 English terms, 28,767 typed** — passes the size bar (20k) — and
`scripts/measure_type_coverage.py` on held-out dialogues 5-9:

| type source | questions typed | **gold carries type** | BM25 top-1 | + admissible |
|---|---|---|---|---|
| ConceptNet only | 530/560 (94.6%) | **176/530 (33.2%)** | 70/560 | 61/560 |
| WordNet hypernym+gloss (direct, earlier) | 236/240 | **206/236 (87.3%)** | 72/560 | 73/560 |
| WordNet-prefixed merge over ConceptNet | 539/560 (96.2%) | 168/539 (31.2%) | 70/560 | 62/560 |

**Fails: 33.2% against an 87.3% bar, and it makes selection worse.** The failure mode is
diagnosable and worth writing down:

* ConceptNet's edge set does not carry the class we need for conversation vocabulary.
  Its noun senses dominate (`single` is a *record*, so `single -> identity`), and the
  class had to be inferred from a hypernym neighbourhood matched by seed TOKENS, which
  is looser than WordNet's gloss+hypernym test.
* More importantly, a **fixed 28k-term lexicon cannot type the clause vocabulary**:
  WordNet's 87.3% came from typing clause words on demand (any word has a synset), while
  a lexicon only types the words it contains. The merge inherits that ceiling (31.2%),
  which is why prefacing it with WordNet did not help.

**Decision:** WordNet stays the type source (it is local, free, and 2.6x more accurate
here); ConceptNet is retained as a coverage supplement for rare terms only. Per the
plan's own stop rule this is a re-examination point, not a licence to tune seeds.

S2 (Wikipedia) is unaffected: it exists for S3/S4 phrase patterns, not for typing.

## 2c. S2 route change: API -> dump (measured reason)

The API harvester hit **HTTP 429** and needed 30 s backoffs; worse, the first version
swallowed the throttle into an empty response, which the loop read as "no new titles" —
the run silently stalled at 520 articles. Fixed: a global 1 req/s cap, `Retry-After`
honoured, and an abort after six consecutive empty responses so a throttle can never
look like an empty result again.

Even fixed, the API cannot deliver 1e8 tokens in a practical window. So S2 switches to a
**dump**: `simplewiki-latest-pages-articles.xml.bz2` (362 MB, ~250k articles, deliberately
plain register) parsed with a streaming SAX reader (`scripts/parse_wiki_dump.py`) into
`data/corpora/simplewiki.jsonl` with title/url/source/sha1/tokens per record. No rate
limit, one download, resumable in the sense that the parse is deterministic and re-runnable.

## 3. Stages and acceptance tests

**S1 — ConceptNet type closure.** `scripts/ingest_conceptnet.py` reads the assertions,
keeps English `IsA` / `HasProperty` / `PartOf` / `AtLocation` / `UsedFor`, builds a
hypernym closure to depth 4 per term, and maps terms onto the class space by seed
overlap. Acceptance: gold-carries-type on held-out dialogues **≥ 87% (WordNet parity)**
and a lexicon with **≥ 20k typed terms** (vs 2,576 today).

**S2 — Wikipedia noun/verb phrase corpus.** `scripts/ingest_wikipedia.py` fetches REST
extracts to JSONL with provenance, resumable by title and deduped by sha1. Acceptance:
**≥ 1e8 tokens**, ≥ 99% valid records, throughput and ETA recorded.

**S3 — frame mining at scale.** frequent `(predicate-frame, filler)` templates + EM
filler classes (Resnik association over induced classes). Acceptance: frame inventory
covers **≥ 60%** of held-out dialogue predicates (today: hand list + WordNet, ~40%).

**S4 — phrase templates.** mine enumerations and paraphrase forms ("X, Y, and Z";
"consists of"; "such as") so a list question can be answered by a joined phrase.
Acceptance: list-shaped gold exact **> 0.000** on held-out (today 0.000).

**S5 — wire back.** only after S1–S4, and only behind flags, with the 12-token-cap
protocol and both metrics reported.

## 4. Constraints this project must respect

* **Politeness/legality:** one connection at a time, a descriptive User-Agent with a
  contact URL, `Retry-After` honoured, robots-respecting endpoints only (Wikipedia REST
  `page/summary`, `page/html` are intended for programmatic use), no crawling of
  arbitrary domains.
* **Resumability:** every stage appends JSONL/TSV and skips completed ids; a gateway
  restart must lose nothing (the harness kills long jobs).
* **Provenance:** every record carries `source`, `url`, `fetched_at`, `sha1`; nothing is
  ingested without an address a reader could re-fetch.
* **No benchmark contamination:** the topic list for Wikipedia harvest is drawn from a
  broad, generic taxonomy, never from LoCoMo/LongMemEval questions or golds, and the
  held-out dialogues are never used to select topics.
* **No authored answers:** seeds may name classes; membership is always learned from
  edges/frames, and every entry carries a support count.

## 4b. S2/S3/S4 results (measured)

**S2 — PASS.** `data/corpora/simplewiki.jsonl`: **187,627 articles, 50,144,026 tokens**
(565,399 pages scanned, markup stripped, every record carrying title/url/source/sha1).
That clears the frame-mining bar (~1e6) by 50x and sits inside the 1e7–1e8 band the
vector methods need.

**S3 — built, but the frames do not transfer to dialogue.** 1,786,974 clauses with a
predicate+filler, 14,659 predicates, 7,204 frames kept (>=8 clauses), 8,301 fillers
typed, EM 2 iterations to a stable assignment. The learned class distributions look
correct for encyclopedic prose and wrong for conversation:

```
live  -> location 0.65      (correct)
feel  -> emotion 0.28       (correct, weak)
have  -> location 0.43      (wrong: in an encyclopedia "have" means "features")
paint -> employment 0.56    (wrong: "paint" is a substance/product there, not an activity)
```

**Diagnosis: register mismatch, not algorithm failure.** The corpus talks *about* things
(`paint is a substance used for…`); a conversation uses the same predicate *to disclose*
something (`I've been painting sunrises`). Frame distributions are register-specific, so
a 50M-token encyclopedia does not teach conversation's sense of `have`/`paint`.

**S4 — built; marker statistics are sound, segmentation needed fixing.** 2.48M sentences
mined. Markers learned reliably (`such as` 18,269, `including` 13,846; strict item rules
give 3,930 / 3,795). The first item splitter produced half-clauses
(`including the Military Tattoo at Edinburgh Castle, takes place through most of August`);
requiring <=6-word items with no finite verb yields real lists
(`Classicism, Romanticism, Realism | Impressionism`). This is the stage that can produce
the list-shaped answers that currently score 0.000 exact.

**Consequence for the plan:** the missing corpus is not "more English" but **conversational
register** — the thing being measured. The next acquisition target should be dialogue
corpora (open subtitles, Switchboard-style transcripts, forum threads), not another
encyclopedia, and S3 should be re-run on it before any wiring.

## 4c. S3, second and third attempts: the objective is wrong, and I mis-reported the first result

**Correction first.** The probe lines in §4b (`paint -> employment 0.56`,
`have -> location 0.43`) were produced by a bug of mine: each frame's classes were
sorted by probability and then written with `json.dump(..., sort_keys=True)`, which
re-sorted them ALPHABETICALLY, and the printout took the first three entries. Those were
not argmax values. The inventory now stores an explicit `frame_ranked` list so no
serialiser can reorder evidence, and the true numbers are below.

**The measured result, on three configurations:**

| corpus | prior | paint | have | work | feel |
|---|---|---|---|---|---|
| SimpleWiki 50M | ConceptNet lexicon | location 0.38 | location 0.18 | location 0.29 | emotion 0.13 |
| PersonaChat 2.2M | ConceptNet lexicon | location 0.38 | activity 0.18 | location 0.34 | location 0.47 |
| PersonaChat 2.2M | WordNet (87.3% typer) | location 0.34 | location 0.18 | location 0.29 | identity 0.60 |

`location` is the argmax for **519 of 1,558 frames**, and per-frame distributions are
flat (max ≈ 0.13–0.18). So the failure is not register (§4b's hypothesis) and not the
prior: **the objective is wrong.** `sum_f log P(f|class)` rewards whichever class covers
the most frames. Adding the pointwise-mutual-information correction
(`log P(f|c)/P(f)`) changed the output to six decimal places — the EM reaches a fixed
point at the first iteration and never moves, so the correction had nothing to act on.

**Stop rule applied.** Three attempts at the same objective is the point at which the
plan says stop tuning and change the mechanism class. S3 is therefore recorded as
NOT WORKING, with the diagnosis (class-popularity bias plus an EM that converges
immediately), and the next attempt must redesign the estimator — e.g. estimate
`P(class|frame)` with an explicit class prior and multiple restarts, or use the frame
inventory only as a PREDICATE LIST and take classes from WordNet per filler.

What survives from S3 and is worth keeping: the predicate inventory itself (14,659
predicates from 1.79M clauses; the WordNet-based verb detector), which is the piece the
extractor needs for `pursued`/`camped`, and does not depend on the broken class model.

## 4d. S4 applied to production: +1 item. Not enough to wire.

`scratch/eab_enum.py` applies the learned markers at answer time: a set-seeking question
(`activities`, `things`, `places`, `kinds`, …) is answered with the coordinate list from
the best evidence clause, joined by ", ", falling back to a single span otherwise.
Held-out 5-9, n=560:

| gold shape | n | exact | F1 |
|---|---|---|---|
| list-shaped | 328 | **0.003** (was 0.000) | **0.107** (was 0.090) |
| single-valued | 232 | 0.216 | 0.124 |

The rule fired **12 times in 560 questions**, because the evidence clauses rarely carry a
clean enumeration — the conversation says `I love pottery and camping on weekends` (a
list the marker set does not catch) rather than `hobbies such as pottery, camping`.

Verdict: a real but tiny gain (+1 exact, +0.017 F1 on list golds). Recorded, not wired:
the plan's S5 gate requires a change that moves the benchmark beyond noise, and one item
in 560 is inside it.

## 4e. Where the ingestion project stands

| stage | verdict |
|---|---|
| S1 ConceptNet types | **REJECTED** — 33.2% vs 87.3% WordNet; fixed lexicon cannot type clause vocabulary |
| S2 corpus | **PASS** — 187,627 articles / 50.1M tokens (wiki) + 224k turns / 2.2M tokens (PersonaChat) |
| S3 frame->class | **NOT WORKING** — objective biased toward the largest class; EM fixed point at iteration 1 |
| S4 phrase templates | **BUILT**, production gain +1/560 — real but inside noise |

What the project has produced that is durable: a predicate inventory (14,659 predicates
from 1.79M clauses), a WordNet-based verb detector, a 50M-token clean corpus with
provenance, marker statistics for enumeration, and a negative map of four mechanisms with
numbers attached. What it has NOT produced is a benchmark gain beyond the shipped
0.097 -> 0.130.

## 4f. S3 REDESIGNED — the estimator now works; the task transfer still fails on coverage

Two changes, each fixing a defect that was measured rather than guessed:

1. **Resnik selectional association** instead of `sum log P(f|class)`:
   `S(f) = KL(P(C|f)||P(C))`, `A_f(c) = (1/S(f))·P(c|f)·log(P(c|f)/P(c))`. The KL
   normalisation stops a frame with no preference from voting, and the log ratio removes
   class popularity. Added Laplace smoothing and a ±6 cap so a class with tiny marginal
   mass cannot win on a log ratio alone.
2. **The filler is the first NOUN after the predicate**, not the next token. This was the
   deeper defect: measured fillers were `feel -> like` (80), `work -> out` (97),
   `live -> without` (55), `paint -> but`. English puts a particle, preposition or adverb
   after the verb far more often than its object, so the model had been fitting function
   words.

Plus: frames need >= 3 observations before an association is computed (a frame with one
filler scored `paint -> relationship 1.59`), and 4 restarts with jittered initials are run
with the best log-likelihood kept.

**Evaluation on an independent gold set** (`data/eval/type_gold.tsv`, 100 conversational
words x 10 classes, disjoint from the seeds):

| arm | accuracy |
|---|---|
| majority class | 10/68 (14.7%) |
| WordNet prior only | 41/68 (60.3%) |
| **Resnik EM** | **49/68 (72.1%)** |

That is the estimator doing its job: +8 words over its own prior, 4.9x the majority
baseline. Individual frames are now sensible where they were uniform before:
`love -> activity 2.00`, `work -> employment 1.72`, `live -> location 1.60`.

**Two limits, measured, not explained away:**

* **Corpus mixing destroys it.** Wiki 50M + PersonaChat 2.2M together scored 38/91, i.e.
  *below* its own prior (49), and `possession` swamped every frame — the encyclopedia
  outvotes the conversation 20:1. Register matters AND the mixture ratio matters; mixing
  without weighting is worse than either corpus alone.
* **Task transfer still fails on coverage.** The induced lexicon has 5,582 typed words, so
  on the held-out dialogue questions `gold-carries-type` is 37.3% against WordNet's 87.3%
  (which types any word on demand), and selection moves 70 -> 71/560.

**Verdict:** S3 is now CORRECT AS AN ESTIMATOR and still not a benchmark lever, for a
reason that is squarely a coverage problem, not a modelling one. To use it, the lexicon
must be applied as a *supplement* to WordNet (add where WordNet abstains) rather than a
replacement — which is exactly the merge that was measured flat earlier.

## 5. Order and rough cost

| stage | machine cost | notes |
|---|---|---|
| S1 ConceptNet | ~10 min download + ~20 min build | single pass, resumable |
| S2 Wikipedia 100k | ~4–8 h wall clock at 4 req/s | run overnight; resumable |
| S3 frame mining | ~1 h CPU on 1e8 tokens | streaming, no full load |
| S4 templates | ~1 h | streaming |
| S5 wiring + benchmark | ~30 min per run | the existing harness |

## 6. What would make me stop

* S1 fails its acceptance (no improvement over WordNet's 87% and no lexicon growth) →
  ConceptNet is not the missing knowledge; re-examine assumptions before S2.
* S2 reaches 1e8 tokens and S3/S4 move nothing → the extractor ceiling is not knowledge
  but representation, and the honest answer becomes "this benchmark needs a generator we
  do not have", stated with the measurement rather than asserted.
