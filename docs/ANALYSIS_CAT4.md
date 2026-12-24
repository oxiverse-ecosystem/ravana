# cat-4 analysis: the largest remaining gap, and the two cheap retrievers that do not close it

Status 2026-12-22. Sources: `scratch/f0_replay2.jsonl` (baseline), `scripts/measure_cat4_oracle.py`,
`scripts/probe_cat4_semantic.py`, `data/benchmarks/locomo/locomo10.json`.

## The category

cat-4 is the largest block: **70 questions, 34 correct (exact 0.486), token F1 0.3147.** The 36 misses
carry F1 **0.0928**, and **25 of them are near-zero** — the engine is not answering them at all, not
answering them badly.

Question shapes: `What did Melanie realize after the charity race?`, `What motivated Caroline to pursue
counseling?`, `Why did Caroline choose the adoption agency?`, `How did Melanie feel after the accident?`,
`What did Melanie do after the road trip to relax?`.

## The information is present — more than in any other category

Gold tokens present in the transcript: **34 of 36 misses have ≥80 % of the gold's words in the
transcript, 26 at 100 %.** That is the opposite of cat-1, where 33 % of golds do not appear at all.

Extractive ceilings on the same 36 misses (`scripts/measure_cat4_oracle.py`):

| scoring of an oracle-chosen span | token F1 |
|---|---|
| engine's actual answer | 0.0928 |
| best whole TURN against gold | 0.3314 |
| best CLAUSE of the best turn | 0.2475 |
| **best SENTENCE anywhere in the transcript** | **0.5236** |

So a perfect extractor could roughly **5.6×** the engine's F1 on these questions, and the whole-turn
ceiling (0.331) shows that even quoting the right turn verbatim would triple it. This is the largest
measured headroom left in the benchmark.

## But the retriever cannot find the turn

BM25 rank of the oracle turn, over all 438 transcript turns:

| retriever | @1 | @5 | @10 | @20 |
|---|---|---|---|---|
| BM25 (engine's own scorer) | 0.11 | 0.19 | 0.19 | 0.28 |
| GloVe mean-cosine | 0.03 | 0.14 | 0.14 | 0.22 |
| rank-sum fusion of the two | 0.11 | 0.19 | 0.22 | 0.25 |

For comparison, cat-1's evidence-turn recall is **53 % @5**. cat-4 is at 19 % @5 — the retriever is the
bottleneck, not the answer formatter.

**The obvious semantic fix fails, measurably.** Mean-of-GloVe cosine is *worse* than BM25 at every k, and
rank-fusion buys nothing at @1 and loses at @20. This is the second time a frozen embedding has failed to
beat lexical matching on this data (the first was the verb-class expansion on cat-1), so "add GloVe" is now
falsified twice rather than assumed.

Why lexical matching fails here is visible in the pairs: the question says *"What motivated Caroline to
pursue counseling?"* and the answer turn says *"my own journey and the support I received, and how
counseling…"* — one shared content word. The questions are **type-conditioned** (`what did X do / feel /
realize / say`) and the answers are arbitrary spans of narrative; there is no lexical bridge to rank on,
and mean-pooled word vectors are too coarse to supply one.

## What the misses are made of

Classified from the replay rows:

| failure | count | example |
|---|---|---|
| wrong turn (gold turn is retrievable but not ranked) | ~24 | q96 `What did Melanie and her family do while camping?` answered from the *previous year's* camping turn |
| right turn, wrong span inside it | ~6 | q106, q84, q129, q142 — engine quotes a neighbouring clause |
| caption leaked as the answer | 2 | q100 → `a family posing for a picture in a yard`; q135 → `a sign with a picture of a guinea pig` |
| why-question refused | 3 | q88, q116, q123 → `don't know why that happens` |
| aggregation / arithmetic | 2 | q91 `married 5 years` → `Since 2019 — 4 years now`; q133 `7 years` → `2 days` |

**Caption guard measured as a null.** `RAVANA_CAPTION_HEAD=1` was run on the 78 misses: exact unchanged
(5/78), token F1 0.1470 → 0.1443. It removes the two leaks above but costs more elsewhere, so it stays
off — recorded rather than adopted.

## Conclusion

cat-4 is a **retrieval** problem with a high ceiling (0.09 → 0.52) and no cheap fix: both BM25 and frozen
GloVe are far below what the extractive ceiling shows is available, and the two scorers do not
complement each other. Closing it needs a retriever that can bridge the type-conditioned question to a
narrative span — the candidates are a learned sparse expansion or a type-conditioned scorer fit on the
corpora already on disk (SQuAD's 218 k question→answer pairs, PersonaChat's 38,922 Q→A turns), not another
similarity function.

That is a build, not a probe, and it should be scoped as one. What must **not** be repeated: adding
another frozen embedding, or tuning BM25 constants — both are now measured dead ends on this data.

---

## Correction and the failed retriever build

### Correction: the retriever had been measured over the wrong pool

The BM25 numbers above rank the gold turn over **all 438 transcript turns**. The engine never searches that
pool — participant recall scores only the named participant's own turns. Measured inside the real pool
(`scripts/measure_cat4_pool_rank.py`, 36 cat-4 misses):

| pool | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| owner-only (what the engine actually ranks) | **0.23** | 0.31 | 0.31 | 0.40 | 0.49 |
| all records | 0.11 | 0.19 | 0.19 | 0.19 | 0.28 |

So retrieval is better than the earlier table implied, and the failure splits into two populations:
**~23 % of misses have the gold record at rank 1 and are still answered wrongly** (a selection/phrasing
failure, not retrieval), while ~half sit beyond rank 20 (a retrieval failure). The single-bottleneck claim
in the section above was therefore too strong, and this table is the one to quote.

### The learned association retriever, built and measured — no usable gain

`scripts/build_qa_assoc.py`: fit P(answer term | question term) over 188,646 SQuAD pairs (support floor
`c >= 5`, `df(a) >= 50`), expand the question with the top-8 associated terms, add their evidence to the
BM25 score with weight λ.

Two defects were found and fixed while measuring, both of which produced *silent nulls*:

1. **Sparse PMI ranked rare proper nouns first** — `counsel -> sallet, richert, oppenheim` — because one
   co-occurrence of a very rare answer term yields an enormous ratio. Replaced with conditional
   probability plus a support floor.
2. **The expansion was numerically inert**: weights were divided by 10 inside the loop, so every λ gave
   byte-identical ranks. That identity is what exposed the bug; after normalising to the max weight, λ
   becomes a real parameter.

Result at the best setting (λ=2), all-records pool:

| | @1 | @5 | @10 | @20 |
|---|---|---|---|---|
| BM25 | 0.11 | 0.22 | 0.22 | 0.36 |
| BM25 + learned expansion | 0.14 | 0.25 | 0.25 | 0.33 |

**+1 case at @1/@5/@10, −1 at @20.** With n=36 one case is 0.028, so this is noise, not a gain. It was not
wired into the engine.

PersonaChat contributed **0 pairs**: its `history` field splits on `\n` with `speaker:` prefixes, and the
cached file does not match that shape. Recorded rather than fixed, because SQuAD alone already showed the
approach does not clear the bar.

### Where this leaves cat-4

Three retrievers have now been measured and all three fail: BM25 (0.31 @5 in the real pool), frozen GloVe
mean-cosine (worse at every k), and SQuAD-fitted conditional-probability expansion (noise). The honest
statement is that cat-4's gap is **not** a similarity-function problem, and that ~23 % of its misses are not
retrieval failures at all.

Before another retriever is attempted, the 8-ish rank-1-but-wrong cases should be diagnosed, because they
show the same evidence being retrieved and then discarded — and that is a far cheaper fix than a new scorer.

---

## The rank-1-but-wrong cases, diagnosed (8 of 36)

`scripts/diagnose_cat4_rank1.py` finds every cat-4 miss where the engine's own pool already ranks the gold
record **first**, then prints that record beside what the engine actually returned. There are 8, and they
fall into three distinct causes — none of them a retrieval problem:

### (a) Correct content, too many words — 4 cases

| case | gold | answer | F1 |
|---|---|---|---|
| q84 | `self-care is important` | `Melanie is starting to realize that self-care is really important.` | 0.60 |
| q136 | `She got hurt and had to take a break from pottery.` | `BTW, recently Melanie had a setback. Last month Melanie got hurt and had to take a break from pottery…` | 0.55 |
| q129 | `a rainbow sidewalk` | `Caroline was out walking in Caroline's neighborhood when Caroline came across this cool rainbow sidewalk…` | 0.29 |
| q108 | `To de-stress and clear her mind` | `Been running longer since their last chat - a great way to destress and clear Melanie's mind.` | 0.27 |

The engine echoes a whole turn — greetings included — where the gold is a short span. This is the
realisation problem, and it is worth 4 cases on its own.

### (b) A why-question refused while the evidence sits at rank 1 — 3 cases

q116 `Why are flowers important to Melanie?` answered `honestly, not totally sure about flowers so far…`
under `strategy=metacognitive_uncertainty`, while the top record reads *"Flowers bring joy. They represent
growth, beauty and reminding us to appreciate the small moments…"*. q88 and q123 show the same shape
(`don't know why that happens`). The why path never consults the evidence that recall already ranked first.

### (c) A different record answered than the one ranked first — 3 cases

q101, q114, q146: strategy is `participant_recall`, the top record is right, and the returned text comes
from a different turn — e.g. q146's #1 record is *"Family's super important to me. Especially after the
accident…"* (a near-verbatim match for the gold) but the answer describes painting. Something inside the
answer path overrides the ranking, and it is not visible from outside; this needs a trace, not a probe.

## Answer-form headroom, and the naive rules that miss it

Re-answering the retrieved record in a shorter form (`scripts/probe_cat4_answer_form.py`, 36 misses):

| answer form from the retrieved record | token F1 |
|---|---|
| whole turn (what the engine does) | 0.0981 |
| **oracle-best clause** (upper bound for clause selection) | **0.2411** |
| shortest clause containing a question keyword | 0.0556 |

So clause selection could **2.5×** the answer quality on these questions, and the obvious rule is worse
than doing nothing — the shortest clause throws away the words the gold actually shares. Any extractor here
has to be scored, not length-pruned.

## What this list says to do next, in order of evidence

1. **Why-question evidence routing** (3 cases, clearest): a why-question must consult the top-ranked
   evidence before escalating to a metacognitive refusal.
2. **Trace the override** in q101/q114/q146 (3 cases): a ranked-first record being replaced inside the
   answer path is a bug, not a capability gap, and it is the same family as the `_all_facts` and
   `_participant_recall_idx` mistakes earlier in this investigation.
3. **Realisation** (4 cases): the only item here that needs the generation subsystem.

---

## Item 1 shipped: why-questions consult ranked evidence first

`participant_recall.why_answer()` runs before the metacognitive refusal. It asks why, resolves the
participant, and admits a turn only when it shares a term that is **rare in memory** (df ≤ 5 %, min 2), so a
why-question about something nobody discussed still fails open to the refusal path. The answer is the
**clause after the statement** — measured: taking the highest-overlap clause returned `Flowers bring joy.`
(F1 0) while the continuation clause carries the reason; preferring later clauses fixed it.

| | before | after |
|---|---|---|
| q116 `Why are flowers important to Melanie?` | `honestly, not totally sure about flowers so far…` (F1 0) | `They were an important part of Melanie's wedding decor and always remind Melanie of that day` (F1 0.50) |
| q88, q123 | refusals | still wrong record (F1 0) |
| **78 misses** | exact 5/78, F1 0.1470 | exact 5/78, **F1 0.1534** |

One case gained, zero regressions, +0.0064 F1. Two of the three why-cases still pick the wrong turn: for
q88 the question says *choose* and the evidence says *chose*, so the shared term is only "adoption" and a
later turn about the same topic wins on session recency. That is a morphology gap (chose/choose), not a
routing bug.

## Item 2: the override is real but not yet located

Instrumented the three cases with `RAVANA_RECORD_FEATURES=1`. The `single_best` branch reports the boost
terms that fired:

| case | best | runner-up | margin | features |
|---|---|---|---|---|
| q101 | 20.30 | 18.14 | 2.16 | `expansion 6.75`, `class_weak`, `ctx_other` |
| q114 | 16.79 | 14.23 | 2.57 | `expansion 2.14`, `triple_match`, `ctx_other` |
| q146 | 11.24 | 11.03 | 0.21 | `expansion 4.41`, `ctx_other` |

`expansion` is the largest single contributor, so it was zeroed through the fitted-coefficient file
(`data/participant_recall_ranker.json` = `{"expansion": 0.0}`, path verified, flat-schema accepted by
`reload_weights`). Result on the 78: **identical** — exact 5/78, F1 0.1534. So expansion is not what
decides these cases despite appearing in the winning score; the remaining suspects are `triple_match`,
`ctx_other`, the predicate/echo boosts, and the clause splitter inside the winning turn. Narrowing further
needs a per-term score dump for the specific winner and runner-up rather than the fired-terms summary.

Recorded as open, with the instrumented numbers, so the next session does not repeat the expansion
experiment.

---

## Item 2 traced: the boosts are small, and the real suspect is the query the ranker sees

`RAVANA_RECORD_FEATURES=1` now also reports **weighted** contributions per fired term and the top-3 scored
records (`features_weighted`, `ranked_top` in the recall trace). For the three override cases:

| case | winner score | weighted terms that fired |
|---|---|---|
| q101 | 20.298 | `expansion 3.04`, `class_weak 0.35`, `ctx_other 0.40` |
| q114 | 16.794 | `triple_match 2.50`, `expansion 0.96`, `ctx_other 0.40` |
| q146 | 11.237 | `expansion 1.99`, `ctx_other 0.40` |

**Every boost is small relative to the score it is added to** (≤ 15 %; typically ≤ 5 %). Repeatedly tuning
coefficients here cannot reorder these pairs, which is consistent with the earlier finding that a fixed
`bm_base` of 1.0 leaves the bonuses unable to move anything — the boosts were never the override.

The decisive observation is in `ranked_top` for q146: the record that actually answers the question
(*"Family's super important to me. Especially after the accident…"*) **is not in the top three at all**,
though it ranks first under a plain BM25 over the same records. The engine ranks a different list because
the query it scores is not the question — the answer path **removes the matched attribute class's cue terms
from the query** (`class_cues - members` is subtracted from `q`) before scoring. For "How did Melanie feel
about her family after the accident?" that deletion strips precisely the discriminating terms and leaves
`accident`, which the pottery turn also contains.

So the override is **query construction**, not scoring weights. That is consistent with the whole session's
pattern: the failure is what the stage is handed, not the arithmetic it does on it (`_all_facts` vs the
fact list, `_participant_recall` vs `_participant_recall_idx`, the un-recentred clause). Next experiment is
therefore to score the *unfiltered* query alongside the class-filtered one and compare, which is a one-line
variant of the existing `bm.score(q, i)` call, not a retriever or a weight search.

## The one-line experiment: FALSIFIED — the class filter was not stripping anything

Scored the pre-strip query alongside the post-strip one (`s += _term("unfiltered_q", 0.0, bm.score(q_unfiltered, i))`,
coefficient 0.0 by default, raised to 0.45 through the fitted-coefficient file). **The term never fired** —
`unfiltered_q` appears in no weighted-feature dump and the top-3 lists are byte-identical at 0.45.

Why: the class filter only removes cue terms that are **not** class members (`_removed = class_cues -
_members`), and for these questions the discriminating words ("family", "feel") are *members*, so nothing was
deleted and `q_unfiltered == q`. The hypothesis in the previous section was wrong. It was reverted rather than
shipped as dead code, and the tree is unchanged from `7de5d02a`.

Two facts from the same run remain useful, and they redirect the search:

1. the answering record **is** in the participant index (verified: one record, Melanie, *"Yeah, you're right,
   Caroline. Family's super important to me. Especially after the accident…"*), so this is not the
   fact-store/index confusion that bit earlier;
2. it still does not reach the top three, while a turn about obsession and pottery scores 8.8+ against a
   question about family and an accident — which cannot happen if the query really is `{feel, family,
   accident}` against a BM25 over those records.

The remaining suspect is therefore **the query text itself at that point in the path**, not the filter: the
`category_only` rewrite (the branch that replaces the surviving terms with the attribute class's cue terms
when every surviving word is a category label) would produce exactly this pattern. Confirming it needs one
logged line — the final `q`, `q_exp` and `klass` for the winning record — which is cheap and is the correct
next step, rather than another hypothesis about scoring.

## The logged line — and a path bug that invalidated the coefficient experiments

The query the ranker actually scores (logged via `query_debug` for q146):

```
klass=family  category_only=False  owner=melanie  n_pool=182
q     = ['feel', 'famili', 'after', 'accid', 'feelfamili', 'familyaft', 'afteraccid']
q_exp = ['cogniz', 'anger', 'awar', 'stimul', 'foreplay', 'experi', 'burn', 'cognis', 'arous', ...]
```

So the query is what it should be — `family` and `accident` are both present, `category_only` is False, and
the previous section's `category_only` suspicion is dead too. Ranking that exact query with plain BM25 over
the same 182 records puts the answering record **first (7.81)**, while the engine scores its winner 11.24.
The difference is entirely inside the scoring bonuses.

**`q_exp` is where it comes from.** Expanding `feel` through WordNet glosses yields `burn`, `experi`,
`knowing`, `arous` — and those match a pottery/hobby turn. In the earlier trace `expansion` was the largest
single term (1.99–6.75 weighted), which is consistent.

### The bug that hid this for two runs

`_weights_path()` resolves to `ravana/data/participant_recall_ranker.json` — the *inner* `ravana/` directory,
one level below the repository root — not `data/participant_recall_ranker.json`. Every coefficient file I
wrote during the previous experiments landed in `data/`, was never read, and `_w()` silently fell back to the
default. That is why zeroing `expansion` "changed nothing": it never loaded.

Verified directly:

```
_weights_path() -> C:\Users\...\projects\ravana\ravana\data\participant_recall_ranker.json
_WEIGHTS before the fix -> {}   # empty: the file sat at the wrong path
```

With the file at the correct path, `expansion: 0.0` takes effect, and its cost is now measured:

| expansion coefficient | exact | token F1 (78 misses) | changed |
|---|---|---|---|
| 0.45 (default) | 5/78 | **0.1534** | — |
| 0.0 | 5/78 | 0.1438 | 4 improved, 6 worsened (worst q106 −0.545) |

So expansion **helps** overall and is not the override to remove; the file has been deleted and the
default restored.

### What is still untraced

The `_term()` recorder covers only the terms routed through it. `PRED_BOOST`, `TYPE_BOOST`,
`FOCUS_HEAD_BOOST`, `ECHO_BOOST`, `QUD_REPLY_BOOST` and `PURPOSE_BOOST` are added as plain instance
attributes, so they never appear in `features_weighted` — and the missing ~3.4 points between the engine's
11.24 and BM25's 7.81 must be one or more of them. **Routing those boosts through `_term()` is the next
instrumentation step**, and it is a small, mechanical change that makes the whole scorer visible instead of
half of it.

## The six hidden boosts, now visible — and the override is quantified

`PRED_BOOST`, `TYPE_BOOST`, `FOCUS_HEAD_BOOST`, `ECHO_BOOST`, `QUD_REPLY_BOOST` and `PURPOSE_BOOST` are now
applied through `_term()`, so they appear in `features_weighted` like every other term. The change is
**behaviour-preserving**: all three diagnostic cases score exactly as before (20.298 / 16.794 / 11.237),
because `_term(name, type(self).X)` reproduces `s += self.X` when no coefficient file exists.

What the full scorer actually looks like on the override cases:

| case | score | composition |
|---|---|---|
| q101 | 20.298 | expansion 3.04 · **qud_reply 3.00** · **pred 2.50** · ctx_other 0.40 · class_weak 0.35 |
| q114 | 16.794 | **qud_reply 3.00** · **pred 2.50** · triple_match 2.50 · expansion 0.96 · ctx_other 0.40 |
| q146 | 11.237 | **qud_reply 3.00** · **pred 2.50** · expansion 1.99 · ctx_other 0.40 |

**That is the override, quantified.** For q146 the winner's BM25 base is only ~3.3 while the turn that
actually answers the question scores **7.81** under plain BM25 — the 7.5 points of `qud_reply + pred +
expansion` carry a weak match over a strong one. Two authored constants (`QUD_REPLY_BOOST = 3.0`,
`PRED_BOOST = 2.5`) are half of every such decision, and neither has any measurement behind it (the constant
audit found no test or fitted value for either).

### First measurement of `QUD_REPLY_BOOST`

Zeroed through the (now correctly pathed) coefficient file and replayed on the 78 misses:

| | exact | token F1 | changed |
|---|---|---|---|
| default (3.0) | 5/78 | 0.1534 | — |
| 0.0 | 5/78 | **0.1538** | 4 improved, 3 worsened |

Neutral — the adjacent-turn reward helps as often as it hurts on this probe. So it is **not** a knob to
turn down blindly; the q146 failure is one of the three it costs. That is a useful negative: the case for
changing the constant is not there, and the next attempt should target *what counts as an adjacent turn*
(the QUD context bridge) rather than its weight.

File deleted, defaults restored, 14 participant_recall tests green.

## The QUD definition, narrowed — measured WORSE, reverted

Removed neighbourhood overlap (`q_ctx & _ctx_tk`) from `_qud_link`, leaving the record's own overlap with
the query and an actual preceding-question match. Rationale: a turn whose *surroundings* mention the topic
is not a reply to anything, so it should not earn the answer-position boost.

| QUD link definition | exact | token F1 (78 misses) | changed |
|---|---|---|---|
| neighbourhood included (default) | 5/78 | **0.1534** | — |
| narrowed | 5/78 | 0.1507 | 0 improved, 2 worsened |

Reverted. The narrowing also left q146 unchanged, which kills the hypothesis behind it: the pottery turn is
not admitted through neighbourhood context at all — it is admitted through **direct overlap**, because the
query contains the stem `feel` and the turn contains *"helps me express my feelings"*.

**So the real defect is a generic verb outvoting two rare nouns.** The query for q146 is
`{feel, famili, after, accid}`; the answering turn matches `famili` **and** `accid`, the pottery turn matches
only `feel` — and `feel` is exactly the kind of term that saturates a conversation. BM25's IDF softens this
but the additive boosts (`pred_boost 2.5` for a predicate match, `qud_reply 3.0`) do not, so a one-word
generic match collects 5.5 points of authored boost while a two-rare-word match collects none of it.

The next candidate is therefore **rarity-weighted matching inside participant scoring**, which is the same
principle already shipped for the fact path (`rank_facts_by_rarity`, measured there as exact 1/78 → 3/78 with
zero losses): rank by the number of RARE query terms matched rather than by total overlap. That is a
consistent, already-validated rule applied one layer down — not another constant.

## Rarity-weighted participant scoring: both variants measured, both worse

The diagnosis was that a generic query term (`feel`) collects `pred_boost 2.5 + qud_reply 3.0` while a
two-rare-word match (`famili`, `accid`) collects nothing. Reusing the fact-path rule, two shapes were built
and both were rejected on measurement.

### Variant A — additive rare-match bonus

`s += 2.0 × (number of RARE query stems the record matches)`, rare = df ≤ 5 % of the pool.

It worked where it was aimed: q146's winner became the correct record (*"Yeah, you're right, Caroline.
Family's super important to me…"*, 13.06 vs the pottery turn's 11.24), and q114's answer moved to
*"Last Friday Caroline went to a council meeting for adoption."* — much closer.

| | exact | token F1 | changed |
|---|---|---|---|
| default | 5/78 | **0.1534** | — |
| rare_match = 2.0 | 5/78 | 0.1437 | 4 improved, 5 worsened (worst q106 −0.545) |

Rejected: the bonus reorders records that were tied on rare-term count, and the ties are common, so it
trades one class of error for another.

### Variant B — gate the boosts on rare-term presence

Instead of adding, require a rare-term match before `pred_boost` / `qud_reply_boost` may be awarded. Gating
can only remove evidence-free reward, so it cannot promote a record on its own — strictly safer.

| | exact | token F1 | changed |
|---|---|---|---|
| default | 5/78 | **0.1534** | — |
| boosts gated | 5/78 | 0.1472 | 5 improved, 4 worsened |

Rejected as well. The pattern across both variants is the same two casualties (q106 −0.545, q142 −0.154):
those hits *depend* on the boosts being generous, which is the honest cost of the current scorer.

**Conclusion: rarity weighting is validated on the fact path and does not transfer to the record path.** The
fact path ranks a small set of gist triples where rarity separates cleanly; the record path ranks hundreds of
conversational turns that share a great many rare-ish words (names, places, dates), so a rare-term count
carries much less signal than it does over facts. That distinction is now measured rather than assumed, and
the code is back to the measured-best state (byte-identical to `cf2b81e3`), 14 tests green.
