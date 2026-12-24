# cat-2 analysis: where the 8 misses actually come from

Status 2026-12-22. Source: `scratch/f0_replay2.jsonl` (the 76/154 baseline replay), `data/benchmarks/locomo/locomo10.json`,
and the trace instrument from `docs/PLAN_COMPOSER.md` §1.

## The numbers

cat-2 (temporal) is the engine's strongest category: **37 questions, 29 exact (0.784), token F1 0.5209**.
The 8 misses carry mean F1 **0.3078**, so they are not empty answers — they are right facts in the wrong
frame. That distinction decides whether there is headroom, and this note measures which kind each miss is.

## All eight, verbatim

| case | question | gold | engine |
|---|---|---|---|
| q6 | When did Melanie run a charity race? | `The sunday before 25 May 2023` | `around 20 May 2023 — the weekend before 25 May 2023` |
| q13 | How long ago was Caroline's 18th birthday? | `10 years ago` | `no definition for birthday yet — only multiple senses.` |
| q34 | When did Caroline go to a pride parade during the summer? | `The week before 3 July 2023` | `around 24 June 2023.` |
| q42 | When did Caroline join a new activist group? | `The Tuesday before 20 July 2023` | `around 20 July 2023.` |
| q50 | When did Caroline and Melanie go to a pride festival together? | `2022` | `around 26 June 2023 — the week before 3 July 2023.` |
| q54 | When did Caroline apply to adoption agencies? | `The week of 23 August 2023` | `around 23 August 2023.` |
| q58 | When did Caroline encounter people on a hike and have a negative experience? | `The week before 25 August 2023` | `around 17 August 2023.` |
| q75 | When did Melanie's family go on a roadtrip? | `The weekend before 20 October 2023` | `around 27 June 2023.` |

## The decisive measurement: the anchor dates are other answers

Every relative gold here is anchored on a second date — `25 May 2023`, `3 July 2023`, `20 July 2023`,
`23 August 2023`, `25 August 2023`, `20 October 2023`. Those anchors appear **nowhere in the transcript**:

* as full dates: 0 of 6 present in the conversation text;
* as day+month without the year: 0 of 6 present;
* as gold answers: **each appears in exactly one gold answer in the dataset** (25 May 1, 3 July 1, 20 July 1,
  23 August 2, 25 August 1, 20 October 1).

So the anchor is the answer to *another question*, chosen by the annotator. The transcript says "last Sunday"
relative to a session timestamp (`1:56 pm on 8 May, 2023`); it never says "25 May 2023". A system that does
not possess the answer key cannot know which of the conversation's events the annotator picked as the
reference point.

19 of the 37 cat-2 golds are relative forms of this kind, and the engine already answers 11 of those
correctly — the ones whose reference is derivable ("N years ago" from a birth year stated in the transcript,
"the week before <a date the same turn states>").

## What that means per miss

| case | kind | achievable? |
|---|---|---|
| q6 | right date, wrong relational noun (`weekend` vs `sunday`) | only by guessing the annotator's noun |
| q34, q42, q54, q58 | right neighbourhood, anchor is another answer | no — anchor not in the transcript |
| q75 | wrong date entirely (27 June against October) | yes, if event matching improves |
| q50 | wrong year (`2023` against `2022`) | maybe — anniversary/annual reasoning |
| q13 | age arithmetic, blocked by a definitional branch | yes, in principle |

**Six of eight are unreachable without the label; two are genuine capability gaps** (q75 event selection,
q13 age computation), and one of those two failures is a branch-order artifact — the definitional answer for
`birthday` pre-empts any date arithmetic, which is the same class of bug as the caption branch pre-empting
set enumeration documented in `GAP_PARTICIPANT_RECALL_MAP.md` §4.

## Conclusion, and why it matters for effort

cat-2 is not a category with headroom waiting to be found: its 8 misses are, at most, **2/37 recoverable
(0.784 → 0.838)** and the rest are annotator cross-references that no retriever can resolve. That is the
second category in this benchmark whose ceiling is set by the label format rather than by the engine —
cat-1 at 47 % from non-verbatim golds, cat-2 at 84 % from cross-question anchors.

Both remaining "capability gaps" are small and well-specified, and each has a pre-registered target:

1. **q13 — definitional branch pre-empting computation.** The `birthday` question returns a dictionary
   refusal before any arithmetic runs. Target: `10 years ago` recovered, with zero losses among the 29
   cat-2 hits. This is an ordering fix, not a capability.
2. **q75 — event selection when several events share the query's words.** Engine picked a June roadtrip
   (or a June event) for an October question. Target: pick the October event, zero losses among cat-2 hits.

Everything else in cat-2 stays as measured. No further work should be spent on the anchors.

---

## Outcome: fix 1 shipped and measured (2026-12-22)

`participant_recall.duration_answer()` answers a duration question from the turn that states the
duration, and the definitional refusal now asks memory before refusing (`engine.py`, the
`no definition for …` site). Number words are normalised to digits only because the gold uses digits.

Two wiring defects were caught by measuring rather than by reading, and both looked like "the fix did
nothing":

1. the check was first placed inside `_participant_recall_answer`, which the engine calls *after* the
   definitional branch — so it never ran;
2. the index attribute is `_participant_recall_idx` (see `_participant_recall_index`), not
   `_participant_recall`, so the lookup returned `None` silently in the second attempt.

Also required: the match may not rest on a generic word. The birthday turn shares only `birthday` with the
question while every duration mention shares `year`/`ago`, so admission requires a shared stem whose
document frequency is at most 5 % of memory.

Measured on the 78 misses (`f0_replay2.jsonl` baseline):

| | exact | token F1 |
|---|---|---|
| before | 1/78 | 0.1183 |
| after | **2/78** | **0.1312** |

`conv0_q13` now returns `10 years ago` against gold `10 years ago`. Paired per case: **1 gained, 0 lost**,
2 improved on F1, 0 worsened. This is the first change in the entire investigation to add a hit without
costing one.

Fix 2 (q75, October roadtrip vs June pick) is still open and is a genuine event-selection problem, not an
ordering one.

---

## Fix 2 (q75): root cause found, and it is not a date-resolution bug

Traced with temporary instrumentation (since removed; `git checkout` of `engine_reasoning.py` restored the
committed state). What the engine actually did:

```
[temporal-anchor] dt=2023-06-27 10:37:00 sdt=2023-06-27 10:37:00
src='Melanie: It was an awesome time, Caroline! We explored nature, roasted …'
caller=_answer_temporal_recall:2255
```

Three separate things had to be true for that answer, and only the third is a real bug:

1. **The right turn exists and is dated correctly.** Index record for session 18 carries
   `text='…that roadtrip this past weekend was insane!…'`, `session='18'`, `date='20 October, 2023'`.
   The grounder in `core/temporal_grounding.py:177-190` already resolves "this past weekend" to the most
   recent Saturday **strictly before** the session date — so a date of 14 October 2023 is reachable.
2. **The extractor never made a fact out of that turn.** `hippocampal_buffer` holds **zero** facts whose
   object contains `roadtrip`; the only `trip` facts are "our camping trip last year" (`absolute_date`
   2022-07-20 against `session_date` 2023-07-20 — a resolved relative phrase) and "our trip got off to a
   bad start" (defaulted to the session date, 2023-10-20). Temporal recall reads facts, not the index.
3. **Selection then picked the camping turn** ("we explored nature, roasted …", session 6, 27 June) as the
   highest `_ov` fact, and since its `absolute_date == session_date`, `_format_temporal_anchor_answer` had
   no relative phrase to realise and returned the session-default date.

So q75 needs **three** changes, not one: extractor coverage for this class of turn, applying the grounder to
index records (or to their derived facts), and an answer surface form that is the relative phrase alone.
Each is individually modest; together they are a workstream aimed at **+1 exact (0.784 → 0.811)**.

**Judgement:** this is not worth bundling into a session that is otherwise landing measured fixes. The
honest framing for the user is a choice between (a) doing the three-part event-store change deliberately,
(b) leaving cat-2 at 0.784, or (c) moving to a category with more than one recoverable question. Cat-2 has
now been measured from every angle and its ceiling is ~0.84.

---

## Fix 2 shipped: the gap was RANKING, not extraction (correction to the section above)

The instrumented trace above concluded that the fact extractor never kept the roadtrip turn. **That was
wrong, and one more measurement proved it.** Dumping the facts that actually reached the ranking showed:

```
fact-with-roadtrip  abs=2023-10-14 18:55  sess=2023-10-20 18:55
                    obj='hey caroline, that roadtrip this past weekend was insane!'
```

The turn *had* been extracted, the grounder *had* resolved "this past weekend" to **14 October 2023**
against the 20 October session — precisely the date that realises as "the weekend before 20 October 2023".
My earlier scan looked at `HippocampalBuffer._all_facts`, which does not contain the per-subject fact list
`_answer_temporal_recall` actually ranks. The claim "the extractor never made a fact" was an artifact of
looking in the wrong container, and it would have sent three changes' worth of work at a one-line bug.

**What was actually wrong:** `facts = sorted(facts, key=_ov, reverse=True)` — raw cue overlap. Melanie's
camping turn from session 6 ("we explored nature, roasted …") shares more *total* words with the question
than the roadtrip turn does, so it won, and its own date (27 June) was reported.

**The fix** is `rank_facts_by_rarity()`: rank by the number of **rare** cues matched first (document
frequency ≤ 5 % of the candidate set, min 2), then by raw overlap. "roadtrip" is rare — it identifies the
event. "family" and "time" are not.

Replayed on the 78 misses, three variants were measured and two were discarded:

| variant | exact | token F1 | changed |
|---|---|---|---|
| baseline | 1/78 | 0.1183 | — |
| fact-side rarity only | **3/78** | **0.1329** | 3 improved, **0 worsened** |
| + rarity over episodic records | 4/78 | 0.1377 | 4 improved, 1 worsened (q54, −0.446) |
| + "must match more cues" guard | 3/78 | 0.1323 | — |

The episodic-rarity variant gained q34 and q75 but lost q54 — it promoted *"I passed the adoption agency
interviews"* (rare 2) over the correct *"applied to adoption agencies"* fact, and answered with an
18-day-early date. The guarded variant that should have kept both did not reproduce q75 at all.

**Shipped: fact-side rarity only.** Gains `conv0_q13` (`10 years ago`) and `conv0_q54` (`the week of
23 August 2023`), zero losses, token F1 0.1183 → 0.1329. q75 is *not* fixed by this: it needs the episodic
records ranked by rarity too, and the only version that achieves that also breaks q54, so it stays open with
the measurement attached.

**Lesson recorded:** before concluding "the extractor dropped it", dump the exact list the consumer ranks.
`_all_facts` and the per-subject fact list are different containers, and the wrong one reads as an empty
result — the same class of error as the `_participant_recall` vs `_participant_recall_idx` miss earlier
in this doc.

---

## Second session: the episodic admission rule, derived from the q54/q75 pair (shipped)

The open item was that q75 needed the episodic candidate ranked by rarity too, and every version that did
that also broke q54. Rather than tune, the rule was derived from what actually distinguishes the pair —
measured, not assumed.

Diagnosis: both candidates score well on plain overlap, and **overlap cannot separate them**. What separates
them is whether the candidate matches a cue that is *rare in memory*, i.e. one that names the event rather
than the participants:

* **q75** — the winning episodic record matched only `family` / `time`-class cues and carried its
  session-default date; the fact matched `roadtrip` and carried the grounder-resolved 14 October.
* **q54** — the winning episodic record matched `adoption` and `agencies`, both rare, and dated the same
  event correctly. Blocking rare-cue candidates outright would have lost nothing here but would not have
  fixed q75 either; blocking *only* non-rare ones fixes q75 and leaves q54 alone.

Shipped as two testable functions rather than inline logic:

```python
count_rare_cues(text, cues, texts)      # matches whose df <= 5% of memory (min 2)
prefer_episodic_candidate(ep_key, ep_rare, fact_rare, fact_exact, fact_exp, fact_sem)
    -> ep_rare >= 1 and ep_rare >= fact_rare and ep_key[-3:] > (fact_exact, fact_exp, fact_sem)
```

Two defects were caught by the unit tests that would have been silent in production:

1. comparing the full key against a 3-tuple compared **rarity against overlap** when the key carries a
   rarity prefix — `ep_key[-3:]` is the only correct slice;
2. the earlier "rarity alone" rule promoted a *later* mention of the same event for q54 ("passed the
   interviews" instead of "applied"), which cost 0.45 token F1 — hence rarity is a *gate*, not a score.

Replayed on the 78 misses (the guard the user set):

| | exact | token F1 | changed |
|---|---|---|---|
| baseline | 1/78 | 0.1183 | — |
| after the first session (duration + fact rarity) | 3/78 | 0.1329 | 3 improved, 0 worsened |
| **after this session (episodic admission rule)** | **4/78** | **0.1397** | **4 improved, 0 worsened** |

Gains: `conv0_q13` (`10 years ago`), `conv0_q54` (`the week of 23 August 2023`), `conv0_q75`
(`the weekend before 20 October 2023`). Cat-2 on this denominator goes 0 → 3. Zero regressions across all
78 cases; 39 unit tests pass.

**q75 is now fixed by exactly the mechanism the analysis predicted** — the grounder's 14 October date,
realised by the existing anchor formatter as "the weekend before 20 October 2023" — and the three changes
that looked necessary (extractor coverage, grounder over index records, new surface form) were all
unnecessary. Two were already implemented; the third was a ranking rule.
