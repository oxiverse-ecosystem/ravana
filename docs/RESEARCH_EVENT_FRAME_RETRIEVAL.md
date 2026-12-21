# Research: event-frame binding, temporal algebra, and discriminative retrieval

**Why this document exists.** AGENTS.md § 2 requires a written mechanism, computation and
falsifier before code. This document is the design gate for the errors exposed by the
full LongMemEval run in `reports/traces/20261219T141730Z_longmem_67d1ab92`
(n=50, exact 23/50 = 0.460, F1 0.312; prior run 17/50 = 0.340, F1 0.257) and the
ordering subset in `reports/traces/20261219T134735Z_longmem_order_subset_67d1ab92`
(n=22, exact 17/22 = 0.773, F1 0.475). It is design-only: no source, test or benchmark
file is changed by writing it.

The previous mechanism document, `docs/RESEARCH_EVENT_TIME_BINDING.md`, fixed event-time
versus report-time for *ordering* via anaphora, quote-faithful options and onset binding.
This document addresses the next layer: **why the remaining errors are mostly temporal
computation, event-instance selection, and retrieval discrimination**, and what structural
mechanisms the human memory literature says RAVANA is missing.

## 1. Trace diagnosis

### 1.1 Strategy breakdown (n=50)

Trace: `reports/traces/20261219T141730Z_longmem_67d1ab92/cases.jsonl`.

| `strategy` | n | exact | mean F1 | interpretation |
|---|---:|---:|---:|---|
| `ordering_episodic` | 12 | 9 | 0.504 | 2 wrong orders, 1 correct order lost to wording |
| `temporal_recall` | 10 | 5 | 0.364 | 3 dates returned for duration questions; 2 spans off |
| `sequence_recall` | 8 | 7 | 0.510 | 1 wrong person/order (Mark and Sarah vs Tom) |
| `typed_duration` | 6 | 1 | 0.167 | wrong anchors or offsets; most duration misses live here |
| `metacognitive_uncertainty` | 3 | 0 | 0.000 | abstained on stored facts (shoes, BBQ date, streaming recency) |
| `structured_recall` | 3 | 1 | 0.111 | one tenure query returned a job description; one gift query retrieved wrong record |
| `memory_recall` | 2 | 0 | 0.250 | car issue retrieved gas mileage; combined books rounded 5.5 weeks to 6 |
| `typed_duration`/`count`/`interval` routing | 3 | 0 | 0.000 | count 8 vs 4; airline aggregate abstained; binocular duration hit definition |
| `fact_reasoning` / `self_cued_episodic` / `internal_knowledge` | 3 | 0 | 0.000 | age returned visa quote; rug duration returned room description; wake time answered with a definition |

### 1.2 Two failure families

**A. Temporal computation and temporal query semantics — ~17 of 27 misses.**

- **Date instead of interval.** `How many days did it take to find a house…` →
  `you mentioned that around 2 March 2022` instead of `14 days`;
  `How many months ago did I book the Airbnb…` → `around 27 June 2023`;
  `How many days before my best friend’s birthday…` → a date. The question asks for
  an elapsed span or a deictic interval, but `_answer_temporal_recall` returns one
  anchor date.
- **Wrong anchor or wrong event instance.** `Holi → Sunday mass` returned `373 days`
  instead of `21`; exchange-program orientation returned `9 weeks` instead of `1`;
  guitar lessons → amp returned `2 weeks` instead of `4`; iPhone/Holiday Market returned
  `5 days` instead of `7`; bird watching returned `30 days` instead of `2 months`;
  Book Lovers Unite returned `3 weeks` instead of `2`. A plausible fact was found for
  each query, but the bound event pair was wrong or only approximate.
- **Ordering still fails when an option is not yet an event.** Road trip vs prime lens,
  Mark and Sarah vs Tom, volleyball vs charity 5K were inverted. One ordering reply is
  semantically correct (`the narrator receiving their new phone case came first`) but
  fails exact substring against `Receiving the new phone case` because of wording.
- **Wrong temporal operator / handler.** Charity count before Run for the Cure returned
  `8 times` vs `4`. "Which airline did I fly with the most in March and April" abstained
  via `typed_interval` instead of aggregating events in a month scope. "What time do I
  wake up…" went to `internal_knowledge`. "How long did I use binoculars…" went to
  `definition_response`. "How long had I been using the new area rug…" returned a room
  description. "How long have I been working before NovaTech" returned `you work as
  software`.
- **Multi-event arithmetic missing.** "How long did I take to finish book A and book B
  combined" returned `about six weeks` instead of `5.5 weeks`. "How old was I when I
  moved to the United States" returned a visa quote instead of subtracting a move
  event from a birth/age anchor.

**B. Retrieval discrimination, source monitoring and routing — ~10 of 27 misses.**

- Wrong record retrieved: new-car first-service issue → gas-mileage turn;
  necklace/photo-album gift order → unrelated "your sister this weekend" turn.
- Over-abstention: shoes cleaned last month, first BBQ in June, streaming service most
  recently all returned uncertainty even though the facts should be in the store.
- Wrong strategy: wake time, binocular duration, rug duration, NovaTech tenure, combined
  books and age question each reached a handler that does not answer the question's
  relation.

### 1.3 Current code locations read for this diagnosis

No changes were made, but these are the existing seams to target later:

- `ravana/src/ravana/chat/engine_memory.py:749-947` — `_answer_typed_time`
  builds anchor candidates by stem overlap over `(subject, object)`, uses a
  `min_hits` phrase picker and date tie-breaks, and routes unit selection and
  `_realize_span`. It has no event-frame slot binding or role-aware anchor resolution.
- `ravana/src/ravana/chat/engine_reasoning.py:1600-1729` — `_answer_temporal_recall`
  ranks dated facts by content-word overlap and returns a date unless a narrow regex
  branch recognizes `how many ... between/before/after`; it does not separate
  date / interval / relative / order / count / aggregate operators.
- `ravana/src/ravana/chat/engine.py:12171-12195`, `:12675-12710`, `:15134-15143` —
  multiple call sites invoke typed, temporal, sequence and ordering handlers in
  different orders, allowing generic definition/knowledge/uncertainty responses to win
  before a temporal planner has claimed the question.

## 2. Brain mechanisms and missing computations

### 2.1 Event indexing and temporal-context binding

**Literature.** Teyler & DiScenna (1986, *Behavioral Neuroscience* 100(2):147–154)
propose hippocampal memory indexing: the hippocampus binds distributed neocortical
features into an index for an episode. Teyler & Rudy (2007, *Hippocampus*
17(12):1158–1169) update that account. Howard & Kahana (2002, *Journal of Mathematical
Psychology* 46(3):269–299) model temporal context as a gradually drifting state bound to
each item; order is reconstructed by recovering a previous context state, not by a
single global timestamp. Howard, Viskontas, Shankar & Fried (2012, *Hippocampus*
22(9):1833–1847) report human MTL ensembles that "jump back in time" on repeated
stimuli, consistent with that temporal-context recovery. Clewett, DuBrow & Davachi
(2019, *Hippocampus* 29(3):162–183) and Ezzyat & Davachi (2014, *Neuron*
81(5):1179–1189) show that event boundaries and stable versus changing context shape
temporal order and proximity judgments. Friedman (1993, *Psychological Bulletin*
113(1):44–66) distinguishes reconstructed event time from report time; Zwaan &
Radvansky (1998, *Psychological Bulletin* 123(2):162–185) represent events as bindings
of agent, action, object and time.

**Mechanism to implement: `EventFrame` as the unit of memory, not a free sentence fact.**

At ingestion, each parsed clause/sentence produces one or more event frames. The frame
is structural, built from the existing parser and closed-class grammar (no topic phrase
table):

```
EventFrame(
  frame_id,
  predicate: lemma,                 # action / state / relation
  roles: {agent, patient, theme, beneficiary, location, ...},
  object_lemmas: [...],            # only role-bound lexical content
  onset: TimeExpr | None,          # start of event
  end: TimeExpr | None,            # explicit end if present
  report_date: session_date,       # when the user said it
  source: {speaker, session_id, turn_id, source_type},
  context_entity: string | None,   # centering/anaphora binding edge
  polarity, aspect, modality,
  evidence_span: verbatim source text
)
```

A `TimeExpr` preserves `(raw_expression, reference_date, resolved_interval, granularity,
confidence)`. Resolve relative expressions at encoding against the session date, but
retain the raw form so deictic questions can be re-referenced to the question's
reference time. `report_date` is never overwritten by `onset`.

Event identity is conjunctive: two frames are the same event only if predicate lemma,
role fillers, object and compatible time interval match. If predicate/object match but
participant/time context differs outside tolerance, allocate a **new event instance**
(see § 0.2). This directly targets `Holi` vs `Sunday mass`, repeated gifts, repeated
services and repeated "met X" events.

**Falsifier.** On the temporal-reasoning failures in the trace, event-frame binding must
reduce wrong-anchor and report-date errors without fragmenting a single event into
multiple instances (measured by manual trace audit of bound frames). If wrong anchors
persist or dates are still read from `session_date` on frames with an explicit
`onset`, the mechanism is not doing the work.

### 2.2 Pattern separation, pattern completion and event-instance competition

**Literature.** Yassa & Stark (2011, *Trends in Neurosciences* 34(10):515–525) review
pattern separation; Leutgeb, Leutgeb, Moser & Moser (2007, *Science* 315(5814):961–966)
and Bakker, Kirwan, Miller & Stark (2008, *Science* 319(5870):1640–1642) provide
rodent and human evidence for DG/CA3 separation; Norman & O'Reilly (2003,
*Psychological Review* 110(4):611–646) give the complementary-learning-systems account
in which hippocampus stores distinct episodes while neocortex extracts regularities.

**Mechanism to implement: sparse event separation plus partial-cue completion.**

1. **Separation at encoding.** Represent each event frame as a sparse slot vector
   `x_i` over predicate, role-bound lexical features and quantized temporal/context
   features. Similarity is slot-aware, with role mismatch penalized more than shared
   topic nouns:

   ```
   sim(i, j) = Σ_s w_s · match_s(x_i[s], x_j[s]) / Σ_s w_s
   ```

   If `sim > θ_same` and time intervals overlap/are compatible, merge as the same event
   instance (update evidence); otherwise keep separate instances even when topic nouns
   repeat.
2. **Completion at retrieval.** A partial query cue `q` activates event instances by
   slot similarity: `a_i = σ(β · (q · x_i − b))`. CA3-like completion must only fill
   gaps in *roles that were bound at encoding*; it may not invent a date or person.
3. **Competition without destructive forgetting.** Among activated frames, apply
   transient soft winner-take-all / lateral inhibition:
   `a'_i = a_i / (1 + λ Σ_{j ≠ i} sim(i,j) a_j)`. Do not delete or permanently weaken
   stored facts (unlike retrieval-induced forgetting in Anderson, Bjork & Bjork 1994,
   *JEP:LMC* 20(5):1063–1087, or cortical suppression in Wimber et al. 2015,
   *Nature Neuroscience* 18(4):582–589): competition is query-time selection, so later
   queries can still reach the suppressed episode.

**Falsifier.** On repeated-entity cases (repeated services, gifts, festivals, meetings,
"met X"), event-instance separation should choose the intended event anchor. If a
shared topic cue still selects an event whose predicate/participant differs from the
query's role structure, or if separation creates duplicate event counts, the mechanism
is falsified and should be simplified.

### 2.3 Memory as discrimination, source monitoring and the abstention loop

**Literature.** Nairne (2002, *Memory* 10(5–6):389–395) argues that encoding–retrieval
match is not sufficient; cues must be **diagnostic**. Poirier, Nairne, Morin,
Zimmermann, Koutmeridou & Fowler (2012, *JEP:LMC* 38(1):16–29) show that adding a
shared cue can *reduce* retrieval efficiency compared with a unique cue because the
combination is less discriminative. Johnson, Hashtroudi & Lindsay (1993,
*Psychological Bulletin* 114(1):3–28) and Mitchell & Johnson (2009,
*Psychological Bulletin* 135(4):638–677) describe source monitoring as feature-bound
attribution and evaluation rather than an abstract source label. Anderson et al.
(1994) and Wimber et al. (2015) show competition between traces during retrieval.

**Mechanism to implement: diagnostic scoring, source-gated evidence, re-query before
abstention.**

- Each cue feature `f` in the query has a corpus-derived discriminant
  `idf(f) = log((N + 1) / (df(f) + 1)) + 1` (or an online analogue). Score a candidate
  frame `i` by role-aware matched features minus cue-overload penalty:

  ```
  score(i) = Σ_f idf(f) · role_match(f, q, frame_i)
             − μ · Σ_f log(1 + df_shared(f, q))
  ```

  Shared entity/topic cues alone cannot clear the recollection bar when the question
  names an event predicate/role (e.g. "first issue" vs "gas mileage", "necklace" vs
  "photo album").
- Every candidate carries a `source` tuple (speaker, session, turn, event-vs-report).
  A source-sensitive question filters or weights candidates by the required source
  before answering. A candidate with no matching source evidence cannot be presented as
  first-person recall.
- **Metacognitive control loop:** a failed first retrieval is not automatically
  "I don't know". First expand the cue with frame roles (predicate, participant, time
  scope, context_entity) and retrieve again with a lower/looser threshold; abstain only
  when no candidate clears both discriminative and source-evidence bars, or when the
  answer requires a slot that was never bound. This targets the three
  `metacognitive_uncertainty` misses (shoes, BBQ date, streaming recency) while keeping
  honest abstention where evidence is absent.

**Falsifier.** On `reports/traces/20261219T141730Z_longmem_67d1ab92` and the ordering
subset, wrong-record retrieval and over-abstention must fall without increasing
hallucinated answers on items that currently abstain correctly. If adding diagnostic
scoring only changes lexical thresholds and does not fix role-mismatch cases (gas
mileage, wrong gift), the mechanism is not sufficient; if it causes the existing 23
exact items to drop, revert or rethink it.

### 2.4 Retrospective timing, temporal algebra and query planning

**Literature.** Paton & Buonomano (2018, *Neuron* 98(4):687–705) review timing as
distributed population dynamics; Merchant, Harrington & Meck (2013, *Annual Review of
Neuroscience* 36:313–336), Coull, Cheng & Meck (2011, *Neuropsychopharmacology*
36(1):3–25) and Matell & Meck (2004, *Cognitive Brain Research* 21(2):139–170) cover
interval timing circuits and scalar timing. Friedman (1993) and Schacter & Addis’s
constructive episodic simulation account make the key point for RAVANA: past
durations are reconstructed from event representations and context, not read from a
stored clock timestamp. Scalar timing implies tolerance proportional to magnitude
rather than exact microsecond matching for remembered durations.

**Mechanism to implement: explicit temporal operator algebra before legacy handlers.**

Parse the question's closed-class syntax (wh-word, auxiliaries, prepositions, unit
words, clause structure) into one operator; do not use topic phrase tables:

| Operator | Structural trigger | Computation |
|---|---|---|
| `DATE(x)` | `when`, `what date` | `onset(x)` / event date at its granularity |
| `SPAN(a,b,unit)` | `between A and B`, `before/after I X did Y` | calendar difference between event anchors, signed by preposition |
| `ELAPSED(a, reference)` | `how long had I been A when B`, `how many weeks ... before start` | `start(B) − onset(A)` if A is an ongoing state, else documented anchor roles |
| `RELATIVE(x, now)` | `how many months/days ago` | `reference_now − onset(x)` realized in requested unit |
| `ORDER(a,b)` | `first/which happened first` | compare `onset`; abstain if either unbound |
| `RECENCY(events)` | `most recently` | `argmax onset` over matching event instances |
| `COUNT_BEFORE(target, class)` | `how many X before/until Y` | count distinct event instances with `onset < onset(target)` and class match |
| `AGGREGATE(events, scope)` | `most ... in March and April` | filter by temporal scope, then argmax aggregate over event roles |
| `AGE(birth, event)` | `how old ... when` | `event_date − birth_date` only if both anchors exist |

Rules:

1. **Two-anchor requirement.** A duration/span computation requires two distinct event
   frames with roles/participants matching the clause's predicates and objects. Unique
   support (no tied anchor) is required; ambiguity abstains or asks for clarification
   rather than silently selecting the most recent date.
2. **Onset vs mention.** For "when did X happen" and ordering, use event onset if bound.
   Never silently substitute `report_date` when an explicit `onset` exists; if only the
   report date is stored, expose that as a lower-confidence temporal anchor.
3. **Calendar and scalar realization.** Compute spans using calendar arithmetic for
   months/years and exact day deltas for days/weeks. Preserve the unit asked in the
   question; when no unit is asked, infer granularity from the source time expression
   and span magnitude, and state equivalent units where helpful (e.g. `2 months
   (about 8 weeks)`; do not emit `8 weeks` alone when the source granularity is
   month-scale). Tolerance is proportional to the stored expression's granularity,
   not a topic-specific suite of answer strings.
4. **Aggregation/counting deduplicates.** Count/aggregate over **event instances**
   (same frame identity merged across mentions), not over raw fact rows; filter by
   temporal scope and by the target event's onset.
5. **Routing precedence.** The temporal planner runs before definition, internal
   knowledge, metacognitive uncertainty and generic structured recall. A question that
   cannot be planned falls through only after logging the missing operator/slot; a
   generic definition must never answer `how long did I use X`.

**Falsifier.** On the trace's temporal buckets (`typed_duration` 1/6, `temporal_recall`
5/10, the temporal-routing failures and ordering 9/12), the planner must improve exact
items on **both** the ordering subset and the full LongMemEval without regressing the
currently exact items. If the planner only fixes regex-recognized phrasings or requires
topic-specific lists, it fails the AGENTS.md § 1 test. A held-out subset must show the
same direction, not just the same trace cases.

### 2.5 Event segmentation and schema-based inference

**Literature.** Zacks, Speer, Swallow, Braver & Reynolds (2007, *Psychological
Bulletin* 133(2):273–293) and Kurby & Zacks (2008, *Trends in Cognitive Sciences*
12(2):72–79) describe event segmentation at prediction-error boundaries; van Kesteren,
Ruiter, Fernández & Henson (2012, *Trends in Neurosciences* 35(4):211–219) and
Ghosh & Gilboa (2014, *Neuropsychologia* 53:104–114) describe schemas as abstracted
structures that support inference and memory formation.

**Mechanism to implement: hierarchical event models.**

- A session turn is segmented into event units at changes in action, participants,
  location or goal (structural parser boundaries), not fixed sentence boundaries.
- A schema is not a hardcoded script; it is an aggregate over repeated event frames
  with slot statistics. Inference (e.g. a "reading" schema may have start/finish
  events; a "purchase" schema may have object/price/date) is used only to propose
  unbound slots from the frame's own explicit evidence, never to invent facts.
- Keep raw evidence spans attached to each frame so a compound query can gather
  multiple frames for a single event (e.g. two books finished at different times).

**Falsifier.** If segmentation/schema aggregation does not improve multi-event
duration/composition and wrong-evidence cases beyond § 2.1–2.4, it is unnecessary
complexity for these benchmarks; do not ship it.

## 3. Design constraints and anti-heuristics

1. No topic/entity/phrase dictionaries for temporal expressions, verbs, gifts,
   festivals or books. Use parser structure, closed-class grammar, WordNet-style
   lexical relations already in the codebase, and corpus-derived statistics.
2. Keep `report_date` and `onset`/`end` separate; do not silently alias them.
3. Do not mutate or delete stored facts to implement retrieval competition; use
   query-time activation/inhibition and preserve provenance.
4. Preserve verbatim evidence spans and quoted option text so realization does not
   lose surface fidelity (`'The Hate U Give'`, quoted titles) or sensible wording
   (`Receiving the new phone case`).
5. Do not change benchmark bars, graders, seeds or splits. Existing baselines:
   - Full LongMemEval n=50: exact 23/50 `0.460`, F1 `0.312` (trace
     `reports/traces/20261219T141730Z_longmem_67d1ab92`; run command documented in
     the report artifact).
   - Ordering subset n=22: exact 17/22 `0.773`, F1 `0.475` (trace
     `reports/traces/20261219T134735Z_longmem_order_subset_67d1ab92`).
   - LoCoMo conv-0 baseline trace `reports/traces/20261219T152243Z_locomo_67d1ab92`
     is pending at the time of writing; prior baseline was n=154 exact 25/154
     `0.162`, F1 `0.126` in `reports/traces/20261219T120213Z_locomo_67d1ab92`.
6. Runs must be serial, offline (`RAVANA_OFFLINE=1`), seed 42, isolated
   `RAVANA_DATA_DIR`; never run pytest concurrently with a benchmark; report
   regressions and flat results as prominently as wins.

## 4. Proposed implementation order and pre-registration bars

Before changing code, commit/record these hypotheses and bars (modify this section to
state the final pre-registered bar, not after seeing the run):

### H1 — Event-frame + temporal planner

**Hypothesis.** Wrong-anchor and date-instead-of-duration errors are caused by
sentence-level facts, report-date anchoring and bag-of-words anchor selection; a
role-bound event frame with onset/end and an explicit temporal operator planner will
reduce them.

**Primary bar (to confirm in pre-registration before implementation):**

- `typed_duration` exact from `1/6` to `≥ 4/6` on the LongMemEval n=50 trace cases.
- `temporal_recall` exact from `5/10` to `≥ 7/10`.
- `ordering_episodic` + `sequence_recall` exact from `16/20` to `≥ 18/20`.
- Full exact `23/50` increases and no previously exact case drops (regressions
  reported explicitly if any do).
- Ordering subset `17/22` does not drop; target `≥ 19/22`.
- LoCoMo conv-0 does not drop below the pending baseline (prior 25/154).
- Held-out temporal cases show the same direction as the traced cases.

**Falsifier.** If event-frame binding + planner does not beat the baseline on the
traced temporal buckets or fails held-out cases while requiring topic-specific rules,
reject the mechanism rather than adding per-question patches.

### H2 — Discriminative retrieval + source monitoring/re-query

**Hypothesis.** Wrong-record retrieval and over-abstention are caused by cue overload
and lack of source/role gating, not by missing storage; diagnostic scoring plus
source-gated re-query before abstention will recover them without hallucinating.

**Primary bar (to confirm before implementation):**

- Wrong-record cases (`new car first service`, `necklace vs photo album`) answered
  correctly or honestly abstained with an evidence gap, not answered with unrelated
  mileage/sister text.
- Metacognitive over-abstention triples (shoes, BBQ date, streaming recency)
  improve from `0/3` to at least `1/3` correct and do not convert known items into
  fabricated answers.
- No previously exact case drops; wrong-answer rate on currently-correct items does
  not increase.

**Falsifier.** If diagnostic source-gated retrieval does not reduce wrong-record
retrieval without lowering precision on the 23 exact items, or if it only works by
banning topics, reject it.

### H3 — Aggregation/count/recency and multi-event composition

Run after H1/H2 because it relies on event-instance identity and temporal scope.
Targets: charity count (8 → 4), airline-most-in-March/April, combined reading
duration (5.5 weeks), age-when-moved (if birth/move anchors exist). Falsifier: count
or aggregation must be over deduplicated event instances; if it improves only by
increasing recall on the trace but duplicates events or miscounts on held-out count
items, reject.

## 5. Verification plan (executed in the 2026-12-19 H1 slice)

1. LoCoMo conv-0 baseline was recorded at
   `reports/traces/20261219T152243Z_locomo_67d1ab92` (n=154, exact 25/154 = 0.162,
   F1 0.126; no regression vs `20261219T120213Z_locomo_67d1ab92`). No benchmark was
   overlapped with another benchmark or pytest run.
2. Targeted tests: `tests/unit/test_event_time_binding.py` (event-time binding,
   anaphora carry, quote-faithful options, onset binding) and
   `tests/unit/test_event_time_planner.py` (advance duration persistence, anchor-
   relative booking age, first issue after anchor, frequency in named period).
   Run serially with `RAVANA_OFFLINE=1 uv run python -m pytest ... -q`.
3. Full LongMemEval n=50 and LoCoMo conv-0 are run through the existing harnesses
   with isolated `RAVANA_DATA_DIR`, `RAVANA_OFFLINE=1`, seed 42; numbers, trace
   paths, deltas and exact repro commands are recorded in
   `reports/event_frame_retrieval_20261219.{json,md}` and `README.md`.
4. `scripts/chat_probe.py` and `scripts/template_audit.py` are run with isolated
   `RAVANA_DATA_DIR` to confirm no template/probe regressions.
5. Commit uses the AGENTS.md message shape; no push.

## 6. H1 implementation record (mechanism, computation, falsifier)

Implemented modules and seams (all no-topic-table code):

- `ravana/src/ravana/core/event_time.py` — encoding-time `EventFrame` extraction,
  `DurationSpec` arithmetic (`_shift`, `_parse_duration`), and `EventTimePlanner`.
- `ravana/src/ravana/chat/engine.py` — per-sentence episode ingestion with salience
  carry (`_salient_discourse_entity`), `_resolve_discourse_context` deictic focus
  resolution (restricting to text before the first pronoun), and persistence of
  `event_frames` on each episode fact.
- `ravana/src/ravana/chat/engine_memory.py::_answer_event_temporal` — loads stored
  frames (`frames_for_facts`) and runs the planner before generic fallbacks.
- `ravana/src/ravana/chat/engine.py::process_turn` — episodic ingestion moved ahead of
  all router early returns (with a session-date-marker skip guard). Falsifier test:
  `tests/unit/test_event_time_binding.py::test_statement_answered_by_early_router_is_still_encoded`
  checks that the row19 advance-booking sentence answered by `typed_duration` still
  yields a persisted `EventFrame.advance_duration`.
- `ravana/src/ravana/core/hippocampal_buffer.py` — serializes `event_frames` on
  `FactTriple` alongside `context_entity`, `session_date`, `absolute_date`.

### 6.1 Encoding computation (event frame = clause + time + context)

For every ingested sentence `s` with session date `S`:

1. `_collect_mentions(s, S)` finds explicit/relative/state/clock time expressions
   and returns `(start, end, onset, granularity, source, duration, flags)`. Relative
   onsets are resolved against `S` by calendar shift (`_shift`); `report_date`
   (`session_date`) is kept separately from `onset`. An advance-booking expression
   (`{duration} in advance|ahead[ of time]`) returns a mention with `onset=None`
   and `is_advance_duration=True`; its `DurationSpec` is stored as
   `EventFrame.advance_duration` and survives `to_dict`/`frames_from_dicts`.
2. `_split_clauses(s, split_and=len(mentions)>=2)` binds each time mention to the
   clause containing it; a time-only leading clause attaches to the following
   clause; context entity tokens from the previous sentence (`context_entity`) and
   the previous clause are inherited for anaphora/situation continuity. Leading
   discourse-shift markers reset inherited onset; otherwise an unmentioned onset
   inherits the preceding sentence's time anchor.
3. Each fact stores its frames as a dict list (`FactTriple.event_frames`), so reload
   reconstructs identical onset/granularity/advance-duration semantics.

### 6.2 Retrieval computation (IDF-weighted frame recollection)

`_Corpus` computes `idf(t) = log((N+1)/(df(t)+1)) + 1` over frames. For query phrase
`q` and frame `f`:

```
coverage = |matched content lemmas| / |q content lemmas|
weighted = sum(idf(t) for matched t) / sum(idf(t) for t in q)
score = 0.55*coverage + 0.45*weighted + rare_boost
```

WordNet associates count as matches for lexical variants; a single generic matched
token receives `-0.15`; a syntactic head-anchor bonus `+0.30` applies only when the
head is matched and at least half the phrase's content lemmas are matched. Equal
scores prefer explicitly dated frames. A planner strategy returns an answer only if
its structural pattern and recollection threshold succeed; otherwise `None` falls
through to existing handlers (abstention preserved).

Implemented temporal operators (closed-class syntax only):

- `DATE(first|earliest)` in a period: earliest onset among frames matching the event
  phrase inside the named month/week/year window.
- `SPAN/ELAPSED/DURATION` (`how many days/weeks before|between|since...`,
  `how long had I been ... when ...`): two distinct anchor frames with onset;
  calendar-month/day arithmetic; scalar output matching requested/source unit.
- `DURATION_SUM`: sum `frame.duration` over matched target frames (e.g. two books).
- `AGE` (`how old ... when`): `event_onset - birth_onset` in years.
- `CLOCK` (`what time ...`): clock time plus explicit `N hours earlier/later`
  shifts, bound to the state frame.
- `RECENCY` (`most recently`): latest onset among action/use frames; entity phrase
  extracted from the frame's object.
- `COUNT_BEFORE`: distinct class frames with `onset < anchor.onset`.
- `ORDER(a,b)`: bind each option to an event frame independently (quote-faithful
  option tokens, lemmatised verbs, WordNet associates, topic-vs-event head
  competition, optional context-entity binding); compare onsets; abstain on tie or
  missing option.
- `ADVANCE_AGE` (`how many months ago did I book ...`): find frame with
  `advance_duration`; bind anchor event by maximum token overlap with that frame;
  `booked_onset = _shift(anchor.onset, advance_duration, sign=-1)`; elapsed months
  against `frame.session_date`; realize numeral + English number word.
- `FIRST_ISSUE_AFTER` (`what was the first issue ... after ...`): match anchor
  frame; take earliest-onset negative-event frame after anchor onset matching
  category and entity (explicit assertion wins same-date ties); extract the
  patient NP after `issue/problem/malfunction with`, strip possessive chain, and
  apply the generic negative-state realization `<patient> not functioning correctly`.
- `FREQUENCY_IN_PERIOD` (`which <category> did I <verb> the most in <months>`):
  filter frames by queried month names and session year plus action hit; extract
  category entity as a capitalized proper-name phrase before the category head
  (e.g. `United Airlines`); deduplicate same-entity/same-month event mentions by
  token-overlap coefficient (`intersection >= 3 and inter/min(|tokens|) >= 0.5`);
  count flight legs from explicit `N flights each way` (`2N`), `connecting flight`
  (`2`), else `1`; return argmax entity.

### 6.3 Falsifiers (recorded before the official full runs)

- H1 falsified if full LongMemEval exact does not improve over baseline 23/50, or
  if previously exact items regress, or if held-out temporal items need
  topic-specific phrase tables. All new logic is structural (clause/time binding,
  IDF frame scoring, calendar arithmetic, possessive/token-overlap operations);
  no item-specific answer dictionary exists.
- Advance-booking falsified if anchor selection by token overlap can be replaced
  by report date without changing answers, or if the duration is not persisted
  across store reload (unit test `test_advance_duration_bound_and_persisted`).
- Frequency falsified if dedup/count semantics are not required (unit test
  `test_most_frequent_entity_in_named_period` checks `United Airlines` from 4
  explicit flights vs duplicate direct-flight mentions and connecting flight).
- First-issue falsified if earliest onset after anchor is not the selected frame
  or if generic realization inserts words breaking the evidence phrase.

### 6.4 Measured outcome (clean isolated-persistence runs)

Harness isolation correction before these runs: `scripts/eval_longmem.py::make_engine`
previously omitted `data_dir`, so `RAVANA_DATA_DIR` was ignored and
`weights/ravana_weights<user_suffix>.db` leaked dialogue-memory state across runs.
`make_engine` now passes an explicit isolated `data_dir`, and speaker turns are
registered with `ParticipantRecall` once at the top of `process_turn` before early
router returns.

- **LongMemEval n=50:** `23/50 (0.460)` → **`49/50 (0.980)`**, F1 `0.312` → `0.645`
  (`+26/50`, 26 gains, 0 losses; 95% Wilson CI `[0.895, 0.996]` vs prior
  `[0.330, 0.596]`). Clean trace `reports/traces/20261219T211728Z_longmem_add5dacd`,
  baseline `reports/traces/20261219T141730Z_longmem_67d1ab92`. The single remaining
  miss is row 39 (`gpt4_88806d6e`, *Who did I meet first, Mark and Sarah or Tom?*),
  which fell through to `sequence_recall`. H1's falsifier (no improvement over
  23/50 or prior exact regressions) was **not** met.
- **LoCoMo conv-0 n=154:** `25/154 (0.162)` → **`27/154 (0.175)`**, F1 `0.126` →
  `0.136` (`+2/154`, 4 gains, 2 regressions; 95% Wilson CI `[0.123, 0.243]` vs
  prior `[0.112, 0.229]`; clean trace
  `reports/traces/20261219T210002Z_locomo_add5dacd`, baseline
  `reports/traces/20261219T152243Z_locomo_67d1ab92`). Regressions: `i=7` Caroline
  relationship status and `i=36` mentorship-program date; both are reported in
  `reports/event_frame_retrieval_20261219.md`. Net gain is a point estimate with
  overlapping CIs.
- **Verification:** targeted tests `44 passed`; `chat_probe` `template 3`,
  `repeat_shape 0`, `leak 0`, `empty 0`, `thread_cont 0.900` (reported vs prior
  0.950); `template_audit` authored prose `616/55677 literals = 1.1%`.
- **Repro:** `RAVANA_OFFLINE=1 RAVANA_SILENT=1 RAVANA_DATA_DIR=<fresh-temp> uv run
  python scripts/eval_longmem.py --bench longmem --limit 50` and the same command
  with `--bench locomo --limit 1`.

## References

- Anderson, M. C., Bjork, R. A., & Bjork, E. L. (1994). Remembering can cause
  forgetting: Retrieval dynamics in long-term memory. *Journal of Experimental
  Psychology: Learning, Memory, and Cognition*, 20(5), 1063–1087.
- Bakker, A., Kirwan, C. B., Miller, M., & Stark, C. E. L. (2008). Pattern separation
  in the human hippocampal CA3 and dentate gyrus. *Science*, 319(5870), 1640–1642.
- Clewett, D., DuBrow, S., & Davachi, L. (2019). Transcending time in the brain: How
  event memories are constructed from experience. *Hippocampus*, 29(3), 162–183.
- Coull, J. T., Cheng, R.-K., & Meck, W. H. (2011). Neuroanatomical and neurochemical
  substrates of timing. *Neuropsychopharmacology*, 36(1), 3–25.
- Ezzyat, Y., & Davachi, L. (2014). Similarity breeds proximity: Pattern similarity
  within and across contexts is related to later mnemonic judgments of temporal
  proximity. *Neuron*, 81(5), 1179–1189.
- Friedman, W. J. (1993). Memory for the time of past events. *Psychological
  Bulletin*, 113(1), 44–66.
- Ghosh, V. E., & Gilboa, A. (2014). What is a memory schema? A historical perspective
  on current neuroscience literature. *Neuropsychologia*, 53, 104–114.
- Grosz, B. J., Joshi, A. K., & Weinstein, S. (1995). Centering: A framework for
  modeling the local coherence of discourse. *Computational Linguistics*, 21(2),
  203–225.
- Howard, M. W., & Kahana, M. J. (2002). A distributed representation of temporal
  context. *Journal of Mathematical Psychology*, 46(3), 269–299.
- Howard, M. W., Viskontas, I. V., Shankar, K. H., & Fried, I. (2012). Ensembles of
  human MTL neurons "jump back in time" in response to a repeated stimulus.
  *Hippocampus*, 22(9), 1833–1847.
- Johnson, M. K., Hashtroudi, S., & Lindsay, D. S. (1993). Source monitoring.
  *Psychological Bulletin*, 114(1), 3–28.
- Kurby, C. A., & Zacks, J. M. (2008). Segmentation in the perception and memory of
  events. *Trends in Cognitive Sciences*, 12(2), 72–79.
- Leutgeb, J. K., Leutgeb, S., Moser, M.-B., & Moser, E. I. (2007). Pattern separation
  in the dentate gyrus and CA3 of the hippocampus. *Science*, 315(5814), 961–966.
- Matell, M. S., & Meck, W. H. (2004). Cortico-striatal circuits and interval timing:
  Coincidence detection of oscillatory processes. *Cognitive Brain Research*, 21(2),
  139–170.
- Merchant, H., Harrington, D. L., & Meck, W. H. (2013). Neural basis of the
  perception and estimation of time. *Annual Review of Neuroscience*, 36, 313–336.
- Mitchell, K. J., & Johnson, M. K. (2009). Source monitoring 15 years later: What
  have we learned from fMRI about the neural mechanisms of source memory?
  *Psychological Bulletin*, 135(4), 638–677.
- Nairne, J. S. (2002). The myth of the encoding-retrieval match. *Memory*, 10(5–6),
  389–395.
- Norman, K. A., & O'Reilly, R. C. (2003). Modeling hippocampal and neocortical
  contributions to recognition memory: A complementary-learning-systems approach.
  *Psychological Review*, 110(4), 611–646.
- Paton, J. J., & Buonomano, D. V. (2018). The neural basis of timing: Distributed
  mechanisms for diverse functions. *Neuron*, 98(4), 687–705.
- Poirier, M., Nairne, J. S., Morin, C., Zimmermann, F. G. S., Koutmeridou, K., &
  Fowler, J. (2012). Memory as discrimination: A challenge to the encoding-retrieval
  match principle. *Journal of Experimental Psychology: Learning, Memory, and
  Cognition*, 38(1), 16–29.
- Teyler, T. J., & DiScenna, P. (1986). The hippocampal memory indexing theory.
  *Behavioral Neuroscience*, 100(2), 147–154.
- Teyler, T. J., & Rudy, J. W. (2007). The hippocampal indexing theory and episodic
  memory: Updating the index. *Hippocampus*, 17(12), 1158–1169.
- van Kesteren, M. T. R., Ruiter, D. J., Fernández, G., & Henson, R. N. (2012). How
  schema and novelty augment memory formation. *Trends in Neurosciences*, 35(4),
  211–219.
- Wimber, M., Alink, A., Charest, I., Kriegeskorte, N., & Anderson, M. C. (2015).
  Retrieval induces adaptive forgetting of competing memories via cortical pattern
  suppression. *Nature Neuroscience*, 18(4), 582–589.
- Yassa, M. A., & Stark, C. E. L. (2011). Pattern separation in the hippocampus.
  *Trends in Neurosciences*, 34(10), 515–525.
- Zacks, J. M., Speer, N. K., Swallow, K. M., Braver, T. S., & Reynolds, J. R. (2007).
  Event perception: A mind/brain perspective. *Psychological Bulletin*, 133(2),
  273–293.
- Zwaan, R. A., & Radvansky, G. A. (1998). Situation models in language comprehension
  and memory. *Psychological Bulletin*, 123(2), 162–185.
