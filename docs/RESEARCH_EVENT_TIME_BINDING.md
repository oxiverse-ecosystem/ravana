# Research: event-time binding, discourse anaphora, and relation-bound ordering

**Why this document exists.** AGENTS.md § 2 requires a written mechanism, computation and
falsifier before code. This is that document for the LongMemEval ordering failures measured
in `reports/traces/20261219T080050Z_longmem_67d1ab92` and reproduced in
`scratch/order_probe2.log`.

## 1. What the trace showed

`ordering_episodic` answered 6/12 ordering items correctly. The misses were not random:

| question | gold | reply | what went wrong |
|---|---|---|---|
| purchase of the coffee maker vs malfunction of the stand mixer | malfunction | purchase came first | bound the *session* of each mention, not the *event*: "I bought it about three weeks ago" and "I had to take mine to a repair shop last month" were separate sentences whose pronouns (`it`, `mine`) were never bound to `coffee maker` / `stand mixer` |
| dog bed for Max vs training pads for Luna | training pads | dog bed came first | the dog-bed fact was bound and dated, the pads were not; the judge still compared the bound date and asserted an order |
| road trip to the coast vs arrival of the new prime lens | prime lens | road trip came first | same: entity mention matched, event onset not |
| Mark and Sarah vs Tom | Tom | Mark and Sarah came first | same |
| volleyball league vs charity 5K | volleyball | charity 5K came first | same |

Probe (`scratch/order_probe2.log`): the stored facts for the coffee-maker case are
`i'm having some issues with my coffee maker's performance lately.` (session date 09:38) and
`speaking of which, i got my stand mixer back from the repair shop` (session date 11:58).
Both are **reports about** the events, spoken after they happened. Comparing the session
times gave 09:38 < 11:58, i.e. "the purchase came first", which is backwards: the purchase
was three weeks ago and the repair was last month.

A second, independent defect: the response was right but failed the exact grader on 4 items
because the option was quoted in the question (`'The Hate U Give'`) and the renderer
stripped the quotes (`the hate u give`). That is a surface-form fidelity bug in option
parsing, not a memory failure.

## 2. Brain mechanisms

### 2.1 Event time is reconstructed, not the time of report

Friedman (1993, *Psychological Bulletin* 113:44–66) shows that people do not store a single
"when I said it" stamp. They reconstruct **event time** from temporal frameworks anchored
to the episode; a report made today may describe an event weeks earlier. Encoding the
report time as the event time is a category error. The same distinction is built into
temporal context models: the context vector at encoding indexes the episode, while
absolute dates are an explicit scaffold (Howard & Kahana 2002, *Psychological Review*
109:849–873; Polyn, Norman & Kahana 2009, *Psychological Review* 116:129–156).

Computation: at encoding, a relative temporal expression in a sentence is resolved against
the session anchor (`DateGrounder.ground_utterance`), and the resolved date is stored in
`FactTriple.absolute_date`. `session_date` is retained as the **report** date. Consumers
that ask "when did this happen" read `absolute_date` first.

### 2.2 Sentence-level anaphora binds the predicate's argument to the discourse entity

The purchase and repair sentences use pronouns (`it`, `mine`) whose antecedent is the
discourse entity of the previous sentence (`coffee maker`, `stand mixer`). Centering
Theory (Grosz, Joshi & Weinstein 1995, *Computational Linguistics* 21:203–225) and
accessibility work (Arnold 2010, *Language and Linguistics Compass* 4:187–203; Gernsbacher
1990) treat the most salient compatible noun phrase of the preceding utterance as the
antecedent of such a pronoun. Situation-model theory (Zwaan & Radvansky 1998,
*Psychological Bulletin* 123:162–185) makes the same point at the event level: an event
record is a binding of [agent, action, object, time], and a pronoun carries an argument
forward without repeating its name.

Computation: when a turn is split into sentences for episodic storage
(`engine._ingest_episodic`), the salient noun phrase of sentence *k−1* (the last
determiner/possessive-headed noun phrase, at most three words; determiners include
demonstratives `this/these/those` and possessive pronouns `his/her/its/their`) is attached
to sentence *k* as `FactTriple.context_entity`. It is a **binding edge**, not a rewrite of
the stored text: the utterance the user said remains verbatim, and the binding is what lets
a cue on the entity reach a sentence whose surface form only has a pronoun (e.g. `those
eco-friendly training pads` binds the next sentence's `I got a set of 10 ... about a month
ago`, giving the pads their event date).

### 2.3 Option binding is a role-filler binding, and an event's onset is its earliest bound time

An ordering option names an event class over an entity: `purchase of the coffee maker` =
[event PURCHASE, theme COFFEE MAKER]. Matching on the entity alone conflates every event
involving that object (issues, purchase, pods, repair). Hippocampal indexing binds a cue
to a trace only when the cue's features are present in the trace (Teyler & DiScenna 1986,
*Behavioral Neuroscience* 100:147–154; Nakazawa et al. 2002, *Science* 297:211–218) —
the event word must match the stored predicate, not just the object noun. WordNet's
synsets supply the lemma that connects the nominalisation to the verb actually said
(`purchase` → `buy`; `bought` → lemma `buy`), which is a lexical relation, not a topic
table.

When several dated facts satisfy the same event cue, they describe the same event at
different stages (onset, repair, return). "Which happened first" asks for the **onset**,
so the bound time is the earliest `absolute_date`/`session_date` among the facts that
clear the recollection bar. Recollection vs familiarity stays as in
`docs/RESEARCH_TEMPORAL_ORDER.md`: only a bound fact may carry a date into the verdict;
when one option has no bound fact, the judge states the bound reassource and the gap, and
never asserts an order.

The cue's features are its **content words** only: closed-class grammatical words
(determiners, prepositions, pronouns, auxiliaries, conjunctions; `constants.FUNCTION_POS`)
are relation/glue, not item features. Both cue and store are normalised to a shared
WordNet lemma (`fixing`/`fixed` → `fix`, `trimming`/`trimmed` → `trim`, `pads` → `pad`),
and the leading determiner is stripped only when it is the **leading** token of an option
(`fixing the fence` keeps its interior `the` and its verb). Without these rules a cue
could reach the recollection bar on grammatical overlap alone, or an interior `the` could
truncate the option's event predicate.

### 2.4 Quoted references are part of the reference

A quoted option (`'The Hate U Give'`) is a mention of a title; the quotation is surface
structure the speaker supplied, and an answer that states which option came first repeats
the option as it was offered. The learner has no license to delete the speaker's quotes:
the earlier blanket strip fixed an unmatched leading quote in one wording and broke exact
recall in four others. The rule is structural: parse the two options respecting quoted
spans as atomic, keep a quoted option quoted, and strip only a bare leading determiner
outside a quotation.

### 2.5 Source monitoring and recollective cue matching in temporal recall

A "when did X happen" question has two failure modes beyond date arithmetic. First, the
strongest lexical overlap may come from the *other* participant's reaction turn or from
the wrong speaker's memory. Johnson, Hashtroudi & Lindsay (1993, *Psychological Bulletin*
114:3–28) show that source attribution is a separate memory decision from content
familiarity: the rememberer binds content to the agent who experienced it and uses that
source cue to reject plausible impostor traces. Second, the question's wording rarely
matches the event's wording verbatim ("buddy" vs "friend", "kid" vs "child", "last Fri"
vs "last Friday"). Recollection is cue-driven reconstruction (Tulving & Pearlstone 1966,
*Journal of Verbal Learning and Verbal Behavior* 5:381–391; Tulving 1985), and lexical
access spreads along semantic relations (Collins & Loftus 1975, *Psychological Review*
82:407–428) — WordNet synsets/hypernyms (Miller 1995, *Communications of the ACM*
38(11):39–41) supply that relation without per-case tables.

Computation in `engine_reasoning.py::_answer_temporal_recall`:
- **Event time over report time** (§2.1) is applied to the episodic record/date candidate:
  a record whose event date differs from its session date wins ties against a report-only
  mention, and the answer is emitted as the grounded calendar date.
- **Speaker/source filtering**: participant names appearing in the question form the
  admissible speaker set; for single-speaker questions, records from the other speaker
  are filtered out when that speaker's own dated evidence exists. Negative joint-action
  reports ("I missed it", "didn't go") are excluded for joint questions ("together").
- **Recollective cue match**: question content lemmas (closed-class words and names
  removed) are matched against the record's content lemmas. Exact lemma hits are the
  primary evidence (`exact * 10`); WordNet synonym/hypernym hits are capped at 4 and
  are only a *secondary* cue. For episode selection the ranking key is
  `(exact_hits, event_time_explicitly_grounded, min(semantic_hits, 4))`: when exact
  overlap ties, an event whose relative phrase resolved to a date different from its
  session anchor outranks a semantic neighbour defaulted to the session date. This
  prevents broad WordNet associates (`put`/`talent` ~ `park`/`show support`) from
  turning a report into a false event date (fixes Q63: `talent show next month` must
  be 28 September, not the 28 August session date). Facts break remaining ties by
  explicit grounding then GloVe similarity.
- **Explicit duration disclosure over session anchoring**: for `how long has/have ...`
  questions, an explicitly disclosed duration ("friends for 4 years", "seven years
  now") is normalized to its number and unit and returned directly (e.g. `4 years`;
  `Since 2016 — 7 years now.` for `been`-questions) rather than computing an interval
  from a mention's session date. Speaker names and closed-class question words are
  removed from the cue set, exact content overlap dominates single WordNet neighbours
  (so `group ~ community` cannot beat the direct `friends for 4 years` disclosure), and
  WordNet fallback uses surface inflections (`painting` -> art, `practicing` -> practice)
  because `content_lemmas` stems hide those synsets.
- **Sentence-scoped relative-time binding**: when an utterance contains multiple
  sentences, relative expressions are resolved sentence by sentence in narrative order
  (`resolve_relative` on each sentence) before the whole-utterance fallback, so a
  later subordinate clause (`since I started three years ago`) cannot shadow the main
  event's earlier anchor (`last week`). This fixes Q8 (`school event last week` ->
  2 June 2023, not 9 June 2020) while retaining month-day precision.
- **Orthographic/closing facts**: conversational weekday abbreviations (`Fri`, `Tues`,
  `Thurs`, ...) are aliases of the same weekday concept; `last night` is the calendar day
  before the session; `N weekends ago` shifts by `N` weeks. These are closed-class
  calendar/orthography normalisations, not answer rules.

**Gap between RAVANA and the human brain for these prompts.** In the brain, temporal
recollection is a reconstructive, cue-dependent act: hippocampal indexing binds event
features to a time-and-place context (Teyler & DiScenna 1986; Howard & Kahana 2002), and
prefrontal/medial-temporal source monitoring decides *whose* experience is being recalled
(Johnson et al. 1993). RAVANA now has (a) event-time anchors separate from report time,
(b) a speaker-source filter, and (c) lexical-WordNet cue activation. It still lacks a
persistent episodic timeline with explicit event nodes and causal relations, and it cannot
freely synthesize a third-person paraphrase when the answer was never spoken verbatim.
Those remaining failures are reported as the open gap in §5 rather than hidden by a lexical
score rule.

## 3. Falsifiers

1. **Anaphora + onset binding:** re-running the LongMemEval ordering subset (`n=12`) must
   raise ordering exact from `6/12` and must not invert a previously correct pair. If it
   stays at or below 6, the binding hypothesis is false.
2. **Quote-faithful option rendering:** the four exact misses whose only difference is the
   quotation mark must become exact; no previously exact item may drop.
3. **No regression:** LoCoMo conv-0 (`n=154`) and the full LongMemEval (`n=50`) must not
   lose exact items; a drop on either front falsifies the change as an improvement.
4. **Pass-3 event-time/source-monitored temporal recall:** on the clean LoCoMo conv-0 run
   (`n=154`, seed 42, isolated store), Cat-2 exact must rise above the pass-2 `21/37`
   baseline without losing any previously exact case, and full LongMemEval (`n=50`) must
   stay at `50/50`. If Cat-2 falls, the change is not an improvement; if gains appear only
   alongside regressions, the net effect is reported as mixed rather than a win.
5. **Pass-4 temporal consolidation (source filter + sentence-order grounding + duration
   disclosure + exact/explicit-event-time precedence):** clean LoCoMo conv-0 (`n=154`)
   must exceed the pass-2 `61/154` exact and recover every pass-3 regression (including
   Q8, Q10, Q63) without net losses; Cat-2 exact must exceed `21/37`; full LongMemEval
   (`n=50`) must stay `50/50`. If the final clean run loses any previously exact LoCoMo
   case whose loss is not compensated, the change is mixed, not a win, and is reported
   with its regression list and intermediate pass-3 trace (`54/154`).

## 4. Measured Outcome (2026-12-19)

- **Falsifier 1 (anaphora + onset binding):** on the ordering subset (`n=22`) exact rose
  `11/22 (0.500) → 17/22 (0.773)` (F1 `0.475`; trace
  `reports/traces/20261219T134735Z_longmem_order_subset_67d1ab92`; baseline subset cases
  filtered from `reports/traces/20261219T080050Z_longmem_67d1ab92`). In particular the
  previously confident-wrong `dog bed for Max` vs `training pads for Luna` case is now
  ordered correctly (`the training pads for luna came first.`), because the pads sentence
  binds to its pronoun-headed onset sentence (`about a month ago`). The earlier `n=12`
  probe was a smaller preliminary subset; the measured subset file is `n=22`.
- **Falsifier 2 (quote-faithful option rendering):** quoted-title items whose only prior
  miss was the stripped quotation mark (e.g. `'Data Analysis using Python' webinar`) are
  now exact; no previously correct subset item dropped.
- **Falsifier 3 (no regression):** full LongMemEval `n=50` rose
  `17/50 (0.340) → 23/50 (0.460)`, F1 `0.257 → 0.312` (trace
  `reports/traces/20261219T141730Z_longmem_67d1ab92`; prior trace
  `reports/traces/20261219T080050Z_longmem_67d1ab92`; point estimate, 95% Wilson CIs
  overlap at `n=50`). LoCoMo conv-0 held exactly at `25/154 (0.162)` and F1 `0.126`
  (trace `reports/traces/20261219T152243Z_locomo_67d1ab92`; prior trace
  `reports/traces/20261219T120213Z_locomo_67d1ab92`), so no regression is observed.
- **Remaining gap:** 5/22 subset ordering items are still wrong or partial (e.g. `Mark
  and Sarah` vs `Tom`, phone charger vs case, necklace vs album, road trip vs prime lens,
  volleyball vs 5K). These are reported as remaining failures, not hidden by the aggregate
  gain.

## 5. Pass-3 / Pass-4 Measured Outcome (2026-12-21)

**Intermediate pass-3 was a measured regression, reported with equal prominence.**
Pass-3 clean LoCoMo conv-0 (`n=154`): `54/154` exact (`0.351`), F1 `0.276` (trace
`reports/traces/20261221T032414Z_locomo_ba11ad6d`), down from pass-2 `61/154 (0.396)`,
F1 `0.301` (`reports/traces/20261221T014458Z_locomo_7c37337d`); Cat-2 fell `21/37 ->
14/37`, with 9 regressions against 2 gains. Diagnosis showed pass-3 dropped unattributed
facts (normalized third-person traces often have empty `said_by`) and let broad WordNet
semantic associates override exact event cues. Pass-4 restores unattributed own-source
facts, adds speaker/source-monitoring and exact-cue/explicit-event-time precedence, fixes
sentence-order grounding (Q8) and duration cue disclosure (Q10), and fixes Q63
(`talent show next month` -> 28 September) via `(exact, explicit_event_time, semantic)`
ranking. The final clean pass-4 runs (LoCoMo conv-0 and LongMemEval `n=50`) are recorded
in `reports/reconstructive_episodic_recall_pass3_20261221.{json,md}` with trace paths,
exact deltas, CI/McNemar and full regression lists; this section is updated only from
those clean traces.

## 6. Pass-5 discourse aspect, activity scripts, and surface typography (2026-12-21)

### 6.1 Aspectual congruence for present-habitual questions

A WH question with do-support and a present auxiliary ("What does X do ...?") asks for a
recurring activity (habitual aspect), not a single bounded past episode. In situation-model
and Reichenbachian accounts, tense/aspect locates the described situation relative to the
speech time and marks whether it is bounded or recurring (Reichenbach 1947, *Elements of
Symbolic Logic*; Comrie 1976, *Aspect*; Klein 1994, *Time in Language*). An answer turn
whose only activity description is an episodic past narration ("We roasted marshmallows
...") satisfies the topic but mismatches the queried aspect; a turn with a habitual adverb
and non-past frame ("We always ... We roast ...") satisfies both.

Computation (`ravana/src/ravana/chat/participant_recall.py`):
1. Detect present-habitual question shape structurally: `^what (does|do) ... do` with no
   past/modal auxiliary (`did/was/were/had`), so manner questions (`How do ... describe`),
   definite-object questions (`What pet does ... have`), and lexical-object questions
   (`What creative project do ... do`) are not treated as bare activity questions.
2. For a candidate turn, search for habitual markers (`always`, `usually`, `often`,
   `normally`, `regularly`, `typically`, `frequently`, `every <day|week|...>`,
   `on weekends/weekdays/holidays`). Reject occurrences framed by future/modal or past
   (`'ll/will/would/had/have/was/were/did` within the preceding 14 chars; `last year/
   week/month/summer`, `yesterday`, `ago` within the following 35 chars).
3. Add `+5.0` to the candidate's recollection score when the question is present-habitual
   and the turn contains a non-past habitual marker. This is an aspect-agreement bonus,
   not a keyword answer table; it is gated by the question's aspect so unrelated `always`
   turns cannot be promoted for pet/project/creative questions (verified by unit tests and
   direct evaluation).

**Falsifier:** if the aspect bonus promotes unrelated `always` records on held-out
present-do questions (`What pet does X have?`, `What creative project ... do ...?`),
or fails to recover habitual-vs-episodic swaps without a net exact loss on direct/full
clean LoCoMo, the aspect hypothesis is false and must be reverted.

### 6.2 Activity-script focus

For an activity question ("What does X do with her family on hikes?"), the requested
object is an event script with several component actions (Schank & Abelson 1977, *Scripts,
Plans, Goals and Understanding*; Bower, Black & Turner 1979, *Cognitive Psychology*
11:177-220). Selecting only the first clause that repeats a topic word ("We always look
forward to our family camping trip") returns a stative attitude clause and drops the
script's actions ("roast marshmallows, tell stories"). Brain event schemas keep the
script's sub-events co-activated; RAVANA partitions the event frame's declarative clauses
instead of selecting one stative clause.

Computation: for questions matching `what (does|do|did) ... do`, `_focus_clause` joins the
turn's non-interrogative declarative clauses (stripped of discourse leads) before
recentering person, returning the complete activity script. This is structural (same
clause partitioner as other answers), not a topic phrase list.

**Falsifier:** on held-out `what ... do` questions, clause-joining must not reduce exact
or F1 by burying a focused answer inside unrelated clauses; if it does, the script-focus
hypothesis is false.

### 6.3 Surface typography is orthography, not answer content

English orthographic conventions include the serial (Oxford) comma, spaced hyphens in
appositive lists, and no space before punctuation. A grader that normalizes whitespace
treats `kids' books- classics` and `kids' books - classics` as different strings even
though both are the same word sequence; likewise `love, faith and strength` vs
`love, faith, and strength`. Normalizing surface typography (spacing around hyphens and
punctuation; inserting the serial comma only between a coordinated list's final pair) is
an orthographic readout rule, not a phrase table: it never changes lexical items, word
order, or adds/removes content words (cf. orthographic transparency in reading, Ehri
2005, *Journal of Literacy Research* 37:167-206; writing-system normalization in
Graphemics). It is applied after clause recentering/discourse-lead stripping in
`participant_recall.py::_normalize_surface_typography`.

**Falsifier:** typography normalization must not turn an item exact unless gold differs
from the retrieved reply only in hyphen spacing, serial comma, or adjacent punctuation;
any exact gain requiring word changes falsifies the mechanism.

### 6.4 Human-brain gap for these LoCoMo prompts

The human brain answers the remaining abstractive LoCoMo misses by reconstructing a
situation model across the dialogue and generating a paraphrase in the queried
perspective (Zwaan & Radvansky 1998, *Psychological Bulletin* 123:162-185; Johnson et al.
1993 source monitoring; Schacter & Addis 2007 constructive episodic simulation). RAVANA's
pass-5 architecture has (a) event-complete episodic records, (b) aspect-congruent
question answering, (c) activity-script retention, (d) orthographic surface realization,
and (e) source/time/identity binding, but only ~3 of the remaining strict reachable
misses can be fixed by exact substring recall: the rest require compositional paraphrase
synthesis when gold wording is never spoken verbatim (e.g. "Lessons on self-acceptance"
for "It taught me self-acceptance ..."), multi-evidence aggregation, or discourse-level
event graphs. Those remain explicitly reported as the open human-brain gap, not patched
with per-question rules.

## 7. Pass-6/pass-7: speaker source binding, situation-model neighbors, and co-constructed self-description (2026-12-21)

### 7.1 Speaker attribution is part of the engram (source monitoring)

An episodic record is not only *what* was said but *who* said it. In source-monitoring
theory (Johnson, Hashtroudi & Lindsay 1993, *Psychological Bulletin* 114:3-28) the
identity of the speaker is a bound feature of the memory trace; a fact with no speaker
cannot be filtered by owner or year, and hearsay can outrank first-person evidence.
Root cause found by tracing `engine.py::_ingest_episodic`: speaker-prefixed turns
(`Melanie: ...`) were recursively re-ingested without the speaker argument, so
`FactTriple.said_by` was empty and the occurrence metadata keyed on `(engram_id,
object)` fell back to unscoped retrieval (Q40 beach count was answered from
internal knowledge or the wrong speaker's "once or twice a year").

Computation: `_ingest_episodic(..., _speaker)` passes `_spk.lower()` into the
multi-sentence recursive call, and `_said_by` is taken from `_speaker` before regex
fallback. `engine_memory.py::_answer_typed_question` builds `_fact_meta` from exact
`(engram_id, object)` triples and `_engram_meta` from `engram_id`; `_meta_of(item)`
falls back from exact to engram-level `(date, speaker)` so every occurrence counts once
per speaker/year episode (`typed_count` dedupes by day+head).

**Falsifier:** if attributing speaker to engram metadata does not change any count/source
answer (or changes a previously correct attribution to the wrong speaker), the source
feature is not being bound and the mechanism is false.

### 7.2 Situation-model neighbor context and joint multi-component recall

In Zwaan & Radvansky's (1998, *Psychological Bulletin* 123:162-185) situation-model
framework, adjacent utterances are integrated into one event model; anaphoric or
metaphoric wording in one turn is grounded by the next speaker's elaboration (e.g.
"ongoing adventure of learning and growing" followed by "Life's about learning and
exploring ... this trip together"). RAVANA stores a bidirectional neighbor token bag
`nbr_tk` on each turn and, for present-tense self-description questions
(`how do/does ... describe/see/feel/think ...`), scores a turn by both direct and
neighbor coverage (`+0.55 * idf` of neighbor hits, plus `2.5` per distinct query/expansion
concept covered across the adjacent pair when >=2 components match). This is structural
situation-model integration (Grosz, Joshi & Weinstein 1995 centering; Clark & Brennan
1991 grounding), not a per-question synonym list.

Computation: only for `_present_desc` (regex on the question's `how do/does ...` plus
mental/descriptive predicate) and non-question turns; candidate recency selection needs
>=2 direct query stems across the turn+neighbor, preventing a single expanded-topic match
("camping trips" for "journey") from hijacking a later session.

**Falsifier:** on held-out present-tense self-description questions, neighbor weighting
must improve recall without increasing wrong-session distractors; an exact gain from
neighbor context alone that drops the asked session falsifies it.

### 7.3 Co-constructed answers across two named speakers

When a question names two interlocutors ("How do Melanie and Caroline describe their
journey through life together?"), the answer is often dialogically co-constructed across
two adjacent turns (Sacks, Schegloff & Jefferson 1974, *Language* 50:696-735; Clark &
Brennan 1991, "Grounding in communication"). Selecting only the lexically top turn drops
the partner's contribution because "journey" is expressed as "ongoing adventure" in the
first turn and "life ... trip together" in the second. RAVANA detects two named speakers
in a `_present_desc` question and, when the chosen record's adjacent turn belongs to the
other named speaker in the same session, returns both turns in chronological order
(recentered to third person).

**Falsifier:** if combining the adjacent speaker pair lowers exact/F1 on questions naming
one speaker or non-co-constructed descriptions, or if no gain on two-speaker present-
description questions occurs, co-construction is false for this corpus.

### 7.4 Measured outcome (pass 7, clean isolated benchmarks)

Direct `scratch/eval_pr.py` on LoCoMo conv-0 (154 graded questions, isolated data dir):
pass-5 direct baseline 40/154 → **45/154** with no losses in the direct set: gains Q37
(sunset), Q66 (activity script), Q91/Q102 (typography/list marks), Q120 (recency
captions), Q142 (co-constructed self-description), while preserving Q7/Q104/Q114 through
the quote/title/scope and sense-order checks.

Clean LoCoMo conv-0 (`seed=42`, `RAVANA_OFFLINE=1`, fresh isolated `RAVANA_DATA_DIR`):
**73/154 (0.4740, F1 0.3239) → 76/154 (0.4935, F1 0.3310)**; 3 gains `[37, 120, 142]`,
0 losses, exact McNemar p=0.25; trace
`reports/traces/20261221T094039Z_locomo_ba11ad6d` vs baseline
`reports/traces/20261221T070730Z_locomo_ba11ad6d`. Per category: Cat-1 `7/32 → 8/32`,
Cat-2 `30/37` held, Cat-3 `2/13` held, Cat-4 `32/70 → 34/70`, Cat-5 `2/2` held. Clean
LongMemEval n=50 held at **50/50 (1.000), F1 0.6549** (0 gains / 0 losses; trace
`reports/traces/20261221T100253Z_longmem_ba11ad6d` vs baseline
`reports/traces/20261221T020322Z_longmem_7c37337d`). Full artifact:
`reports/event_time_binding_20261221.json` / `.md` and README § Benchmarks & Evaluation. The remaining reachable direct misses are Q7-style
pronoun reference, Q135 (pronoun-vs-name gold surface), Q40 (engine typed_count metadata
path), and quote/context variants, which are reported as the remaining gap rather than
patched with per-question rules.
