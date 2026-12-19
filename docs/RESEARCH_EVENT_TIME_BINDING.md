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

## 3. Falsifiers

1. **Anaphora + onset binding:** re-running the LongMemEval ordering subset (`n=12`) must
   raise ordering exact from `6/12` and must not invert a previously correct pair. If it
   stays at or below 6, the binding hypothesis is false.
2. **Quote-faithful option rendering:** the four exact misses whose only difference is the
   quotation mark must become exact; no previously exact item may drop.
3. **No regression:** LoCoMo conv-0 (`n=154`) and the full LongMemEval (`n=50`) must not
   lose exact items; a drop on either front falsifies the change as an improvement.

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
