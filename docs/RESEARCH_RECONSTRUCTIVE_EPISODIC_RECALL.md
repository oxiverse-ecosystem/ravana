# Research: Reconstructive Episodic Recall, Perspective Re-centering, and Cross-Episode Integration

Date: 2026-12-20
Scope: remaining LoCoMo conv-0 failures after the discourse-recall pass
(trace `reports/traces/20261220T064013Z_locomo_d35f12dd`, 42/154 exact,
F1 0.1843; baseline `reports/traces/20261220T045907Z_locomo_33fa9afe`,
34/154, F1 0.1593).

## 1. Root-cause audit of the 112 misses

The trace was joined to the LoCoMo gold evidence turns (`evidence` fields
`D<session>:<turn>`).  Of the 112 misses:

| bucket | count | evidence |
|---|---:|---|
| answered by `participant_recall` route | 85 | trace `strategy` + `exact=0` |
| `participant_recall` misses whose gold has >1 evidence turn | 32 | 32/85 set/multi-episode questions |
| `participant_recall` reply contains first-person `I/my/me` under a third-person participant question | 73 | 73/85 raw-playback replies |
| `participant_recall` reply has ≥0.5 token overlap with a gold evidence turn yet `exact=0` | 20 | gold turn retrieved, answer not isolated/adapted |
| gold string appears verbatim in *some* transcript turn | 13 | retrieval/focus ceiling for literal extraction |
| temporal (cat-2) misses outside participant recall | 17 | date/interval expression errors, separate time mechanism |
| category-3 hypothetical misses | 11 | constructive simulation / trait evidence |

Representative mechanisms visible in the miss cases:

1. **Verbatim playback instead of gist/focus.**  The reply is the whole stored
   turn (greeting + unrelated clauses + question), e.g. i=91 returns 50 tokens
   for the answer `love, faith, and strength`; i=125 returns `in my slipper`
   (first person) for the third-person gold `In Melanie's slipper`; i=83
   returns `self-care is really important` (speaker's intensifier retained).
   An oracle that only selects the best sentence already in the reply raises
   full-benchmark F1 from 0.1843 to 0.2253 (`exact` unchanged), showing the
   reply is diluted rather than wrong in many cases.
2. **Event fragmentation.**  `ParticipantRecall.add_turn` creates separate
   competing records for every sentence of a >400-char turn.  i=98's gold-turn
   D4:13 is 424 chars; the short first sentence won BM25 and lost the actual
   answer sentence "They talked about different therapeutic methods and how to
   best work with trans people."  A turn is a coherent event, not independent
   sentence records.
3. **Single-winner recall where the question asks for a set.**  i=60
   (`What instruments does Melanie play?`, gold `clarinet and violin`) needs
   D15:26 (`I play clarinet`) plus D2:5 (`playing my violin`).  The old fusion
   path used a hard-coded list of plural topic words and concatenated whole
   turns, so it both missed grammatical plurals outside that list and returned
   noisy multi-turn dumps.
4. **No deictic re-centering.**  The stored turn is the speaker's first-person
   utterance; the question is about that speaker in third person.  Returning
   `my slipper` fails to answer about Melanie's slipper; a human listener
   shifts deixis to the addressee's frame before answering (Levinson 2004;
   Johnson 1993).

No new lexicon or topic reply table is introduced: every change below is a
structural retrieval/formulation computation driven by question grammar and
the stored event.

## 2. Neuro-cognitive mechanisms and computation

### 2.1 Reconstructive retrieval and question focus (gist extraction)

- Bartlett, F. C. (1932). *Remembering: A Study in Experimental and Social
  Psychology*. Cambridge University Press. Memory is schema-driven
  reconstruction, not verbatim replay.
- Winocur, G., & Moscovitch, M. (2011). Memory transformation and systems
  consolidation. *Journal of the International Neuropsychological Society*,
  17(5), 766–780. Detailed hippocampal traces transform into schematic/gist
  representations; verbatim detail is not the default output.
- Robin, J., & Moscovitch, M. (2017). Details, gist and schema:
  hippocampal–neocortical interactions underlying recent and remote episodic
  and spatial memory. *Current Opinion in Behavioral Sciences*, 17, 114–123.
- Schacter, D. L., & Addis, D. R. (2007). The cognitive neuroscience of
  constructive memory: remembering the past and imagining the future.
  *Philosophical Transactions of the Royal Society B*, 362, 773–786.
  Retrieval is constructive: the system recombines stored elements to answer
  the current query rather than replaying the episode.
- Roberts, C. (2012). Information structure in discourse: towards an
  integrated formal theory of pragmatics. *Semantics and Pragmatics*, 5,
  1–69 (QUD). Stalnaker, R. (1978). Assertion. *Syntax and Semantics*, 9,
  315–332. Rooth, M. (1992). A theory of focus interpretation. *Natural
  Language Semantics*, 1(1), 75–116. A WH question is an open proposition
  λx.P(x); the answer contributes the focused constituent, not the whole
  context.

**Computation (implemented).**  After selecting the best episodic event E,
split E into clauses S(E) on sentence/semicolon boundaries.  For each clause
c score question alignment:

```
focus(c) = Σ_{t∈Q∩c} idf(t)                         (question content overlap)
         + 0.5 Σ_{s∈wn_spread(Q)∩c} idf(s)           (semantic associate match)
         + 1.2·1[class(c) ∧ Q asks attribute class]  (answer-type membership)
         + 0.8·1[question_follows(c)]               (QUD answer-position prior)
         + 0.6·1[predicate_synonyms(q_verb)∩c != ∅]  (predicate-focus agreement)
         - ∞·1[ack_shaped(c) ∨ pure_question(c)]     (speech-act noise)
```

where `idf` is the BM25 IDF already computed from the participant's store.
The highest-scoring clause(s) are returned instead of the raw turn.  The
oracle bound for sentence selection on the current trace is F1 0.2253; if the
computed focus selector does not capture a significant share of that gain on
held-out dialogues it is falsified.

### 2.2 Event-complete pattern completion

- Marr, D. (1971). Simple memory: a theory for archicortex. *Philosophical
  Transactions of the Royal Society B*, 262, 23–81.
- Teyler, T. J., & DiScenna, P. (1986). The hippocampal memory indexing
  theory. *Behavioral Neuroscience*, 100(2), 147–154.
- Rolls, E. T. (2013). The mechanisms for pattern completion and pattern
  separation in the hippocampus. *Frontiers in Computational Neuroscience*,
  7, 74.
- Kurby, C. A., & Zacks, J. M. (2008). Segmentation in the perception and
  memory of events. *Trends in Cognitive Sciences*, 12(2), 72–79.

A partial cue reinstates the full indexed event; fragmentation of one event
into competing records breaks that indexing.  **Computation:** store each
conversational turn as one episodic record E.  Any clause segmentation is
local to E for focus extraction only; retrieval scores the whole event using
BM25 over its full token set, so a short fragment can never outrank its own
event and delete the rest of the episode.  Falsifier: removing the >400-char
sentence records must not lose any previously correct case and must recover
event-complete answers (targeti=98 in the trace).

### 2.3 Cross-episode integration for set-valued questions

- Shohamy, D., & Wagner, A. D. (2008). Integrating memories in the brain.
  *Neuron*, 60(6), 983–991.
- Zeithamova, D., Dominick, A. L., & Preston, A. R. (2012). Hippocampal and
  ventral medial prefrontal activation during retrieval-mediated learning
  supports novel inference. *Neuron*, 75(1), 168–179.
- Kumaran, D., Hassabis, D., & McClelland, J. L. (2016). What learning
  systems do intelligent agents need? Complementary learning systems theory
  updated. *Trends in Cognitive Sciences*, 20(7), 512–534.
- Eichenbaum, H. (2017). Memory: organization and control. *Annual Review of
  Psychology*, 68, 19–45.

**Computation.**  Set-valued query detection is grammatical, not lexical:
the WH-NP head noun is plural (regular `-s/-es`, `-ies`, or irregular plural
table) or the question contains a closed-class quantifier (`all`, `some`,
`types`, `kinds`, `list`, `which ... and ...`).  For a set-valued query, take
the top event E1, then integrate further events Ek whose BM25 score clears
`τ·S(E1)` (τ = 0.55) and that satisfy the query predicate/answer type; union
their focused clauses, deduplicating by stem overlap (MMR).  A single-winner
query returns only the top event.  Falsifier: if replacing the old hand-written
plural list with grammatical plurality + predicate gating loses any
single-fact question or fails to recover multi-evidence items (i=60, i=65,
i=66), the integration hypothesis is rejected.

### 2.4 Deictic re-centering and source monitoring

- Levinson, S. C. (2004). Deixis and pragmatics. In L. R. Horn & G. Ward
  (Eds.), *The Handbook of Pragmatics* (pp. 97–121). Blackwell.
- Johnson, M. K. (1993). Source monitoring and memory distortion.
  *Philosophical Transactions of the Royal Society B*, 348(1563), 1563–1572.
- Levelt, W. J. M. (1989). *Speaking: From Intention to Articulation*. MIT
  Press. Conceptualizer → formulator; the answer is formulated from the
  listener's perspective with morphosyntactic agreement.
- Pickering, M. J., & Garrod, S. (2004). Toward a mechanistic psychology of
  dialogue. *Behavioral and Brain Sciences*, 27(2), 169–190.

**Computation.**  If the question names the record owner in third person
(`Caroline's ...`, `What did Melanie ...`), re-center the selected clause from
the speaker's first person to the owner: `I am → <Owner> is`,
`I have → <Owner> has`, `I <verb> → <Owner> <verb>+3sg`, `my → <Owner>'s`,
`me → <Owner>`, `myself → <Owner>`, `I'm → <Owner> is`, `I've → <Owner> has`;
preserve second-person address inside quoted material only when it is the
question's focus.  The shift is gated by third-person owner reference, so
direct user questions (`what did I tell you`) keep existing source-monitoring
behavior.  Falsifier: on counterfactual third-person questions the shifted
reply must preserve polarity/content and improve exact/F1; any grammatical
agreement error ("Melanie am") or source-attribution error falsifies it.

### 2.5 Source-grounded, time-anchored, multimodal episodic binding (2026-12-20 extension)

Remaining LoCoMo conv-0 misses after the first reconstructive pass were
re-audited against the gold evidence turns.  The failures were not a need for
more topic-specific retrieval tweaks; they were mechanisms a listener uses to
bind an utterance to its speaker, time, situation model and discourse
position:

- **Johnson, M. K., Hashtroudi, S., & Lindsay, D. S. (1993).** Source
  monitoring. *Psychological Bulletin*, 114(1), 3-28.
- **Friedman, W. J. (1993).** Memory for the time of past events.
  *Psychological Bulletin*, 113(1), 44-66.
- **Zwaan, R. A., & Radvansky, G. A. (1998).** Situation models in language
  comprehension and memory. *Psychological Bulletin*, 123(2), 162-185.
- **Clark, H. H. (1996).** *Using Language*. Cambridge University Press.
- **Clark, H. H., & Haviland, S. E. (1977).** Comprehension and the given-new
  contract. In R. O. Freedle (Ed.), *Discourse Production and Comprehension*
  (pp. 1-40). Ablex.
- **Schegloff, E. A., & Sacks, H. (1973).** Opening up closings. *Semiotica*,
  8(4), 289-327.
- **Roberts, C. (2012).** Information structure in discourse. *Semantics and
  Pragmatics*, 5, 1-69.
- **Lieber, R. (2004).** *Morphology and Lexical Semantics*. Cambridge
  University Press.
- **Klein, C., & Nichols, S. (2012).** Memory and the sense of personal
  identity. *Mind*, 121(483), 677-702.

**Computation (implemented in `participant_recall.py` and `engine.py`).**

1. *Grammatical-role owner resolution.*  Collect all speaker mentions in the
   question with `(position, speaker, possessive)`.  Prefer the NP in
   subject position after the WH-word/auxiliary (`What did Melanie read from
   Caroline's suggestion?` -> Melanie), then a possessive modifier or
   sentence-initial subject; do not break ties alphabetically.  Source
   monitoring (Johnson et al. 1993): only the resolved owner's turns count as
   own evidence; other speakers' turns are discounted (`HEARSAY_WEIGHT = 0.7`)
   unless the question is explicitly about them.
2. *Polar source-monitoring verification.*  For a yes/no auxiliary question
   (`did/does/do/is/are/was/were/has/have/had/can`), extract the predicate in
   its local clause and require a first-person self-attribution in the
   owner's turn (`I made ...`, `my ...`) rather than a third-party subject.
   Positive self-attribution -> `Yes`; another speaker's first-person
   self-attribution of the same action/possession -> `No`; otherwise abstain.
   This is a truth-value verification, not a span echo.
3. *Event-time anchoring.*  Parse explicit month/day/year expressions in the
   question; when turns carry session dates matching the constraint, restrict
   the candidate pool to those episodes before scoring (`Friedman 1993`).
   Relative-time and session-date grounding remain in `core/event_time.py`.
4. *Multimodal situation model.*  `[image: caption] text` attaches the image
   description to the episodic turn without exposing the caption marker to
   other routers.  A demonstrative presentation (`Here's ...`, `made this`)
   resolves to the depicted content; depicted text (`sign that says ...`) is
   returned when the question asks what it says/reads; captions support
   predicate-agreement scoring (Zwaan & Radvansky 1998; Clark 1996).
5. *Discourse bridging and contrastive focus.*  A recommendation speech act in
   one speaker's turn binds its quoted title to another speaker's anaphoric
   `that book you recommended` (Clark & Haviland 1977; Johnson et al. 1993).
   Unpunctuated compounds receive closed-orthography alternatives (`road
   trip` <-> `roadtrip`, Lieber 2004).  Contrastive exclusion (`besides X`)
   removes the excluded alternative from the evidence query.  A `what/which`
   question about a presented object may resolve through the focus clause or
   its bound caption; mixed acknowledgement/question turns whose declarative
   clause carries none of the query content are down-weighted as solicitations
   rather than answers (Schegloff & Sacks 1973; Roberts 2012).
6. *Identity predication.*  A category-only `what identity` question adds
   weight only when a clause predicates the category of the speaker
   (`I am a ...`, `identify as a ...`), not when the category word occurs
   incidentally in an event noun phrase (Klein & Nichols 2012).

**Falsifiers.**  On a held-out dialogue split (not conv-0): if owner resolution
misattributes an answer to a speaker mentioned only as giver/object; if polar
verification returns Yes for a third party's action or No for the owner's own
action; if date anchoring drops the correct episode when the question's time
expression matches it; if caption binding returns a depicted object for a
non-demonstrative turn; or if these mechanisms decrease exact/F1 on the full
LoCoMo conv-0 and LongMemEval n=50 clean runs relative to the committed
baseline (`fbea01ee`), the corresponding mechanism is rejected.  All deltas
are reported per case, including regressions.

### 2.6 Event-time recency, centering continuation, and joint-action binding (2026-12-21 extension)

The follow-up audit of the 100 remaining misses after the clean 54/154 run
(trace `reports/traces/20261220T171939Z_locomo_fbea01ee`) found failures that
are mechanisms of *when* an event happened, *which discourse participant and
object* an anaphor continues, and *whether two speakers share an action* — not
missing synonyms or topic words.

- **Friedman, W. J. (1993).** Memory for the time of past events.
  *Psychological Bulletin*, 113(1), 44–66. Event time and deictic recency
  (`recently`, `lately`, `latest`) are evaluated against the episodic timeline,
  not the wording of a particular retelling.
- **Howard, M. W., & Kahana, M. J. (2002).** A distributed representation of
  temporal context. *Journal of Mathematical Psychology*, 46(3), 269–299.
  Temporal context is a recency-weighted superposition of past events;
  retrieving `latest` should weight the most recent dated episode.
- **Grosz, B. J., Joshi, A. K., & Weinstein, S. (1995).** Centering: a
  framework for modeling the local coherence of discourse. *Computational
  Linguistics*, 21(2), 203–225. The backward-looking center of an anaphoric
  follow-up (`It was made for ...`, `It was one of those moments ...`) is the
  most salient entity/moment of the preceding discourse segment.
- **Zwaan, R. A., & Radvansky, G. A. (1998).** Situation models in language
  comprehension and memory. *Psychological Bulletin*, 123(2), 162–185.
  Listeners update a current situation model across adjacent turns when a
  speaker elaborates after a listener backchannel.
- **Shohamy, D., & Wagner, A. D. (2008).** Integrating memories in the brain.
  *Neuron*, 60(6), 983–991; **Zeithamova, D., Dominick, A. L., & Preston,
  A. R. (2012).** *Neuron*, 75(1), 168–179. Novel "both/together" answers
  require integrating relational information across distinct episodic traces.
- **Reichenbach, H. (1947).** *Elements of Symbolic Logic*. Macmillan;
  **Klein, W. (1994).** *Time in Language*. Routledge. A durative
  `how long ...` question asks for a temporal extent that is already lexicalized
  in the episodic fact (`for 4 years`), rather than the interval between a
  mention date and now.
- **Johnson, M. K., Hashtroudi, S., & Lindsay, D. S. (1993).** Source
  monitoring. *Psychological Bulletin*, 114(1), 3–28. Numeric counts must be
  attributed to the asked speaker and deduplicated by event identity.

**Computation (implemented).** (1) `ParticipantRecall._recency_pick` fires
only for closed-class recency deictics (`recently/lately/latest/newest`), not
when the question contains an explicit month/year; it stems both raw text and
caption tokens (`tk`/`cap_tk` stores), requires the queried predicate and topic
across at least two distinct session numbers (so one surface retelling cannot
win), then chooses the maximum session among matching episodes, preferring a
presented work with a caption subject (`painting of ...`) within that session.
(2) `_elaboration_answer` follows the retrieved episode through up to three
next records: after a listener backchannel (short/ack-shaped other-speaker
turn), a same-speaker anaphoric continuation (`it/that/this/those`) whose
predicate matches the question predicate supplies the focused answer clause.
(3) `_joint_shared_answer` requires `both/together` + two named speakers +
a shared action lemma; it intersects the object noun phrases of each speaker's
own caption-bearing creation episodes and returns the shared plural object.
(4) `_resolve_pronominal_object` applies backward-looking centering when a
`what/which` answer clause begins `It was made/painted/...`: it scans the
owner's preceding two turns in the same discourse context for an object-creation
NP (`I made this stained glass window ...`) and returns its canonical
indefinite NP (`a stained glass window`). (5) In
`engine_reasoning.py::_answer_temporal_recall`, an explicit `how long` question
(not `how long ago` / `how long did it take`) scans episodic facts for a
stated duration phrase, requires at least two content-lemma cues in common with
the question, and returns that extent before mention-date anchoring. (6) The
typed numeric counter filters by the asked speaker and deduplicates repeated
episode evidence by `(day, head token)`.

**Falsifiers.** On held-out conversations and on the clean LoCoMo conv-0 /
LongMemEval n=50 runs: if recency selection regresses explicit-date questions,
if centering/elaboration returns a non-owner or wrong-gender/entity antecedent,
if joint-action integration returns a shared object not present in both
speakers' own episodes, if duration extraction returns a mention-to-now
interval instead of the stated extent, or if speaker/episode deduplication
changes a verified count downward, the corresponding mechanism is rejected.
Unit coverage lives in `tests/unit/test_reconstructive_recall_pass2.py`; every
per-case gain and regression is reported in the trace and report artifact.

## 3. Empirical evaluation plan

- Unit tests: event-complete retrieval of a long turn, plural set integration
  across two turns, first-person→third-person possessive and verb agreement,
  question-focus clause selection, fail-closed on unknown participant.
- Isolated LoCoMo conv-0 clean run with `RAVANA_OFFLINE=1`, `seed=42`,
  `RAVANA_DATA_DIR` temp; compare per-case trace against
  `reports/traces/20261220T064013Z_locomo_d35f12dd`.
- LongMemEval n=50 clean run to verify no regression in prior fronts.
- Report both gains and regressions per case; exact and F1; trace paths and
  repro commands in `reports/reconstructive_episodic_recall_20261220.{json,md}`
  and README § Benchmarks & Evaluation.

## 4. Remaining gap between RAVANA and human episodic memory

The trace audit (baseline 48/154 exact on LoCoMo conv-0, category breakdown
4/32, 20/37, 2/13, 21/70, 1/2) shows four qualitatively different gaps rather
than one retrieval bug:

1. **Event-complete binding is still shallow.** RAVANA now recovers complete
   turns for retrieval and contrastive sets, but a human binds an event's
   actors, action, objects, time, place, and internal state into one situation
   model (Zwaan & Radvansky 1998) and can later query any facet without a
   lexical match. RAVANA's focus extraction remains clause-level and lexical;
   clauses that answer through paraphrase (for example `feel` → `mean the
   world to me`, `realize` → `self-care`) still depend on WordNet expansion
   rather than an inference over the retrieved situation model.
2. **Multimodal scene memory.** Humans encode the content of a seen photograph
   with its conversational context; RAVANA previously saw only the speaker's
   words. Caption-aware retrieval and quote extraction close the events whose
   gold label is literally in the caption (e.g. a potted object, a protest
   sign), but depicting a scene does not yet let RAVANA answer questions about
   emotional reactions or unseen objects without an explicit caption. This is
   a representational gap, not a ranking-weight gap.
3. **Pragmatic answer type and QUD tracking.** Human working memory keeps the
   immediately preceding question and expects the next turn to answer it
   (Schegloff & Sacks 1973); RAVANA has a QUD feature but cannot yet reliably
   distinguish a topic-introducing mention from the answer turn when both
   contain query words. Polar verification now uses source monitoring, but
   presupposition failures (third-party actions, negated events) and
   multi-turn follow-ups remain underdeveloped.
4. **Event-time and scalar reasoning.** Explicit dates and repeated events are
   now first-class for event-time questions, but relative intervals crossing
   session boundaries, durations, and count/set aggregation over experiences
   still split across the router (temporal planner vs participant recall) and
   lack a shared event frame. Humans represent time as an episodic timeline
   anchored to the self (Friedman 1993; Tulving 2002); RAVANA keeps session
   dates on records but does not yet reconstruct a unified timeline when a
   question mentions a date or elapsed interval.

In addition, the exact-match LoCoMo metric requires the gold phrase itself to
appear in the reply; some human-paraphrased gold answers cannot be produced by
any extractive mechanism without risking hallucination. Those cases are
counted as extractions/paraphrase failures in the report rather than patched
with lookup tables.
