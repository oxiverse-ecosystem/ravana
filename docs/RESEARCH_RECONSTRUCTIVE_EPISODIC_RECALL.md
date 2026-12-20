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
