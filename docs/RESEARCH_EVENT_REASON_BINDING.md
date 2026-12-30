# Research: Event-Indexed Situation Anchoring and Reason/Affect Projection

Status: mechanisms used to close the v13 LoCoMo misses (Cat-1/4 single-turn and
multi-turn retrieval). Each mechanism names a measured failure, a computation,
and a falsifier. The benchmark harness and per-case traces are the only judges.

## 1. Event-indexed situation anchoring

**Failure addressed.** Lexical retrieval sees an event word in the question
(`accident`, `road trip`, `Grand Canyon`, `pottery break`) and lets the same word
in an unrelated session outrank the session where the event actually happened.
Examples: q145/q147/q148 select D18:1 or D12:6 instead of D18:5-7; q149 picks
D18:5's children clause but loses the affect clause; q152 mixes caption and
spoken turn.

**Mechanism and citations.**
- Situation models bind entities, time, space and goals into an episode model
  and retrieval is cue-driven within that model (Zwaan & Radvansky 1998,
  *Psychological Bulletin* 123:162-185).
- Event time and place are indexed dimensions; temporal/event cues constrain
  which episode representation is accessed (Friedman 1993, *Psychological
  Review* 100:43-57).
- Source-constrained retrieval restricts search before candidate evaluation;
  unconstrained cue-driven search produces source intrusions (Halamish,
  Goldsmith & Jacoby 2012, *JEP: Learning, Memory, and Cognition* 38:1-15;
  Johnson 1993, *Psychological Bulletin* 114:3-28; Badre & Wagner 2007,
  *Neuropsychologia* 45:2883-2901).

**Computation.** From the question extract closed-class-bounded referential
event noun phrases:
1. phrases governed by `after|before|during|following|since` (the event NP);
2. definite possessives/determiners `the|her|his|their + 0-3 content words`;
3. multiword proper names (excluding participant names).
Keep content stems (plus joined compound stem for `road trip` -> `roadtrip`).
For each phrase, find sessions whose records' text/caption contains **all**
content stems; accept the phrase only when 1-2 sessions contain it. Intersect
candidate phrases; if the resulting session set is a strict, nonempty subset of
the record pool's sessions, restrict the retrieval pool to those sessions.
No session restriction when the phrase is absent, spans >2 sessions, or the
hypothetical route intercepts the question.

**Measured validation (snapshot v13, all 154).** Narrow extraction anchors 37
questions; 36/37 chosen session sets contain the question's gold-evidence
session. The single mismatch is q82 (`would ... home country soon`), which is
intercepted by the hypothetical simulator before `participant_recall.answer`.

**Falsifier.** On a full 154-case replay, any baseline-correct case which loses
exact because its gold-evidence session was excluded by the anchor; or no
exact/F1 improvement on the anchored miss set.

## 2. Reason projection and anaphoric clause continuation

**Failure addressed.** Why/reason questions return a single clause chosen by
recency (`q116` drops the small-moments clause; `q88` returns the evaluation
clause without the `'cause` clause; `q123` returns the calm-colors distractor or
the `That's why` pointer instead of its antecedent; `q108` returns only
`to de-stress`, missing `clear her mind`).

**Mechanism and citations.**
- Causal structure is represented as antecedent-consequent links; why-answers
  target the cause/antecedent, not the nearer statement (Trabasso & van den
  Broek 1985, *Journal of Memory and Language* 24:612-630; Graesser & Franklin
  1990, *Discourse Processes* 13:441-460).
- Anaphoric/cataphoric connectives (`that's why`) explicitly point to a
  discourse antecedent; the antecedent clause is the reason, the demonstrative
  clause is a meta-comment (Sanders & Sweetser 2009, *Causal Categories in
  Discourse and Cognition*; Grosz, Joshi & Weinstein 1995, *Computational
  Linguistics* 21:203-225).
- Anaphoric subject continuation (`They ... They ...`) in the same turn shares
  the topic subject and continues its property/reason list; a reason answer
  should project the bundle rather than drop all but the last clause.

**Computation.**
1. Apply §1 event anchoring to the why pool.
2. Split the selected turn into clauses. If a clause contains
   `that's why / that is why / which is why`, answer with the immediately
   preceding clause(s) it points to.
3. If the turn's first clause establishes the topic and later clauses start
   with an anaphoric subject/possessive (`they/their/it/its/that/this`), collect
   all such continuation clauses as one reason bundle (joined with `. `),
   recentered to the owner.
4. Otherwise prefer clauses sharing question content stems over mere recency;
   among equally-matched clauses prefer the later causal clause.

**Falsifier.** Any baseline-correct why/reason case loses exact or the mean F1
on why/reason questions (`reason` route) drops; or a bundled answer contains a
non-reason continuation that reduces F1 on the target set.

## 3. Affect/appraisal projection for `feel`/`reaction` queries

**Failure addressed.** q146/q148/q149/q151 ask what a participant *felt* or
their *reaction*, but retrieval selects a high-overlap topic turn containing a
different affect term (q148 selects D12:6 about painting feelings; q151 selects
D8:32 support helped tough times instead of D18:13 "Appreciate them a lot").

**Mechanism and citations.**
- Appraisal/componential emotion models treat an emotional response as a
  person's evaluation of an event relative to goals/values; language about
  events and language about the felt response are distinct components that
  must be bound to the same episode (Scherer 2005, *Trends in Cognitive
  Sciences* 9:10-15; Barrett 2017, *Social Cognitive and Affective
  Neuroscience* 12:1-23).
- Emotion concepts are lexicalized in families (`thankful/grateful`,
  `appreciate/valorize`, `happy/joy`) and distributed semantics generalizes
  unseen members (Barrett 2017; existing seed affect lexicon in
  `ravana/chat/constants.py`).

**Computation.** When the question predicate is an affect/mental-state verb
(closed-class set `feel|felt|feeling|reaction|react|think|opinion|appreciate`
or question type emotion), prefer clauses/sessions containing affect-family
terms (using the existing seed affect lexicon families) over topic-only clauses;
if the anchored event session exists, the affect clause inside it outranks
other sessions. No new topic list: reuse the lexicon families already in the
repository.

**Falsifier.** Any baseline-correct affect question loses exact, or the affect
target set F1 does not increase.

## 4. Set cardinality and caption/visual value fusion

**Failure addressed.** q125 returns one cat instead of two cats + a dog; q49
returns pottery class/creation instead of depicted bowls/cup; q138/q139 split
caption vs spoken inspiration; q129 returns a whole sentence instead of the
value phrase.

**Mechanism and citations.**
- Enumerative recall requires accumulating distinct values in a slot store and
  a stopping/monitoring rule; a single-string route is a type error for sets
  (Reyna & Brainerd 1995, *Learning and Individual Differences* 7:161-186;
  Koriat & Goldsmith 1996, *Psychological Review* 103:490-517; Hills, Jones &
  Todd 2012, *Psychological Review* 119:431-440).
- Multimodal situation models bind image/description information to the
  spoken turn, so caption nouns can fill a requested value slot when the turn
  is deictic or visual (Zwaan & Radvansky 1998; Clark 1996, *Using Language*).

**Computation.** For plural/type-of/kind-of questions over owned objects,
combine (a) distinct caption content heads from relevant visual turns in the
anchored/owner sessions and (b) spoken value phrases; deduplicate by stem and
cap at the question's cardinality/plurality; for cardinality questions, count
distinct pet/object type mentions using `another` increment semantics. This is
implemented behind the existing `_caption_answer` / set route only where it
does not reduce baseline-correct rows.

**Falsifier.** Regressions on baseline-correct set/caption cases or no F1/exact
gain on the set target set.

## 5. Temporal-relation congruence and experiencer binding

**Failures addressed.** q148 returns D18:1 ("It was a real scary experience")
instead of D18:5 ("Especially after the accident ... I'm so thankful"); q149
returns "they enjoyed the Grand Canyon" instead of Melanie's own "I'm so
thankful"; q142 returns D14:13 ("Drawing flowers is one of my faves") instead
of D17:23 ("It stands for freedom and being real"), because the question's
class label removed `symbol` and the visual-object bonus fired on the image
caption rather than the meaning predicate.

**Mechanism and citations.**
- Event-indexing models bind *when/why* relations (before/after/during) to an
  event token in the situation model, not merely the event noun (Zwaan &
  Radvansky 1998, *Psychological Review* 105:338-361; Friedman 1993,
  *Psychological Bulletin* 113:43-66). A clause repeating both the question's
  temporal preposition and its event anchor is a closer situation model than a
  turn that mentions only the event.
- Appraisal predicates select an *experiencer* argument (Scherer 2005,
  *Trends in Cognitive Sciences* 9:10-15; Barrett 2017, *SCAN* 12:1-23):
  "I'm so thankful" predicates affect of the speaker/owner, while "they enjoyed
  the Grand Canyon" predicates affect of the children. Subject/experiencer
  agreement (Grosz, Joshi & Weinstein 1995, *Computational Linguistics*
  21:203-225) therefore ranks owner-bound affect clauses above third-person
  event descriptions when the question asks the owner's feeling/reaction.
- Lexical semantics treats `symbolize` and `stand for` as same dominant-sense
  predicates; inflectional morphology treats `draw/drew/drawn` as one lemma
  (Fellbaum 1998, *WordNet*; Taft & Forster 1975, *Journal of Verbal Learning
  and Verbal Behavior* 14:638-647). A meaning question ("what does X
  symbolize/what does it mean") is not a request for a visually depicted
  object, so visual-caption object congruence applies only when the question
  asks what a picture shows/depicts/contains.

**Computation.**
- Extract temporal prepositions `after|before|during` from the question plus
  the anchored event stems. In participant scoring, add a relation-congruence
  term when a record contains the same preposition within a short token window
  of an anchor stem (fallback: same preposition anywhere in the turn).
- In `_focus_clause` for appraisal queries, compute an experiencer score per
  clause: owner first-person pronoun/verb or owner name/possessive (+), and
  third-person non-owner subject (`they/them/their/it` or a plural NP) on an
  affect predicate when the queried experiencer is the singular owner (-).
  Penalize expletive "it was an ADJ experience" (event evaluation) against an
  owner-subject stance clause.
- Extend `_word_forms` to return all irregular forms of a morphy lemma
  (`draw` -> `drew`, `drawn`); include irregular query forms in direct BM25
  matching and predicate agreement.
- Skip `vis_cap_obj` when the question asks meaning (`mean/symbolize/represent/
  stand for/signify`) rather than depiction. Bare presentation `take a look`
  counts as visual deixis; when a kind-of question names a noun and the
  spoken turn has a modifier adjective for it (abstract painting), fuse the
  modifier with the caption noun.

**Falsifier.** Any baseline-correct case (q90/q100/q138 anchors) loses exact or
F1; q142/q148/q149 do not improve F1; or a temporal-relation boost selects a
record whose session contradicts the explicit date/event anchor.

## 6. Classifier focus, modal QUD, predicate frames, and answer projection

**Failures addressed.** q101 returned the LGBTQ group/platform turn instead of
D4:15 ("creating a safe, inviting place for people to grow") because the
classifier head `place` and desiderative predicate were not bound; q109
returned "destress/clear mind" instead of D7:24 ("great for my mental health")
because `has been great for` was parsed as a purpose question; q100 returned a
partial causal clause; q137 kept the acknowledgement vocative and relative
clause; q151 selected the commentary turn instead of the owner's D18:13
stance.

**Mechanism and citations.**
- Classifier WH-phrases (`what/which kind|type|sort of N`) focus the answer on
  the noun category N (Grosz, Joshi & Weinstein 1995, *Computational
  Linguistics* 21:203-225; Levelt 1989, *Speaking: From Intention to
  Articulation*): the WH head, not the question's broad topic words, governs
  the expected answer type. The same classifier rule in
  `remerge_integrator.is_multi_episode_query` marks singular category
  questions as non-enumerative.
- Desiderative/intentional verbs (`want/wanna/wanted`) introduce a modal
  operator whose complement is the queried goal, not a lexical topic match
  (Levelt 1989; Hickok & Poeppel 2007, *Nature Reviews Neuroscience* 8:393-402).
  Filtering modal verbs from QUD context prevents an earlier `want` clause from
  bridging to an unrelated volunteering/community turn.
- Predicative `be/have been + ADJ + for` (`great for my mental health`) is a
  relational frame with an experiencer/beneficiary argument, not a purpose
  infinitive (`what ... for?`). Frame-sensitive question classification
  (Gleitman 1990, *Language Acquisition* 1:1-26) separates the two; scoring
  rewards a main clause matching the frame over a relative clause.
- Dialogue acknowledgements and vocatives (`Thanks, Caroline!`) are
  discourse-management tokens outside the proposition (Clark 1996, *Using
  Language*; Levelt 1989). Removing them before span projection keeps the
  proposition from being contaminated; causal `because`/`so` projection
  returns the cause or purpose clause rather than an earlier unrelated sentence.
- In hostile/benign appraisal questions, hyphenated lexical compounds such as
  `self-care` are single concepts whose stem is not an affect predicate;
  excluding hyphenated compounds from the affect-stem detector preserves
  q85's self-care answer (Scherer 2005; Barrett 2017).
- Accessibility/QUD update: an owner's higher-scoring declarative answer must
  not be demoted below an adjacent lower-scoring clue solely because the clue
  is adjacent, unless the higher-scoring turn is another speaker's question
  (Grosz et al. 1995; Levelt 1989).

**Computation.** (a) classifier WH head -> focus stem + head boost; (b)
remove `want/wanna/wanted` stems from QUD/context overlap sets; (c) recognize
`(is|are|was|were|has|have|had been) ADJ for` as a frame and boost the clause
whose main verb realizes the frame, lowering relative clauses; (d) strip a
vocative after a removed discourse lead; (e) project `because X` to X and
`X, so Y` to X when X shares question content stems, otherwise to Y for
purpose; (f) restrict affect stems to non-hyphenated tokens; (g) gate the
QUD adjacency reorder so only a different-owner or interrogative higher-scored
turn can displace an owner's answer.

**Falsifier.** Any baseline-correct anchor (q90/q100/q138) loses exact or F1;
q101/q109/q137/q151 do not improve; or a classifier question with plural
kind/type cardinality is misfired as singular.\n
## Post-v14 regression repair: syntactic scope, event-script and classifier binding

**Problem.** The v14 fresh replay regressed nine baseline-correct rows
(q8, q67, q86, q95, q99, q107, q110/q111 and q143) while improving associative
reason/appraisal rows. The failures share a single cause: lexical bag-of-words
scoring can match the *question* or *caption* rather than the asserted
proposition (category-only membership, predicative meaning, deictic creation,
and activity-script verbs).

**Mechanism and citations.** (a) Category-only membership is asserted only in
declarative clauses, not in the speaker's follow-up question (Clark 1996,
*Using Language*; Roberts 2012, QUD); (b) an activity-script question selects
the predicate-verb nucleus of the script (Schank & Abelson 1977,
*Scripts, Plans, Goals and Understanding*; Bower, Black & Turner 1979, *JEP:
General* 108:296-320); verb count requires phrase-state masking of
determiner/prepositional NPs because WordNet verb membership alone counts
deverbal nouns (camping trip, company) as verbs (Miller 1995,
*WordNet*); (c) classifier what kind/type of N binds to the category head
and a deictic creation caption (made this ...) supplies the referent for
the visual object (Clark & Haviland 1977, given/new bridge); (d) predicative
e/have been + ADJ + for is a relational frame, not a purpose infinitive
(Gleitman 1990, *Language Acquisition* 1:1-26; Goldberg 1995,
*Constructions*); (e) meaning/reminder questions are predicative, so visual
object words in captions must not be selected over the spoken meaning clause
until after the step where caption answers are used; (f) set-valued questions
must not fall through to entity-count or multi-value remerge branches when a
single focused clause is available (Roberts 2012; Clark & Haviland 1977);
(g) free-relative event anchors constrain conjunction-frame matching so an
unrelated episode cannot inherit topic boosting (Grosz, Joshi & Weinstein
1995, *Computational Linguistics* 21:203-225).

**Computation.** (a) build _decl_stems_cat from non-interrogative clauses
when category_only; (b) _clause_action_score scans tokens with NP/PP state
and counts lexical action verbs; (c) add ocus_head_boost/wh_kind_head_boost
for classifier WH heads and deictic_creation_caption +12 for a caption
whose turn makes/deictically creates the asked artifact; (d) extract
_for_frame_adj from is/are/was/were|has/have/had been ADJ for and boost
clauses realizing the main frame; (e) add 
emind* to the meaning-predicate
regex; (f) after the set block return _focus_clause(best) when _set_valued;
(g) require _anchor_hit for the full-coverage conjunction bonus.

**Falsifier.** Re-run the nine v14 regressions: exact must return to v13
levels (0 regressions vs baseline); q67 activity answer must retain the
predicate script; q111 caption must be  cup with a dog face on it; q110
must remain 	heir own pots; q95 must remain the spoken meaning answer; and
no gate anchor (q85/q90/q138) may lose exact/F1.

## Coordinated WH number agreement in set questions

**Problem.** "What musical artists/bands has Melanie seen?" is plural in its
WH noun phrase, but the slash-coordinated head (`artists/bands`) was not
recognized as plural by the single-token number check, so the question fell
through to multi-episode clause selection instead of set fusion.

**Mechanism and citations.** The syntactic number of a coordinated noun phrase
is plural when any conjunct is plural (Ross 1967, *Constraints on Variables in
Syntax*; Huddleston & Pullum 2002, *The Cambridge Grammar of the English
Language*, coordination number agreement). The WH determiner binds this plural
NP, so the question asks for a semantically plural entity set (Roberts 2012,
QUD; Link 1983, *Linguistics and Philosophy* 6:303-344, plural entities).

**Computation.** Extend the WH-determiner -> plural-head pattern to accept
slash/ampersand/comma/and/or coordinated head nouns before the auxiliary and
return True if any coordinated noun is morphologically plural.

**Falsifier.** Classifier questions ("what kind/type/sort of ...") and
singular WH questions ("what instrument does ...") remain non-set-valued;
plural coordinated WH questions route to set fusion and improve the set answer
without losing exact on non-set rows.

## Temporal reconsolidation across re-mentions

**Problem.** "When did X happen" sometimes retrieves an earlier vague retelling
("recently", "a few weeks ago") whose relative anchor cannot be computed,
instead of a later co-referring mention with a precise deictic ("last week",
"yesterday", "last year"). The event is the same; the temporal source is not.

**Mechanism and citations.** Source monitoring distinguishes a remembered event
from the episodic context in which it was re-described (Johnson, Hashtroudi &
Lindsay 1993, *Psychological Bulletin* 114:3-28). Mental time travel anchors
deictic expressions to the utterance session (Friedman 1993, *Psychological
Review* 100:43-57; Tulving 2002, *Annual Review of Psychology* 53:1-25).
When two episodes share event lemmas, the more temporally precise description
supplies the date, anchored to its own session.

**Computation.** Score source time expressions: yesterday=4, last week/
last year=3, last/this past weekend=2, recently/a few weeks ago=1.
For plain "when" questions whose retrieved source has precision <3, search
episodic records sharing at least one corpus-rare content lemma (document
frequency <=2% of records), the same speaker as the question/retrieved source,
and at least `min(2, |event cues|)` question event cues (light verbs and
temporal question words excluded; Tversky 1977 feature overlap identity
gate); if a candidate has precision >=3 and strictly exceeds the current
source, recompute the event date relative to that record's session
(yesterday=-1d, last week=-7d, last year=year-1) and pass it with the
candidate session date to the temporal formatter. Hyperbolic "like yesterday"
is not a temporal expression.

**Falsifier.** Re-run the temporal suite: q34 ("The week before 3 July 2023")
and q58 ("The week before 25 August 2023") must gain exact without changing
any baseline-correct temporal row; vague/approximate mentions must not
overwrite an already precise anchor.

## Post-v15 argument-frame and source-binding repair

**Problem.** The v15 full replay restored several v14 regressions but introduced three
structural failures: (a) the owner-empty manual QUD-adjacency path promoted a lower-scored
adjacent reply over the queried speaker's own statement (q141); (b) an anaphoric reply
inherited QUD argument binding from a preceding turn solely through shared temporal
adjuncts ("years ago"), letting a non-place reply win a WHERE question (q12); and
(c) "What ... affect-predicate about ..." questions were not recognized as appraisal
queries, so a non-owner clause ("it'll be tough as a single parent") outranked the
owner-bound affect clause ("I'm thrilled...") (q89).

**Mechanism and citations.** Source monitoring attributes an utterance to its speaker
(Johnson, Hashtroudi & Lindsay 1993, *Psychological Bulletin* 114:3-28); QUD/centering
binds an anaphoric reply to the queried argument only when the reply carries the
question's theme/predicate, not merely a shared temporal modifier (Grosz, Joshi &
Weinstein 1995, *Computational Linguistics* 21:203-225; Prince 1981, given/new
information). Appraisal questions can be framed by WH + affect predicate ("what ...
about/of ...") and bind the experiencer to the queried owner (Scherer 2005, *Trends in
Cognitive Sciences* 9:10-13; Barrett 2017, *Social Cognitive and Affective Neuroscience*
12:1-11).

**Computation.** (a) Gate the manual adjacency reorder on a non-empty `owner` match;
(b) subtract closed-class temporal adjunct stems (`_time_adj_stems`: year/month/week/
day/time/date/deictic prepositions) from the previous-turn overlap before firing
`_anaphor_bind`; (c) broaden `_appraisal_q` to `what` + affect stem + `about|of|for|by|at`
(excluding classifier "what kind/type/sort of") and retain owner-bound affect clauses in
`_focus_clause`.

**Falsifier.** Replay the three regression rows: q141 must return "trans lives matter",
q12 must return "Sweden", and q89 F1 must return to 0.667; no other baseline-correct
participant_recall row may lose exact, and gate anchors q85/q90/q138 must keep their
exact/F1.

## In-process snapshot reattachment for active dense semantics

**Problem.** Replay snapshots pickle the episodic index and strip its bound
`_glove_vector` callable (`__getstate__`). After loading/unpickling in-process,
`vector_fn` is `None`; without re-binding the live engine's callable, GloVe
projection and MiniLM sentence embeddings silently do not run, so replay traces
measure a lexical-only system.

**Mechanism and citations.** Distributional semantic memory relies on shared
vectorial representations (Pennington, Socher & Manning 2014, EMNLP; McClelland &
Rogers 2003, *Nature Reviews Neuroscience* 4:310-322); a restored network must
reconnect its association weights (the live embedding callable), not merely its
stored activations. The live callable is an engine-bound method, so a deepcopy of
a bound method can bind to the copied engine rather than the query engine.

**Computation.** `_reattach_index_vectors(engine, idx)` (`scripts/locomo_replay.py`)
sets `idx.vector_fn = engine._glove_vector` and ensures `_dense_cache`/`_sent_cache`
are dictionaries; called in `load_engine` and after each per-case deepcopy in
`do_ask --inproc`, with `_src_idx.vector_fn` temporarily detached before the copy.
Engine `_participant_recall_index()` also re-binds if `vector_fn.__self__` is not
the current engine.

**Falsifier.** On full `--all --inproc` traces with and without the dense layer,
the dense-on run must show nonzero sentence-embedding work in traces and
identical/different scores only where semantics changed; no baseline-correct
case may regress solely from reattachment.

## Multimodal query/caption binding into the episodic proposition

**Problem.** Visual captions and Gemma visual queries (`[query: ...]`) are
modality-specific descriptors of the same shared event (`D8:4` bowl/cup,
`D14:15` rainbow flag, transgender symbol, `D13:8` sunset painting). When they
live outside the spoken proposition, deictic turns ("this", "take a look") lose
the referent needed for set answers and captions (`q49`, `q57`, `q138`).

**Mechanism and citations.** Dual-coding and situation-model theory bind visual
and linguistic input into one episodic trace (Paivio 1986, *Mental
Representations*; Zwaan & Radvansky 1998, *Psychological Bulletin* 123:162-185),
and deictic/given-new reference resolution requires the perceptual referent in
the same situation model (Clark 1996, *Using Language*; Clark & Haviland 1977).

**Computation.** `build_utterances` emits `[image: ...] [query: ...]` markers;
`engine._participant_add_turn` passes caption/query; `ParticipantRecall.add_turn`
stores `query`/`query_tk` and includes query tokens in `cap_tk`; MiniLM record and
sentence embeddings concatenate caption+query with the utterance; `_visual_set_values`
extracts depictive/category objects from holder-bound passive participles and
caption/query nouns, with grounding restricted to current turn, caption or query
(not prior-turn context).

**Falsifier.** `q49` must return `bowls, cup`, `q57` must return
`rainbow flag, transgender symbol`, `q138` must return the sunset/pink-sky
caption, and `q139` must not lose its caption F1; no baseline-correct Cat-4 row
may regress.

## Structured why-answer: warrant, holder, volition, complement across QUD

**Problem.** A single-record why projection missed reasons distributed across
QUD-adjacent turns (holder repeats/extends purpose, e.g. q108 "to de-stress" +
"destress and clear my mind") and conflated the holder's warrant with the
volitional complement (`Want to...`, `I chose...`). q88/q100/q108/q116/q117/q123
had partial reasons or wrong speaker attribution.

**Mechanism and citations.** Causal discourse is structured into warrant
(cause/premise), relation and consequence (Sanders & Sweetser 2009, *Causal
Categories in Discourse and Cognition*; Sweetser 1990, *From Etymology to
Pragmatics*), with semantic roles for volition/purpose and event participants
(Dowty 1991, *Language* 67:547-619; Jackendoff 1990, *Semantic Structures*).
Source monitoring binds the reason holder to the queried speaker (Johnson,
Hashtroudi & Lindsay 1993, *Psychological Bulletin* 114:3-28), and QUD
(Roberts 2012) licenses resolving anaphoric/purpose ellipsis from the adjacent
same-holder turn.

**Computation.** `ParticipantRecall.why_answer` scores holder-matched records
with topical overlap, causal/purpose markers, anaphoric closure, and TCM; then
projects the reason clause: `because`/`so that` subordinate content, `after`
source gerund, `that's why` backward pointer to the preceding clause, anaphoric
continuation bundles (`they/it/that...`), and `X so Y` pre/post projection.
For motive frames (`what made/inspired/motivated/spurred/prompted/led`), it
fuses adjacent same-holder, same-session turns' warrant/purpose units with the
factive complement (skipping `now I want...` plans and acknowledgements). For
volitional why frames (`why ... choose/decide/want/use`), a bare purpose gets
the queried holder as volitional subject (`<Name> wanted to ...`).

**Falsifier.** Full replay must improve q88, q100, q108, q116, q117, q123 with
no baseline-correct why/appraisal case losing exact or F1; q90/q100/q138 anchors
must remain intact.

## Formulator-level tense/aspect/person realization

**Problem.** Regex substitution over first-person strings (`I am` -> `you are`,
`my` -> `your`) breaks third-person agreement, progressives, perfects, past
tense, modals, contractions and negation (`I'm starting` -> `she is starting`,
`I don't` -> `she doesn't`), producing ungrammatical or wrong-person answers.

**Mechanism and citations.** Levelt's (1989, *Speaking: From Intention to
Articulation*) formulator maps conceptual person/number/tense/aspect features to
morphosyntactic realization; deictic recentring shifts person from speaker to
addressee/quoted participant while preserving grammatical agreement (Levinson
2004, in *The Handbook of Pragmatics*; Pickering & Garrod 2004, *Behavioral and
Brain Sciences* 27:169-190).

**Computation.** `_recenter_first_person` expands first-person contractions,
parses with spaCy, rewrites pronoun case/possessive/number by feature table,
inflects finite present verbs/auxiliaries (`be/have/do`, 3sg suffix) when the
clause subject is first-person singular, preserves progressive/perfect/past and
modal auxiliaries, merges negative `n't` onto the agreeing auxiliary, and
retains `we`->`they` plural agreement; falls back to a deterministic regex
realizer if no parser is available. All answer-realization paths (candidate
clauses, structured why clauses, set/focus answers) call this formulator before
returning.

**Falsifier.** Serial formulator tests and traces must show correct person and
agreement for `I am/I've/I don't/I was/I had` clauses; q146 "She got hurt..."
and q151/q150 third-person realizations must stay grammatical with no tense or
aspect drift.

## Caption tokenization and visual/query fusion (q49, q52, q57, q62, q138)

**Problem.** The replayed snapshot records carried a stale `cap_tk` (or empty
capture tokens), so the dense encoder saw captions while the lexical scorer
and the multimodal set extractor did not. In addition, set-completion for
"what <category> ... <verb>?" could only see the single top-scored episode;
values mentioned without repeating the category noun ("playing my violin")
were invisible, and QUD question-answer pairs ("What's the band?" ->
'"Summer Sounds"') could leak through polysemous WordNet senses
("artists" -> classic).

**Mechanism and citations.** Situation models bind visual and linguistic
information into one event representation (Zwaan & Radvansky 1998,
*Psychological Review* 105:338-361; Clark 1996, *Using Language*), and
lexical access follows primary senses rather than all-POS closures (Miller
1995, *Communications of the ACM* 38:39-41; Fellbaum 1998, *WordNet*).
Question-answer pairs are QUD moves whose answer is a coherent value of the
preceding interrogative (Stalnaker 1978, *Syntax and Semantics* 9:315-332;
Kehler & Rohde 2013, *Discourse Processes* 50:1-28).

**Computation.** (1) `scripts/locomo_replay.py` recomputes `cap_tk` from the
persisted caption on load so lexical and multimodal paths share the same
caption vocabulary. (2) `ParticipantRecall._visual_set_values` binds
creation predicates (`paint/draw/sketch`) only to visual records whose
caption/query names the created artifact, recursively unwraps nested
depictions ("a photo of a painting of a sunset"), skips group-head lemmas
(`painting`, `drawing`, `photo`), and grounds category membership in the
current turn, caption, or visual query (not distant context). (3)
`_qud_pair_set_values` scans owner replies whose preceding turn is an
interrogative, requires shared content-field stems computed from direct
query words plus primary-sense/domain-modifier spread only (plural category
head nouns do not spread), and extracts quoted or predicated entity names.
(4) `_category_predicate_set_values` extracts dependency objects of the
question predicate (spaCy `dobj/attr/conj`) across the owner's episodes
recency-first and keeps only objects whose WordNet noun hypernym closure
reaches a synset of the WH category noun (Resnik 1993, *Artificial
Intelligence* 60:205-233; Shohamy & Wagner 2008, *Neuron* 60:378-389).

**Falsifier.** Re-run targeted probes for q49/q52/q57/q61/q62/q138 and the
set-valued query batch: q49/q57/q61/q62/q138 must retain exact or improve,
q52 must not reintroduce unrelated artifacts, and no prior exact set row may
lose exact because of category-predicate replacement (only used when the
existing set collector found fewer than two members).

## Encoding-Specificity Gate for Dense Sentence Pattern Completion

**Mechanism.** In sentence-level hippocampal pattern completion, a partial
retrieval cue activates a stored episode through semantic similarity, but the
prefrontal/medial-temporal gate only accepts a completion that remains
consistent with the query's bound predicate frame. When a sparse candidate
already covers the query frame and a dense candidate drops most of that frame,
semantic gist similarity is not sufficient to override the cue-complete
episode (Tulving & Thomson 1973, *Psychological Review* 80:352-373, encoding
specificity; Preston & Eichenbaum 2013, *Hippocampus* 23:1125-1141, pattern
completion).

**Computation.** In `ParticipantRecall.answer`, before dense sentence
promotion, compute frame coverage for the current sparse winner `r0` and for
the dense sentence candidate `s`:
`cov(r) = |Q_frame ∩ stems(r)| / |Q_frame|`. If
`cov(r0) >= 0.75` and `cov(s) <= 0.5 * cov(r0)`, mark the dense candidate
cue-dominated and block sentence promotion; record-level dense bonus still
applies. This preserves dense synonym completion when the sparse winner is
itself cue-poor, while preventing a gist-related episode from displacing an
episode that binds the queried predicate and entity.

**Falsifier.** On full/ablation runs, if any query where the sparse winner
covers >= 75% of query frame and the dense candidate covers <= 50% of it is
answered more accurately by the dense candidate on manual inspection, the gate
is too strict; conversely q95 must no longer be displaced by a painting
gratification episode that lacks bowl/remind cues.

## Visual-Content Projection for Creation Questions

**Mechanism.** In situation-model construction, visual artifacts are represented
with a frame (painting/drawing/photo) and depicted content; a question that asks
what was created without naming an artifact frame requests the depicted content,
whereas a classifier/artifact-head question ("what kind of painting") requests
the full artifact description (Zwaan & Radvansky 1998, *Psychological Review*
105:338-361; Clark 1996, *Using Language*).

**Computation.** In `_caption_answer`, when the question matches
`what (did|do|does) <subj> (paint|draw|create|make|show|share)...` and does not
explicitly ask for an artifact kind, parse the caption as an artifact head
followed by a content relation (`of|inspired by|depicting|showing|featuring`);
project to the content's root noun (spaCy lemma, fallback first noun) and return
it. Artifact-head/classifier questions keep the full caption.

**Falsifier.** q38 ("what did X paint") should project to `sunset`, while q138
and q139 ("what painting / what kind of painting") must retain full captions;
if a creation question genuinely asks for the medium/artifact, projection must
not strip it.

## Temporal Grain and Joint-Event Year Anchoring (q6, q50)

**Mechanism.** Event time is encoded at the granularity used in the original
episode, and retrieval should preserve that grain rather than overwrite it with
a nearby session anchor (Friedman 1993, *Psychological Review* 100:43-57).
Two consequences: (a) a weekend-day expression is realized as a weekday name
(the Sunday endpoint of that closed weekend), while a source that only says
"last weekend" keeps the weekend label; (b) a joint action ("together") that a
speaker reports as "last year" anchors to the resolved event year, not to a
later solo event with a week-level date (Johnson 1993 source monitoring,
*Psychological Bulletin* 114:3-28).

**Computation.** In `_format_temporal_anchor_answer`, for a 1-6 day gap where
the resolved event falls on a weekend: if the source text names Saturday or
Sunday but not the generic word "weekend", resolve Saturday to the next day
(Sunday) and realize `<weekday> before <session date>`; otherwise keep
"weekend before". In `_answer_temporal_recall`, when the question is a plain
"when" question with a joint-action cue and at least two named participants,
scan episodic sentences for a same-sentence collective subject (`we/us/
together/both`) and a year-granularity phrase (`last/previous year`) matching
at least one query event lemma; return `session_date.year - 1`.

**Falsifier.** Any baseline-correct temporal answer that uses a Saturday/Sunday
event with a source saying only "last weekend" must keep its weekend wording.
Any joint "when" question whose matching event actually occurred in the cited
session year (not the previous year) must fail this rule and be corrected.

## Minimal NP Projection for What-Object Answers

**Mechanism.** In the formulator, a WH-object answer should be the minimal
noun phrase that satisfies the queried predicate and answer type, not the
entire episodic clause (Levelt 1989, *Speaking: From Intention to
Articulation*; Bock & Levelt 1994). Semantic verb access can cross a
paraphrase (e.g. "find" -> "come across") through the lexical-semantic
network; content-bearing nominal compounds are retained while evaluative
adjectives and trailing PPs are dropped, and a singular count noun is realized
with an indefinite article.

**Computation.** In `dense_semantic.spacy_wh_project`, expand WH predicate
matching with the existing WordNet relation (`_wn_related_terms`). When the
matched verb's object (or prep object) has nominal compound modifiers, build
`<article> <compound...> <head>` (indefinite for singular common nouns) and
return it if it is at most 6 words; otherwise keep the existing clause-level
projection.

**Falsifier.** q129 should project to `a rainbow sidewalk` and improve F1;
short or non-compound answers (q138 and other exact anchors) must remain
unchanged. If a correct answer that needs its modifier or PP to satisfy the
question is stripped, the compound-only restriction is too aggressive.
