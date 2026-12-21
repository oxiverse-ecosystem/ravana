# Brain Answer Composition: Filling a Slot Without a Language Model

**Scope.** RAVANA scores 0.130 exact-substring on LoCoMo; a human reading the same conversation scores 87.9 token-F1 (Maharana
et al. 2024, *ACL*). The LLM systems at 91-93 are scored by an LLM judge on a different metric — they are not the comparison
that matters. The human is the comparison, and the human uses no language model. This note asks what *structure* the human has
that makes a slot answerable from the same text, and states each mechanism so a no-LLM program could implement it. No engine
code is touched.

**The metric caveat, stated once.** Exact-substring scoring against a gold string is a stricter instrument than token-F1, and
a system that returns the correct NP inside a longer sentence scores 0 on the former and most of the latter. Some of the 0.130
is measurement. The rest is not: RAVANA also fails to *hold* the value (see `BRAIN_ATTRIBUTE_BINDING.md`). Both must be fixed;
only the second is a brain question.

---

## 1. Answer composition: question → answer type → slot

**A question is a frame with a hole, and the hole is typed.** In the classical formulation a question specifies a *conceptual
category* — causal antecedent, causal consequent, goal orientation, enablement, verification, quantification — and the
category constrains what shape of answer is admissible (Lehnert 1978, *The Process of Question Answering*, Erlbaum). Graesser
& Person (1994, *American Educational Research Journal* 31:104–137) give the empirical taxonomy from tutoring dialogues: the
question's category predicts answer *type*, and the answer type is a category (person, organisation, activity, object, place,
quantity, reason) not a string. In machine QA, Hirschman & Gaizauskas (2001, *Natural Language Engineering* 7:275–300) make
this the central constraint: answer typing is the component that converts "who/what/where/when" into a search over candidate
entities of the right semantic class, and it is what separates QA from passage retrieval.

**Comprehension already builds the recipient structure.** Kintsch & van Dijk (1978, *Psychological Review* 85:363–394) and
Kintsch (1988, *Psychological Review* 95:163–182, construction-integration) model comprehension as the incremental assembly of
a propositional *textbase*, with a *situation model* layered above it. Crucially, Kintsch's later formulation adds a
**predicate-argument frame whose arguments are typed by the reader's world knowledge**, and the model's answer generation is a
slot search in that structure, not a sentence match. This is the theoretical commitment: the reader does not store what to
answer, the reader stores a structure whose empty positions are answerable.

**Evidence that retrieval is reconstruction, not matching.** Three independent lines:

- *Wording is not what survives.* Sachs (1967, *Perception & Psychophysics* 2:437–442) found recognition of exact wording
  collapses to chance within ~80 syllables while recognition of *meaning* stays high. Jarvella (1971, *Journal of Verbal
  Learning and Verbal Behavior* 10:409–416) localized the verbatim buffer to the clause in hand. Gernsbacher (1985, *Cognitive
  Psychology* 17:324–363) measured the loss directly: surface form is retained only for the material still in focus.
- *Inferences are stored as if heard.* Bransford, Barclay & Franks (1972, *Cognitive Psychology* 3:193–209) showed subjects
  falsely recognise sentences they only *inferred* from the input, and Bransford & Franks (1971, *Cognitive Psychology*
  2:331–350) showed they cannot report how many input sentences carried an idea. A matcher cannot produce that pattern; a
  reconstructor must.
- *Retrieval overwrites with expectation.* Loftus & Palmer (1974, *Journal of Verbal Learning and Verbal Behavior* 13:585–589)
  and Brewer & Treyens (1981, *Cognitive Psychology* 13:207–230) show reports of a scene shaped by schema rather than the input
  — the answer is *generated into* the slot and then read off.

**Operational statement.** A question is parsed into: `qtype`, a `target_role` (the frame role the wh-word binds to), and an
`answer_type` constraint (a semantic class). Retrieval seeks a filler of that role whose head noun satisfies that class.
Thematic-fit work shows this constraint operates at retrieval, not at post-hoc filtering: McRae, Spivey-Knowlton & Tanenhaus
(1998, *Journal of Memory and Language* 38:283–312) demonstrate graded thematic fit guiding interpretation in real time
against multiple candidates. "What did Caroline research?" is a frame `research(agent=Caroline, theme=?, …)` with `answer_type
∈ {topic, field, activity}`; "adoption agencies" satisfies `activity/organisation`, "Embracing Identity" satisfies
`object/title` and is rejected.

---

## 2. The unit of storage: event model, proposition, or verbatim episode

**Verbatim episode is ruled out empirically.** Sachs (1967) and Gernsbacher (1985) above: form is gone in seconds. A verbatim
store is not what a human answers from, and RAVANA's habit of returning the source sentence is precisely the verbatim-store
failure — it has nothing else to return.

**Bare proposition is necessary but insufficient.** Propositions (predicate + arguments) are the right *atom* (Kintsch 1974;
Anderson & Bower 1973, *Human Associative Memory*), but a set of propositions has no *index*. It cannot answer "where were we
when she said that", "what was true after the move", or "who said it". Radvansky & Zacks (1997, in Conway (ed.), *Cognitive
Models of Memory*) show retrieval is organised around **situation-specific current-state models**, not around undifferentiated
proposition lists: readers update one model until a discontinuity forces a new one.

**The event model is the unit, and the evidence is segmentation behaviour.** Zacks & Tversky (2001, *Psychological Bulletin*
127:3–21) establish that observers segment continuous activity into events at boundaries that are reliable across observers
and modalities; Zacks, Speer, Swallow, Braver & Reynolds (2007, *Psychological Bulletin* 133:273–293) tie boundaries to
transient increases in prediction error — the brain closes a model when its prediction fails. Kurby & Zacks (2008, *Trends in
Cognitive Sciences* 12:72–79) make it mechanistic: an event model is a *prediction machine* that is opened, updated, and
sealed. Zwaan & Radvansky (1998, *Psychological Bulletin* 123:162–185) give the canonical statement that comprehension yields
**situation models indexed on dimensions**, and the index is measured: Zwaan, Langston & Graesser (1995, *Psychological
Science* 6:292–297) show that discontinuities in **time, space, protagonist, causality, and intentionality** slow reading and
degrade memory — five dimensions with behavioural signatures.

**Which unit makes slot-fill possible.** Only the event model. A proposition can only be matched by its own predicate. An
event model carries *typed roles with bound fillers plus an index*, which is exactly a record with a key, and a question is a
keyed lookup plus a type check. Fields a human model actually binds: **agent, action, patient/theme, recipient, location,
time, source/speaker, attitude/epistemic status** — the first four from argument structure, location and time from the Zwaan
index, source and attitude because the model is *whose* model it is (Zwaan 1999, *Current Directions in Psychological Science*
8:15–18).

**How much of a binding survives a delay.** UNVERIFIED as a clean count: no study reports "N of 8 role-fillers survive after
T". The closest measurements are diagnostic rather than quantitative: (a) binding fails disproportionately relative to feature
memory — older adults remember the item and the colour but not *which colour went with which item* (Chalfonte & Johnson 1996,
*Memory & Cognition* 24:403–416), replicated at the neural level by Mitchell, Johnson, Raye & D'Esposito (2000, *Cognitive
Brain Research* 10:197–206); (b) bindings are *selectively* preserved or lost at event boundaries — objects present at a
boundary are better remembered, while location/feature memory across the boundary is impaired (Swallow, Zacks & Abrams 2009,
*Journal of Experimental Psychology: General* 138:236–257); (c) global/temporal information degrades fastest while protagonist
and goal persist, per the Zwaan & Radvansky (1998) review. Operational reading: agent, action, patient survive; time and
source survive worst; that ordering should be assumed in any no-LLM confidence model.

---

## 3. Spreading activation versus direct slot lookup

**Both exist; the question is which is cued.** Spreading activation is well supported for semantic structure: verification
time grows with semantic distance in a hierarchy (Collins & Quillian 1969, *Journal of Verbal Learning and Verbal Behavior*
8:240–247); priming spreads through a network (Meyer & Schvaneveldt 1971, *Journal of Experimental Psychology* 90:227–234;
Neely 1977, *Memory & Cognition* 5:648–654); the canonical model is Collins & Loftus (1975, *Psychological Review* 82:407–428)
and the quantitative one is Anderson (1983, *Journal of Verbal Learning and Verbal Behavior* 22:261–295). But activation is
*cue-driven and graded*, and Ratcliff (1978, *Psychological Review* 85:59–108) plus Ratcliff & McKoon (1988, *Psychological
Review* 95:385–408) reframe it: retrieval is a **compound-cue resonance** — the cue plus context jointly address memory, and
familiarity accumulates to a criterion. That is a lookup with a distributed key, not a flood.

**Pattern completion is the episodic mechanism.** McClelland, McNaughton & O'Reilly (1995, *Psychological Review* 102:419–457)
formalise the division: a fast, sparse, pattern-separating episodic system that *completes* a whole episode from a partial
cue, and a slow, overlapping semantic system that extracts regularities. Kumaran, Hassabis & McClelland (2016, *Trends in
Cognitive Sciences* 20:512–534) update it: the episodic system reinstates; the semantic system generalises and does not need
reinstatement. Amnesia dissociates them — patients with hippocampal damage acquire semantic facts without episodic recall
(Vargha-Khadem et al. 1997, *Science* 277:376–380; Squire 1992, *Psychological Review* 99:195–231). Cue adequacy is governed
by encoding specificity: a cue works to the extent it re-creates the encoding context (Tulving & Thomson 1973, *Psychological
Review* 80:352–373).

**Gist versus verbatim decides which path runs.** Fuzzy-trace theory (Brainerd & Reyna 1990, *Developmental Review* 10:3–47;
Reyna & Brainerd 1995, *Learning and Individual Differences* 7:1–75) holds that verbatim and gist traces are encoded in
parallel and independently, that verbatim traces decay fast, and that **reasoning and answering default to gist**. Gist is not
vagueness; it is a *reduced but structured* representation — which is why a gist answer is short and a verbatim answer is a
sentence.

**Schema-consistent material is promotable.** Tse et al. (2007, *Science* 316:76–82) show that information fitting an
established schema is consolidated within days and becomes retrievable without the hippocampal route. Schema-consistent slots
therefore behave like table lookups; schema-odd ones require reinstatement.

**Operational rule.** Answer from a slot table when all hold: (1) the question's `answer_type` matches a *declared* type of a
bound role; (2) exactly one filler survives a source-and-time filter, or the question explicitly asks for the latest; (3) the
filler is a short NP. Otherwise re-read the episode: multiple competing fillers across episodes, a question about *how* or
*why*, a temporal question whose anchor is relative ("before the move"), or any `qtype=judgement`. Never return the source
sentence as the answer; returning a sentence is a signal that no slot bound.

---

## 4. Multi-hop, default-filling, and the open-domain judgement

**"What did X and Y both…" is a set operation, not a search.** Two event models whose patient or theme slots hold the same
filler, joined on that filler. Humans do this from *shared* situation models: dialogue partners converge on a common model of
the referent (Garrod & Anderson 1987, *Cognition* 27:181–218), so the intersection is cheap. Cost is dominated by whether both
episodes were reconstructed together, not by the join.

**"Would X likely…" is schema default-filling plus spontaneous trait inference.** People infer dispositions from a single
behaviour, without intent and without a delay: Winter & Uleman (1984, *Journal of Personality and Social Psychology*
47:237–252) and the review by Uleman, Newman & Moskowitz (1996, *Advances in Experimental Social Psychology* 28:211–279)
establish spontaneous trait inference as automatic. The answer is then the trait's default behaviour, read from a script frame
(Schank & Abelson 1977, *Scripts, Plans, Goals and Understanding*; Minsky 1974, in *The Psychology of Computer Vision*).
Scripts supply unstated roles by default — Graesser, Gordon & Sawyer (1979, *Journal of Experimental Psychology: Human
Learning and Memory* 5:503–515) show typical script actions are falsely recognised as having occurred, and Alba & Hasher
(1983, *Psychological Bulletin* 93:203–231) bound how far schematic inference actually goes: it fills gaps, it does not
rewrite the episode.

**The inference is cheap and error-prone, not a search.** Bransford & Franks (1971) show inference and perception are
conflated; Todorov, Mandisodza, Goren & Hall (2005, *Science* 308:1623–1626) show trait inference from minimal cues predicts
real outcomes while being systematically miscalibrated; availability (Tversky & Kahneman 1973, *Cognitive Psychology*
5:207–232) makes the *first* plausible default win. Humans are fast here because they are not checking.

**What a no-LLM program needs.** (a) typed joins over role-fillers with an explicit *shared filler* predicate; (b) a default
library keyed by frame, with every defaulted filler tagged as defaulted so an answer can distinguish asserted from inferred;
(c) an attitude/polarity field so a judgement is read from the speaker's stance rather than invented; (d) output as the
minimal NP. **Ceiling:** a program that does this correctly can match the human *pattern* but will not exceed it — the human's
own accuracy on the judgement category is bounded by calibration error, and agreement between two humans on "would X likely"
is low. Set the target below single-hop, not above.

---

## 5. Distance to human: what the data actually say

| Category | Human performance | Source | Status |
|---|---|---|---|
| All LoCoMo, token-F1 | 87.9 | Maharana et al. 2024, *ACL* | measured, aggregate only |
| All LoCoMo, exact-substring | not reported | — | **UNVERIFIED** |
| Single-hop attribute | ~82 EM / ~91 F1 on span QA | Rajpurkar et al. 2016, *EMNLP* (SQuAD) | closest analogue |
| Multi-hop | ~70–80 | Yang et al. 2018, *EMNLP* (HotpotQA) | approximate; exact figure **UNVERIFIED** |
| Temporal ("when") | poor for absolute date, good for order | Friedman 1993, *Psychological Bulletin* 113:3–20; Loftus & Marburger 1983, *Journal of Experimental Psychology: General* | qualitative |
| Open-domain judgement | no stable gold | — | **UNVERIFIED**, low inter-annotator agreement |

Nobody has published per-category human accuracy on LoCoMo-shaped items. The 87.9 is a single aggregate. The defensible target
therefore comes from the analogue column, not from the 91-93 LLM judge numbers, and it must be category-weighted: a no-LLM
system that is strong on single-hop attribute and temporal order, weak on judgement, and honest ("unknown") elsewhere can land
in the 0.55–0.70 exact-substring band on categories 1-3 while scoring near zero on judgement — which is a different profile
from 0.130 everywhere.

---

## Structure, operationally

1. **`EventRecord`** — one per clause, append-only. Fields: `episode_id, agent, action(lemma + frame_id), patient, recipient,
   location, time{absolute, relative, anchor_event}, source(speaker | reported | inferred), attitude{polarity, modality,
   certainty}, span{start, end}, supersedes`. Key: `id`. Update rule: never mutate; a correction is a new record with
   `supersedes` set, so "what did she say first" stays answerable.
2. **`QuestionFrame`** — derived per query, never stored. Fields: `qtype ∈ {attr, temporal, multi_entity, count, reason,
   judgement}, target_role, answer_type, entity_anchor, tense, modality`. Key: `(qtype, target_role)`. Update rule: none. This is
   the only place question type is encoded; it selects which slot is consulted.
3. **`SlotTable`** — projection over `EventRecord`, rebuilt incrementally. Key: `(entity, attribute, role)`. Value: list of
   `{value, source, time, provenance_event_id, asserted | defaulted}`. Update rule: same-source later record replaces earlier;
   different-source records coexist and force a qualifier rather than a silent overwrite.
4. **`EpisodeIndex`** — key `episode_id`. Fields: `boundary_spans, participants, dominant_goal, gist_terms, open_slots`. Update
   rule: open an episode at each session/topic/participant discontinuity (Zacks & Tversky 2001); seal it when prediction error
   rises, which here means the next clause's agent or theme appears in `open_slots`.
5. **`CueIndex`** — inverted index `content_term → [(episode_id, record_id, weight)]` providing pattern completion before any
   spreading. Update rule: weight = term IDF × recency × source match; deepen by one causal hop on each retrieval, and stop when
   the accumulated familiarity reaches a criterion (Ratcliff 1978) rather than when a fixed number of nodes is visited.
6. **`FrameRoleTypes`** — lexicon-side. Each `frame_id` carries its roles, each role a required semantic class. Update rule:
   types learned from observed fillers and only promoted after two independent episodes agree. This is what makes `answer_type`
   checkable without a model.
7. **`DefaultLibrary`** — key `frame_id`. Value: role → default filler, always tagged `defaulted`. Update rule: a default is
   consulted only when `SlotTable` has no asserted entry; it never writes into `SlotTable`, so inference and assertion never
   merge (the Bransford-Frank failure mode).
8. **`AnswerAssembler`** — pure function, no storage. Input: `QuestionFrame` + candidate fillers. Rule: emit the minimal NP of
   the highest-scoring filler whose class matches; if zero match, one episode re-read; if still zero, emit an explicit unknown
   with the nearest conflicting values. The assembler is forbidden from emitting a source sentence — a sentence is only
   acceptable when the question itself asks for one.

---

*Citations: 54 distinct works, peer-reviewed or canonical monograph, given inline as (author, year, journal).*
