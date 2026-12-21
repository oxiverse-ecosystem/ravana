# Brain-Attribute Binding: Design Brief for Participant-Specific Facts

**Scope.** Why RAVANA scores 0/32 on LoCoMo Cat-1 ("What did Caroline research?" → "Adoption
agencies") and what a no-LLM encoder must store instead. No engine code is changed by this note.
**Observed failures, quoted from the harness:**

| # | Input | RAVANA stored | Gold | Failure class |
|---|---|---|---|---|
| F1 | "I read a book called *Embracing Identity*" | `Caroline embraces identity` | Caroline's book title | Filler collapses into predicate |
| F2 | "I'm swamped with the kids & work" | `Melanie is kids work` | Melanie's state | Attribute value fused, arguments unbound |
| F3 | "What did Caroline research?" | full sentence returned | `Adoption agencies` | Cue → sentence, not cue → value |
| F4 | (implicit) | speaker's *opinion* logged as fact *about* speaker | attribution | No source/speaker slot |

The thesis: RAVANA stores text plus a `speaker → verb → rest` triple. The brain stores
**conjunctive event records with typed role-fillers and a source tag**, and retrieves them by
gist-cued reconstruction. Every failure above is a missing slot, not a missing word.

---

## 1. Relational / role-filler binding at encoding

**Conjunctive coding is the unit.** Hippocampal neurons do not encode "item" and "place"
separately and then co-fire; they develop *conjunctive* item–place responses whose selectivity
tracks the animal learning *what happens where*, rising from 0 to >52% of position cells across
training and predicting correct performance (Komorowski, Manns & Eichenbaum 2009, *J Neurosci*
29:9918–9929). Conjunctions are learned, sparse, and only appear when the task demands a
*binding*, not a co-occurrence. RAVANA never forms one: it records a linear string, so
"Caroline" and "Embracing Identity" are adjacent tokens, never bound roles.

> **UNVERIFIED:** the brief cites "Komorowski 2013 *Neuron*" for conjunctive/ensemble coding.
> I could not confirm a 2013 *Neuron* paper by Komorowski. The verified, load-bearing citation
> for conjunctive role-filler coding is Komorowski, Manns & Eichenbaum 2009, *J Neurosci*
> 29:9918–9929. Treat the 2013 *Neuron* reference as unconfirmed.

**Element vs conjunctive coding dissociate, and the dissociation is diagnostic.** Older adults
show a *disproportionate* deficit for bound features over the features themselves (item, colour,
location remembered; "which colour was at which location" not), which is the signature of a
binding failure rather than an encoding-strength failure (Chalfonte & Johnson 1996,
*Memory & Cognition* 24:403–416). RAVANA has full "feature memory" — every word is retained
verbatim — and near-total binding failure. That is exactly the F1/F2 pattern, and it means
adding more text (bigger context, more paraphrase) cannot fix it.

**Pattern separation / completion define the failure modes on the retrieval side.** The dentate
gyrus orthogonalises similar inputs so two similar experiences get non-overlapping codes, while
CA3 completes a stored pattern from a partial cue (Yassa & Stark 2011, *Trends Neurosci*
34:515–525; Rolls 2013, *Front Syst Neurosci* 7:74). Completion from *any part* is what makes
"what did Caroline research" able to reinstate the whole record (Eichenbaum 2004, *Neuron*
44:109–120, describing associative representation, sequential organisation and relational
networking as the three elemental hippocampal operations). RAVANA has completion of the
*sentence* — it returns the whole utterance (F3) — but not completion of the *record*: it cannot
traverse from `agent=Caroline` + `predicate=research` to `value=adoption agencies`, because no
such edge was ever written. Its "separation" is also degenerate: two turns by the same speaker
differ only in string content, so similarity is lexical, not structural, and near-duplicate
states ("swamped with kids & work" / "busy with the kids") collapse into one muddled triple (F2).

## 2. Person/entity knowledge: a name indexes values, it is not a token

**Distributed-plus-hub.** Conceptual knowledge is stored in modality-specific distributed
regions plus a single amodal convergence zone in the anterior temporal lobe that represents
similarity structure rather than features; damage to it produces pan-modal, pan-category
semantic loss (Patterson, Nestor & Rogers 2007, *Nat Rev Neurosci* 8:976–987). The hub holds no
attribute values itself — it is the *index* that lets any modality-specific value be reactivated
together. Applied here: "Caroline" must be a **key with a slot table**, whose entries are
`research → adoption agencies`, `book → Embracing Identity`, `age → 32`. Those values live
"elsewhere" (in the session where they were said) but are reachable *through* the name.

**Person identity nodes are pre-semantic.** Face/name recognition routes through person identity
nodes that fire for a known individual before any biographical semantics is retrieved; the node
is the gateway, the semantics is downstream (Burton, Bruce & Johnston 1990, *Br J Psychol*
81:361–380 — **UNVERIFIED** page range). The functional point is architectural: recognition and
recall are separate stages, so "which person" is resolved before "which fact".

**Unique entities depend on the temporal pole.** Retrieval of names for unique entities
(people, landmarks) recruits left temporal pole more than common-noun retrieval (Grabowski et
al. 2001, *Hum Brain Mapp* 13:199–212 — **UNVERIFIED** page range); the temporal pole is also
the convergence zone implicated in person-specific semantic knowledge (Olson, Plotzker & Ezzyat
2007, *Brain* 130:1711–1727 — **UNVERIFIED** page range).

**Why RAVANA's binding is wrong-headed.** Its extractor treats the speaker as a *prefix*. The
quoted title "Embracing Identity" is then read as a verb phrase and the speaker becomes its
subject (F1). Nothing in a co-occurrence model distinguishes "Caroline" as an index from
"Caroline" as a nearby noun; the hub account says the index must be a distinct object with
typed, retrievable slots.

## 3. Event models and situation models: the unit is the event, not the sentence

**Comprehension builds a situation model.** Readers construct an integrated representation of
*who did what where when*, indexed on five dimensions — space, time, causation, protagonist,
intentionality — and memory probes are answered from that model, not from the sentence form
(Zwaan & Radvansky 1998, *Psychol Bull* 123:162–185). Crucially, the model is *updated* at
dimension shifts, which is why the "current protagonist" is a standing slot rather than a
per-sentence field.

**Event segmentation sets the storage boundary.** Observers segment continuous activity into
events at multiple hierarchical timescales, with transient activation at boundaries in posterior
temporal/parietal and lateral frontal cortex, and segmentation is tied to working-memory
updating and to what enters long-term memory (Kurby & Zacks 2008, *Trends Cogn Sci* 12:72–79).
Event models are maintained while the event persists and *replaced* at boundaries (Zacks, Speer,
Swallow, Braver & Reynolds 2007, *Psychol Bull* 133:273–293 — **UNVERIFIED** page numbers).

**Consequence for RAVANA.** A LoCoMo turn is often *not* an event boundary: one utterance may
contain two events ("I just got back from the adoption agency, and my sister is pregnant"), and
one event may span turns. Storing per-sentence guarantees that a multi-event utterance is stored
as a single unbound blob (F2: "kids & work" is one state, "Melanie" the experiencer, and the verb
`is` supplies nothing). Storing per-event means the same sentence yields two records, each with
a complete role set, which is what the gold answers index into.

## 4. Source memory: WHO said it is stored separately from WHAT was said

**Source monitoring is a distinct memory process.** Judgements about the origin of a
representation — did I say it, did you say it, did I read it — are made by evaluating
qualitative features (perceptual detail, contextual detail, semantic plausibility, prior
knowledge) against flexible criteria, and are systematically error-prone (Johnson, Hashtroudi &
Lindsay 1993, *Psychol Bull* 114:3–28). fMRI work localises source memory to a network
including anterior prefrontal cortex operating over content representations in posterior
regions — i.e. content and tag are dissociable (Mitchell & Johnson 2009, *Psychol Bull*
135:638–677).

**Why this produces false attribution.** If the tag is lost, the content survives with the
nearest available agent as its subject. "I'm swamped with the kids & work" is a *report about
the speaker's state*; with the source slot dropped, the extractor writes a *property of the
speaker* (F2). Same mechanism makes a quoted attitude ("I think adoption is complicated") become
a fact ("Caroline thinks adoption is complicated" is tolerable; "adoption is complicated" is
not). A speaker's *opinion* and a *fact asserted by* that speaker occupy different record types
in the brain's accounting even when they share a proposition.

**Operational rule.** Every record needs `source = {speaker, session_id, turn_id, span,
modality}` plus an `attribution` field with values `asserted_by_speaker`, `reported_by_speaker`,
`quoted_text`, `narrator_description`. The LoCoMo gold answer "Adoption agencies" is
`asserted_by_speaker`; "Embracing Identity" is `quoted_text` — and quoted text must never enter
the predicate slot (F1).

## 5. Attribute-value retrieval: gist cue → specific filler

**Two traces, not one.** Every experience lays down a verbatim trace (surface form, fragile,
short-lived) and a gist trace (meaning, durable, generalises); retrieval can be driven by either,
and gist-driven retrieval supports meaning-based judgements while producing characteristic
distortions (Brainerd & Reyna 1990, *Dev Rev* 10:3–47; Reyna & Brainerd 1995, *Learning and
Individual Differences* 7:1–75; Brainerd & Reyna 2004, *Dev Rev* 24:396–439).

**The reconstruction pipeline implied by FTT.** Cue "what did Caroline research" is matched
against *gist* — `{agent: Caroline, predicate: research}` — which reinstates the gist trace; the
verbatim value is then recovered by re-accessing the specific encoding episode. If the gist
trace exists but the verbatim value has been abstracted away, the system produces a plausible
but wrong filler. Reconstruction is therefore *generative and error-prone by design*: episodic
memory is constructive, recombining stored elements, and its failures (false memory,
confabulation, misattribution) are the same machinery that makes it useful (Schacter & Addis
2007, *Phil Trans R Soc B* 362:773–786 — **UNVERIFIED** page numbers).

**Availability vs accessibility.** A trace can be present and unreachable: cues determine what
is *accessible*, and unguided recall under-reports what is *available* (Tulving & Pearlstone
1966, *J Verbal Learning & Verbal Behavior* 5:381–391 — **UNVERIFIED** page numbers). This is
precisely F3: the sentence containing "adoption agencies" is available — RAVANA returns it — but
the *cue-specific slot* is not a retrieval target, so the answer is inaccessible behind a
sentence-shaped blob. Retrieval must be defined as **slot lookup returning a filler**, with the
supporting sentence attached as provenance, not as the result.

## 6. Implementation-viable encoding schema (no LLM required)

One **event record** per event (not per sentence), emitted by a deterministic rule system:
tokenise → detect clause boundaries and cue phrases → assign roles by a closed-class lexicon
(determiners, prepositions, copulas, reporting verbs, quote marks) plus a small verb-frame table
(`research` → `{agent, patient}`; `read` → `{agent, patient}`; `be` → `{experiencer, state}`).

```
EventRecord {
  event_id, session_id, turn_id, span, time_expression?, time_resolved?
  agent:      EntityRef            # who performs / who is described
  predicate:  VerbFrame(name, lemma, alternation)
  patient:    EntityRef | Value    # object acted on
  attribute:  AttrType             # research | book | job | age | pet | state | ...
  value:      SurfaceValue         # "adoption agencies" — the FILLER, stored as a unit
  qualifiers: {negation, modality, tense, quantifier}
  source:     {speaker, attribution, evidence_span}
  gist:       {agent, attribute}   # the retrieval key, deliberately coarse
  verbatim:   span                 # provenance only, never a retrieval result
}
EntityRef { canonical_name, aliases[], type: person|org|place|object|concept }
```

**Slot → observed failure:**

| Failure | Missing/wrong slot | Why the slot fixes it |
|---|---|---|
| F1 `Embracing Identity` → *Caroline embraces identity* | `value` + `attribution=quoted_text` | Quoted span can never fill `predicate`; it fills `value` under `attribute=book` |
| F2 *Melanie is kids work* | `attribute=state` + `value="swamped with the kids & work"` | Copula frames take `experiencer` + `state`; the PP is one value unit, not two nouns |
| F3 sentence returned instead of "Adoption agencies" | `gist {agent, attribute}` retrieval key | Index is `(Caroline, research) → value`, sentence only provenance |
| F4 opinion as fact | `source.attribution` | `reported_by_speaker` vs `asserted_by_speaker` separates quote from claim |
| Cross-session bleed | `session_id` + `time_expression` | Pattern separation is by session, not by lexical similarity |
| Two events in one turn | `event_id` per clause | Segmentation yields two records with complete roles |

**Answering the brief's question directly — what RAVANA would have to store that it does not
store now:** (a) a `value` field that is *distinct from* the predicate and holds the filler as a
unit; (b) an `attribute` type that makes the value addressable; (c) a `(agent, attribute) → value`
gist index that is the retrieval entry point; (d) a `source.attribution` field separating quote,
report and assertion; (e) `session_id`/time to separate near-duplicate experiences; (f) event
records rather than sentence records; (g) an `EntityRef` registry so a name is an index with a
slot table, not a token; (h) `qualifiers` (negation/modality) so "I don't have kids" cannot
become `Melanie has kids`. Of these, (a)+(c) alone would move Cat-1 off zero.

---

## References

1. Brainerd, C. J., & Reyna, V. F. (1990). Gist is the grist: Fuzzy-trace theory and the new intuitionism. *Developmental Review*, 10, 3–47.
2. Brainerd, C. J., & Reyna, V. F. (2004). Fuzzy-trace theory and memory development. *Developmental Review*, 24(4), 396–439.
3. Burton, A. M., Bruce, V., & Johnston, R. A. (1990). Understanding face recognition with an interactive activation model. *British Journal of Psychology*, 81, 361–380. [page range UNVERIFIED]
4. Chalfonte, B. L., & Johnson, M. K. (1996). Feature memory and binding in young and older adults. *Memory & Cognition*, 24(4), 403–416.
5. Eichenbaum, H. (2004). Hippocampus: Cognitive processes and neural representations that underlie declarative memory. *Neuron*, 44(1), 109–120.
6. Grabowski, T. J., et al. (2001). A role for left temporal pole in the retrieval of words for unique entities. *Human Brain Mapping*, 13, 199–212. [page range UNVERIFIED]
7. Johnson, M. K., Hashtroudi, S., & Lindsay, D. S. (1993). Source monitoring. *Psychological Bulletin*, 114(1), 3–28.
8. Komorowski, R. W., Manns, J. R., & Eichenbaum, H. (2009). Robust conjunctive item–place coding by hippocampal neurons parallels learning what happens where. *Journal of Neuroscience*, 29(31), 9918–9929.
9. Kurby, C. A., & Zacks, J. M. (2008). Segmentation in the perception and memory of events. *Trends in Cognitive Sciences*, 12(2), 72–79.
10. Mitchell, K. J., & Johnson, M. K. (2009). Source monitoring 15 years later: What have we learned from fMRI about the neural mechanisms of source memory? *Psychological Bulletin*, 135(4), 638–677.
11. Olson, I. R., Plotzker, A., & Ezzyat, Y. (2007). The enigmatic temporal pole: A review of findings on social and emotional processing. *Brain*, 130, 1711–1727. [page range UNVERIFIED]
12. Patterson, K., Nestor, P. J., & Rogers, T. T. (2007). Where do you know what you know? The representation of semantic knowledge in the human brain. *Nature Reviews Neuroscience*, 8, 976–987.
13. Reyna, V. F., & Brainerd, C. J. (1995). Fuzzy-trace theory: An interim synthesis. *Learning and Individual Differences*, 7(1), 1–75.
14. Rolls, E. T. (2013). The mechanisms for pattern completion and pattern separation in the hippocampus. *Frontiers in Systems Neuroscience*, 7, 74.
15. Schacter, D. L., & Addis, D. R. (2007). The cognitive neuroscience of constructive memory: Remembering the past and imagining the future. *Philosophical Transactions of the Royal Society B*, 362, 773–786. [page numbers UNVERIFIED]
16. Tulving, E., & Pearlstone, Z. (1966). Availability versus accessibility of information in memory for words. *Journal of Verbal Learning and Verbal Behavior*, 5, 381–391. [page numbers UNVERIFIED]
17. Yassa, M. A., & Stark, C. E. L. (2011). Pattern separation in the hippocampus. *Trends in Neurosciences*, 34(10), 515–525.
18. Zacks, J. M., Speer, N. K., Swallow, K. M., Braver, T. S., & Reynolds, J. R. (2007). Event perception: A mind–brain perspective. *Psychological Bulletin*, 133(2), 273–293. [page numbers UNVERIFIED]
19. Zwaan, R. A., & Radvansky, G. A. (1998). Situation models in language comprehension and memory. *Psychological Bulletin*, 123(2), 162–185.
20. Komorowski et al. (2013), *Neuron* — cited in the brief for conjunctive/ensemble coding. **UNVERIFIED: could not confirm this paper exists; superseded by ref. 8.**

---

## What RAVANA is missing (ranked)

1. **A `value` slot distinct from the predicate** — without it the filler is absorbed into a
   verb phrase (F1, F2); with it "adoption agencies" is a persistable, returnable unit.
2. **A gist key of `(agent, attribute)` used as the retrieval index** — replaces sentence
   similarity with a two-field lookup, converting "return the sentence" into "return the filler".
3. **An `attribute` type inventory** (research, book, job, age, pet, state, …) — makes values
   addressable and exclusive, so `research` is not answered with a `book` and later turns
   *overwrite* rather than *accumulate*.
4. **`source.attribution` separating quoted / reported / asserted** — the one slot that stops a
   title from becoming a claim and an opinion from becoming a fact about its speaker (F1, F4).
5. **Event segmentation before extraction (one record per event, not per sentence)** — fixes
   multi-event utterances and prevents incomplete role sets being frozen into storage (F2).
6. **An `EntityRef` registry with aliases, so a name is a hub index over a slot table** — makes
   "Caroline" a key whose values are reachable by any of her turns, across sessions, instead of a
   token that happens to appear in some sentences.
7. **`session_id` + time + `qualifiers` (negation, modality) on every record** — provides the
   pattern separation the current store lacks, so near-duplicate states and negated states do not
   merge into one wrong fact.
8. **Retrieval defined as slot-fill returning (value, provenance), with the verbatim span
   demoted to evidence** — implements gist-cued reconstruction instead of pattern-completing a
   whole sentence, and makes the "available but inaccessible" failure observable rather than
   silent.
