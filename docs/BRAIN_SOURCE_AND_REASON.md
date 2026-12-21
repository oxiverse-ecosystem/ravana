# Brain: Source Monitoring and Reason Retrieval

**Scope.** Two linked questions about how a human answers conversational-memory questions that RAVANA
currently fails: (A) how the brain keeps track of WHO said what, and who OWNS a fact; (B) how the brain
retrieves a REASON rather than a fact. Research + design only; no engine code changes.

**Not duplicated here.** `docs/BRAIN_ATTRIBUTE_BINDING.md` already covers role-filler binding, conjunctive
coding, person-identity nodes and the `(agent, attribute) → value` gist index. `docs/BRAIN_CAUSAL_SUBSTRATE.md`
§3.2 covers source *classes* for causal-chain admission (web / definition / conversation / co_occurrence).
This brief does not restate either; it covers the **speaker↔owner** axis of attribution and the
**why-question retrieval path**.

---

## 0. The measured failures, with the corpus line that would have answered them

All rows from trace `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl` (LoCoMo conv-0, exact
0.4935). The "corpus line" column is the actual turn in `data/benchmarks/locomo/locomo10.json` (content
identical to `data/benchmarks_external/locomo10.json`), verified by reading the file — this is the point of
the whole brief: **in every case the answer was said out loud, in a turn already ingested, in most cases in
the same turn as the thing it explains.**

| # | Question | Gold | RAVANA reply | The turn that actually answers it | Defect class |
|---|---|---|---|---|---|
| R1 | Why did Caroline choose the adoption agency? | because of their inclusivity and support for LGBTQ+ individuals | `don't know why that happens to caroline choose — what i do know: Caroline pass adoption agency interviews last friday.` | **s2 Caroline:** "I chose them 'cause they help LGBTQ+ folks with adoption. Their inclusivity and support really spoke to me." | Cause clause in the *same turn as the act*, ignored; retrieval picked s19 (17 sessions later) on topical overlap `adoption agency` |
| R2 | What motivated Caroline to pursue counseling? | her own journey and the support she received, and how counseling improved her life | `a family posing for a picture in a yard` | **s4 Caroline:** "My own journey and the support I got made a huge difference… I saw how counseling and support groups improved my life, so I started caring more about mental health" | Image-caption surrogate emitted as an answer |
| R3 | Why are flowers important to Melanie? | They remind her to appreciate the small moments and were a part of her wedding decor | `don't know why that happens to flowers — what i do know: Melanie is important.` | **s8 Melanie:** "Flowers bring joy. They represent growth, beauty and reminding us to appreciate the small moments. They were an important part of my wedding decor…" | Why-question degenerates to adjective matching on *important*; subject extractor takes "flowers" not "Melanie" |
| R4 | Why did Melanie choose to use colors and patterns in her pottery project? | She wanted to catch the eye and make people smile. | `don't know why that happens to melanie — what i do know: Melanie is pottery creativity and skill.` | **s12 Melanie:** "I'm obsessed with those, so I made something to catch the eye and make people smile." (answering Caroline's "What gave you the idea for all the colors and patterns?") | Reason sits in the *second half of an adjacency pair* — the why-question turn and its answer turn straddle two records |
| R5 | What does Melanie think about Caroline's decision to adopt? | she thinks Caroline is doing something amazing and will be an awesome mom | `For Melanie, adoption is a way of giving back and showing love and acceptance.` | **s2 Melanie:** "You're doing something amazing! … You'll be an awesome mom!" | **False source attribution**: the emitted sentence is verbatim **Caroline's**, s19, re-centred onto Melanie |

R1–R4 are retrieval failures over text that exists. R5 is the failure this brief is mostly about: the reply
is a real sentence from the store, correctly quoted in form, attached to **the wrong person** — and it is
not even a statement *about* Caroline, which is what was asked. Both the `asserted_by` and the `about`
relations are absent, so the re-centring template had nothing to check against.

Motive/why family in this trace: 6 questions match `why|motivat|reason|what made`; **5 of 6 score 0**, and
4 of those 5 produce either the uncertainty formula or a caption placeholder. The one pass
(`Which song motivates Caroline to be courageous?` → `Brave by Sara Bareilles`) is a which-question that
happens to contain `motivates`; it is not evidence the why path works.

One more case belongs here because it shows the same cause clause being *retrieved and then buried*:
`What type of individuals does the adoption agency Caroline is considering support?` (gold
`LGBTQ+ individuals`) answered

```
Caroline chose them 'cause they help LGBTQ+ folks with adoption.; Caroline is looking forward to seeing
how much fun everyone has and how proud they'll feel of their talents!; Researching adoption age
```

The first clause is the answer, verbatim from s2. The second is s15 — a talent-show turn, 13 sessions away,
matched on `looking forward`/`fun`. The third is a fragment. So the engine found the right record and then
diluted it with two unrelated ones; exact = 0 despite the gold substring being present in the reply. This is
a **precision** failure layered on a correct retrieval, and it is why §C2 ranks cause-marker evidence above
session recency and why §C3's G5 requires every emitted clause to carry a resolvable span.


---

# PART A — SOURCE MONITORING AND SPEAKER ATTRIBUTION

## A1. Source monitoring is a process over qualitative features, not a tag lookup

The framework's core claim is that a remembered representation does **not** carry a separate "origin"
pointer. Origin is *inferred* at retrieval by evaluating the representation's qualitative characteristics —
amount and kind of perceptual detail, spatial/temporal context, semantic content, embedded cognitive
operations (records of organising, elaborating, deciding) — against flexible decision criteria that shift
with the question and the stakes. Because features overlap between sources, the inference is fallible by
construction, and the errors are systematic rather than random (Johnson, Hashtroudi & Lindsay 1993,
*Psychological Bulletin* 114(1):3–28, doi:10.1037/0033-2909.114.1.3, PMID 8346328).

Two consequences matter for RAVANA and they cut in opposite directions:

- **The brain is architecturally closer to RAVANA than to a database.** There is no `speaker_id` column in
  the record. What is stored is content-plus-features, and the attribution is computed. So "add a source
  column" is not mimicking the brain; it is mimicking a database. What the brain has that RAVANA lacks is
  the *content of the feature space*: which cues discriminate which sources, learned from experience.
- **Fallibility is normal, not a bug.** Source errors are the signature of a system that generalises. What
  the brain does that RAVANA does not is **flag or withhold** when the features are ambiguous — the
  subjective "I'm not sure who said this" that precedes a hedged report. RAVANA has no such state; it either
  emits a confident sentence or emits the uncertainty formula, and the formula is keyed to the wrong thing
  (it says "don't know why", not "don't know who").

**Feature-based attribution is what makes R5 possible.** In R5 the emitted sentence had strong semantic
overlap with the question (adoption, family, love, acceptance) and belonged to a turn by *a different
speaker*, 17 sessions away. Semantic plausibility is one of the criteria Johnson et al. name — and it is the
one that is *anti-correlated* with correct attribution when two people discuss the same topic. A system
whose only criterion is topical similarity will be maximally wrong precisely in the conversations where a
source tag matters most.

## A2. Reality monitoring, external-source monitoring, and interpersonal source monitoring

Three nested distinctions, and RAVANA conflates all three.

**Reality monitoring** is the discrimination of externally perceived from internally generated
(self-generated) events — did I see it or did I imagine it (Johnson & Raye 1981, "Reality monitoring",
*Psychological Review* 88(1):67–85, doi:10.1037/0033-295X.88.1.67). Perceived events carry more perceptual
and contextual detail; imagined events carry more record of the cognitive operations that produced them.

**External source monitoring** is discrimination *among* external sources — which of two people said it,
which of two documents contained it. This is the one operational in a two-speaker dialogue.

**Interpersonal reality monitoring** is the applied case: judging whether *another person's* memory report
is of something they perceived or something they inferred. Johnson, Bush & Mitchell (1998, "Interpersonal
reality monitoring: Judging the sources of other people's memories", *Social Cognition* 16(2):199–224,
doi:10.1521/soco.1998.16.2.199) showed that observers make these judgements using the same feature criteria —
and are wrong in the same directions.

**Why this matters for a chat engine specifically.** A LoCoMo turn is not a report of perception; it is
mostly a *report of a mental state* ("I'm thrilled", "I want to help people", "I'm obsessed with those") or
a *report of a past event* ("Last Friday, I went to an LGBTQ+ counseling workshop"). The distinction that
governs whether the content may be re-used as a world fact is exactly the reality-monitoring distinction:
`I went to X` is an external-event report; `I want to help people` is an internal-state report. RAVANA
stores both identically and asserts both as facts, which is how "I'm a big fan of pottery - the creativity
and skill is awesome" becomes `Melanie is pottery creativity and skill` (R4) — an internal evaluation
promoted to a property.

## A3. The neural substrate: left lateral prefrontal cortex retrieves the source

Source retrieval is not a passive read-out; it is a **controlled, cue-specified retrieval operation**, and
the control is lateralised to the left.

- Dobbins, Foley, Schacter & Wagner (2002, "Executive control during episodic retrieval: multiple prefrontal
  processes subserve source memory", *Neuron* 35(5):989–996, doi:10.1016/S0896-6273(02)00858-9,
  PMID 12372291) dissociated two prefrontal contributions: a **right** anterior/ventrolateral response
  tracking the *demand to monitor* (present for item recognition regardless of source), and a **left**
  ventrolateral response tracking *source-specific* re-retrieval — i.e. the act of recovering the
  task-relevant, cue-specified attribute rather than the item.
- Dobbins, Simons & Schacter (2004, "fMRI evidence for separable and lateralized prefrontal memory
  monitoring processes", *Journal of Cognitive Neuroscience* 16(6):908–920,
  doi:10.1162/0898929041502751, PMID 15298779) confirmed the lateralised separation between general
  monitoring and the source-specifying operation.
- Mitchell & Johnson (2009, "Source monitoring 15 years later", *Psychological Bulletin* 135(4):638–677,
  doi:10.1037/a0015850, PMC2859897) synthesise the arc: **anterior prefrontal cortex performs the
  attribution/verification operation over content represented in posterior cortex** — content and tag are
  dissociable, and the tag operation is a distinct act of processing, not a field of the content record.
- The lesion evidence closes it: frontal-lobe patients show **source amnesia with intact item memory** —
  they know the fact and cannot say where it came from (Janowsky, Shimamura & Squire 1989, "Source memory
  impairment in patients with frontal lobe lesions", *Neuropsychologia* 27(8):1043–1056,
  doi:10.1016/0028-3932(89)90184-X, PMID 2797412). Reality-monitoring deficits in aging follow the same
  pattern of preserved content with degraded source (Mitchell & Johnson 2009, above).

**The transferable principle is "item memory and source memory are separable, and source is the harder,
more controlled one."** A system that stores item memory only will *not* degrade gracefully into "no
answer" — it will produce the item with whatever source is nearest to hand. That is R5 exactly, and it is
why the defect cannot be fixed by better retrieval scoring: scoring operates on item similarity, and item
similarity is blind to the dimension that is wrong.

## A4. Schema congruence is a generator of FALSE attribution

This is the part most often left out, and it is the direct explanation of R5.

Johnson (1997, "Source monitoring and memory distortion", *Philosophical Transactions of the Royal Society
B* 352(1362):1733–1745, doi:10.1098/rstb.1997.0156) states the mechanism: attribution runs on fast heuristic
processes plus slower deliberate checks that "retrieve additional supporting or disconfirming evidence" and
"evaluate plausibility and consistency given general knowledge, schemes, biases and goals." When the fast
path is used alone, **schema-consistent content is preferentially misattributed to the source the schema
predicts.** The better the content fits the expected speaker, the more likely it is to be credited to them.

Behavioural demonstrations, all showing that *plausibility is not provenance*:

- Johnson, Foley, Suengas & Raye (1988, "Phenomenal characteristics of memories for perceived and imagined
  autobiographical events", *Journal of Experimental Psychology: General* 117(4):371–376,
  doi:10.1037/0096-3445.117.4.371) — the feature profile differs by source, and the differences are graded,
  not categorical.
- Lindsay & Johnson (1989, "The eyewitness suggestibility effect and memory for source", *Memory &
  Cognition* 17(3):349–358, doi:10.3758/BF03198473) — suggestibility is substantially a **source**
  failure: subjects accept suggested content while often unable to say it came from the question rather
  than the event.
- Zaragoza & Lane (1994, "Source misattributions and the suggestibility of eyewitness memory", *JEP:
  Learning, Memory, and Cognition* 20(4):934–945, doi:10.1037/0278-7393.20.4.934) — source misattribution
  increases with the number of suggestible encounters, i.e. **with repeated topical exposure**, which is the
  same gradient that drives RAVANA to pick the most topically similar turn.
- Loftus, Miller & Burns (1978, "Semantic integration of verbal information into a visual memory", *JEP:
  Human Learning and Memory* 4(1):19–31, doi:10.1037/0278-7393.4.1.19) — the original demonstration that
  post-event verbal information is integrated into the memory itself, erasing the boundary between what was
  seen and what was said about it.

**The generative reading.** Confabulated attribution is not a failure of the memory system's machinery; it
is that machinery running with one criterion (congruence) instead of two (congruence *and* an
independent source check). Johnson's slower deliberate check is the second criterion. RAVANA has the first
and no second.

## A5. A fact ABOUT a person is not the person's own opinion: the attitude wrapper

R5 asks for `Melanie`'s mental state *about* `Caroline`'s act. Three distinct record types are in play and
they are not interchangeable:

1. **World fact**: `adoption_agency supports LGBTQ+ individuals` — asserted, has a truth value independent
   of who said it.
2. **Reported fact**: `Caroline chose agency A` — asserted by Caroline, about Caroline's own act.
3. **Propositional attitude**: `Melanie believes [Caroline is amazing]` — an *intensional* context. The
   embedded proposition is not asserted by the system, only attributed to Melanie. Substitution of
   co-referential terms inside the brackets can change truth value; asserting the embedded proposition
   commits the system to something Melanie may be wrong about.

The developmental evidence says this wrapper is a distinct representational format, not a decoration.
Leslie (1987, "Pretense and representation: The origins of 'theory of mind'", *Psychological Review*
94(4):412–426, doi:10.1037/0033-295X.94.4.412) proposed **decoupling**: a mental-state representation is a
three-place structure — *agent*, *attitude* ("pretend"/"believe"/"want"), *expression* — in which the
expression is quarantined from the world model. Perner (1991, *Understanding the Representational Mind*,
MIT Press; ISBN 0-262-16123-3 — **UNVERIFIED** ISBN) formalised the same as the **M-representation**, and
the point of both is explicit: without the wrapper, the child (or the engine) treats the content of a
belief as a fact about the world.

The neural correlate is the representation of *attitudes* specifically, dissociable from the representation
of the person or of the content. Saxe & Powell (2006, "It's the thought that counts: specific brain regions
for one component of theory of mind", *Psychological Science* 17(8):692–699,
doi:10.1111/j.1467-9280.2006.01768.x, PMID 16913952) found right temporoparietal junction responds to the
*content of a belief as held by an agent* even when the belief is false and the agent is a cartoon — the
attitude is the operative variable, not the person and not the proposition.

**Errors predicted by the wrapper account, and observed in RAVANA:**

| Error | Mechanism | Trace instance |
|---|---|---|
| Attitude dropped → embedded proposition asserted as world fact | decoupling failure | "I'm a big fan of pottery - the creativity and skill is awesome" → `Melanie is pottery creativity and skill` (R4) |
| Attitude re-attributed to the wrong agent | source confusion *inside* the wrapper | Caroline's s19 "For me, adoption is a way of giving back…" → `For Melanie, adoption is…` (R5) |
| Attitude's content replaced by the asker's frame | wrapper filled from the question's topic rather than the store | R5 in full: the store never says Melanie holds *that* view |
| Second-person attitude lost | "You'll be an awesome mom" is Melanie→Caroline; needs `about=Caroline`, `attitude=evaluative` | the actual answer to R5 sits in s2 and was not used |

## A6. Why `speaker` as a text prefix loses all of this — and what the tag must carry

RAVANA stores a turn as `Caroline: I chose them 'cause they help LGBTQ+ folks with adoption`. Three
irreversible losses happen at that moment:

1. **The prefix is a token, so re-centring overwrites it.** The generation template replaces first-person
   pronouns with a name drawn from the question, not from the record. `speaker` is therefore not an
   immutable field — it is *text that the template may rewrite*. R5 is the proof: a sentence whose true
   `asserted_by` was Caroline was emitted under Melanie's name, and nothing in the pipeline could object.
2. **The prefix carries no attitude.** `Caroline: X` is a single relation (uttered-by). It cannot express
   *asserted / reported / opined / desired / hypothesized / wondered*, so the system cannot know that
   `I want to help people` must not become `Caroline helps people`, or that `I'm obsessed with those` is not
   a property.
3. **The prefix cannot separate `asserted_by` from `about`.** In two-party dialogue those are different
   almost half the time: `Melanie: You'll be an awesome mom!` has `asserted_by=Melanie`,
   `about=Caroline`. A prefix has one slot and the two facts compete for it. Every second-person turn in
   the corpus is therefore a coin flip, and every question of the form "what does X think about Y" is
   unanswerable by construction.

A source tag that survives re-centring must carry, per record:

| Field | Why it cannot be derived later | Brain evidence |
|---|---|---|
| `asserted_by` (participant id, immutable) | the only field that can veto a re-centring | JHL 1993; Mitchell & Johnson 2009 |
| `about` (participant/entity id, or `world`) | separates "Melanie's view" from "Caroline's act"; second-person turns need it | Leslie 1987; Saxe & Powell 2006 |
| `attribution_kind` ∈ {asserted, reported, opined, desired, hypothesized, wondered} | decides whether the content may be asserted at all | JHL 1993 (criteria); Perner 1991 (M-representation) |
| `evidence_class` ∈ {spoken, image_caption, session_summary, narrator} | a caption is a different source class and must never answer a question | Johnson & Raye 1981 (source classes); JHL 1993 |
| `polarity` / `modality` | "I don't have kids" must not become `has kids`; already flagged as missing in `BRAIN_ATTRIBUTE_BINDING.md` | Johnson 1997 |
| `quoted` (bool) | a title or quotation must not fill a predicate or a claim slot | JHL 1993 |
| `span`, `session_id`, `turn_id`, `date` | the provenance that makes a composed claim checkable | Mitchell & Johnson 2009 (content/tag dissociation) |

The single-sentence version: **`speaker` is not metadata, it is a participant in the record; and a record
needs two participants — who asserted it, and who it is about — plus a stated attitude.** Everything in
Part A reduces to that.

---

# PART B — ANSWERING WHY QUESTIONS FROM MEMORY

## B1. The situation model has a causation and an intentionality dimension

Comprehension does not store sentences; it builds an integrated model of *who did what, where, when, and
why*, and memory probes are answered from that model (Zwaan & Radvansky 1998, "Situation models in language
comprehension and memory", *Psychological Bulletin* 123(2):162–185, doi:10.1037/0033-2909.123.2.162). The
model is indexed on five dimensions — **space, time, causation, protagonist, intentionality** — and it is
*updated* at dimension shifts, which is why the current protagonist is a standing slot rather than a
per-sentence field.

The relevant point for RAVANA is arithmetic. RAVANA indexes on **two** of the five: protagonist (weakly,
via the speaker prefix) and lexical content. It has no time axis (the `date` field exists but does not
participate in retrieval), no space axis, and **neither the causation nor the intentionality dimension at
all**. A why-question is a probe on exactly the two dimensions that are absent. It is not a retrieval
scoring problem; the requested coordinate does not exist in the space being searched. That is why the
failure is uniform across R1–R4 rather than noisy: the engine is not ranking wrong, it is answering from a
2-D projection of a 5-D model.

The distinction between the causation and intentionality dimensions also tells you which *kind* of why is
being asked, and the two have different answers:

- **Causal why** (R1: why this agency?) → an antecedent condition in the world: the agency's inclusivity,
  the help it gives LGBTQ+ people.
- **Intentional why** (R4: why those colours?) → a goal in the agent's mind: "to catch the eye and make
  people smile". A goal is not a cause; it does not precede the act in the world, it is the act's purpose.
- **Function why** (R3: why are flowers important to you?) → the role the object plays in the agent's
  evaluative scheme: they remind her to appreciate small moments; they were her wedding decor.

Three different answer shapes. RAVANA produces one: a property triple. That mismatch is visible in R3,
where the engine answered `Melanie is important` — it converted a function-why into a copula fact because
the only frame it has is a copula.

## B2. Event structure is a goal hierarchy, not a flat action list

Events are represented partonomically — coarse events contain finer ones — and the hierarchy is organised
around **goals** (Zacks & Tversky 2001, "Event structure in perception and conception", *Psychological
Bulletin* 127(1):3–21, doi:10.1037/0033-2909.127.1.3, PMID 11271755). Observers segment behaviour at
multiple timescales, and the segmentation they produce is not arbitrary: the boundaries align with the
completion of sub-goals (Kurby & Zacks 2008, *Trends in Cognitive Sciences* 12(2):72–79,
doi:10.1016/j.tics.2007.11.002; Zacks 2020, "Event perception and memory", *Annual Review of Psychology*
71:165–191, doi:10.1146/annurev-psych-010419-051101, PMID 31905113).

The direct experimental demonstration that goals organise *memory* is Lichtenstein & Brewer (1980, "Memory
for goal-directed events", *Cognitive Psychology* 12(3):412–445, doi:10.1016/0010-0285(80)90015-8): in
goal-directed action sequences, **the superordinate goal and its outcome are remembered better than the
intermediate actions that implement them.** The goal is not an inference performed at recall; it is the
spine of the representation at encoding, and the actions hang off it.

**Applied.** R4's reason ("I made something to catch the eye and make people smile") *is* the superordinate
goal of the pottery act. In a goal-hierarchy representation it is the top node of the same event that
contains `made the bowl`. It is not a neighbouring fact that must be found by similarity; it is the parent.
RAVANA stores it as a separate sentence with no edge to the act, so recovering it requires a similarity
match on `pottery`/`colours`, and the similarity match finds `I'm a big fan of pottery - the creativity and
skill is awesome` instead, because that sentence has more content words in common with the question.

This is the structural reason better scoring cannot fix R3/R4: **the correct answer and the wrong answer are
both topically similar, and the difference between them is graph position, not lexical overlap.**

## B3. Causal links are built at encoding, which is why "why" is answerable later

The narrative-comprehension literature establishes that causal relations are computed **during** reading,
not reconstructed at test.

- Trabasso & van den Broek (1985, "Causal thinking and the representation of narrative events", *Journal of
  Memory and Language* 24(5):612–630, doi:10.1016/0749-596X(85)90049-0) showed that narrative
  representations are causal networks: statements are connected by necessary and sufficient causal
  relations, the *causal chain* (the path from opening to outcome) is what readers judge central, and
  importance ratings, recall probability and summarisation all track causal centrality rather than
  serial position or vividness.
- Graesser, Singer & Trabasso (1994, "Constructing inferences during narrative text comprehension",
  *Psychological Review* 101(3):371–395, doi:10.1037/0033-295X.101.3.371) specify when inference happens
  **on-line**: causal-antecedent inferences (what made this happen) and superordinate-goal inferences are
  generated as the text is read, subject to the "search after meaning" and coherence conditions. The
  reader does not wait to be asked why.
- Singer, Halldorson, Lear & Andrusiak (1992, "Validation of causal bridging inferences in discourse
  understanding", *Journal of Memory and Language* 31(4):507–524, doi:10.1016/0749-596X(92)90026-T) showed
  the causal bridge is *validated* at encoding — readers check whether the proposed cause actually explains
  the consequence, which is why a plausible-but-non-explanatory bridge slows comprehension.

**The consequence is the central design claim of this brief.** Because the link is built at encoding, "why"
questions are answerable from memory by **traversing a stored edge**. When the link was *not* built at
encoding (because the text did not state it, or the encoder did not mark it), the why-question is answered
by *constructing* an answer at retrieval — and the constructive machinery produces a plausible cause, not
the actual one (§B6). There is no third option. An engine either stored the reason or it is guessing.

RAVANA is in the guessing branch for every why-question, which is why the template correctly says
`don't know why that happens` and then — the real defect — **appends a fact anyway**, converting a
legitimate abstention into a wrong assertion:

```
don't know why that happens to caroline choose — what i do know: Caroline pass adoption agency interviews last friday.
```

The first clause is honest. The second clause is the confabulation: it supplies *a* nearby fact in the
grammatical position of a cause. A human who cannot remember why says only the first clause.

## B4. Intentions are part of the perceptual symbol, not a separate inference

Barsalou's account holds that conceptual knowledge is represented as **perceptual symbols** — partial
re-enactments of the sensory, motor and introspective states that were active during experience — organised
into **frames** with attribute-value structure and simulated on demand (Barsalou 1999, "Perceptual symbol
systems", *Behavioral and Brain Sciences* 22(4):577–609, discussion 610–660,
doi:10.1017/S0140525X99002149, PMID 11301525; Barsalou 2008, "Grounded cognition", *Annual Review of
Psychology* 59:617–645, doi:10.1146/annurev.psych.59.103006.093639).

Two things follow that matter here:

1. **Introspective states are perceptual symbols too.** The agent's own goal, effort and affective response
   are part of the simulation of the event, not a separate proposition about it. This is why "I wanted to
   catch the eye" is remembered as part of the pottery-making episode rather than as an addendum to it.
2. **Frames have slots for the goal.** A frame for an action type carries the goal as an attribute, so
   `make (agent, object, goal)` is one structure. RAVANA's frame is `(agent, predicate, object)` — the goal
   slot has been dropped, and with it the only place a reason could live.

The `BRAIN_ATTRIBUTE_BINDING.md` schema already has `predicate: VerbFrame(name, lemma, alternation)`. The
gap is narrow and specific: the verb frame needs a `goal` field, and the record needs an edge to it.

## B5. Reconstructing another person's motive is medial prefrontal work

When the reason was *not* stated, humans do not abstain — they infer the motive. That inference is a
distinct system with a distinct substrate.

Amodio & Frith (2006, "Meeting of minds: the medial frontal cortex and social cognition", *Nature Reviews
Neuroscience* 7(4):268–277, doi:10.1038/nrn1884, PMID 16552413) place mental-state attribution in medial
prefrontal cortex together with posterior cingulate, temporoparietal junction and superior temporal sulcus,
and — the load-bearing claim — argue that mPFC's function is **decoupling**: representing another person's
mental state as a state, separate from the actual state of the world, so that the two can diverge.

Frith & Frith (2012, "Mechanisms of social cognition", *Annual Review of Psychology* 63:287–313,
doi:10.1146/annurev-psych-120710-100449, PMID 21838544) split this into two systems: an **implicit,
automatic** mentalizing that runs continuously and cheaply, and a **deliberate, controlled** system in
anterior/mid mPFC recruited when the automatic inference is insufficient — when the person's behaviour does
not fit the situation, or when an explicit judgement is demanded. That is exactly the "why did she do that?"
case: the act is known, the motive is not, so the controlled system runs a simulation of the person's
beliefs and desires and outputs a candidate motive.

Saxe & Powell (2006, above) localise the belief-content component to right TPJ; the mPFC component is the
*attitude toward a person's disposition* — precisely what R5 asks for and what `For Melanie, adoption is a
way of giving back` is not.

Narrative supplies the same machinery from fiction. Mar & Oatley (2008, "The function of fiction is the
abstraction and simulation of social experience", *Perspectives on Psychological Science* 3(3):173–192,
doi:10.1111/j.1745-6924.2008.00073.x) argue that stories are a technology for exercising the simulation of
others' mental lives, and Oatley (2016, "Fiction: Simulation of social worlds", *Trends in Cognitive
Sciences* 20(8):618–628, doi:10.1016/j.tics.2016.06.002, PMID 27449184) generalises it: readers run
simulations of characters' intentions from sparse cues.

**The design lesson is a distinction RAVANA currently cannot make:** an *inferred* motive and a *stated*
motive are different objects. The brain has both, but it tags the first as inference — which is why people
say "she must have wanted to…" rather than "she wanted to…". RAVANA has neither, so it can only produce
either a stated fact in the wrong position (R1–R4) or a substitution (§B6). Any no-LLM inference layer must
carry `reason_source ∈ {stated, inferred}` or it will launder its own guesses into reported fact.

## B6. When the reason was never encoded, people confabulate a plausible one

This is the best-documented failure in the whole area, and the reason is not stupidity — it is that the
machinery which produces a reason is the same machinery that would produce a correct one.

- **Nisbett & Wilson (1977), "Telling more than we can know: Verbal reports on mental processes",
  *Psychological Review* 84(3):231–259, doi:10.1037/0033-295X.84.3.231.** People have no direct
  introspective access to the higher-order processes that generate their own responses; when asked why,
  they report a *theory* about what plausibly caused the response, applying the same causal rules an
  outside observer would. The reported reason is a confabulation that is usually right and sometimes
  systematically wrong — and it is delivered with full confidence.
- **Gazzaniga (2000), "Cerebral specialization and interhemispheric communication: does the corpus callosum
  enable the human condition?", *Brain* 123(7):1293–1326, doi:10.1093/brain/123.7.1293.** The
  **left-hemisphere interpreter**: after behaviour is produced by a system with no access to the
  explanation, the left hemisphere constructs a coherent narrative of why. Split-brain patients produce
  confident, fluent, false reasons for actions they did not choose.
- **Johansson, Hall, Sikström & Olsson (2005), "Failure to detect mismatches between intention and outcome
  in a simple decision task", *Science* 310(5745):116–119, doi:10.1126/science.1111709.** Choice blindness:
  subjects justify a choice they did not make, at length, without noticing. The justification is generated
  for the option in front of them, not retrieved for the option they picked.
- **Schacter (2012), "Adaptive constructive processes and the future of memory", *American Psychologist*
  67(8):603–613, doi:10.1037/a0029869, PMID 23163437.** Constructive memory recombines stored elements to
  simulate possible episodes; the same recombination that supports planning and imagination produces false
  memory and confabulation. **The errors are the price of the flexibility, not a separate bug.**
- **Turner, Cipolotti, Yousry & Shallice (2008), "Confabulation: damage to a specific inferior medial
  prefrontal system", *Cortex* 44(6):637–648, doi:10.1016/j.cortex.2007.01.002, PMID 18472034.** Lesion
  analysis localises confabulation to inferior medial PFC, and the interpretation is a **strategic-retrieval**
  one: memories are retrieved by cue-driven search and then *verified*; the verification/monitoring stage is
  what fails, so plausible retrieved material is emitted as if it answered the question. This is the
  cleanest brain-level statement of RAVANA's defect: **retrieval works, verification is absent.**
- **Lombrozo (2006), "The structure and function of explanations", *Trends in Cognitive Sciences*
  10(10):464–470, doi:10.1016/j.tics.2006.08.004, PMID 16942895.** Explanations are selected for their
  *value to the explainer* — simplicity, generality, coherence with prior belief — not for their truth. A
  good explanation is one that is easy to hold, which is exactly why a plausible cause beats an accurate
  one when both are available and only one is checkable.
- **Kelemen (1999), "Why are rocks pointy? Children's preference for teleological explanations of the
  natural world", *Developmental Psychology* 35(5):1252–1261** — **UNVERIFIED** page range;
  doi:10.1037/0012-1649.35.5.1252 — the default mode for why-questions is *purpose*, and it is suppressed
  only by specific learning. A why-answering engine that defaults to purpose will be fluent and often wrong
  on causal (non-purpose) questions, which is the R1/R3 distinction again.

**Synthesis for R1–R4.** RAVANA's `don't know why … what i do know: X` is a *better-than-human* first clause
and a *worse-than-human* second clause. It abstains correctly, then breaks the abstention by filling the
cause position with a retrieved fact. Nisbett & Wilson's subjects at least generated a cause that was
*about* the effect; RAVANA emits a fact that is merely nearby. The fix is not to generate better causes —
it is to make the abstention complete.

## B7. What a reason-searching engine must have at ENCODING time

Everything above converges on one claim: **the reason must be captured when the turn is read, because a
reason that was never linked at encoding cannot be recovered by retrieval — only invented.**

Required at ingest, per event record:

1. **A reason slot on the act.** `reason_for: event_id` on the cause/goal clause, and the inverse edge on
   the act. Without the edge there is no traversal, and R1–R4 reduce to similarity search.
2. **The cause marker, stored verbatim.** The surface cue that licensed the link:
   `because`, `'cause`, `since`, `so`, `so that`, `that's why`, `in order to`, `wanted to`, `to <VP>`,
   `made me`, `helped me`, `led me to`, `the reason is`. The marker is evidence, not decoration: it is what
   distinguishes a cause clause from a juxtaposed clause. R1's `'cause` and R4's `so` are both present and
   both unrecorded.
3. **The reason type.** `cause` (antecedent condition — R1), `purpose` (goal of the act — R4),
   `function` (role of an object in the agent's scheme — R3), `enabler` (precondition), `motive`
   (internal state driving the act — R2). Zwaan & Radvansky's causation/intentionality split plus
   Lichtenstein & Brewer's goal hierarchy supply the taxonomy; the answer shape differs per type, so the
   type must be known before the answer is built.
4. **The agent whose reason it is.** A reason can belong to the speaker, to the addressee, or to a third
   party. `reason_of: participant_id`. R3's failure is partly this: the engine took `flowers` as the
   subject of importance and had no way to say the reason belongs to *Melanie's* evaluative scheme.
5. **The adjacency-pair link.** R4's reason is in the *answer* turn to a why-question in the *previous*
   turn. Two records, one reason. Ingest must carry `answers_turn: turn_id` when a turn follows a question
   with substantive overlap, or R4 is unreachable no matter how good the retrieval is.
6. **`reason_source ∈ {stated, inferred}`** (§B5). No inferred reason may be emitted as reported fact.

## B8. What it must NOT do

Four prohibitions, each tied to a measured row:

1. **Never present a retrieved fact as a cause.** The `what i do know:` clause is this defect in its
   current form (R1, R3, R4). If no `reason_for` edge is found, the answer is the abstention and nothing
   else. Brain basis: Turner et al. 2008 — the failure mode is unverified plausible material emitted as an
   answer; Schacter 2012 — construction without a verification gate is confabulation.
2. **Never let a non-answer evidence class enter an answer position.** R2's `a family posing for a picture
   in a yard` is an image caption. A caption is a *description of an image*, not a claim about a
   participant, and must be filtered by `evidence_class` before composition. Brain basis: Johnson & Raye
   1981 / JHL 1993 — reality monitoring is discrimination by source class, and a caption is a different
   class from speech.
3. **Never re-attribute a first-person sentence to a different participant.** The re-centring template may
   apply only when `record.asserted_by == question.participant`. Otherwise the record must be emitted as a
   relay ("Caroline said …"), which is a *correct* answer shape and would have scored R5 partially rather
   than substituting a wrong claim. Brain basis: JHL 1993 (source criteria); Mitchell & Johnson 2009
   (attribution is a distinct operation over content).
4. **Never answer a why-question with a property copula.** `Melanie is important` (R3) and `Melanie is
   pottery creativity and skill` (R4) are type errors: the question asks for a cause/purpose/function and
   the answer is an attribute assertion. A type check on the expected answer shape — the machinery
   `RESEARCH_DISCOURSE_RECALL_20261220.md` §2.6 already proposes for purpose construction — must gate this.

---

# PART C — WHAT THIS IMPLIES FOR A NO-LLM ENGINE

## C1. Ingest-time fields

Two additions to the `EventRecord` already specified in `BRAIN_ATTRIBUTE_BINDING.md` §6 — nothing there is
removed. The first block replaces `source: {speaker, attribution, evidence_span}` with a two-participant tag;
the second is the reason/goal structure that Part B requires.

```
SourceTag {
  asserted_by:    ParticipantId        # immutable; the re-centring gate
  about:          ParticipantId | EntityId | WORLD   # who/what the content is about
  attribution_kind: asserted | reported | opined | desired | hypothesized | wondered
  evidence_class:   spoken | image_caption | session_summary | narrator
  quoted:         bool
  polarity:       positive | negative            # negation / denial
  modality:       actual | possible | counterfactual | habitual
  span, session_id, turn_id, date
}
```

```
ReasonLink {
  reason_of:     ParticipantId        # whose reason this is (not always the speaker)
  reason_for:    EventId              # the act being explained — the edge that makes why answerable
  reason_type:   cause | purpose | function | enabler | motive
  cause_marker:  "because" | "'cause" | "since" | "so" | "so that" | "in order to"
               | "wanted to" | "to<VP>" | "that's why" | "made me" | "led me to" | null
  reason_clause: SurfaceValue         # the filler, stored as a unit
  reason_source: stated | inferred    # inferred never emitted as reported fact
  answers_turn:  TurnId | null        # for reasons delivered in the second half of an adjacency pair
}
```

Populating these without an LLM is a closed-class problem, which is why it is tractable:

| Field | Deterministic rule |
|---|---|
| `asserted_by` | the `Name:` prefix, resolved once into a `ParticipantId` and never rewritten |
| `about` | `you`/`your` in a turn by X addressed to Y → `about=Y`; `I`/`my`/`me` → `about=asserted_by`; third-person name → that `EntityRef`; a bare topic noun → `WORLD` |
| `attribution_kind` | reporting verbs (`said`, `told`, `mentioned`) → `reported`; cognition verbs (`think`, `believe`, `feel`, `hope`) → `opined`; volition (`want`, `hope to`, `plan to`, `wish`) → `desired`; `maybe`/`might`/`probably` → `hypothesized`; `wonder`/`not sure` → `wondered`; otherwise `asserted` |
| `evidence_class` | `blip_caption` present on the turn → `image_caption`; a summary turn → `session_summary`; else `spoken` |
| `reason_type` | `because`/`'cause`/`since` + a state or event → `cause`; `wanted to`/`so that`/`in order to`/`to<VP>` → `purpose`; `<X> is important to me` / `means <Y> to me` → `function`; `so I could` / `helped me` → `enabler`; `<feeling> made me` → `motive` |
| `reason_for` | the nearest preceding verb-phrase in the same turn whose agent is `reason_of`; failing that, the act named in the preceding question turn (`answers_turn`) |

## C2. The why-question retrieval rule

A why-question is a **typed probe for an edge**, not a similarity query. The rule, in full:

```
answer_why(q):
  (actor, act) = parse_why(q)            # why | what motivated X to VP | X's reason for VP
                                          # | what made X VP | what led X to VP | how come
  Q = reason_type_from_q(q)              # "why … important to" -> function; "why … choose/decide" -> purpose|cause
                                          # "what motivated" -> motive; default -> cause

  cands = records where reason_of == actor
  cands = [c for c in cands if pass_cause_test(c)]        # <<< the gate
  cands = [c for c in cands if c.attribution_kind in {asserted, reported, opined, desired}]

  rank by:  c.reason_for.act_lemma == act          (3)
          + c.turn_id == act_turn_id               (3)   # same turn: R1, R3
          + c.answers_turn is not null             (2)   # adjacency pair: R4
          + c.reason_type == Q                     (2)
          + c.session_id == act_session_id         (1)   # never sufficient alone
          + recency                                (0.5) # tiebreak only

  if cands == []:  return ABSTAIN(reason="actor never stated why")
  return compose(cands[0])               # shape by reason_type, clause verbatim

pass_cause_test(c):
  return (c.cause_marker is not null)
      or (c.reason_type in {purpose, function, motive} and has_goal_predicate(c.reason_clause))
```

`pass_cause_test` is the whole fix for R1–R4. It is a **one-bit predicate**: either a cause marker was
recorded or a goal predicate is present. Without it, the engine's own uncertainty formula is the honest
answer and must be emitted **alone**.

Note the two ranking terms that carry most of the weight and cost nothing:

- **same-turn (weight 3).** R1, R2, R3 all have the reason in the *same turn* as the act. Any same-turn
  cause clause should outrank a cross-session topical match by a wide margin. RAVANA currently picks s19
  over s2 for R1 — 17 sessions and zero cause markers versus the correct turn, which had a cause marker and
  the act's own verb. A single `cause_marker is not null` filter inverts that ranking with no tuning.
- **adjacency pair (weight 2).** R4 is unreachable without it: the reason lives in the answer turn to
  Caroline's why-question. Both turns are already in the store; the edge between them is not.

**Answer shape follows `reason_type`,** and this is where R3 and R4 stop being copulas:

| `reason_type` | Answer shape | R |
|---|---|---|
| `cause` | `because <clause>` | R1 |
| `purpose` | `<actor> wanted to <clause>` / `to <VP>` | R4 |
| `motive` | `<actor> … because <clause>` | R2 |
| `function` | `<object> <clause>` framed as the actor's scheme (`remind her to …`) | R3 |

## C3. The attribution filter replacing "speaker as text prefix"

Five gates, applied in order, before any composed claim is emitted. This is the mechanical substitute for
Johnson's "slower deliberate check" and it is what makes the project's existing rule — *a composed claim
with unprovenanced links must never be emitted* — enforceable rather than aspirational.

```
G1 asserted_by is authoritative.
   A record's participant may be re-centred ONLY IF record.asserted_by == q.subject.
   Otherwise the record is emitted with its real speaker attached (relay form).
   -> vetoes R5 (Caroline's s19 sentence under Melanie's name).

G2 about-ness is checked separately from asserted_by.
   If record.about == q.subject and record.asserted_by != q.subject,
   the answer is a RELAY: "<asserted_by> said <clause, second person resolved to q.subject>".
   -> recovers R5 from the actual s2 turn ("You'll be an awesome mom").

G3 attribution_kind must be admissible for the question type.
   "what does X think/feel about Y"  -> require opined|desired|wondered, about == Y
   "what did X do/say"               -> require asserted|reported
   "why"                             -> require a ReasonLink (C2)
   else                              -> ABSTAIN
   -> stops an asserted world-fact being served as somebody's opinion and vice versa.

G4 evidence_class must be spoken for any answer position.
   image_caption / session_summary are admissible only for
   "what is in the picture" / "summarise" question shapes.
   -> vetoes R2's "a family posing for a picture in a yard".

G5 every emitted clause carries its (session_id, turn_id, span).
   A composed claim whose links do not all resolve to stored spans is not emitted.
```

The gate ordering matters: **G1 before G2**, because the failure mode is not "no source" but "confident
wrong source". A system that checks `about` first and `asserted_by` second will happily relay a sentence
that was never said by the person it names.

## C4. Recommendation → brain evidence → measured failure removed

| # | Recommendation | Brain evidence | Failure removed |
|---|---|---|---|
| 1 | `SourceTag` with `asserted_by` immutable and re-centring gated on it (G1) | JHL 1993; Mitchell & Johnson 2009; Janowsky et al. 1989 | **R5** — Caroline's sentence emitted as Melanie's view |
| 2 | `about` as a second participant field, relay form for second-person turns (G2) | Leslie 1987 (decoupling); Saxe & Powell 2006; Amodio & Frith 2006 | **R5** recovered from s2; every "what does X think about Y" question becomes answerable |
| 3 | `attribution_kind` ∈ {asserted, reported, opined, desired, hypothesized, wondered} (G3) | Perner 1991 (M-representation); Johnson & Raye 1981 | R4's `I'm a big fan of pottery` no longer becomes a property; opined/desired no longer asserted as world fact |
| 4 | `evidence_class` on every record, captions barred from answer positions (G4) | Johnson & Raye 1981; JHL 1993 (source classes) | **R2** — caption surrogate emitted as answer |
| 5 | `ReasonLink` with `reason_for` edge, `cause_marker`, `reason_type` | Zwaan & Radvansky 1998 (causation/intentionality); Trabasso & van den Broek 1985; Graesser et al. 1994; Lichtenstein & Brewer 1980 | **R1, R2, R3** — reasons already stated in-turn, never linked |
| 6 | `pass_cause_test` gate on the why path; abstain with **no appended fact** | Turner et al. 2008 (verification stage); Schacter 2012; Nisbett & Wilson 1977 | **R1, R3, R4** — the `what i do know:` confabulation |
| 7 | `answers_turn` adjacency-pair edge | Graesser et al. 1994 (on-line causal inference); Graesser & Franklin 1990 (QUEST: why-answers are sought in the causal structure of the question's referent) | **R4** — reason in the answer turn to a why-question |
| 8 | Answer shape keyed to `reason_type`, copula barred for why | Zwaan & Radvansky 1998; Lombrozo 2006 (explanation type governs form) | R3 `Melanie is important`; R4 `pottery creativity and skill` |
| 9 | `reason_source ∈ {stated, inferred}`; inferred reasons hedged and never composed into fact | Frith & Frith 2012 (explicit vs implicit mentalizing); Gazzaniga 2000 (interpreter) | prevents a future inference layer from re-introducing the same defect with better grammar |

Recommendation 6 is the cheapest and should be shipped first: it removes three wrong answers without adding
a single new extraction, by deleting a clause. Recommendations 1, 4 and 6 together are the minimal set —
they touch no ranking and add no vocabulary.

---

## D. Falsifiers

Each is measurable against the existing trace, without a full benchmark rerun.

| Claim | Falsified if |
|---|---|
| The reason is present in the store for R1–R4 | a substring search for the gold's content words over the ingested turns of that dialogue finds nothing (already checked: all four present, three in the same turn as the act) |
| `cause_marker is not null` inverts the R1 ranking | adding only that filter leaves s19 above s2 for R1 |
| The `what i do know:` tail contributes nothing but wrong assertions | stripping it moves exact down on the why subset (measured analogue: stripping the `sources disagree` tail moved exact 0.0974 → 0.0909, i.e. the tail is cosmetic noise — `PARTICIPANT_RECALL.md` §1) |
| `asserted_by` gating is what fixes R5 | gating only `about` (relaying whatever record mentions Caroline) produces a different wrong answer rather than s2's sentence |
| Captions are a distinct, removable class | a caption-only filter changes no non-caption answer on the 154 cases |
| The why path generalises beyond these 5 | the gates fire on fewer than half of the 282 cat-1 multi-hop golds (they should not be expected to; cat-1 is composition, `PARTICIPANT_RECALL.md` §4d) |

A concrete pre-registration: apply G1+G4+`pass_cause_test` only; expect the 5 measured why/motive cases to
move from 0/5 to **at least 2/5 exact** (R1 and R4 quote the gold's content nearly verbatim; R3's gold is a
paraphrase and may not clear an exact-substring grader), and expect **no change** outside the why/motive
subset except where a caption was previously emitted. If exact drops anywhere else, the gates are firing too
broadly and should be narrowed to question shapes with a cause cue.

## E. Limits and contested evidence

- **The two-participant tag is a modelling commitment, not a finding.** Source monitoring theory says
  attribution is computed from features; it does not say a record should carry two participant slots. That
  step is justified by the *engineering* requirement (a re-centring template must be vetoable) and by the
  intensionality of propositional attitudes (Leslie, Perner), not by the source-monitoring literature alone.
- **`about` is genuinely hard for a no-LLM encoder.** Second-person turns are easy (`you` → addressee).
  Third-person and topic-level `about` are not: "Adoption is complicated" has `about=WORLD` with a topic
  field. The schema should allow `about=WORLD, topic=<EntityRef>` rather than forcing a participant.
- **The reason taxonomy is a design choice.** `cause`/`purpose`/`function`/`enabler`/`motive` maps onto
  Zwaan & Radvansky's two dimensions plus the teleology literature, but the boundaries are not sharp in
  either the psychology or the corpus. R2 ("what motivated Caroline") could legitimately be `motive` or
  `cause`; the answer shape is the same either way, so the cost of a mis-typed reason is low.
- **Turner et al.'s strategic-retrieval account of confabulation is one of several.** Competing accounts
  (temporal-context / reality-filter, motivational) are not settled; the part used here — that a
  verification stage exists and its failure yields plausible emitted content — is common to them and is
  what the design leans on. **UNVERIFIED:** no single consensus statement of the mechanism.
- **The brain has no `behavior` for "abstain with no content".** Humans almost always emit *something*
  (Nisbett & Wilson). RAVANA's rule that it must abstain cleanly is therefore a *stricter-than-human*
  engineering constraint adopted because the benchmark grades exact match and because the project's
  provenance rule forbids unprovenanced composed claims. This is a deliberate divergence and should be
  recorded as such, not presented as brain-faithful.
- **`Kelemen 1999` page range unverified** (marked in §B6). The claim used — a default teleological stance
  for why-questions — is well established; the exact page numbers are not confirmed here.
- **`Perner 1991` ISBN not independently confirmed**; the DOI (10.7551/mitpress/6988.001.0001) resolves.

## F. References

1. Amodio, D. M., & Frith, C. D. (2006). Meeting of minds: the medial frontal cortex and social cognition. *Nature Reviews Neuroscience*, 7(4), 268–277. doi:10.1038/nrn1884. PMID 16552413.
2. Barsalou, L. W. (1999). Perceptual symbol systems. *Behavioral and Brain Sciences*, 22(4), 577–609 (disc. 610–660). doi:10.1017/S0140525X99002149. PMID 11301525.
3. Barsalou, L. W. (2008). Grounded cognition. *Annual Review of Psychology*, 59, 617–645. doi:10.1146/annurev.psych.59.103006.093639.
4. Dobbins, I. G., Foley, H., Schacter, D. L., & Wagner, A. D. (2002). Executive control during episodic retrieval: multiple prefrontal processes subserve source memory. *Neuron*, 35(5), 989–996. doi:10.1016/S0896-6273(02)00858-9. PMID 12372291.
5. Dobbins, I. G., Simons, J. S., & Schacter, D. L. (2004). fMRI evidence for separable and lateralized prefrontal memory monitoring processes. *Journal of Cognitive Neuroscience*, 16(6), 908–920. doi:10.1162/0898929041502751. PMID 15298779.
6. Frith, C. D., & Frith, U. (2012). Mechanisms of social cognition. *Annual Review of Psychology*, 63, 287–313. doi:10.1146/annurev-psych-120710-100449. PMID 21838544.
7. Gazzaniga, M. S. (2000). Cerebral specialization and interhemispheric communication: does the corpus callosum enable the human condition? *Brain*, 123(7), 1293–1326. doi:10.1093/brain/123.7.1293.
8. Graesser, A. C., & Franklin, S. P. (1990). QUEST: A cognitive model of question answering. *Discourse Processes*, 13(3), 279–303. doi:10.1080/01638539009544760.
9. Graesser, A. C., Singer, M., & Trabasso, T. (1994). Constructing inferences during narrative text comprehension. *Psychological Review*, 101(3), 371–395. doi:10.1037/0033-295X.101.3.371.
10. Janowsky, J. S., Shimamura, A. P., & Squire, L. R. (1989). Source memory impairment in patients with frontal lobe lesions. *Neuropsychologia*, 27(8), 1043–1056. doi:10.1016/0028-3932(89)90184-X. PMID 2797412.
11. Johansson, P., Hall, L., Sikström, S., & Olsson, A. (2005). Failure to detect mismatches between intention and outcome in a simple decision task. *Science*, 310(5745), 116–119. doi:10.1126/science.1111709.
12. Johnson, M. K. (1997). Source monitoring and memory distortion. *Philosophical Transactions of the Royal Society B*, 352(1362), 1733–1745. doi:10.1098/rstb.1997.0156.
13. Johnson, M. K., Bush, J. G., & Mitchell, K. J. (1998). Interpersonal reality monitoring: Judging the sources of other people's memories. *Social Cognition*, 16(2), 199–224. doi:10.1521/soco.1998.16.2.199.
14. Johnson, M. K., Foley, M. A., Suengas, A. G., & Raye, C. L. (1988). Phenomenal characteristics of memories for perceived and imagined autobiographical events. *Journal of Experimental Psychology: General*, 117(4), 371–376. https://psycnet.apa.org/record/1989-14448-001 [DOI string **UNVERIFIED**]
15. Johnson, M. K., Hashtroudi, S., & Lindsay, D. S. (1993). Source monitoring. *Psychological Bulletin*, 114(1), 3–28. doi:10.1037/0033-2909.114.1.3. PMID 8346328.
16. Johnson, M. K., & Raye, C. L. (1981). Reality monitoring. *Psychological Review*, 88(1), 67–85. doi:10.1037/0033-295X.88.1.67.
17. Kelemen, D. (1999). Why are rocks pointy? Children's preference for teleological explanations of the natural world. *Developmental Psychology*, 35(5), 1252–1261. doi:10.1037/0012-1649.35.5.1252. [page range **UNVERIFIED**]
18. Kurby, C. A., & Zacks, J. M. (2008). Segmentation in the perception and memory of events. *Trends in Cognitive Sciences*, 12(2), 72–79. doi:10.1016/j.tics.2007.11.002.
19. Leslie, A. M. (1987). Pretense and representation: The origins of "theory of mind". *Psychological Review*, 94(4), 412–426. doi:10.1037/0033-295X.94.4.412.
20. Lichtenstein, E. H., & Brewer, W. F. (1980). Memory for goal-directed events. *Cognitive Psychology*, 12(3), 412–445. doi:10.1016/0010-0285(80)90015-8.
21. Lindsay, D. S., & Johnson, M. K. (1989). The eyewitness suggestibility effect and memory for source. *Memory & Cognition*, 17(3), 349–358. doi:10.3758/BF03198473.
22. Loftus, E. F., Miller, D. G., & Burns, H. J. (1978). Semantic integration of verbal information into a visual memory. *Journal of Experimental Psychology: Human Learning and Memory*, 4(1), 19–31. doi:10.1037/0278-7393.4.1.19.
23. Lombrozo, T. (2006). The structure and function of explanations. *Trends in Cognitive Sciences*, 10(10), 464–470. doi:10.1016/j.tics.2006.08.004. PMID 16942895.
24. Mar, R. A., & Oatley, K. (2008). The function of fiction is the abstraction and simulation of social experience. *Perspectives on Psychological Science*, 3(3), 173–192. doi:10.1111/j.1745-6924.2008.00073.x.
25. Mitchell, K. J., & Johnson, M. K. (2009). Source monitoring 15 years later: What have we learned from fMRI about the neural mechanisms of source memory? *Psychological Bulletin*, 135(4), 638–677. doi:10.1037/a0015850. PMC2859897.
26. Nisbett, R. E., & Wilson, T. D. (1977). Telling more than we can know: Verbal reports on mental processes. *Psychological Review*, 84(3), 231–259. doi:10.1037/0033-295X.84.3.231.
27. Oatley, K. (2016). Fiction: Simulation of social worlds. *Trends in Cognitive Sciences*, 20(8), 618–628. doi:10.1016/j.tics.2016.06.002. PMID 27449184.
28. Perner, J. (1991). *Understanding the Representational Mind*. MIT Press. doi:10.7551/mitpress/6988.001.0001. [ISBN **UNVERIFIED**]
29. Saxe, R., & Powell, L. J. (2006). It's the thought that counts: specific brain regions for one component of theory of mind. *Psychological Science*, 17(8), 692–699. doi:10.1111/j.1467-9280.2006.01768.x. PMID 16913952.
30. Schacter, D. L. (2012). Adaptive constructive processes and the future of memory. *American Psychologist*, 67(8), 603–613. doi:10.1037/a0029869. PMID 23163437.
31. Singer, M., Halldorson, M., Lear, J. C., & Andrusiak, P. (1992). Validation of causal bridging inferences in discourse understanding. *Journal of Memory and Language*, 31(4), 507–524. doi:10.1016/0749-596X(92)90026-T.
32. Trabasso, T., & van den Broek, P. (1985). Causal thinking and the representation of narrative events. *Journal of Memory and Language*, 24(5), 612–630. doi:10.1016/0749-596X(85)90049-0.
33. Turner, M. S., Cipolotti, L., Yousry, T. A., & Shallice, T. (2008). Confabulation: damage to a specific inferior medial prefrontal system. *Cortex*, 44(6), 637–648. doi:10.1016/j.cortex.2007.01.002. PMID 18472034.
34. Zacks, J. M. (2020). Event perception and memory. *Annual Review of Psychology*, 71, 165–191. doi:10.1146/annurev-psych-010419-051101. PMID 31905113.
35. Zacks, J. M., & Tversky, B. (2001). Event structure in perception and conception. *Psychological Bulletin*, 127(1), 3–21. doi:10.1037/0033-2909.127.1.3. PMID 11271755.
36. Zaragoza, M. S., & Lane, S. M. (1994). Source misattributions and the suggestibility of eyewitness memory. *Journal of Experimental Psychology: Learning, Memory, and Cognition*, 20(4), 934–945. doi:10.1037/0278-7393.20.4.934.
37. Zwaan, R. A., & Radvansky, G. A. (1998). Situation models in language comprehension and memory. *Psychological Bulletin*, 123(2), 162–185. doi:10.1037/0033-2909.123.2.162.

## G. Ranked summary

1. **A two-participant source tag, with `asserted_by` immutable.** The re-centring template must be
   *vetoable*. This alone removes R5, the only row in §0 where the engine invented a claim rather than
   missing one, and it makes "what does X think about Y" answerable at all. (JHL 1993; Mitchell & Johnson
   2009; Leslie 1987)
2. **A cause-marker gate on the why path: no marker, no answer, no appended fact.** Deletes three wrong
   answers and adds no extraction. Cheapest change in the document. (Turner et al. 2008; Schacter 2012;
   Nisbett & Wilson 1977)
3. **`ReasonLink` with a `reason_for` edge and a `reason_type`.** Converts why-questions from similarity
   search into graph traversal, and fixes the copula answer shape. (Zwaan & Radvansky 1998; Trabasso & van
   den Broek 1985; Lichtenstein & Brewer 1980; Graesser et al. 1994)
4. **`evidence_class`, with captions barred from answer positions.** Removes R2 and the whole class of
   surrogate-answer emissions. (Johnson & Raye 1981; JHL 1993)
5. **`answers_turn`, the adjacency-pair edge.** Without it R4 stays unreachable even with a perfect reason
   slot, because the reason is in the *reply*. (Graesser et al. 1994; Graesser & Franklin 1990)
6. **`attribution_kind`.** Stops internal evaluations ("I'm obsessed with those", "I want to help people")
   from being asserted as properties, which is the mechanism behind most of the copula garbage in the
   trace. (Perner 1991; Johnson 1997)

The ordering is by (failures removed) / (implementation cost), not by intellectual interest. Item 2 can be
written as a deleting patch today.
