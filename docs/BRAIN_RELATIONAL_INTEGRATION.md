# Brain Relational Integration: How Separate Episodes Combine Into One Answer

**Scope.** On LoCoMo dialogue 0 RAVANA ingests 438 dated two-person turns and answers 154 questions at 0.4935 exact-substring
(trace `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl`). Cat-1 (multi-hop, n=32) scores 8/32. Of the 24 misses,
**0 retrieved the complete evidence set** and 22 retrieved no gold turn at all; the gold answers need a mean of **2.54 evidence
turns** each. Cat-3 (open-domain, n=13) is 0/13. This note asks the neuroscience question behind those numbers — *how does a
brain answer a question that no single episode contains?* — and then states, stage by stage, what a no-LLM engine would have to
be built out of to do the same. No engine code is changed here.

**What this note is not.** It is not a ranking problem. RAVANA's current mechanism is one BM25 index over raw turns
(`ravana/src/ravana/chat/participant_recall.py`), roughly twenty hand-tuned additive constants (`PRED_BOOST`, `TYPE_BOOST`,
`FOCUS_HEAD_BOOST`, `ECHO_BOOST`, `QUD_REF_BOOST`, `PURPOSE_BOOST`, `HEARSAY_WEIGHT`, …), a `scored[0]` best-turn selection, and
a text-concatenation branch that can staple up to three clause strings together when a regex says the question is set-valued.
There are exactly two cross-episode binds in the file, and both are surface-pattern recognisers rather than operators:
`_joint_shared_answer`, which fires only when the question contains `both`/`together`, names two speakers, uses a verb from a
six-item whitelist **and** the shared object is recoverable from an image caption; and `_recommended_title_answer`, which binds a
quoted title in the giver's recommendation turn to the reader's question. Each recognises one phrasing, neither can be composed
with the other, and neither can answer a two-slot question. That is a demonstration of composition, not a facility for it. No
reweighting of twenty constants produces an operator that does not exist.

**Verified metadata.** Every DOI below was resolved against Crossref on 2026-12-21; volumes, pages and years are as returned.
Where a paper's specific empirical result is asserted, the assertion is the paper's headline finding.

---

## 0. The measured shape of the failure: "multi-hop" is not one operation

"Multi-hop" is used loosely in the benchmark; the 24 cat-1 misses decompose into three structural operations — **union**,
**join**, **arithmetic** — plus three slot properties that decide whether a filled slot is right: **polarity**, **qualifier**,
**cause**. This matters because each has a different brain basis and a different fix.

| Case (trace id) | Question | Gold | Evidence set | What the gold actually requires |
|---|---|---|---|---|
| `conv0_q57` | What symbols are important to Caroline? | Rainbow flag, transgender symbol | D14:15, D4:1 | **UNION + CLAUSE FOCUS** over 2 episodes of `symbol_of` |
| `conv0_q16` | What activities does Melanie partake in? | pottery, camping, painting, swimming | D5:4, D9:1, D1:12, D1:18 | **UNION** over 4 episodes, 2 of them image-captions, deduplicated, enumerated |
| `conv0_q19` | Where has Melanie camped? | beach, mountains, forest | D6:16, D4:6, D8:32 | **UNION** over 3 episodes of `camp_at` |
| `conv0_q24` | What books has Melanie read? | "Nothing is Impossible", "Charlotte's Web" | D7:8, D6:10 | **UNION** over 2 episodes, title-normalised |
| `conv0_q66` | What are some changes Caroline has faced during her transition journey? | Changes to her body, losing unsupportive friends | D16:15, D11:14 | **UNION + POLARITY** — one conjunct is a *loss*, and RAVANA returned the clause about friends who *stayed* |
| `conv0_q56` | What subject have Caroline and Melanie both painted? | Sunsets | D14:5, D8:6 | **JOIN** on a shared object across two agents — and both objects are in image captions |
| `conv0_q14` | What career path has Caroline decided to persue? | counseling or mental health for Transgender people | D4:13, D1:11 | **UNION + QUALIFIER** — the gold merges both turns and keeps the restrictor `for Transgender people` |
| `conv0_q88` | Why did Caroline choose the adoption agency? | because of their inclusivity and support for LGBTQ+ individuals | (single turn) | **CAUSAL SLOT** — a `because` argument attached to a decision event |
| `conv0_q91` | How long have Mel and her husband been married? | 5 years | (single turn) | **ARITHMETIC** — session date minus start date, in years |

The evidence sets above are the benchmark's own annotation (`evidence` is a list of dialogue-turn ids), so the claim that this is
a multi-source problem is measurable rather than impressionistic: **28 of the 32 cat-1 questions are annotated with more than one
evidence turn**, the 24 misses average **2.54** evidence turns, and only 4 cat-1 questions are answerable from a single turn at
all. The mean for all 32 is 2.31. Any mechanism whose output is one turn is therefore wrong on 28 of 32 by construction — before
ranking quality is even considered.

Two consequences follow immediately.

1. **The union cases outnumber the join cases.** Most of cat-1 is not inference at all; it is *retrieval of every member of a
   set*, which single-best-turn selection makes impossible by construction. A selector that returns `argmax` cannot return four
   things.
2. **The join and arithmetic cases are genuinely compositional** and account for the residual. The one helper that exists covers
   a single narrow instance (both-agent, caption-borne object) and therefore cannot generalise: `_joint_shared_answer` keys on the
   *caption regex* `painting of X`, not on a stored relation, so it works for "both painted sunsets" and fails for every other
   shared-attribute question in the set.

The rest of this document is organised around what the brain does for each of those three operations, and ends with a staged
design.

---

## 1. Transitive inference and flexible recombination

**The core finding: the hippocampus binds relations that were never experienced together.** Zeithamova & Preston (2010,
*Journal of Neuroscience* 30(44):14676–14684, DOI 10.1523/JNEUROSCI.3250-10.2010) trained participants on overlapping paired
associates across *separate* study episodes (AB in episode 1, BC in episode 2) and tested transfer to the never-studied AC pair.
Encoding activation in medial temporal lobe — hippocampus and parahippocampal cortex — uniquely predicted success on the novel
transfer trials; prefrontal activation predicted trial-by-trial transfer success at retrieval, and MTL–PFC coupling was higher on
transfer than on retrieval of directly learned pairs. Their interpretation is *integrative encoding*: overlapping experiences are
linked into a combined representation during learning and recombined at test. Shohamy & Wagner (2008, *Neuron* 60(2):378–389,
DOI 10.1016/j.neuron.2008.09.023) obtained the same behavioural result with a mechanistic twist: hippocampal–midbrain coupling at
the *encoding* of the second, overlapping pair predicted later inference, tying integration to a reward-prediction signal rather
than to deliberate reasoning. Preston, Shrager, Dudukovic & Gabrieli (2004, *Hippocampus* 14(2):148–152,
DOI 10.1002/hipo.20009) showed the same novel-relational use in a transitive-inference paradigm, and Zeithamova, Dominick &
Preston (2012, *Neuron* 75(1):168–179, DOI 10.1016/j.neuron.2012.05.010) localized the benefit to vmPFC activity *during encoding
of the second episode* — the integration is done when the material arrives, and only read out at test.

**The representation is a network, not a sentence.** Eichenbaum (2004, *Neuron* 44(1):109–120,
DOI 10.1016/j.neuron.2004.08.028) states the relational-network position directly: hippocampal representations encode relations
among items and events, which is why the system supports flexible, inferential use of memory rather than repetition of a trained
response. Konkel & Cohen (2009, *Frontiers in Neuroscience* 3:166–174, DOI 10.3389/neuro.01.023.2009) make the representational
claim explicit — relational memory is memory for the *binding* among the constituent elements, and it is dissociable from memory
for the elements themselves. Ryan, Althoff, Whitlow & Cohen (2000, *Psychological Science* 11(6):454–461,
DOI 10.1111/1467-9280.00288) supply the lesion-side evidence: amnesic patients with hippocampal damage were impaired on relational
memory even where item memory was intact. Preston & Eichenbaum (2013, *Current Biology* 23(17):R764–R773,
DOI 10.1016/j.cub.2013.05.041) review the hippocampal–prefrontal interplay that makes the comparison across episodes possible.

**Why this is fatal for a document store, stated precisely.** Integration in these experiments works because the *same* node is
written to twice. B in episode 1 and B in episode 2 are one representation, so the A–B and B–C links meet in a shared element
with no comparison step. RAVANA has no shared element. Each turn is an independent document; the only thing two turns share is a
token, and that sharing is recomputed per query by BM25 and then discarded. There is no persistent node at which two episodes can
meet, so the join that the hippocampus performs for free has no place to happen in the engine. This is the structural reason the
22 no-gold-turn misses occur: candidate generation is a single ranked list from a single cue, and nothing in the architecture can
ask "which other turn mentions this same entity in this same role".

**Design constraint that falls out.** Integration must happen at **ingest**, not only at answer time, because the brain does it
at encoding of the second episode (Zeithamova et al. 2012). A store built at query time from a bag of turns can only re-derive
co-occurrence; a store built at ingest can accumulate, per entity, the relations that entity has entered into, across sessions.

---

## 2. Relational integration in prefrontal cortex

**The operation has a dedicated substrate, and its cost scales with arity.** Waltz, Knowlton, Holyoak, Boone, Mishkin,
Santos, Thomas, Miller & Lechner (1999, *Psychological Science* 10(2):119–125, DOI 10.1111/1467-9280.00118) ran the dissociation
that matters most here: patients with focal prefrontal damage showed a selective and catastrophic deficit in the integration of
relations on both deductive and inductive tasks, while patients with anterior temporal damage matched for overall IQ integrated
normally — and the prefrontal patients were *more* accurate than the temporal patients on tests of episodic memory and semantic
knowledge. Double dissociation: the elements were intact, the **binding** was destroyed. That is precisely RAVANA's profile. The
integration deficit is not a memory deficit, and adding memory does not fix it. Christoff, Prabhakaran, Dorfman, Zhao, Kroger,
Holyoak & Gabrieli (2001, *NeuroImage* 14(5):1136–1149, DOI 10.1006/nimg.2001.0922) supply the parametric side: rostrolateral
prefrontal engagement increases with the relational-integration demand of the task, over and above semantic retrieval. Bunge,
Helskog & Wendelken (2009, *NeuroImage* 46(1):338–342, DOI 10.1016/j.neuroimage.2009.01.064) applied the stringent test — matching
the single-relation condition for difficulty — and found that **left**, not right, rostrolateral prefrontal cortex survives it.
Ramnani & Owen (2004, *Nature Reviews Neuroscience* 5(3):184–194, DOI 10.1038/nrn1343) place relational integration among the
core functions of anterior prefrontal cortex, and Prabhakaran, Smith, Desmond, Glover & Gabrieli (1997, *Cognitive Psychology*
33(1):43–63, DOI 10.1006/cogp.1997.0659) show the same frontoparietal system engaged by Raven's Progressive Matrices, the
canonical multi-relation problem.

**Relational complexity gives the quantitative account, and it predicts decomposition.** Halford, Wilson & Phillips (1998,
*Behavioral and Brain Sciences* 21(6):803–831, DOI 10.1017/S0140525X98001769) define the difficulty of a problem as the number of
dimensions — arguments — that must be bound *simultaneously* in one relation, and show that performance collapses past a small
limit (roughly four dimensions in adults, fewer in children) unless the problem is segmented into lower-arity chunks processed in
sequence. This is the most useful single idea in the literature for RAVANA's case: a question needing 2.54 evidence turns is a
relation of arity ≈ 3, sitting at or over the boundary, so the *correct* response of a bounded system is not to hold it all at
once but to **segment it into binary relations and compose them in a chain**. Decomposition is therefore not an engineering
convenience; it is the capacity-respecting strategy the data predicts.

**Control, not storage, is what prefrontal cortex contributes.** Miller & Cohen (2001, *Annual Review of Neuroscience* 24:167–202,
DOI 10.1146/annurev.neuro.24.1.167) frame prefrontal function as the maintenance of task-relevant context that biases competition
among otherwise-competing representations. Two things follow for the engine: (i) retrieval must be *goal-directed* — the slots
derived from the question determine what is looked for, rather than the question being one undifferentiated query; and (ii) the
biasing is competitive, so a mechanism that returns a single winner is not a simplification of this account but a caricature of
it — the brain's selection is over a maintained set.

---

## 3. Schema-mediated integration, and the false-integration warning

**Prior structure lets new information integrate in one trial.** Tse, Langston, Kakeyama, Bethus, Spooner, Wood, Witter & Morris
(2007, *Science* 316(5821):76–82, DOI 10.1126/science.1135935) gave rats a schema — a previously learned set of flavour–place
associations — and then taught new, schema-consistent pairs; those pairs were acquired in a *single* trial and became
hippocampus-independent far faster than in schema-naive animals. Kumaran, Hassabis & McClelland (2016, *Trends in Cognitive
Sciences* 20(7):512–534, DOI 10.1016/j.tics.2016.05.004) update complementary learning systems to explain this: the neocortex can
absorb new material quickly when it is consistent with existing structured knowledge, while the hippocampus remains necessary
for rapid encoding of arbitrary associations and for the replay that trains the cortex (see also McClelland, McNaughton &
O'Reilly 1995, *Psychological Review* 102(3):419–457, DOI 10.1037/0033-295X.102.3.419). Gilboa & Marlatte (2017, *Trends in
Cognitive Sciences* 21(8):618–631, DOI 10.1016/j.tics.2017.04.013) define a schema as an associative network plus the abstraction
over it, with ventromedial prefrontal cortex as the convergence zone. van Kesteren, Ruiter, Fernández & Henson (2012, *Trends in
Neurosciences* 35(4):211–219, DOI 10.1016/j.tins.2012.02.001) supply the routing rule: schema-congruent information is encoded
preferentially through medial prefrontal routes, schema-incongruent information through the hippocampus.

**The warning, which is the part engineers skip.** Schema congruence does not only speed integration; it **manufactures**
integration. Schlichting & Preston (2015, *Current Opinion in Behavioral Sciences* 1:1–8, DOI 10.1016/j.cobeha.2014.07.005) make
this the headline of the integration review: the same mechanism that yields adaptive inference yields memory distortion, with
participants endorsing relations that were never presented. Preston & Eichenbaum (2013) make the same point about the
hippocampal–prefrontal comparison process — comparison that supports valid inference also supports false or blended relational
judgements. van Kesteren et al. (2012) frame the congruence effect as a trade of flexibility for assimilation. In other words, a
system that can answer cat-3 (open-domain) questions by schema is *necessarily* a system that will sometimes answer with an
unexperienced relation.

For RAVANA, which has a hard rule against unprovenanced composed claims, this is not a reason to avoid schema — it is the reason
provenance monitoring must be a **separate stage** from composition (section 6d). The brain separates them too: source monitoring
is a distinct process with its own neural signature, not a byproduct of retrieval (Johnson, Hashtroudi & Lindsay 1993,
*Psychological Bulletin* 114(1):3–28, DOI 10.1037/0033-2909.114.1.3; Johnson & Raye 1981, *Psychological Review* 88(1):67–85,
DOI 10.1037/0033-295X.88.1.67; Mitchell & Johnson 2009, *Psychological Bulletin* 135(4):638–677, DOI 10.1037/a0015849).

**Consequence for cat-3.** The 0/13 on open-domain questions should be read as *correct abstention under an unmet precondition*,
not as a retrieval bug. A schema-licensed answer is only admissible where the relation family is closed (the engine knows the
relation type and its argument types) and the specific link is evidenced. Otherwise the honest output is the one RAVANA already
produces for "why did Caroline choose the adoption agency" — except that it should be a clean, marked abstention rather than the
current `don't know why that happens to caroline choose - what i do know: …` hybrid.

---

## 4. Working-memory integration limits

**The state is small, and that is the design constraint, not a bug to optimise away.** Cowan (2001, *Behavioral and Brain
Sciences* 24(1):87–114, DOI 10.1017/S0140525X01003922) puts the focus of attention at about four chunks; Halford et al. (1998)
put the relational bound at about four dimensions. Miller & Cohen (2001) explain the consequence: because maintenance is
capacity-limited, selection is competitive, and what survives is what the current goal biases.

Three implications, each of which contradicts something the current mechanism does:

1. **A single score is not a maintained set.** The engine's `scored[0]` throws away the runner-up candidates that a competitive
   selection would keep active. The brain's answer to capacity limits is *selection over a maintained set*, not *truncation to
   one*.
2. **Intermediate results must be externalised.** Halford et al.'s segmentation strategy only works if each chunk's result can be
   written down and re-read; otherwise the chain re-consumes the same capacity it was meant to relieve. In an engine this means a
   materialised tuple store is not merely convenient storage — it is the functional equivalent of the scratchpad that makes
   multi-step composition possible at all.
3. **Arity must be capped, explicitly.** An integration stage that tries to bind five arguments at once will fail in the same way
   a person does. The design in section 6 caps every operator at binary or ternary and chains them.

---

## 5. Why retrieval of one episode cannot answer a two-episode question

Four distinct arguments converge here; the current mechanism violates all four.

**Encoding specificity.** Tulving & Thomson (1973, *Psychological Review* 80(5):352–373, DOI 10.1037/h0020071) established that
what is retrieved is determined by the interaction of the encoded trace and the retrieval cue — a cue that overlaps the trace's
*encoding context* retrieves it, and a semantically similar cue that does not may fail. Tulving & Pearlstone (1966, *Journal of
Verbal Learning and Verbal Behavior* 5(4):381–391, DOI 10.1016/S0022-5371(66)80048-8) had already separated **availability** from
**accessibility**: the items were in the store (free recall failed) yet retrievable with the right cue (cued recall succeeded).
This is the exact diagnosis of RAVANA's cat-1 misses. The gold evidence *is* in the 438 turns — the oracle ceiling in the module
docstring (10/32 cat-1 golds verbatim in a single turn) confirms availability — but the composite question is a cue that matches
none of the individual encoding contexts, so the evidence is inaccessible.

**Cue overload / diagnosticity.** Nairne (2002, *Memory* 10(5/6):389–395, DOI 10.1080/09658210244000216) argues that an
encoding–retrieval match is necessary but not sufficient: what matters is cue *specificity*, because a cue that matches many
traces retrieves none of them well. The numbers in this dialogue make the point concretely: of 419 raw turns, 129 mention
`Caroline`, 59 contain `support`, 23 contain `important`, 16 `camp`, 15 `friends`. A question like "what activities does Melanie
partake in" is a low-specificity cue against that corpus — the answer words (`pottery`, `camping`, `painting`, `swimming`) sit in
four turns across three different sessions and the question names none of them — so BM25 spreads its mass and returns one turn
that merely contains an activity. A per-slot cue (`Melanie` + relation `does_activity`) is diagnostic in Nairne's sense.
**The decomposition in section 6b is therefore a cue-specificity operation before it is anything else.**

Two further cases show that cue specificity is necessary but not sufficient, which is why the design has four stages and not one.

- *Retrieved right, read wrong.* `change` occurs in 6 turns, and one of them — D16:15, `It's definitely changed them. Some close
  friends kept supporting me, but a few weren't able to handle it.` — is a genuine gold evidence turn for "changes Caroline has
  faced". The engine retrieved it and then emitted the clause about friends who *kept supporting* her. The retrieval was correct;
  the read inverted the polarity. No amount of better ranking fixes this.
- *Retrieved the right turn, chose the wrong clause, and needed a second source anyway.* Turn D14:15 reads: `The rainbow flag mural
  is important to me as it reflects the courage and strength of the trans community. The eagle symbolizes freedom and pride,
  representing my own resilience and that of others.` Both the gold's first member (`Rainbow flag`) and the distractor (`eagle`)
  are in that single turn. The question word `symbols` matched the string `symbolizes`, so the engine emitted the eagle clause and
  dropped the clause that answers the question. Even a correct clause choice would not have been enough: the annotated second
  evidence turn (D4:1) is an image-bearing greeting whose caption describes a necklace, so the gold's second member
  (`transgender symbol`) is carried by the visual description rather than by the spoken sentence. Three failures stacked in one
  nine-word question — which is why the design cannot be a single stage.

**An index is not a summary.** Teyler & DiScenna (1986, *Behavioral Neuroscience* 100(2):147–154, DOI 10.1037/0735-7044.100.2.147)
proposed the hippocampal indexing theory: the hippocampus stores a pointer that can reactivate a distributed cortical trace of one
experience. An index is exactly what RAVANA has — a document id plus a lexical signature. An index is superb at *reactivating one
episode* and structurally incapable of *composing two*, because a pointer has no arguments. This is why the engine's best answers
are always quotations of one turn: it has the right data structure for the wrong task.

**Summary representations, and what they cost.** Nadel & Moscovitch (1997, *Current Opinion in Neurobiology* 7(2):217–227,
DOI 10.1016/S0959-4388(97)80010-4) and Nadel, Samsonovich, Ryan & Moscovitch (2000, *Hippocampus* 10(4):352–368,
DOI 10.1002/1098-1063(2000)10:4<352::AID-HIPO2>3.0.CO;2-D) argue for a separate hippocampal trace per experience: repeated
experiences of the same kind leave *multiple* traces, and what looks like a summary is the overlap of them. Winocur & Moscovitch
(2011, *Journal of the International Neuropsychological Society* 17(5):766–780, DOI 10.1017/S1355617711000683) and Winocur,
Moscovitch & Bontempi (2010, *Neuropsychologia* 48(8):2339–2356, DOI 10.1016/j.neuropsychologia.2010.04.016) give the
transformation account: over time and repetition the trace is *transformed* into a schema-like neocortical representation that
keeps gist and schema-consistent detail and **loses** episode-specific binding; Moscovitch, Cabeza, Winocur & Nadel (2016,
*Annual Review of Psychology* 67:105–134, DOI 10.1146/annurev-psych-113011-143733) review the evidence.

The engineering reading is precise and it is a two-layer claim:

- **A pure index answers "what happened in that turn" and nothing else.** RAVANA is pure index. Hence one-turn answers, and hence
  the systematic failure on anything needing a second turn.
- **A pure summary answers gist and aggregation, and loses provenance.** A summary representation would answer "what activities
  does Melanie partake in" (the union is the gist) but would not tell you which session each came from, and would blur polarity —
  precisely the failure measured on "changes during her transition journey", where a summary-level representation of "friends"
  collapsed *lost unsupportive friends* into *friends kept supporting her*.
- **A system that needs both must have both layers, linked.** Nadel et al. (2000) is the argument that they are linked by multiple
  traces rather than by one overwriting the other. That linkage is exactly the provenance requirement in section 6d.

Ranganath & Ritchey (2012, *Nature Reviews Neuroscience* 13(10):713–726, DOI 10.1038/nrn3338) supply the anatomical version of the
two-layer claim: an anterior-temporal system for item/semantic structure and a posterior-medial system for episodic/scene
structure, interacting rather than substituting. Hintzman (1986, *Psychological Review* 93(4):411–428,
DOI 10.1037/0033-295X.93.4.411) supplies the computational version: in a multiple-trace model a probe returns an *echo* summed
over all similar traces, which is how a set of episodes produces a graded, aggregate response — the formal licence for a union
operator over stored traces rather than a single-winner pick.

---

## 6. What this implies for a no-LLM engine

The design is four stages. Each stage names the evidence it comes from and the specific measured failure it removes. The stages
are ordered because each one's output is the next one's input, and because the ingest stage is what makes query-time composition
cheap (Zeithamova et al. 2012: integration is done when the material arrives).

Summary of the mapping:

| Stage | Brain analogue | Measured failures removed |
|---|---|---|
| (a) predicate/argument store at ingest | relational network (Eichenbaum 2004); encoding-time integration (Zeithamova et al. 2012) | polarity inversion; missing `cause`; lost qualifier |
| (b) query decomposition into slots | relational complexity / segmentation (Halford et al. 1998); goal context (Miller & Cohen 2001); retrieval control (Badre & Wagner 2007) | compound-cue misses (22/24 retrieved no gold turn) |
| (c) integration operators | hippocampal binding + recombination (Zeithamova & Preston 2010; Shohamy & Wagner 2008); multiple-trace echo (Hintzman 1986); integration substrate (Waltz et al. 1999) | union (activities/places/books/symbols), join (both painted), arithmetic (5 years) |
| (d) provenance gate | source monitoring (Johnson et al. 1993; Mitchell & Johnson 2009) | false integration; silent wrong answers; unmarked abstention |

### (a) Ingest-time predicate/argument store

**Evidence.** Eichenbaum (2004) — the stored format is relations among items, not sentences. Zeithamova et al. (2012) — the
binding is created at encoding of the second episode, so a store that only forms relations at query time is doing the work in the
wrong place. Konkel & Cohen (2009) — the binding is dissociable from the elements, so it must be represented, not inferred from
co-occurrence at read time.

**Schema.** One tuple per asserted relation, emitted at ingest from each declarative clause:

```
tuple := {
  subj:      entity_id            # canonical, after deictic binding
  rel:       relation_family      # closed set, e.g. symbol_of, career_goal, camp_at,
                                  #   cause, member_of, part_of, kin_of, owns, reads,
                                  #   paints, duration_start, feels_about
  obj:       span | entity_id     # keep the surface span, plus a canonical entity if resolvable
  qualifier: span | null          # restrictor on obj: "for Transgender people"
  polarity:  +1 | -1              # asserted vs negated/lost/ended
  session:   int
  date:      ISO date | null      # the session date, copied onto every tuple from that session
  speaker:   entity_id            # who asserted it
  turn_id:   str                  # provenance
  span:      (start, end)         # character offsets into the turn
  confidence: float               # extractor's own margin; not a ranking weight
}
```

Three properties carry the brain argument.

- **`subj`/`obj` are canonical entity ids, not strings.** This is the shared-node requirement from section 1: two episodes can
  only meet at an identical node. Alias resolution (`caroline`, `Caroline's`, `I` when the speaker is Caroline, `her` bound by
  centering) happens at ingest, once, not per query.
- **`polarity` is a field, not a lexical accident.** This single field removes the measured transition-journey failure: the gold
  conjunction is *+1 body changes* and *−1 losing unsupportive friends*; the engine retrieved a +1 turn about friends and reported
  it as the answer. A tuple store that records `polarity=-1, rel=lose, obj=friends(unsupportive)` cannot be silently read as its
  opposite, because the retrieval stage must match polarity to the question's.
- **`cause` is a relation family, not an inference.** "Why did Caroline choose the adoption agency" needs a tuple
  `(caroline, cause, inclusivity_and_LGBTQ_support, qualifier=null, polarity=+1)` linked to `(caroline, choose, adoption_agency)`.
  The reason is stated in the dialogue; the engine failed because its extractor has five regex families (possessive sub-entity,
  first-person copula, origin, career, activity) and `because` is not among them. The measured reply —
  `don't know why that happens to caroline choose - what i do know: Caroline pass adoption agency interviews last friday` — is the
  engine correctly reporting an empty causal slot while being unable to retrieve the filler that exists one turn away.

**Induction, without an LLM.** The existing clause splitter and deictic binding are the right front end; what is missing is a
*relational* lexicon alongside the existing `ATTRS` attribute taxonomy. `ATTRS` maps question words to answer *categories*; the
relation inventory maps clause patterns to (family, argument roles). It stays closed and small — the point is not coverage of
English but coverage of the relation families the benchmark asks about, each with typed slots so that the integration stage can
join on them.

The same trace proves the filler exists and is retrievable: `conv0_q87` ("What type of individuals does the adoption agency
Caroline is considering support?") produced `Caroline chose them 'cause they help LGBTQ+ folks with adoption.` — the causal
clause, with its `'cause` marker, was retrieved *for a different question*. `conv0_q88` then failed on the same sentence because
there was no `cause` slot to fill and no causal branch to route to. This is availability without accessibility (Tulving &
Pearlstone 1966) in a single dialogue: the information is present, the cue is wrong, and the representation has no relation for it
to land in.

**Failure removed.** Polarity inversion (transition journey); absent causal slot (adoption agency); qualifier loss (career path,
where "for Transgender people" must survive as `qualifier`, not be dropped in a paraphrase).

### (b) Query decomposition into required slots

**Evidence.** Halford et al. (1998) — a high-arity relation must be segmented into binary chunks; this is the capacity-respecting
strategy, not an optimisation. Miller & Cohen (2001) — retrieval is biased by a maintained goal context, so the goal must exist
as a structure before retrieval runs. Badre & Wagner (2007, *Neuropsychologia* 45(12):2883–2901,
DOI 10.1016/j.neuropsychologia.2007.06.015) — ventrolateral prefrontal cortex exerts control over memory by selecting which
representations are brought into play, i.e. cue selection is a controlled operation. Nairne (2002) — the selected cue must be
diagnostic, which a per-slot cue is and a whole-question cue is not.

**Output schema.**

```
plan := {
  anchors:      [entity_id]                 # entities named or implied by the question
  answer_type:  person | thing | place | time | quantity | reason | set[thing]
  slots: [ { rel: relation_family,
             from: anchor | "$prev",        # "$prev" = chained output of the previous slot
             polarity: +1 | -1 | any,
             qualifier: span | null,
             required: bool } ]
  cardinality:  one | all                   # "all" for plural/`some`/`what Xs`
  constraints:  { date_range?, session?, exclude: [span] }
  operator:     fill | union | join | chain | subtract | duration
}
```

**Decomposition rules, each tied to a measured case.**

- *Wh-word → answer type.* `why` requires a slot with `rel=cause`; `how long` requires `operator=duration` over a
  `duration_start` tuple plus the session date; `what/which + plural head` sets `cardinality=all` and `operator=union`.
- *Number of named entities → arity.* Two named agents plus a shared predicate is `operator=join` on `obj`; this is the general
  form of the both-painted case and replaces the `both|together` regex.
- *Head noun → relation family candidates.* "symbols" → `symbol_of`; "activities" → `does_activity`; "camped" → `camp_at`;
  "books … read" → `reads`. This is the same mechanism as `ATTRS` but keyed to relations with argument roles, so the retrieval
  stage can ask for `(caroline, symbol_of, *)` rather than for the string "symbols important to Caroline".
- *Set quantifiers → enumeration.* "some changes", "what activities", "where has … camped" all require `cardinality=all`; the
  engine must then be prepared to return k items, which no `argmax` can do.

**Failure removed.** The compound-cue failure behind 22/24 no-gold-turn misses: each slot issues its own diagnostic query, so the
`symbol` slot and the `transgender` slot retrieve independently instead of competing inside one BM25 score. It also removes the
`_set_valued_question` regex's cap of three concatenated clauses, because `cardinality=all` is a property of the plan and the
union operator decides how many survive.

### (c) Integration stage: union, join, chain, arithmetic, enumeration

**Evidence.** Zeithamova & Preston (2010) and Shohamy & Wagner (2008) — cross-episode binding yields relations never experienced
together, and the binding is what supports the inference. Preston & Eichenbaum (2013) — hippocampal–prefrontal interplay is the
mechanism of comparison across episodes. Waltz et al. (1999) — integration is a *dissociable* operation, destroyed by prefrontal
damage while item memory survives; Christoff et al. (2001) — its engagement scales with the number of relations, which is why the
operators below are binary/ternary and chained rather than n-ary. Hintzman (1986) — a probe over multiple traces returns a summed
echo, the formal basis for `union` as a memory operation rather than an aggregation hack. Friedman (1993, *Psychological
Bulletin* 113(1):44–66, DOI 10.1037/0033-2909.113.1.44) — memory for the time of past events is reconstructive, computed from
dated anchors and distance, not read off a stored duration; this licenses computing "5 years" rather than looking for it.

**Operators.** Each takes tuples and returns tuples plus a proof object.

1. `union(anchor, rel, polarity, type_filter)` → all distinct `obj` for that anchor and relation, deduplicated after entity
   canonicalisation, ordered by session date then confidence. Emits `cardinality=all` answers.
   *Removes:* symbols, activities, camped places, books read, LGBTQ events.
2. `join(rel, agents=[a,b], key=obj)` → objects that both agents stand in `rel` to. This is the general form of
   `_joint_shared_answer`, keyed on the stored relation rather than a caption regex plus a six-verb whitelist, so it covers
   "both painted", "both visited", "both lost" with no new code path per verb.
   *Removes:* both-painted sunsets; and makes the existing helper a special case instead of the only case.
   *Note why the existing helper succeeds where it does:* in `conv0_q56` both answers are carried by image captions
   (`a photo of a painting of a sunset on a small easel`, `a photo of a painting of a sunset with a palm tree`). The helper was
   written to key on `painting of X` in a caption, so it matches precisely the one case where the answer arrives in that channel.
   That is evidence that relation-keyed retrieval works, and evidence that a caption-shaped regex does not generalise: three of the
   other union cases (`conv0_q16`, `conv0_q19`, `conv0_q57`) also depend on captions but cannot use that path.
3. `chain(a, rel1, rel2)` → `y` where `(a, rel1, x)` and `(x, rel2, y)`. This is the transitive-inference operator proper, and the
   one that needs the shared node from (a) to exist.
   *Removes:* the class of questions where the intermediate entity is named only by description.
4. `duration(anchor, rel=duration_start, now=session_date)` → difference in years/months, with explicit unit and inclusive/exclusive
   convention. The measured failure replied `Since 2019 - 4 years now` against a session date in 2024, i.e. it read a stored
   surface duration instead of computing against the anchor. Friedman (1993) is the reason to compute: the stored trace carries a
   date, not a duration.
   *Removes:* the marriage question, off-by-one included.
5. `enumerate(candidates)` → when more than one candidate survives and `cardinality=one`, return a ranked list with the top item
   first rather than discarding the alternatives; when `cardinality=all`, return all evidenced members.
   *Removes:* the silent collapse of multi-member answers into one member (the activities case returned
   `hiking in the mountains and exploring forests` — a real activity, an incomplete set).
6. `subtract`, `negate` — for `besides X`, `no longer`, `stopped`. Polarity-aware, so `lost unsupportive friends` is not read as
   `friends supported her`.

**Arity discipline.** No operator takes more than three arguments; longer plans chain. This is the Halford et al. (1998) capacity
argument applied literally, and it is also what makes the composition auditable in (d): each step has a small, checkable premise.

**Failure removed.** Union (5 measured cases), join (1), arithmetic (1). Together these are the majority of the 24 cat-1 misses that
are not pure retrieval failures.

### (d) Provenance and the composed-answer gate

**Evidence.** Johnson, Hashtroudi & Lindsay (1993) — source monitoring is the set of processes by which a rememberer determines
*where* a piece of knowledge came from; it is a distinct operation, and it is what fails in confabulation. Johnson & Raye (1981) —
reality monitoring separates perceived from imagined content. Mitchell & Johnson (2009) — source memory has its own fMRI
signature, dissociable from item memory, which is evidence that the brain does not treat provenance as a free rider on retrieval.
Preston & Eichenbaum (2013) and Schlichting & Preston (2015) — integration without monitoring produces confident false inference;
this is the failure mode the project's hard rule exists to prevent.

**Proof object.** Every emitted answer carries:

```
proof := {
  answer:   span | [span],
  links: [ { tuple_id, turn_id, session, date, span } ],   # one per slot, in plan order
  operator: fill | union | join | chain | duration | ...,
  complete: bool,
  missing:  [slot_index]                                   # empty iff complete
}
```

**The gate.** Emit the composed answer only when:

1. every `required` slot in the plan has ≥1 tuple whose `polarity` matches the question's;
2. every join/chain key is *identical* after entity canonicalisation (string similarity is not identity — this is the
   shared-node requirement from section 1, and it is where a near-miss alias must fail rather than pass);
3. `answer_type` of each filler is compatible with the plan's `answer_type`;
4. for `duration`, both the start anchor and the reference date are evidenced (the session date counts as evidence only if the
   session is dated).

Otherwise emit the **maximal evidenced partial**: the filled slots, each with its provenance, and an explicit statement of which
slot is unfilled. That is the difference between the current
`don't know why that happens to caroline choose - what i do know: …` (ungrammatical, unmarked, and emitted as if it were an
answer) and a monitored output: *"Caroline chose the adoption agency — evidenced in one turn; the reason slot is unevidenced in
the retrieved turns."* The partial answer is not a failure; it is the honest state of the evidence, and it is auditable.

**Why this is not just hygiene.** The schema section (3) establishes that a system capable of schema-mediated integration is
necessarily capable of false integration. The gate is the mechanism that buys the first without the second: it checks *which
episode supplied each link*, which is exactly what source monitoring does and exactly what a similarity score cannot do. A BM25
score is a monotone function of overlap; provenance is a relation between an output token and a stored span. No amount of
reweighting converts the former into the latter.

**Failure removed.** All of them, in the specific sense that the remaining failures become *marked* rather than silent: a wrong
polarity cannot pass check 1, an unfilled causal slot cannot pass it either, and an arithmetic answer with no evidenced anchor
cannot pass check 4.

---

## 7. Rollout, instrumentation, and what not to do

**Order of work.** (a) before (b) before (c); (d) lands with (c) because an operator without a gate is a confabulation engine.
The cheapest first increment is (a) + `union` alone: it addresses the largest single block of cat-1 misses (the aggregation
questions) and needs no join logic.

**Instrumentation.** The trace already carries a per-case `recall` field; add `evidence_set_recall` (fraction of gold evidence
turns retrieved) and `proof_complete` (bool) per case. Report per-operator accuracy rather than one aggregate: union-recall,
join-precision, duration-accuracy, abstention-rate. A single exact-substring number cannot distinguish "did not retrieve" from
"retrieved and failed to compose", and the 8/32 currently hides both.

**Acceptance, stated in advance.** Cat-1 ≥ 16/32 with `evidence_set_recall` ≥ 0.9 on union questions and zero emitted composed
answers with `complete=false`. Cat-3 stays near zero by design; a rise there without a corresponding provenance audit should be
treated as evidence of false integration, not of progress.

**What not to do.** Do not add a twenty-first boost constant. The measured defect is the absence of an operator and of a shared
node; a global scalar in a single score can only re-rank turns that already exist, and Halford et al. (1998) is the argument that
no weighting solves a missing binding. The existing `_joint_shared_answer` should be *generalised into* `join`, not extended
verb by verb — each added verb is a symptom that the relation is being recovered from surface form at query time instead of being
stored at ingest.

---

## References

All DOIs resolved against Crossref, 2026-12-21.

1. Badre, D. & Wagner, A. D. (2007). Left ventrolateral prefrontal cortex and the cognitive control of memory. *Neuropsychologia* 45(13):2883–2901. DOI 10.1016/j.neuropsychologia.2007.06.015
2. Bunge, S. A., Helskog, E. H. & Wendelken, C. (2009). Left, but not right, rostrolateral prefrontal cortex meets a stringent test of the relational integration hypothesis. *NeuroImage* 46(1):338–342. DOI 10.1016/j.neuroimage.2009.01.064
3. Christoff, K., Prabhakaran, V., Dorfman, J., Zhao, Z., Kroger, J. K., Holyoak, K. J. & Gabrieli, J. D. E. (2001). Rostrolateral prefrontal cortex involvement in relational integration during reasoning. *NeuroImage* 14(5):1136–1149. DOI 10.1006/nimg.2001.0922
4. Cowan, N. (2001). The magical number 4 in short-term memory: a reconsideration of mental storage capacity. *Behavioral and Brain Sciences* 24(1):87–114. DOI 10.1017/S0140525X01003922
5. Eichenbaum, H. (2004). Hippocampus: cognitive processes and neural representations that underlie declarative memory. *Neuron* 44(1):109–120. DOI 10.1016/j.neuron.2004.08.028
6. Friedman, W. J. (1993). Memory for the time of past events. *Psychological Bulletin* 113(1):44–66. DOI 10.1037/0033-2909.113.1.44
7. Gilboa, A. & Marlatte, H. (2017). Neurobiology of schemas and schema-mediated memory. *Trends in Cognitive Sciences* 21(8):618–631. DOI 10.1016/j.tics.2017.04.013
8. Halford, G. S., Wilson, W. H. & Phillips, S. (1998). Processing capacity defined by relational complexity: implications for comparative, developmental, and cognitive psychology. *Behavioral and Brain Sciences* 21(6):803–831. DOI 10.1017/S0140525X98001769
9. Hintzman, D. L. (1986). "Schema abstraction" in a multiple-trace memory model. *Psychological Review* 93(4):411–428. DOI 10.1037/0033-295X.93.4.411
10. Johnson, M. K., Hashtroudi, S. & Lindsay, D. S. (1993). Source monitoring. *Psychological Bulletin* 114(1):3–28. DOI 10.1037/0033-2909.114.1.3
11. Johnson, M. K. & Raye, C. L. (1981). Reality monitoring. *Psychological Review* 88(1):67–85. DOI 10.1037/0033-295X.88.1.67
12. Konkel, A. & Cohen, N. J. (2009). Relational memory and the hippocampus: representations and methods. *Frontiers in Neuroscience* 3(2):166–174. DOI 10.3389/neuro.01.023.2009
13. Kumaran, D., Hassabis, D. & McClelland, J. L. (2016). What learning systems do intelligent agents need? Complementary learning systems theory updated. *Trends in Cognitive Sciences* 20(7):512–534. DOI 10.1016/j.tics.2016.05.004
14. McClelland, J. L., McNaughton, B. L. & O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review* 102(3):419–457. DOI 10.1037/0033-295X.102.3.419
15. Miller, E. K. & Cohen, J. D. (2001). An integrative theory of prefrontal cortex function. *Annual Review of Neuroscience* 24:167–202. DOI 10.1146/annurev.neuro.24.1.167
16. Mitchell, K. J. & Johnson, M. K. (2009). Source monitoring 15 years later: what have we learned from fMRI about the neural mechanisms of source memory? *Psychological Bulletin* 135(4):638–677. DOI 10.1037/a0015849
17. Moscovitch, M., Cabeza, R., Winocur, G. & Nadel, L. (2016). Episodic memory and beyond: the hippocampus and neocortex in transformation. *Annual Review of Psychology* 67:105–134. DOI 10.1146/annurev-psych-113011-143733
18. Nadel, L. & Moscovitch, M. (1997). Memory consolidation, retrograde amnesia and the hippocampal complex. *Current Opinion in Neurobiology* 7(2):217–227. DOI 10.1016/S0959-4388(97)80010-4
19. Nadel, L., Samsonovich, A., Ryan, L. & Moscovitch, M. (2000). Multiple trace theory of human memory: computational, neuroimaging, and neuropsychological results. *Hippocampus* 10(4):352–368. DOI 10.1002/1098-1063(2000)10:4<352::AID-HIPO2>3.0.CO;2-D
20. Nairne, J. S. (2002). The myth of the encoding-retrieval match. *Memory* 10(5/6):389–395. DOI 10.1080/09658210244000216
21. Prabhakaran, V., Smith, J. A. L., Desmond, J. E., Glover, G. H. & Gabrieli, J. D. E. (1997). Neural substrates of fluid reasoning: an fMRI study of neocortical activation during performance of the Raven's Progressive Matrices Test. *Cognitive Psychology* 33(1):43–63. DOI 10.1006/cogp.1997.0659
22. Preston, A. R. & Eichenbaum, H. (2013). Interplay of hippocampus and prefrontal cortex in memory. *Current Biology* 23(17):R764–R773. DOI 10.1016/j.cub.2013.05.041
23. Preston, A. R., Shrager, Y., Dudukovic, N. M. & Gabrieli, J. D. E. (2004). Hippocampal contribution to the novel use of relational information in declarative memory. *Hippocampus* 14(2):148–152. DOI 10.1002/hipo.20009
24. Ramnani, N. & Owen, A. M. (2004). Anterior prefrontal cortex: insights into function from anatomy and neuroimaging. *Nature Reviews Neuroscience* 5(3):184–194. DOI 10.1038/nrn1343
25. Ranganath, C. & Ritchey, M. (2012). Two cortical systems for memory-guided behaviour. *Nature Reviews Neuroscience* 13(10):713–726. DOI 10.1038/nrn3338
26. Ryan, J. D., Althoff, R. R., Whitlow, S. & Cohen, N. J. (2000). Amnesia is a deficit in relational memory. *Psychological Science* 11(6):454–461. DOI 10.1111/1467-9280.00288
27. Schlichting, M. L. & Preston, A. R. (2015). Memory integration: neural mechanisms and implications for behavior. *Current Opinion in Behavioral Sciences* 1:1–8. DOI 10.1016/j.cobeha.2014.07.005
28. Shohamy, D. & Wagner, A. D. (2008). Integrating memories in the human brain: hippocampal-midbrain encoding of overlapping events. *Neuron* 60(2):378–389. DOI 10.1016/j.neuron.2008.09.023
29. Teyler, T. J. & DiScenna, P. (1986). The hippocampal memory indexing theory. *Behavioral Neuroscience* 100(2):147–154. DOI 10.1037/0735-7044.100.2.147
30. Tse, D., Langston, R. F., Kakeyama, M., Bethus, I., Spooner, P. A., Wood, E. R., Witter, M. P. & Morris, R. G. M. (2007). Schemas and memory consolidation. *Science* 316(5821):76–82. DOI 10.1126/science.1135935
31. Tulving, E. & Pearlstone, Z. (1966). Availability versus accessibility of information in memory for words. *Journal of Verbal Learning and Verbal Behavior* 5(4):381–391. DOI 10.1016/S0022-5371(66)80048-8
32. Tulving, E. & Thomson, D. M. (1973). Encoding specificity and retrieval processes in episodic memory. *Psychological Review* 80(5):352–373. DOI 10.1037/h0020071
33. van Kesteren, M. T. R., Ruiter, D. J., Fernández, G. & Henson, R. N. (2012). How schema and novelty augment memory formation. *Trends in Neurosciences* 35(4):211–219. DOI 10.1016/j.tins.2012.02.001
34. Waltz, J. A., Knowlton, B. J., Holyoak, K. J., Boone, K. B., Mishkin, F. S., Santos, M. de M., Thomas, C. R., Miller, B. L. & Lechner, K. (1999). A system for relational reasoning in human prefrontal cortex. *Psychological Science* 10(2):119–125. DOI 10.1111/1467-9280.00118
35. Winocur, G. & Moscovitch, M. (2011). Memory transformation and systems consolidation. *Journal of the International Neuropsychological Society* 17(5):766–780. DOI 10.1017/S1355617711000683
36. Winocur, G., Moscovitch, M. & Bontempi, B. (2010). Memory formation and long-term retention in humans and animals: convergence towards a transformation account of hippocampal-neocortical interactions. *Neuropsychologia* 48(8):2339–2356. DOI 10.1016/j.neuropsychologia.2010.04.016
37. Zeithamova, D., Dominick, A. L. & Preston, A. R. (2012). Hippocampal and ventral medial prefrontal activation during retrieval-mediated learning supports novel inference. *Neuron* 75(1):168–179. DOI 10.1016/j.neuron.2012.05.010
38. Zeithamova, D. & Preston, A. R. (2010). Flexible memories: differential roles for medial temporal lobe and prefrontal cortex in cross-episode binding. *Journal of Neuroscience* 30(44):14676–14684. DOI 10.1523/JNEUROSCI.3250-10.2010
