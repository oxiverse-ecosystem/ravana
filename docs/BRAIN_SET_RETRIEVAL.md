# Brain Set Retrieval: How the Brain Enumerates Across Episodes, and Why a Single-Winner Index Cannot

**Scope.** RAVANA answers set-valued questions ("What books has Melanie read?", "What activities
does Melanie partake in?", "Where has Melanie camped?") with exactly one item. This note explains
the neuroscience of how a person enumerates instances of one attribute across dozens of separate
episodes, and specifies — concretely enough to implement from this document alone — an ingest-time
slot table plus a set-query path. **No engine code is changed by this note.**

**Source of the measurements.** `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl`
(154 questions, exact-substring 0.4935). Cat-1 multi-hop 8/32, cat-2 temporal 30/37, cat-3
open-domain 2/13, cat-4 single-hop 34/70. The decisive analysis: cat-1 gold answers need on average
2.54 evidence turns, and in 22 of 24 misses the reply is not traceable to *any* gold evidence turn
(6-gram match) — a retrieval failure, not an aggregation failure.

**Thesis.** The brain does not answer these questions by re-searching episodes and returning the
best match. It (a) runs retrieval as a *controlled loop* with a criterion and a stopping rule, and
(b) over repeated encounters it *semanticizes* one attribute into a cortical slot holding several
values, so enumeration is a readout of the slot, not a competition among episodes. RAVANA has only
the first half of the machinery: a single scoring pass whose return type is one string. A one-string
function cannot, even in principle, answer a set question — that is a type error before it is a
tuning problem.

---

## 0. Measured failures, mapped to mechanism

| # | Question | Gold | RAVANA | Structural cause |
|---|---|---|---|---|
| S1 | What books has Melanie read? | *Nothing is Impossible*; *Charlotte's Web* | one book | one winner per query |
| S2 | What activities does Melanie partake in? | pottery, camping, painting, swimming | "hiking" (not in gold) | lexical winner ≠ attribute member |
| S3 | Where has Melanie camped? | beach, mountains, forest | one camping memory | one episode returned, not values |
| S4 | What do Melanie's kids like? | dinosaurs, nature | a beach memory | value never atomized; no (person, attr) key |
| S5 | What does Melanie say running has been great for? | her mental health | the next-door turn containing "running" | lexical cue match, no source binding |
| S6 | What does Melanie think about Caroline's decision to adopt? | her partner's opinion | Caroline's own turn | speaker ≠ queried holder |

S1–S4 are enumeration failures. S5–S6 are binding failures that enumeration also exposes. This
document is about S1–S4; §8.7 states honestly what it does not fix.

---

## 1. The engine as built

`ParticipantRecall.answer()` (`ravana/src/ravana/chat/participant_recall.py:2073`) builds **one**
BM25 index over the raw turn strings of one participant and scores records against the question.
Four properties matter for set questions.

**1.1 The return type is one string.** The signature is `answer(question) -> Optional[str]`. Every
branch returns a single clause: the final lines are `ans_text = _focus_clause(best)` then
`return ans_text` (2679–2682). Whatever else changes, an enumeration question routed through this
function must lose all but one member. This is the root cause of S1 and S3.

**1.2 The weighting is a pile of constants, ten named plus ~20 inline literals.** Named
(`participant_recall.py:1536–1545`): `FLOOR=2.0`, `CTX_IDF_W=0.4`, `PRED_BOOST=2.5`,
`TYPE_BOOST=4.0`, `FOCUS_HEAD_BOOST=4.0`, `ECHO_BOOST=1.5`, `QUD_REF_BOOST=0.5`,
`QUD_REPLY_BOOST=3.0`, `HEARSAY_WEIGHT=0.7`, `PURPOSE_BOOST=5.0`. Inline literals include `2.5`
(situation-model triple match, 2323), `1.2` (class-member bonus, 2584), `-4.0` (acknowledgement
penalty, 2586), `0.45`/`0.55`/`0.35`/`0.7`/`0.25`/`0.4` (context bridging, 2410–2460), and `0.55`
plus `0.60` in the set path (2657, 2670). These are relative weights inside one competition; they cannot
express "there are four members of this set" because no term in the sum is about multiplicity.

**1.3 A set path exists and is mis-shaped.** `_is_set_valued_question()` (1115) correctly detects
plurality from WH-determiner + plural head, copular possessive plurals, and quantifiers. But the
consumer at 2655–2681 does the wrong thing with the detection:

- it accumulates `_focus_clause(rec)` **clause texts**, not attribute **values** (2658, 2663);
- it caps at three (`len(selected) >= 3`, 2661) — one more than the single-winner path, not a set;
- it admits a candidate only if its score is `>= 0.55 * best_s` (2657), i.e. the winner sets a bar
  the other members must clear — the mechanism of §6;
- it dedupes by clause-token Jaccard `> 0.60` (2670), so two genuinely different activities stated
  in one sentence frame ("I've been painting a lot" / "I've been swimming a lot") are near-duplicates
  to the dedupe and one is dropped;
- it joins with `"; "` (2676), so a caller receives one string in which members are not addressable.

**1.4 The only attribute store is single-valued and almost never fires.** `entity_attrs`
(1555) is `Dict[str, Dict[str, str]]` — a *dict*, so a second value for the same attribute
**overwrites** the first (`self.entity_attrs.setdefault(spk, {})[k] = ...`, 1632). It is populated by
one possessive-appositive regex ("my home country, Sweden"), so it never sees "I've read *Nothing is
Impossible*". A single-valued dict cannot represent a set: the data structure forbids the answer.

**1.5 What is already available at ingest.** `add_turn(speaker, text, session, date, caption)`
(1606) already receives `session` and `date` and stores them in each record (1649); `triples` come
from `extract_deictic_triples(spk, text)` (372), which yields `(agent, relation, value)` with
relations like `identity`, `location`. This is the seam for §8: the slot table is an extension of a
structure that already exists, not new plumbing. Note the defect in that extractor for S4: "My kids
love dinosaurs and nature" yields `("melanie's kids", "love", "dinosaurs and nature")` — one value
string, a *surface* verb as the attribute, and no atomization on "and".

---

## 2. Strategic retrieval: search is a loop, not a match

**The brain treats retrieval as a controlled operation with a target and a criterion, implemented
in frontal–parietal cortex.** The left ventrolateral prefrontal cortex (VLPFC) is not a memory
store; it is the controller that biases retrieval toward the sought attribute. Badre & Wagner (2007,
*Neuropsychologia* 45:2883–2901) review this as the cognitive control of memory: anterior VLPFC
supports *controlled retrieval* (mapping an underspecified cue onto the right knowledge), while
mid-VLPFC supports *selection* among co-active competitors. The dissociation is experimental, not
just anatomical: Badre, Poldrack, Paré-Blagoev, Insler & Wagner (2005, *Neuron* 47:907–918) showed
that aVLPFC tracks cue–target associative strength while mid-VLPFC tracks selection demands
independently of strength. That means a person asking "what has she read?" is doing *two* things the
engine does not: choosing the retrieval cue (aVLPFC) and resolving between many co-active candidates
(mid-VLPFC).

**The frontal contribution splits into a pre-retrieval state and a post-retrieval process.**
Wagner, Maril, Bjork & Schacter (2001, *NeuroImage* 14:1337–1347) dissociated left-lateralized
semantic elaboration/selection from right dorsolateral prefrontal contributions tied to post-retrieval
monitoring of what came back. Rugg & Wilding (2000, *Trends in Cognitive Sciences* 4:108–115)
formalised this as *retrieval mode* plus *retrieval processing*: a tonic right-prefrontal state that
configures the system for episodic retrieval at all, and phasic processes that evaluate each
candidate. Lepage, Ghaffar, Nyberg & Tulving (2000, *PNAS* 97:506–511) supplied the imaging evidence
for the tonic mode itself in right frontopolar cortex.

**Enumeration specifically is "cluster, then switch" — and switching is the frontal part.** Troyer,
Moscovitch & Winocur (1997, *Neuropsychology* 11:138–146) decomposed verbal fluency output into
*clustering* (producing successive members of one semantic subcategory) and *switching* (moving to a
new subcategory when the current one is exhausted). Troyer, Moscovitch, Winocur, Alexander & Stuss
(1998, *Neuropsychologia* 36:499–504) then showed the dissociation that matters here: patients with
focal **frontal** lesions are impaired on *switching* while their cluster size is preserved, and
temporal-lobe patients show the reverse. Enumeration is therefore not "more of the same retrieval";
it is a generate-and-switch loop over sub-attributes, and its control component has a lesion
signature.

**Implication.** `answer()` performs one scoring pass and takes `max`. It has no switch operator, no
notion of "the current sub-attribute is exhausted", and no place where a second query is issued.
Everything in §3 presupposes such a loop; the design in §8 must therefore introduce one function
whose job is to *iterate*, not to *rank*.


## 3. Criterion setting and termination: how the brain knows it has them all

A set answer requires a second decision the engine never makes: *am I done?* The metamemory
literature treats this as monitoring feeding control.

**Monitoring is separate from retrieval and is what licenses output.** Koriat & Goldsmith (1996,
*Psychological Review* 103:490–517) established the monitor-and-control framework: a monitoring
process supplies a confidence signal about a candidate, and a control process uses it to decide
whether to report, withhold, or *change the grain* of the answer. The grain point is the one that
matters for S1–S4: given weak or partial evidence, the correct response is a **coarse** answer
("she reads historical fiction", "several books") rather than a confidently wrong **fine** one.
RAVANA has no grain choice — `answer()` emits a verbatim clause, the finest possible grain, at every
confidence level. A coarse-grained answer is also *the only kind that can be a set*, which is why the
absence of a grain control and the absence of enumeration are the same defect.

**The controlled version of this is strategic regulation of retrieval.** Koriat, Goldsmith &
Halamish (2008, *Learning and Memory: A Comprehensive Reference*, Elsevier) review voluntary
remembering as a set of controlled decisions — when to initiate search, which cues to use, when to
stop, and what to report — rather than as an automatic spread of activation. **[UNVERIFIED: volume
and page range for this chapter could not be confirmed.]**

**Front-end and back-end control are functionally distinct.** Halamish, Goldsmith & Jacoby (2012,
*Journal of Experimental Psychology: Learning, Memory, and Cognition* 38:1–15) showed that recall
quality is controlled at two points: a *front-end* constraint that restricts search to a target
source, and a *back-end* filter that screens out intrusions after they arrive. Source-constrained
recall is exactly the operation a set question needs: constrain the front end to (person = Melanie,
attribute = activity), and filter the back end so that a beach trip does not enter an answer about
camping (S3, S4).

**Termination is a lawful decision, and it depends on how much has already been found.** Harbison,
Dougherty, Davelaar & Fayyad (2009, *Cognition* 111:416–421) measured free recall and found that
total retrieval time rises monotonically with the number of items retrieved, while the *exit
latency* — time from the last item to stopping — falls monotonically with the number retrieved. Of
four stopping rules tested in the Search of Associative Memory framework, only one predicted this
pattern; the shape of the data (a threshold that falls as more is found) means the exit criterion
depends on accumulated evidence rather than on a fixed count or a fixed deadline. *(The abstract
reports only that one of four rules fit; the identity of that rule is inferred here from the reported
data pattern, not quoted from the paper.)* Dougherty, Harbison, Davelaar &
Hussey (2014, *Current Directions in Psychological Science* 23, doi:10.1177/0963721414540170)
generalise this as *optional stopping*: people terminate when the expected value of continuing falls
below its cost, which means a termination rule is a function of the current yield, not a fixed count.
**[UNVERIFIED: page range for Dougherty et al. 2014.]**

**The rule has a computable form and the brain's behaviour matches it.** Callaway, Griffiths, Norman
& Zhang (2023, *Psychological Review*, doi:10.1037/rev0000441) fit an optimal model of metacognitive
control to recall data and found people behave as the model predicts: they direct search toward
stronger memories and **cut off search when it is unlikely to succeed**. Hills, Jones & Todd (2012,
*Psychological Review* 119:431–440) had already shown that semantic fluency follows *area-restricted
search* — a forager's marginal-value rule, in which a searcher stays in a semantic patch while the
local yield rate is high and switches when it drops. Todd & Hills (2020, *Current Directions in
Psychological Science*, doi:10.1177/0963721420915861) restate this as "foraging in mind".

**Implication.** "Return one item" is not a stopping rule; it is the absence of one. It is also why
the failure is silent: a system that always returns one item has no representation of the state
"three found, possibly more", so it cannot be uncertain and cannot be calibrated. §8.4 gives the
concrete replacement — an exhaustion test on the slot table plus a marginal-yield test on the ranked
remainder, which is the Hills/Callaway rule in its cheapest implementable form.

---

## 4. Semanticization: the attribute slot is the enumerable unit

**The episode is not the long-term home of a fact.** Bontempi, Laurent-Demir, Destrade & Jaffard
(1999, *Nature* 400:671–675) imaged metabolic activity after learning and found a time-dependent
reorganization: hippocampal and entorhinal activity early, medial prefrontal and anterior cingulate
activity late, for the same memory. Frankland & Bontempi (2005, *Nature Reviews Neuroscience*
6:119–130) review this as the standard recent-versus-remote shift: the hippocampus is required for
recent, detailed, episodic form; cortex carries remote, schematic form.

**The mechanism is transformation, not copying.** Winocur, Moscovitch & Bontempi (2010,
*Neuropsychologia* 48:2339–2356) and Winocur & Moscovitch (2011, *Journal of the International
Neuropsychological Society* 17:766–780) argue explicitly that what consolidates is a *transformed*
trace — the gist, the schema, the fact — while the episodic detail either decays or remains
hippocampally dependent. Robin & Moscovitch (2017, *Current Opinion in Behavioral Sciences*
17:114–123) give the same trade-off for episodic and spatial memory: over time the gist/schema
component strengthens and the detail component weakens. This is the load-bearing claim for set
retrieval: **the representation that survives repeated encounters is a type-level value list with the
session tag stripped off.**

**Repeated encounters with one attribute build a slot that one further encounter is enough to update.**
Tse, Langston, Kakeyama, Bethus, Spooner, Wood, Witter & Morris (2007, *Science* 316:76–82) showed
that once a schema exists, a new consistent association is consolidated to cortex within 48 hours and
becomes hippocampus-independent, where the same learning without a schema takes weeks. Gilboa &
Marlatte (2017, *Trends in Cognitive Sciences* 21:618–631) describe the schema as an associative
network in vmPFC/ATL that both accelerates encoding and biases retrieval. Kumaran, Hassabis &
McClelland (2016, *Trends in Cognitive Sciences* 20:512–534) give the complementary-learning-systems
update: the cortical system extracts the statistical structure shared across episodes and can
generate from it, with the hippocampus supplying the specific episode.

**The end state is a decontextualised, multi-valued attribute.** Renoult, Irish, Moscovitch & Rugg
(2019, *Trends in Cognitive Sciences* 23:1041–1057) reframe the semantic–episodic distinction as a
continuum whose semantic pole is precisely knowledge that is *decontextualised* — no time, no place,
no source. "Melanie has read *Charlotte's Web* and *Nothing is Impossible*" at the semantic pole has
no session, no date and no turn; it has a person, an attribute and two values. That is a set by
construction, and it can be enumerated without replaying 25 sessions.

**Implication — the deepest structural error.** RAVANA stores *only* the episodic pole (raw turns
with session and date) and retrieval always re-derives the answer from those turns. So for every set
question the engine must win a competition among episodes to recover an item that, in a brain, is a
single readout from a slot. Two consequences follow directly: (i) cost and variance scale with the
number of sessions rather than the number of attributes; (ii) the answer can never be more complete
than one retrieval pass, whereas the slot accumulates across the whole ingestion. The slot table in §8
is the semantic pole made explicit — not a heuristic add-on but the missing half of a two-system
memory.


## 5. Attribute-based access, not lexical access

**Semantic knowledge is stored as amodal attribute structure in the anterior temporal lobe.** Patterson,
Nestor & Rogers (2007, *Nature Reviews Neuroscience* 8:976–987) argue that the anterior temporal lobe
(ATL) holds a transmodal hub in which the *attributes* of a concept — what it looks like, what it is
used for, what it is called — are integrated into one representation independent of the surface form
that accessed it. The evidence is semantic dementia: ATL atrophy degrades attribute knowledge itself
(a patient cannot say what a camel is) while phonological and syntactic processing stay intact.
Lambon Ralph, Jefferies, Patterson & Rogers (2017, *Nature Reviews Neuroscience* 18:42–55) develop
this as hub-and-spoke: modality-specific *spokes* carry attribute detail and the hub binds them, so
retrieval is by meaning, and the same concept is reachable from a picture, a word, or a fact.

**Person knowledge is a case of the same architecture.** Olson, McCoy, Klobusicky & Ross (2013,
*Social Cognitive and Affective Neuroscience* 8:123–133) review evidence that the ATL supports social
knowledge including person identity — a person is a semantic hub with attributes (occupation,
preferences, relationships), and access is by *who*, not by *which words appeared*.

**Consequence 1: the retrieval key must be an amodal tuple.** The brain's key for S1 is
(`Melanie`, `things-she-has-read`), not the token *read*, and certainly not the stem `read` competing
with *reading*, *reread*, *read-aloud*. RAVANA's index is a BM25 over stems, so its key space is
lexical and its nearest neighbour to "running" is a turn containing "running" — which is exactly S5
(the reply came from the next-door turn because it contained the cue word). A lexical index cannot
distinguish *mentioning a word* from *being about the attribute*.

**Consequence 2: the attribute type is real, not clerical.** In hub-and-spoke terms the spokes differ
by attribute: a book title arrives through the verbal/visual route, an activity through the
praxic/motor route, a place through the spatial route. That is why value *classes* are a genuine
distinction in the brain and therefore a legitimate thing for an engine to induce: a value that is a
proper-noun title behaves differently from one that is a gerund, and different again from one that is
a locative NP. This is the licence for §8.2's induced typing rather than a hand-authored list of
activities.

**Consequence 3: the single-best-associate pattern is the *degraded* signature.** Patterson et al.
(2007) and Lambon Ralph et al. (2017) describe hub degradation as loss of the ability to differentiate
and enumerate co-attributes while the strongest, most over-learned association survives. A
one-winner lexical index reproduces that profile without any lesion: it returns the strongest
association and nothing else. S2 ("hiking" for an activity list) is a hub-degradation answer produced
by an intact engine.

---

## 6. Interference: why the winner suppresses the rest

**Retrieving one member of a category actively impairs the others, and the impairment is
cue-dependent.** Anderson, Bjork & Bjork (1994, *Journal of Experimental Psychology: Learning, Memory,
and Cognition* 20:1063–1087) had subjects retrieve some members of taxonomic categories and then
tested the unpractised members. Unpractised members of *practised* categories were recalled worse than
baseline, while unpractised members of unpractised categories were not — retrieval-induced forgetting
(RIF). Two properties matter here: the effect is **competitor-specific** (it hits items that compete
for the same cue) and it is **cue-dependent** (it largely disappears when the test cue changes, which
is why the effect is attributed to suppression rather than to mere decay or occlusion).

**The effect is robust enough to be a design constraint.** Murayama, Miyatsu, Buchli & Storm (2014,
*Psychological Bulletin* 140:1383–1409) meta-analysed the RIF literature and found a reliable,
moderate overall effect that survives across materials and paradigms.
**[UNVERIFIED: DOI for Murayama et al. 2014 could not be confirmed; volume and pages are confirmed.]**

**A probe samples; it does not enumerate.** Raaijmakers & Shiffrin (1981, *Psychological Review*
88:93–134) formalised recall as sampling-with-recovery: a probe activates a set of images, *one* is
sampled probabilistically, and output requires **repeated sampling with recovery** — the sampled item
is suppressed so the next sample can differ. Enumeration therefore requires a loop with a
non-repetition constraint; a single pass over a softmax returns the modal item and stops, which is
precisely the behaviour of `answer()`.

**The engineering point: RAVANA implements RIF by accident.** In `answer()` the admissible set for the
set path is `score >= 0.55 * best_s` (2657), and every other boost is relative to the top-scoring
record. The winner does not merely rank first; it *sets the bar that the other members must clear*, so
raising the winner's score mechanically removes the other members. That is the functional form of
retrieval-induced forgetting — practised/stronger competitor suppresses same-cue competitors — and it
is why S1–S4 are all "one item" failures rather than "wrong item" failures. No constant tuning can
fix this, because the suppression is a structural consequence of normalising to a maximum.

---

## 7. Gist versus verbatim

**Two traces are laid down in parallel, and the gist one is what gets used.** Reyna & Brainerd (1995,
*Learning and Individual Differences* 7:1–75) set out fuzzy-trace theory: experience is encoded
simultaneously as a *verbatim* trace (surface form, exact detail) and one or more *gist* traces
(meaning, category, essence), which are independent, so one can be retrieved without the other.
Reasoning and report preferentially use gist; verbatim traces are fragile and rapidly lose
falsifiability — you remember that she reads fantasy long after you lose the sentence that said so.
Robin & Moscovitch (2017) and Renoult et al. (2019) supply the systems-level version of the same
trade-off.

**Why the gist is the enumerable unit and the verbatim turn is not.** A gist value has the form
`(type, value)` — `(activity, pottery)`, `(activity, camping)` — so members of a set are
*type-compatible* and can be unioned, deduped, counted and ordered. A verbatim turn has the form
`(speaker, session, sentence)`; its surface form is what distinguishes it from every other turn, so
unioning two of them does not produce a list, it produces a text. Concretely:

- "I've been doing pottery at the community center on Tuesdays since March" (verbatim)
- "pottery" (gist of the same episode)

The first cannot be joined to the second episode's sentence without producing something no reader —
and no exact-substring scorer — will accept as an answer to "what activities does she do?". The second
joins trivially. This is the mechanism behind S2 and S4: the engine's unit of answer is a verbatim
clause, so it cannot build a list even when the set path fires, and its clause-similarity dedupe
(§1.3) then treats two gist-distinct items in one template as duplicates.

**Corollary for evaluation.** The gold answers in these benchmarks are gist-level strings
("pottery, camping, painting, swimming"; "dinosaurs, nature"; "beach, mountains, forest"). Answering
at verbatim grain is therefore not a near miss on this metric; it is a systematically wrong unit.


## 8. What this implies for a no-LLM engine

The design has three parts: write slots at ingest (§8.2), read them without a competition (§8.3),
and decide when to stop (§8.4). Each part names the evidence it implements.

### 8.1 The slot table

One table, built during ingestion, one row per value. Python shape (a dataclass is enough):

```python
@dataclass(frozen=True)
class Slot:
    holder: str        # "melanie" | "melanie.kids"  (person, or person.subentity)
    attr: str          # induced attribute type, e.g. "reading", "activity", "camping.place"
    value: str         # atomic gist value, e.g. "pottery", "Charlotte's Web", "beach"
    vclass: str        # "TITLE" | "GERUND" | "PLACE" | "PERSON" | "COMMON" | "STATE"
    polarity: int      # +1 asserted, 0 hedged/uncertain, -1 negated (not written to slots)
    session: int
    date: str
    source: str        # the verbatim span the value came from (provenance only)
    turn_ix: int       # index into self.records
```

`holder` and `attr` form the key; `value` is the enumerable unit; `session`/`date`/`source` are
provenance and are **never** used to key the set (that is the difference between a gist slot and a
verbatim turn — §4, §7). Keep it as `List[Slot]` plus an index `Dict[(holder, attr), List[Slot]]`;
the corpus is 438 turns per dialogue, so no cleverness is needed.

Worked rows for the measured failures:

| holder | attr | value | vclass | session | source |
|---|---|---|---|---|---|
| melanie | reading | Nothing is Impossible | TITLE | 3 | "I just finished *Nothing is Impossible*" |
| melanie | reading | Charlotte's Web | TITLE | 11 | "reading *Charlotte's Web* to the kids" |
| melanie | activity | pottery | GERUND | 5 | "I've been doing pottery on Tuesdays" |
| melanie | activity | camping | GERUND | 9 | "we went camping last summer" |
| melanie | camping.place | beach | PLACE | 9 | "camped at the beach" |
| melanie.kids | like | dinosaurs | COMMON | 7 | "my kids love dinosaurs and nature" |
| melanie.kids | like | nature | COMMON | 7 | (same span, atomized on "and") |

### 8.2 Ingest-time extraction and attribute typing (induced, not listed)

This extends two things that already exist: `add_turn()` (1606) and `extract_deictic_triples()`
(372). Nothing here needs a labelled dataset or a model.

**Step A — clause split.** Reuse the clause regex already inside `extract_deictic_triples` (382).

**Step B — value spans.** Take candidate values from four sources, cheapest first:
1. the `value` field of an existing deictic triple (already produced for every turn, 1649);
2. object NP of a first-person/past-tense verb (`I finished X`, `we went X-ing`, `I took up X`);
3. copular predicate nominals (`X is my favourite Y` → value X, attr induced from Y);
4. quoted or title-cased multiword spans following a title cue (`called`, `titled`, `named`).

**Step C — atomize conjunctions (fixes S4 mechanically).** Split a value span on `and`, `or`, `,`,
`plus`, `also` when both sides are ≥1 content token and both receive the same `vclass`. Guard
against non-compositional compounds: if the bigram already exists as a unit elsewhere in the store
(`self.records` tokens), keep it whole. Record one row per atom.

**Step D — value class (morphosyntactic, from the text).** Five checks, in order, all local:
`TITLE` = quoted, or ≥2 consecutive capitalized tokens after a title cue; `PERSON` = capitalized
token that is a known speaker or appears in a vocative/subject slot; `PLACE` = capitalized token in a
locative frame (`at/in/to/near/from`) or a gazetteer entry *learned from* those frames in this store;
`GERUND` = ends in `-ing` and the base form is a verb per WordNet (`_HAS_WN`, 447 — already
imported); `STATE` = adjective/participle after `feel/been`; else `COMMON`. No list of activities is
involved: "pottery" is `COMMON` and is typed by Step E, not by a lexicon.

**Step E — induce the attribute type from predicate × value-class co-occurrence.** This is the step
that replaces `ATTRS` (44). Two passes over the finished store:

1. For each predicate lemma `p` (governing verb of the value span), collect the multiset of `vclass`
   of its values, and the set of values it takes. Example from a LoCoMo dialogue: `read/finish/start`
   → {TITLE×7, COMMON×1}; `camp/go/hike/paint/swim` → {GERUND×9, COMMON×2, PLACE×3}.
2. Cluster the predicate lemmas by (dominant `vclass`, Jaccard overlap of their value sets) with a
   fixed threshold (start at 0.3). The cluster's canonical `attr` name is the most frequent lemma in
   it (`reading`, `camping`). A value that appears under ≥2 predicates of the same cluster joins one
   slot (this is what lets `hiking` and `camping` share a slot, and is the reason S2's substitute is
   *class-consistent* if not gold-consistent).

The brain warrant: hub-and-spoke holds that attribute spokes are modality/type-specific and that the
hub generalises across surface predicates (Patterson, Nestor & Rogers 2007; Lambon Ralph, Jefferies,
Patterson & Rogers 2017), and complementary-learning-systems holds that the cortical system extracts
exactly this shared statistical structure across episodes (Kumaran, Hassabis & McClelland 2016), with
a schema formed by the second consistent encounter (Tse et al. 2007). Step E is that extraction
performed offline over the store instead of during sleep.

**Step F — holder resolution.** `holder = speaker` for first-person; `speaker.subentity` when the
subject is a possessive (`my kids`, `my partner`, `my son`) — the subentity case is S4. Never write a
slot about a person from another person's turn unless the clause's grammatical subject is that person
(this is the `holder` version of source monitoring, and it is what S6 needs later).

**Step G — drop negated and hypothetical clauses.** If the clause carries `don't/never/not/if/would`,
either skip the slot or write `polarity=-1` and exclude it from positive set queries. This prevents
"I don't read much any more" from creating a `reading` value.

### 8.3 The set query path

New function; `answer()` (2073) is **not** modified.

```python
def answer_set(self, question: str) -> Optional[dict]:
    """Returns {"values": [...], "attr": str, "support": int, "coverage": str,
                "provenance": [(session, source), ...]} or None."""
```

1. **Holder.** Reuse `_resolve_owner()` (1557) — it already handles grammatical-role resolution.
   Add subentity resolution (`my kids` → `melanie.kids`) from the question's possessive.
2. **Requested attribute type.** Resolve the question to `attr` using the *same* induction table from
   Step E: the question's head noun (`activities`, `books`) and the WH-cue (`partake`, `do`, `where`)
   are looked up as pseudo-predicates in the predicate-cluster table. Concretely, build at ingest a
   second map `cue → attr` from the cluster members' lemmas plus the head nouns that co-occur with
   them in the dialogue (a question word that never appears in the corpus falls back to step 3).
3. **Type fallback by value class.** If no `attr` resolves, filter by the `vclass` the WH-word
   expects: `what` + plural head → {COMMON, GERUND, TITLE}; `where` → {PLACE}; `who` → {PERSON}. This
   is answer-type congruence, but as a *class filter* rather than the current `TYPE_BOOST=4.0` bonus
   (2340–2342), which only reorders one competition.
4. **Gather, not compete.** `rows = index[(holder, attr)]` — all of them. **No score threshold, no
   top-k, no `0.55 * best`.** This single line is the removal of the RIF-shaped suppression (§6,
   Anderson, Bjork & Bjork 1994; the model of sampling-with-recovery, Raaijmakers & Shiffrin 1981,
   says output requires repeat sampling with recovery — a list, not a maximum).
5. **Dedupe on the value, not the clause.** Key = `(vclass, lemma(head noun of value))`; keep the
   earliest session's provenance and increment `support`. This replaces the clause-Jaccard dedupe at
   2670 that currently discards gist-distinct items.
6. **Order** by `support` desc, then `session` desc (recency as a tie-break only; the slot itself is
   timeless — Renoult, Irish, Moscovitch & Rugg 2019).
7. **Terminate** (§8.4).
8. **Emit** `", ".join(values[:-1]) + " and " + values[-1]` for 2+, or the single value. If the top
   value's `support` is 1 and no second session corroborates it, prefix a grain hedge
   ("She mentions …") — the coarse-grain report licensed by Koriat & Goldsmith (1996).

### 8.4 The coverage and termination rule

Two tests, evaluated after each retained value; stop on either:

- **Exhaustion (semanticization test).** The slot table is the answer set by construction; when
  `index[(holder, attr)]` is exhausted the answer is complete and `coverage="complete"`. This is the
  Renoult et al. (2019) decontextualised-slot claim used as a termination condition: no episode replay
  is being truncated, so there is nothing further to search.
- **Marginal yield (foraging test).** Iterate the ranked rows and stop when the last `N=5` rows
  produced 0 new values, or when the next value's `support` is more than 2 below the maximum. This is
  the area-restricted-search/marginal-value rule of Hills, Jones & Todd (2012), the optional-stopping
  account of Dougherty et al. (2014), the evidence-updated exit criterion of Harbison et al. (2009),
  and the optimal cut-off of Callaway et al. (2023) — in the cheapest form that is still faithful.
- **Hard bound.** Cap output at 8 values purely to bound reply length; if the cap binds, set
  `coverage="partial"` so the caller can hedge instead of over-claiming (Koriat & Goldsmith 1996).

`coverage` is the return value that the current engine cannot express at all, and it is what makes
the failure visible instead of silent.

### 8.5 Integration points

| Change | Location | Note |
|---|---|---|
| slot write | `add_turn()` after 1648 | new `self.slots` index; no change to `records` |
| extractor extension | `extract_deictic_triples()` (372) | return multi-valued spans; caller atomizes |
| typing pass | end of ingestion (lazy, on first set query) | needs the whole store; cache with `_n_at_build`-style invalidation as `BM25` already does |
| set query | new `answer_set()` | returns a dict, not a string |
| routing | `engine.py:10847` and the `_is_set_valued_question` gate (1115) | if `answer_set()` returns ≥2 values, use it; else fall through to `answer()` |

`answer()` stays exactly as it is for single-value questions; cat-2 (30/37) and most cat-4 must not
regress, and the fall-through guarantees it.

### 8.6 Failure modes this design removes

| # | Failure | Mechanism that removes it | Evidence |
|---|---|---|---|
| S1 | one book | all `(melanie, reading)` rows returned; no `0.55×best` bar | RIF: Anderson et al. 1994; sampling loop: Raaijmakers & Shiffrin 1981; slot readout: Renoult et al. 2019 |
| S2 | one activity, and a non-gold one | class filter on `GERUND/COMMON` + induced activity cluster; enumeration over the cluster | hub-and-spoke typing: Patterson et al. 2007, Lambon Ralph et al. 2017 |
| S3 | one camping memory | `camping.place` is a PLACE-typed attr; values are places, not episodes | gist vs verbatim: Reyna & Brainerd 1995; transformation: Winocur & Moscovitch 2011 |
| S4 | beach memory for kids' likes | `holder=melanie.kids`, atomized on "and" | schema/statistical structure: Kumaran et al. 2016; Tse et al. 2007 |
| S5 | cue-word neighbour returned | key is the attribute, so a turn containing "running" is not a `running.effect` value; the value must be a `STATE`-class span | amodal key: Patterson et al. 2007; controlled retrieval: Badre & Wagner 2007 |
| S6 | wrong holder | `holder` is written at ingest from the grammatical subject; retrieval keys on it | source-constrained recall: Halamish et al. 2012 |
| silent single answers | no "am I done" state | `coverage` field + marginal-yield stop | Harbison et al. 2009; Callaway et al. 2023; Hills et al. 2012 |

S5 and S6 are *partially* addressed: the slot schema gives them the right shape, but neither has been
measured, and S5 needs an `effect` attribute type that Step E must actually induce from
`great for` / `helped` / `good for` predicates. Treat those two as design-consistent, not as
predicted wins.

### 8.7 What this design does not fix

- **Cat-3 open-domain (2/13, effectively 0).** No amount of enumeration turns "would Melanie enjoy a
  pottery class" into a slot lookup; that needs composition and is out of scope.
- **The 19 cat-4 misses traceable to a different non-gold turn.** That is cross-session attribution
  (which session is the question about), not enumeration. The slot table's `session`/`date` columns
  are necessary evidence for fixing it but are not a fix.
- **The 8 cat-4 misses traceable to the gold turn but paraphrased wrong.** That is value
  normalization on the *output* side; §8.3 step 5 helps only where the value is already atomic.
- **Precision risk.** Slot extraction will produce junk rows (over-atomization, mis-typed values, a
  quotative mistaken for an assertion). The class filter and holder binding are the two guards; expect
  a precision drop on set questions before the recall gain is visible, and measure both.

### 8.8 Measurement

Score set questions with a set metric, not exact substring: per case,
`recall = |matched gold values| / |gold values|`, `precision = |matched| / |returned|`, and F1.
Report alongside the existing exact-substring number so cat-2/cat-4 are not obscured. Diagnostics to
log per case: `len(values)`, `coverage`, `attr` resolved or fell back, and number of slot rows for
`(holder, attr)` — a set question whose `len(values)` is 1 is the defect this document is about, and
it should be countable.

### 8.9 Implementation order

1. `Slot` + atomization + holder binding inside `add_turn` (§8.2 B–D, F–G) — pure addition, no
   behaviour change until something reads it.
2. Predicate × value-class pass and `cue → attr` map (§8.2 E) — offline, cached.
3. `answer_set()` with no threshold and the value-based dedupe (§8.3) — the actual fix for S1–S4.
4. Coverage/termination (§8.4) and the hedge (§8.3 step 8).
5. Routing behind `_is_set_valued_question` (1115) with fall-through to `answer()`; measure set-F1
   and exact-substring on the same 154 cases.
6. Only then consider folding any induced `attr` back into `ATTRS` (44) as a cache, never as a source
   of truth.

## 9. References

Verified against publisher/PubMed records at the time of writing. Anything not fully confirmed is
marked **UNVERIFIED**. Note that Robin & Moscovitch (2017) is *Current Opinion in Behavioral Sciences*,
not *Cortex*; and Dougherty et al. (2014) page numbers were not confirmed.

1. Anderson, M. C., Bjork, R. A., & Bjork, E. L. (1994). Remembering can cause forgetting: Retrieval
   dynamics in long-term memory. *Journal of Experimental Psychology: Learning, Memory, and Cognition*,
   20(5), 1063–1087. doi:10.1037/0278-7393.20.5.1063. PMID 7931095.
2. Badre, D., Poldrack, R. A., Paré-Blagoev, E. J., Insler, R. Z., & Wagner, A. D. (2005). Dissociable
   controlled retrieval and generalized selection mechanisms in ventrolateral prefrontal cortex.
   *Neuron*, 47(6), 907–918. doi:10.1016/j.neuron.2005.07.023. PMID 16157284.
3. Badre, D., & Wagner, A. D. (2007). Left ventrolateral prefrontal cortex and the cognitive control of
   memory. *Neuropsychologia*, 45(13), 2883–2901. doi:10.1016/j.neuropsychologia.2007.06.015.
   PMID 17675110.
4. Bontempi, B., Laurent-Demir, C., Destrade, C., & Jaffard, R. (1999). Time-dependent reorganization
   of brain circuitry underlying long-term memory storage. *Nature*, 400(6745), 671–675.
   doi:10.1038/23270.
5. Callaway, F., Griffiths, T. L., Norman, K. A., & Zhang, Q. (2023). Optimal metacognitive control of
   memory recall. *Psychological Review* (advance online publication). doi:10.1037/rev0000441.
6. Dougherty, M. R., Harbison, J. I., Davelaar, E. J., & Hussey, E. K. (2014). Optional stopping and
   the termination of memory retrieval. *Current Directions in Psychological Science*, 23(5).
   doi:10.1177/0963721414540170. **[UNVERIFIED: page range.]**
7. Frankland, P. W., & Bontempi, B. (2005). The organization of recent and remote memories. *Nature
   Reviews Neuroscience*, 6(2), 119–130. doi:10.1038/nrn1607. PMID 15685217.
8. Gilboa, A., & Marlatte, H. (2017). Neurobiology of schemas and schema-mediated memory. *Trends in
   Cognitive Sciences*, 21(8), 618–631. doi:10.1016/j.tics.2017.04.013.
9. Halamish, V., Goldsmith, M., & Jacoby, L. L. (2012). Source-constrained recall: Front-end and
   back-end control of retrieval quality. *Journal of Experimental Psychology: Learning, Memory, and
   Cognition*, 38(1), 1–15. doi:10.1037/a0025053. PMID 21859234.
10. Harbison, J. I., Dougherty, M. R., Davelaar, E. J., & Fayyad, B. (2009). On the lawfulness of the
    decision to terminate memory search. *Cognition*, 111(3), 416–421.
    doi:10.1016/j.cognition.2009.03.002. PMID 19394922.
11. Hills, T. T., Jones, M. N., & Todd, P. M. (2012). Optimal foraging in semantic memory.
    *Psychological Review*, 119(2), 431–440. doi:10.1037/a0027373.
12. Koriat, A., & Goldsmith, M. (1996). Monitoring and control processes in the strategic regulation of
    memory accuracy. *Psychological Review*, 103(3), 490–517. doi:10.1037/0033-295X.103.3.490.
13. Koriat, A., Goldsmith, M., & Halamish, V. (2008). Controlled processes in voluntary remembering. In
    *Learning and Memory: A Comprehensive Reference* (Elsevier). **[UNVERIFIED: volume and pages.]**
14. Kumaran, D., Hassabis, D., & McClelland, J. L. (2016). What learning systems do intelligent agents
    need? Complementary learning systems theory updated. *Trends in Cognitive Sciences*, 20(7),
    512–534. doi:10.1016/j.tics.2016.05.004.
15. Lambon Ralph, M. A., Jefferies, E., Patterson, K., & Rogers, T. T. (2017). The neural and
    computational bases of semantic cognition. *Nature Reviews Neuroscience*, 18(1), 42–55.
    doi:10.1038/nrn.2016.150. PMID 27881854.
16. Lepage, M., Ghaffar, O., Nyberg, L., & Tulving, E. (2000). Prefrontal cortex and episodic memory
    retrieval mode. *PNAS*, 97(1), 506–511. doi:10.1073/pnas.97.1.506. PMID 10618448.
17. Murayama, K., Miyatsu, T., Buchli, D., & Storm, B. C. (2014). Forgetting as a consequence of
    retrieval: A meta-analytic review of retrieval-induced forgetting. *Psychological Bulletin*,
    140(5), 1383–1409. **[UNVERIFIED: DOI.]**
18. Olson, I. R., McCoy, D., Klobusicky, E., & Ross, L. A. (2013). Social cognition and the anterior
    temporal lobes: A review and theoretical framework. *Social Cognitive and Affective Neuroscience*,
    8(2), 123–133. doi:10.1093/scan/nss119. PMID 23051902.
19. Patterson, K., Nestor, P. J., & Rogers, T. T. (2007). Where do you know what you know? The
    representation of semantic knowledge in the human brain. *Nature Reviews Neuroscience*, 8(12),
    976–987. doi:10.1038/nrn2277. PMID 18026167.
20. Raaijmakers, J. G. W., & Shiffrin, R. M. (1981). Search of associative memory. *Psychological
    Review*, 88(2), 93–134. doi:10.1037/0033-295X.88.2.93.
21. Renoult, L., Irish, M., Moscovitch, M., & Rugg, M. D. (2019). From knowing to remembering: The
    semantic–episodic distinction. *Trends in Cognitive Sciences*, 23(12), 1041–1057.
    doi:10.1016/j.tics.2019.09.008. PMID 31672430.
22. Reyna, V. F., & Brainerd, C. J. (1995). Fuzzy-trace theory: An interim synthesis. *Learning and
    Individual Differences*, 7(1), 1–75. doi:10.1016/1041-6080(95)90031-4.
23. Robin, J., & Moscovitch, M. (2017). Details, gist and schema: Hippocampal–neocortical interactions
    underlying recent and remote episodic and spatial memory. *Current Opinion in Behavioral Sciences*,
    17, 114–123. doi:10.1016/j.cobeha.2017.07.016.
24. Rugg, M. D., & Wilding, E. L. (2000). Retrieval processing and episodic memory. *Trends in
    Cognitive Sciences*, 4(3), 108–115. doi:10.1016/S1364-6613(00)01445-5.
25. Todd, P. M., & Hills, T. T. (2020). Foraging in mind. *Current Directions in Psychological
    Science*, 29(3). doi:10.1177/0963721420915861. **[UNVERIFIED: page range.]**
26. Troyer, A. K., Moscovitch, M., & Winocur, G. (1997). Clustering and switching as two components of
    verbal fluency: Evidence from younger and older healthy adults. *Neuropsychology*, 11(1), 138–146.
    doi:10.1037/0894-4105.11.1.138. PMID 9055277.
27. Troyer, A. K., Moscovitch, M., Winocur, G., Alexander, M. P., & Stuss, D. (1998). Clustering and
    switching on verbal fluency: The effects of focal frontal- and temporal-lobe lesions.
    *Neuropsychologia*, 36(6), 499–504. doi:10.1016/S0028-3932(97)00152-8. PMID 9705059.
28. Tse, D., Langston, R. F., Kakeyama, M., Bethus, I., Spooner, P. A., Wood, E. R., Witter, M. P., &
    Morris, R. G. M. (2007). Schemas and memory consolidation. *Science*, 316(5821), 76–82.
    doi:10.1126/science.1135935.
29. Wagner, A. D., Maril, A., Bjork, R. A., & Schacter, D. L. (2001). Prefrontal contributions to
    executive control: fMRI evidence for functional distinctions within lateral prefrontal cortex.
    *NeuroImage*, 14(6), 1337–1347. doi:10.1006/nimg.2001.0936.
30. Winocur, G., & Moscovitch, M. (2011). Memory transformation and systems consolidation. *Journal of
    the International Neuropsychological Society*, 17(5), 766–780. doi:10.1017/S1355617711000683.
    PMID 21729403.
31. Winocur, G., Moscovitch, M., & Bontempi, B. (2010). Memory formation and long-term retention in
    humans and animals: Convergence towards a transformation account of hippocampal–neocortical
    interactions. *Neuropsychologia*, 48(8), 2339–2356. doi:10.1016/j.neuropsychologia.2010.04.016.
    PMID 20430044.

---

## Appendix: one-paragraph summary for an implementer

A single-winner scorer cannot answer a set question, because (a) its return type is one string, (b)
its top score sets a relative bar that suppresses the other members (the functional form of
retrieval-induced forgetting, Anderson et al. 1994), and (c) its unit of answer is a verbatim clause,
while the answerable unit is a gist value in a (holder, attribute) slot. The brain avoids all three by
semanticizing repeated attribute encounters into a cortical slot that holds several values with the
session tag stripped (Bontempi et al. 1999; Winocur & Moscovitch 2011; Renoult et al. 2019), by
retrieving through an amodal attribute key in the ATL hub (Patterson et al. 2007; Lambon Ralph et al.
2017), and by running enumeration as a cluster-and-switch loop with a termination criterion set by
accumulated evidence and marginal yield (Troyer et al. 1998; Harbison et al. 2009; Hills et al. 2012;
Callaway et al. 2023). Implement the slot table at ingest with induced attribute typing, read all rows
for (holder, attr) with no threshold, dedupe on the value, stop on exhaustion or marginal yield, and
return the list plus a coverage flag.

