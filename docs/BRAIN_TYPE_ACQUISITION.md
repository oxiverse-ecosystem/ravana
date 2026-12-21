# How the brain acquires semantic attribute types from exposure — and the inventory RAVANA must learn

**Status:** research brief + mechanism spec. No engine code changed, no benchmark run. **Question.** RAVANA stores dialogue facts
but cannot match *identity* to "transgender woman", *relationship status* to "single", *activities* to "pottery, camping".
Distances are flat (73/73/73/72 across weightings) because question word and stored value never co-occur, so no surface metric
separates the right value from any other. The missing piece is an **acquired type inventory**: slots, and for each slot a learned
distribution over the fillers that belong in it. **Tags:** `[STATED]` the paper says it; `[DERIVED]` arithmetic or direct
implication; `[UNCONSTRAINED]` the brain evidence is silent — an engineering choice to measure, not borrow.

## 1. What kind of knowledge is "single is a relationship state"?

**1.1 Graded structure, no boundaries — not a definition, not a label on a word.** Rosch & Mervis (1975, *Cognitive Psychology* 7:573–605) show membership is predicted by
family resemblance — shared features with other members — and typicality is continuous. McCloskey & Glucksberg (1978, *Memory &
Cognition* 6:462–472) found borderline items subjects judge neither clearly in nor out. Most everyday categories have no
necessary-and-sufficient features, so `single -> RELATIONSHIP_STATUS` stored as a tuple records the *output* of categorization
while skipping the computation that produces it.

**1.2 The basic level is the entry point.** Rosch, Mervis, Gray, Johnson & Boyes-Braem (1976, *Cognitive Psychology* 8:382–439)
and Rosch (1978, in *Cognition and Categorization*, 27–48): categories form a hierarchy and one level — the *basic* level —
maximises within-category similarity relative to between-category similarity, carries the common shape and motor program, is named
first by children, and has the shortest, most frequent labels. For RAVANA: `RELATIONSHIP_STATUS` and `IDENTITY` are basic-level
slots; `PERSON_PROPERTY` is too coarse (swallows age, mood, job, identity), `MARITAL_STATUS_SUBTYPE_4` too fine (never enough
instances). **Build the inventory at the level where a slot has both many fillers and low filler-to-filler dissimilarity.**

**1.3 Prototype and exemplar are both statistical; neither is definitional.** Nosofsky (1986, *JEP: General* 115:39–57) formalises
categorization as similarity to stored exemplars with attention weights learned from feedback. Smith & Minda (1998, *JEP: LMC*
24:809–824) fit the *same* data with a prototype model in early epochs and an exemplar model later — abstraction is a summary of
exemplars, not a rival. Ashby & Maddox (2005, *Annual Review of Psychology* 56:149–178) review the competition and conclude
multiple systems coexist. **Operationally: keep exemplars, maintain a running centroid, use the centroid when data are thin.**

**Why polymorphism decides the architecture.** "single", "married", "divorced", "widowed", "dating" share almost no features with
each other. They cohere because they answer the same question and fill the same predicate role. This is the load-bearing
structural fact: **type membership is a property of the slot, not of the filler.** Clustering value strings alone cannot recover
it; the evidence must be *which predicate the value filled, and what else filled it*.

**1.4 Theories cohere categories but are prior knowledge.** Murphy & Medin (1985, *Psychological Review* 92:289–316): categories
cohere because of causal-explanatory theories (bones go with dogs because dogs eat bones), which is why "transgender woman is an
identity" feels necessary rather than statistical. But the theory is prior; for a system with no innate theory, theory-based
categorization is `[UNCONSTRAINED]` — a later constraint, not the acquisition mechanism.

**1.5 Statistics are sufficient, and infants use them.** Saffran, Aslin & Newport (1996, *Science* 274:1926–1928): 8-month-olds
segment words from transitional probabilities after **2 minutes** of exposure. The load-bearing result for us is Lany & Saffran
(2010, *Psychological Science* 21:284–291): infants heard an artificial language in which **distributional cues (a determiner-like
frame) reliably marked two word categories**; only the cued group then learned word–picture associations *and generalised to novel
category members*. `[STATED]` Distributional category structure **enables** later semantic generalisation, and the reverse order
fails. Learn the slot from the frame first, then attach values.

## 2. Selectional preferences: a predicate expects a distribution over classes

**2.1 The formal object.** Resnik (1996, *Cognition* 61:127–159) defines a selectional constraint information-theoretically, not
as a rule: a taxonomic class hierarchy over nouns (he used WordNet); `P(c | p, r)`, the probability predicate `p` in role `r`
takes a class-`c` argument, estimated from observed co-occurrence; selectional **strength** `S(p,r) = D(P(c|p,r) || P(c))`, the KL
divergence from the class prior; and **association** `A(c) = P(c|p,r)·log[P(c|p,r)/P(c)] / S`, ranking preferred classes.
`[STATED]` His implemented model learned these from naturally occurring text and predicted adult plausibility judgements; anomaly
came out **graded**, which he argues is why definitional selectional restrictions failed empirically. This is exactly what RAVANA
needs: not `identity -> [word list]` but `identity -> distribution over learned classes`, from which "transgender woman" scores
high and "pottery" low.

**2.2 Distributional successors.** Erk (2007, *ACL*) replaces the taxonomy with similarity to prototype fillers — the variant that
survives small counts, because it backs off to prototypes instead of needing per-class counts. Bergsma, Lin & Goebel (2008,
*EMNLP*) learn preferences discriminatively from unlabelled text. Baroni & Lenci (2010, *Computational Linguistics* 36:673–721)
generalise to third-order distributional tensors. `[STATED]` All report usable preferences at 10⁸–10⁹ tokens; none report a
working estimate below ~10³ predicate–argument pairs.

**2.3 Neuroscience of role–filler fit.** Kuperberg, Sitnikova, Caplan & Holcomb (2003, *Cognitive Brain Research* 17:117–129) is
the sharpest result. *"For breakfast the eggs would only eat…"*: the verb assigns **agent**, eggs are inanimate and a likely
**theme**. `[STATED]` The animacy/role violation produced a **P600** (N400 only marginal); a pragmatic violation that required no
role reassignment produced a clean **N400**. Their interpretation: the parser detects the filler does not fit the assigned role
and attempts a **structural repair — reassigning agent to theme**. That is precisely *filler does not fit this slot; try another
slot in the same predicate*, and it is a different signal from semantic oddity. Hagoort, Hald, Bastiaansen & Petersson (2004,
*Science* 304:438–441) showed world-knowledge violations ("Dutch trains are white") elicit an N400 of the same latency and
topography as lexical-semantic violations: `[STATED]` type/world knowledge is integrated in the same ~250–500 ms window, not
checked afterwards. Kuperberg (2007, *Brain Research* 1146:23–49) and Kuperberg & Jaeger (2016, *Language, Cognition and
Neuroscience* 31:32–59) frame comprehension as probabilistic prediction over role–filler combinations, with N400 indexing
prediction error.

**2.4 Operational form.** A slot stores (i) `P(c | p, r)`, (ii) `S`, (iii) observed fillers with counts. At comprehension a filler's cost is
`-log P(class(f) | p, r)`; high cost flags a probable **mis-parse (role reassignment)**, not a false fact. Low `S` means the predicate is
permissive and the slot carries no typing information — record that, do not default to "unknown class". `[DERIVED]`

## 3. Complementary Learning Systems: two timescales, and what "enough exposure" means

**3.1 The architecture claim.** McClelland, McNaughton & O'Reilly (1995, *Psychological Review* 102:419–457): hippocampus learns
episodes fast with sparse, pattern-separated codes; neocortex learns statistical structure slowly with overlapping distributed
codes, because fast overlapping updates cause **catastrophic interference** (McCloskey & Cohen 1989, *Psychology of Learning and
Motivation* 24:109–165). The remedy is **interleaved rehearsal** — new material replayed mixed with old so the shared
representation is not overwritten. Kumaran, Hassabis & McClelland (2016, *Trends in Cognitive Sciences* 20:512–534) update it:
replay is a **goal-dependent weighting of experience statistics**, prioritised by relevance and prediction error, and once
structure exists, new *consistent* information integrates in very few exposures.

**3.2 The numbers, honestly.** `[STATED]` McClelland et al.'s simulations interleave the full training set for many epochs; the paper
states **no behavioural exposure threshold** and must not be quoted as if it did. What it constrains is architectural: **two stores, and
consolidation into the slow store must be interleaved with negatives.**

**3.3 Consequence for consolidation.** Write a fact to an episodic store on first encounter, never straight into the inventory.
Promotion requires (a) `k` independent episodes instantiating the same slot–filler relation and (b) interleaved replay against
competing fillers — otherwise the new type overwrites the old, which is the measured flat-distance failure. `[DERIVED]`

**3.4 "Enough text" is a per-slot count, not a corpus size.** A corpus that never contains the predicate in the role contributes
zero at any size. `[DERIVED]` A distribution over classes needs ~30+ observations per (predicate, role) for a stable KL estimate;
a rank ordering of 3–5 classes needs ~10. `[UNCONSTRAINED]` as a brain claim — nobody has measured the human threshold for
acquiring a selectional preference; sweep it. A 400-turn dialogue yields single-digit observations for a slot like relationship
status. **That is the defect: not a bad metric, a data regime below every threshold in this literature.**

## 4. Fast mapping: one exposure makes a placeholder, ten make a word

**4.1 The classic result.** Carey & Bartlett (1978, *Papers and Reports on Child Language Development* 15:17–29): twenty children
aged 3;0–3;10 heard *"bring the chromium tray, not the blue one"*, the new word referring to olive green. `[STATED]` **Half
learned something from a single exposure**, tested 7–10 days later in a different context — but the knowledge was *partial*: they
could pick the chromium object, not name the colour. They had a **placeholder with a constraint** ("this word is a colour term"),
not a meaning.

**4.2 What a placeholder contains.** Bloom (2000, *How Children Learn the Meanings of Words*, MIT Press): fast mapping yields a
hypothesis, not an entry, built from the **syntactic frame** (Landau & Gleitman 1985, *Language and Experience*, Harvard UP;
Naigles 1990, *Journal of Child Language* 17:357–374 — children use frame to fix verb meaning), **pragmatic contrast** (Markman
1989, *Categorization and Naming in Children*, MIT Press — mutual exclusivity) and **prior category knowledge**. Markson & Bloom
(1997, *Nature* 387:813–815) show a fast-mapped label can be retained and generalised after a delay, so the placeholder is
durable; Heibeck & Markman (1987, *Child Development* 58:1021–1034) extend fast mapping to properties and actions.

**4.3 One exposure does not make a usable type.** Horst & Samuelson (2008, *Infancy* 13:128–157): children fast-map readily but
**retain little at 24 hours without additional encounters**. McMurray, Horst & Samuelson (2012, *Psychological Review*
119:831–877) resolve it — referent selection is fast and associative, *learning* is slow and integrates over trials. `[STATED]` Yu
& Smith (2007, *Psychological Science* 18:414–420): cross-situational statistics alone recover word–referent pairs despite
ambiguity, given repetition across situations.

**4.4 Adult second-language numbers — the closest measured analogue for a corpus learner.** Webb (2007, *Applied Linguistics*
28:46–65): **~10 encounters** for form–meaning recognition, more for productive and collocational knowledge. Nation (2006,
*Canadian Modern Language Review* 63:59–82) puts receptive recognition at 8–12. `[STATED]` Ladder for RAVANA: **1 exposure →
placeholder; ~10 → recognition-quality type; 30–50 → distribution-quality type.** `[DERIVED]`

## 5. The semantic hub: what degrading it predicts, and which of our failures match

**5.1 The account.** Patterson, Nestor & Rogers (2007, *Nature Reviews Neuroscience* 8:976–987): knowledge is **hub-and-spoke** —
modality-specific spokes converge on an amodal anterior-temporal hub that computes similarity across modalities. Lambon Ralph,
Jefferies, Patterson & Rogers (2017, *Nature Reviews Neuroscience* 18:42–55): the hub is **graded, pan-modal, distributed,
dimensionality-reduced** — it stores a point in a similarity space from which any modality-specific output can be reconstructed,
not a label or a feature list. Rogers et al. (2004, *Psychological Review* 111:205–235) implement the degradation and reproduce
the patient data.

**5.2 Predictions against our failures.**

| Predicted by hub degradation | RAVANA's observed failure |
|---|---|
| Semantic errors are **within-category confusions**, not random (semantic paraphasia) | **Wrong-sense answers** — a neighbouring value answers the question |
| Loss is **graded by frequency and typicality**, never all-or-none (Warrington 1975, *QJEP* 27:635–657; Hodges et al. 1992, *Brain* 115:1783–1806) | Some slots work, most do not; partial, not crashed |
| **Superordinate survives longer than subordinate** (Warrington 1975) | Can say *what kind of thing* is asked, not *which value* |
| Naming a specific attribute fails before **slot membership** does | **Cannot type a value** — stored verbatim, unplaceable |
| **Amodal, distributed** — no label lookup | Flat distances: no label to look up, surface features carry no type |

The last row is the diagnosis. `[DERIVED]` Flat, uninformative distances are what a similarity space looks like when its
dimensions are wrong — here, lexical surface. Rogers et al.'s model gets structure because its inputs are co-occurrence with what
the item is used with and talked about in, not its spelling; RAVANA embeds values by their own surface form, so "single" and
"married" sit far apart while "single" and "pottery" can sit close.

**5.3 What the format implies.** Do not append a `type` string to a fact. Compute membership at read time as graded similarity
against slot-conditioned representations, returning top-k with a margin. A label table is the format the hub evidence rules out —
and the format no amount of data repairs, because a missing label is a missing row.

## 6. Replay, sleep and schema: which facts become types, and how fast

**6.1 Schema accelerates consolidation by orders of magnitude.** Tse et al. (2007, *Science* 316:76–82): rats trained on
flavour–place paired associates over days developed a neocortical **schema**; a new pair learned in **a single trial** then became
**hippocampus-independent within 48 hours**, versus the weeks-to-months usually assumed. `[STATED]` Tse et al. (2011, *Science*
333:891–895) found the mechanism: schema-consistent learning up-regulates immediate-early genes in prelimbic medial prefrontal
cortex, and blocking that region prevents both the new learning and recall of the schema.

**6.2 Sleep is when interleaving happens.** Diekelmann & Born (2010, *Nature Reviews Neuroscience* 11:114–126) review slow-wave
sleep supporting system consolidation and replay, with hippocampus reinstating episodes to cortex. Kumaran et al. (2016) add the
selection rule: replay is **prioritised by prediction error and goal relevance**, so consolidation is not uniform.

**6.3 The prioritisation rule this licenses.** `[DERIVED]` Two signals, pulling in opposite directions, both required:
**prediction error** tags a fact as worth replaying (Kumaran et al. 2016) — which is how a rare disclosure ("I'm a transgender
woman") in a stream of small talk gets learned from few exposures; **schema fit** sets how fast replay converts it into structure
(Tse et al. 2007) — a fact fitting an existing slot consolidates in 1–2 replays, one requiring a *new* slot needs many and may
never consolidate without a schema.

## What this implies for an implementable mechanism

Ten components: input, what is stored, when written, how read at query time, and the exposure threshold the cited work implies.
`UNCONSTRAINED` marks choices the brain evidence does not make.

1. **Slot table (predicate–role inventory).** *Input:* parsed dialogue turns. *Stored:* `(predicate lemma, role, n_obs,
   mean_prediction_error)` — no fillers, no types. *Write:* first observation of the predicate in that role. *Read:* a
   question's head noun plus frame maps to a slot before any value is retrieved. *Threshold:* **1 exposure per slot**
   `[UNCONSTRAINED]` — a slot is a syntactic fact; the evidence constrains the filler distribution, not the slot's existence.

2. **Slot-conditioned value representation.** *Input:* each value as it is bound. *Stored:* `v = normalise(Σ_fillers
   w·idf(predicate))` over the predicates whose role the value filled — **not** the value's own surface embedding. *Write:* at
   binding, incrementally. *Read:* cosine to the slot centroid replaces lexical overlap; this is the change that can move
   73/73/73/72. *Threshold:* **≥5 distinct fillers in the slot** before trusted `[DERIVED]`; below that use the exemplar path
   (item 4).

3. **Slot centroid (prototype), versioned.** *Input:* fillers. *Stored:* running mean and variance per slot. *Write:* only
   during consolidation, never online. *Read:* coarse typing when the slot is data-poor. *Threshold:* **10 fillers** for a
   stable mean `[DERIVED]` — and prototypes beat exemplars only in early epochs (Smith & Minda 1998) `[STATED]`.

4. **Exemplar store (episodic, verbatim, never averaged).** *Input:* every `(slot, filler, sentence, speaker, turn)` bind.
   *Stored:* the record unchanged plus source. *Write:* **on first exposure** — the hippocampal analogue (McClelland et al.
   1995). *Read:* similarity over whole records for retrieval; raw material for replay. *Threshold:* **1 exposure** `[STATED]`
   (Carey & Bartlett 1978; retention caveat Horst & Samuelson 2008).

5. **Selectional preference distribution with strength.** *Input:* counted `(predicate, role, class)` triples. *Stored:*
   `P(c|p,r)` and `S = D(P(c|p,r)||P(c))`. *Write:* only from the consolidated store, interleaved with negatives. *Read:* at
   encoding, score the candidate filler's class; `-log P` above threshold flags role reassignment (Kuperberg et al. 2003).
   *Threshold:* **~30 observations per (predicate, role)** for a usable KL estimate, **~10** for a 3–5 class rank ordering
   `[DERIVED]`; the human threshold is `[UNCONSTRAINED]`.

6. **Learned class hierarchy (basic-level cut).** *Input:* slot-conditioned value representations. *Stored:* agglomerative
   clusters with merge heights, cut where within-cluster similarity over between-cluster similarity is maximised (Rosch et al.
   1976). *Write:* monthly / every N consolidations. *Read:* supplies `class(f)` for item 5 and a superordinate fallback when a
   value is otherwise untypeable (Warrington 1975 predicts superordinates survive). *Threshold:* **hundreds of distinct
   values** `[UNCONSTRAINED]` — no measured human number exists.

7. **Replay buffer with priority.** *Input:* episodic records. *Stored:* `π = prediction_error × (1 + schema_fit)`, sampled
   without replacement, **mixed with equal mass of old records** (anti-interference; McClelland et al. 1995). *Write:* at bind
   time. *Read:* drives items 5–6. *Threshold:* interleave ratio **≥1:1 old:new** `[DERIVED]`; cycle count `[UNCONSTRAINED]`.

8. **Promotion gate (episode → type).** *Input:* `k` independent records instantiating the same slot with consistent class
   assignment. *Stored:* a type assertion with `n_support` and a consistency score. *Write:* only if `n_support ≥ k` **and**
   consistency clears threshold; else the fact stays episodic. *Read:* the assertion is a prior at query time, never a hard
   filter. *Threshold:* **k = 10** recognition-quality (Webb 2007); **k = 30** distribution-quality `[STATED]`/`[DERIVED]`.

9. **Schema-consistency fast path.** *Input:* a new fact at bind time. *Stored:* `schema_fit = max_c P(c | slot)`. *Write:* if
   high, schedule **1–2 replays** and allow it to bypass the full gate; if low, slow path, and it may found a new slot. *Read:*
   affects scheduling only, never truth. *Threshold:* **1–2 replays for schema-consistent facts** (Tse et al. 2007, 2011)
   `[STATED]` in rats; transfer to a text store is `[UNCONSTRAINED]`.

10. **Graded read-out, never argmax.** *Input:* a query slot. *Stored:* nothing new. *Read:* top-k classes with memberships and
    a margin; if `margin < θ`, return **UNTYPED** and let the caller abstain or ask. The hub is graded and distributed
    (Patterson et al. 2007; Lambon Ralph et al. 2017), degradation is frequency- and typicality-ordered rather than all-or-none,
    and an argmax over a flat distribution is exactly the failure being repaired — it converts "no evidence" into a confident
    wrong label. *Threshold:* `θ` is `[UNCONSTRAINED]`, swept against held-out questions.

**Not constrained by the brain evidence, stated plainly:** dimensionality of the value representation; number of slots; clustering
algorithm and cut height; replay batch size and schedule; `θ` in item 10; whether "sleep" is a batch job or online sampling.
Everything the literature *does* constrain is structural: two stores, interleaving, slot-conditioned rather than
surface-conditioned similarity, graded rather than label-lookup typing, and thresholds near **1 / 10 / 30** exposures for
placeholder / recognition / distribution.

