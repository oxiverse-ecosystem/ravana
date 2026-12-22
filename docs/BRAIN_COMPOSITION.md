# Brain Composition: How a Set Answer Is Built, and What Part of It Needs No Language Model

**Scope.** This note is about *formulation* — the third of three functions a set answer requires.
`BRAIN_SET_RETRIEVAL.md` establishes that the engine must **enumerate** (loop, criterion, stopping
rule) and that a single-winner index cannot. `BRAIN_LINEARIZATION_SPEC.md` establishes how a
composed message becomes **word order**. Neither answers the question in between: given a schema that
knows which values belong to a frame, and a retrieval index that can find them, **what decides
membership, what stops the list repeating itself, and what turns the survivors into a string?**

**Thesis.** All three of those are retrieval-and-realisation, not generation. The brain does not
sample a sentence from a learned distribution to answer "what activities does Melanie do"; it holds a
category constraint, runs a patchy search under that constraint, suppresses what it has already said,
and hands the surviving lemmas to a separate encoding stage that is procedural. Each of those four
steps has a published mechanism and each can be written as an algorithm. What cannot be written
without a language model is narrower than it looks and is listed explicitly in §7.

**Definition, fixed once so the rest is falsifiable.** A *template* is a stored output string with
holes — `"She enjoys {X} and {Y}."`. This note contains none, and the algorithm in §6 contains none.
A *grammar* is a procedure over categories that emits function words and inflects the lemmas it is
given (Kempen & Hoenkamp 1987). The design below uses a grammar and no templates; §4 argues that this
distinction is the one the production literature actually draws, and that conflating the two is what
makes "no templates" sound impossible when it is not.

---

## 1. Membership: a schema prior and an episodic attestation, intersected

**A schema is, by the standard definition, a slot with an embedded set of response options.** Ghosh &
Gilboa (2014, *Neuropsychologia* 53:104–114) reviewed the psychological literature and extracted four
*necessary* features of a schema — (1) an associative network structure, (2) basis on multiple
episodes, (3) lack of unit detail, (4) adaptability — plus four it is sensitive to, of which the
decisive one here is **(8) "embedded response options."** That last feature is not a metaphor for a
slot; it is the claim that a schema carries, as part of its structure, the range of values that may
fill its positions. A frame→value table with PMI weights is a literal implementation of features
(1), (2), (3) and (8). The design is not inspired by schema theory; it is schema theory with the
weights exposed.

**The prior is a selectional restriction, and the classical formalisation of selectional restrictions
is information-theoretic.** Resnik (1996, *Cognition* 61:127–159) proposed modelling a predicate's
constraint on its arguments with exactly two components: a taxonomic representation of concepts, and a
probabilistic formalisation computed "on the basis of simple, observable frequencies of co-occurrence
between predicates and their arguments." His selectional preference strength is a KL divergence
between the argument-class distribution conditioned on the predicate and the unconditional
distribution. RAVANA's PMI(frame→value) is the pointwise version of the same quantity. This matters
for the design doc because it means the PMI table is not an ad-hoc heuristic that needs defending on
its own terms: it is a specific, published, thirty-year-old model of how a predicate constrains what
may fill its argument position, and Resnik's paper includes a *learned* implementation evaluated
against human judgements.

**But the prior alone is the S2 failure.** In `BRAIN_SET_RETRIEVAL.md` §0, S2 asks "What activities
does Melanie partake in?", gold is *pottery, camping, painting, swimming*, and the engine answers
"hiking." Hiking is not a retrieval error in the usual sense — it is a *correct* high-PMI filler for
an activity frame and a *false* claim about Melanie. A schema prior with no episodic gate produces
plausible strangers. Pure attestation produces the opposite error: S4's "dinosaurs and nature" is
attested but unatomised and class-ambiguous. The mechanism that fixes both is the **conjunction**, and
the conjunction is what a two-store architecture gives you for free:

```
member(v, f, speaker)  ⟺  pmr(f, v) ≥ τ_schema   AND   attested(v, f, speaker)   AND   class(v) ∈ κ(f)
```

**The middle term is a distinct memory system, and the literature names the thing it produces.**
Renoult, Davidson, Palombo, Moscovitch & Levine (2012, *Trends in Cognitive Sciences* 16:550–558)
argue that declarative memory is not two poles but three: between culturally-shared semantic memory
and context-bound episodic recollection lies **personal semantics** — knowledge of one's own past that
is idiosyncratically personal like an episode but context-free like a fact ("Nicholas is the name of my
youngest brother"). That is exactly what a slot table built from 438 turns of one speaker's
conversation contains, and it is why the table is neither a knowledge base nor an episode log. The
design implication is sharp: **the slot table is the third store, and neither of the other two can
substitute for it.** A semantic prior cannot tell you Melanie hikes; an episode index cannot tell you
that hiking *and* camping are the same kind of thing.

**Membership is graded, and grading happens at retrieval rather than as a post-filter.** McRae,
Spivey-Knowlton & Tanenhaus (1998, *Journal of Memory and Language* 38:283–312) showed thematic fit
modulating interpretation in real time across competing candidates, i.e. the constraint is applied
while candidates are still in play rather than after a winner is chosen. Operationally: `member()` must
be a term inside the scoring function, not a boolean applied to a ranked list. A post-filter cannot
rescue a candidate that lost the ranking for the wrong reason — which is precisely S2, where the
attested values were never in the top three because nothing in the sum was about attestation.

**Schema-consistent encoding also means the memory is already partly shaped by the slot.** Ghosh &
Gilboa's feature (3), *lack of unit detail*, is the load-bearing one for a 438-turn corpus: the stored
value is the gist of encounters, not the sentences. That is why §6 can treat a value as an atom
("painting") rather than as a clause ("I've been painting a lot"), and why atomisation is an ingest
problem, not a query problem.

---

## 2. The lateral prefrontal contribution: a criterion plus a switch, not a program

**Verbal fluency decomposes into two dissociable components, and the decomposition is the single most
useful fact in this literature for a system designer.** Troyer, Moscovitch & Winocur (1997,
*Neuropsychology* 11:138–146) proposed that fluency output consists of **clustering** — producing
successive members of one semantic or phonemic subcategory — and **switching** — shifting to a new
subcategory when the current one is exhausted. Their correlational data (54 older, 41 younger adults)
showed both components correlate with words generated on semantic fluency, while on phonemic fluency
**switching** correlated more highly than clustering. Troyer (2000, *Journal of Clinical and
Experimental Neuropsychology* 22:370–378) supplied norms over 411 adults and stated the strategy
explicitly: generate within a subcategory, and switch only after exhausting it. That is a *search
policy*, and it is what §6 implements.

**The two components have different lesion signatures, which is what makes the decomposition a
mechanism claim rather than a scoring convenience.** Troyer, Moscovitch, Winocur, Alexander & Stuss
(1998, *Neuropsychologia* 36:499–504) tested 53 patients with focal frontal lesions, 23 with unilateral
temporal lesions, and 55 controls: **phonemic-fluency switching was impaired only with frontal
lesions**, while **semantic-fluency clustering was impaired only with temporal-lobe lesions** and left
temporal patients produced smaller clusters than right. Enumeration therefore is not "more retrieval."
It is a generate-and-switch loop, and the switch operator localises separately from the store it
searches. A no-LLM system must accordingly have a *separate* switch function; a loop that re-queries
with a slightly perturbed query string is not implementing switching, it is re-running the same
retrieval.

**Within lateral PFC the job is selection among co-active alternatives, and the demand — not the
retrieval — drives it.** Thompson-Schill, D'Esposito, Aguirre & Farah (1997, *PNAS* 94:14792–14797)
reinterpreted left inferior frontal gyrus (LIFG) activity as **selection of information among competing
alternatives** rather than retrieval of semantic knowledge per se: "it is selection, not retrieval, of
semantic knowledge that drives activity in the left IFG." Grindrod, Bilenko, Myers & Blumstein (2008,
*Brain Research* 1229:167–178) tightened this — LIFG was engaged by *resolution* of competition, not by
competition alone. For the design: the expensive operation is picking one value out of several live
candidates, and that cost is a function of how many candidates are live. An algorithm that keeps the
candidate set small (by applying `member()` early) is doing the same thing the brain does.

**Switching specifically is the LIFG operation, and its stated computational problem is duplicate
avoidance — the bridge between §2 and §3.** Hirshorn & Thompson-Schill (2006, *Neuropsychologia*
44:2547–2557) found greater LIFG activation during switching than during free generation or
self-reported clustering, and framed the mechanism as follows: initiating a switch "may require the
selection of weakly activated representations over active (but already reported) representations." They
report exactly the two things §6 needs: switching is a distinct operation, and its difficulty is
**overriding items already emitted** rather than finding new ones.

**The criterion's *type* has its own substrate, which supports treating the rule as data.** Costafreda,
Fu, Lee, Everitt, Brammer & David (2006, *Human Brain Mapping* 27:799–810) meta-analysed 22 experiments
(197 subjects, 41 LIFG peaks) and found phonemic fluency peaks significantly **dorsal** to semantic
fluency peaks within LIFG (95% CI of the difference, 1.9–17.4 mm in z). The rule being applied changes
*where* the constraint is enforced. That is consistent with — though it does not prove — the design
choice of holding the criterion as a parameter (`κ(f)`, `τ_schema`) rather than compiling a separate
search routine per question type.

**Clustering and switching load on different cognitive resources, so the switch is budget-limited.**
Unsworth, Spillers & Brewer (2011, *Quarterly Journal of Experimental Psychology* 64:447–466) ran a
latent-variable analysis over semantic and letter fluency plus working memory capacity (WMC),
inhibition, vocabulary and processing speed. Only **WMC and processing speed** predicted unique
variance in **switching**; the paper explicitly describes a "two-stage cyclical search process in which
participants first search for higher order categories and then search for specific items within these
categories." Design consequence: the number of switches is a *bounded resource*, so an enumeration loop
must have an explicit switch budget. That is not an engineering compromise; it is the human profile.

**The search is patchy — local runs, then a jump — and that structure is what makes the output look
organised rather than scattered.** Hills, Jones & Todd (2012, *Psychological Review* 119:431–440)
applied optimal foraging theory to animal fluency and found successive items were produced in local
"patches" with global transitions between them; Hills, Todd & Jones (2015, *Topics in Cognitive Science*
7:513–534) modelled this as a two-stage cue-switching process over a semantic-space representation, with
patch boundaries **shifting with each recall** — i.e. the patches are recomputed against a memory that
the recall itself has changed. Two caveats stated plainly: (a) the "optimal foraging" *interpretation* is
contested — Abbott, Austerweil & Griffiths (2015, *Psychological Review*, doi:10.1037/a0038693
[UNVERIFIED: volume and pages]) showed a plain random walk on a word-association network reproduces the
same behavioural signature, and Jones, Hills & Todd replied in the same volume. (b) Hills et al.'s own
2015 result argues that the search "does not use categorical information," which is in tension with the
schema constraint of §1. The resolution used in §6 is the conservative one: **the patch structure is the
observable and is implementable; its optimality is not claimed and its independence from categories is
not assumed.** Patches are computed by clustering the surviving candidates, not by trusting a taxonomy.

---

## 3. Not repeating yourself: competition, and the special status of "already said"

**Lateral inhibition over accumulators is the standard computational account of choosing among
mutually exclusive alternatives, and it produces exactly the graded suppression a dedupe needs.**
Usher & McClelland (2001, *Psychological Review* 108:550–592) model choice as gradual, leaky,
stochastic accumulation in non-linear units with **leakage and competition through lateral inhibition**,
accounting for the log-linear relation between reaction time and number of alternatives. The properties
that matter for a list: inhibition is *graded* (a strong competitor suppresses neighbours
proportionally), it is *transient* (leakage lets suppressed units recover if the winner stops being
supported), and it scales with the number of alternatives. A boolean "already in the output set" check
has none of these three properties.

**Retrieval-induced forgetting gives the mechanism a direction and a memory trace.** Anderson & Bjork
(1994, in Dagenbach & Carr, eds., *Inhibitory Processes in Attention, Memory, and Language*, Academic
Press, pp. 265–325) taxonomised inhibition in long-term memory; Anderson, Bjork & Bjork (1994, *JEP:
LMC* 20:1063–1087) demonstrated that retrieving some members of a category impairs later recall of the
others. Norman, Newman & Detre (2007, *Psychological Review* 114:887–953) implemented this as a network
model in which "regular oscillations in feedback inhibition" strengthen weak parts of a target memory
**and weaken competing memories**. Two facts follow. First, suppression of non-selected competitors is
a *feature* of correct retrieval, not a bug. Second, it is implemented by inhibition, not by deletion —
which is why §6 decays scores instead of masking ids.

**Output position itself degrades later recall, so suppression is partly a function of the list you have
already produced.** Roediger & Schmidt (1980 — note the year: 1980, *Journal of Experimental Psychology:
Human Learning and Memory* 6:91–105, not the commonly miscited 2000) showed recall of a category's
members declined with the category's test position, and concluded that "the act of recall can itself
serve as a source of forgetting." This is the empirical warrant for making the dedupe term depend on
*how much has already been emitted*, not just on *what*.

**And the specific case — do not emit the near-duplicate of an item already on the list — is exactly
what the switching literature describes.** Hirshorn & Thompson-Schill (2006), quoted in §2, frame the
switch as selecting "weakly activated representations over active (but already reported)
representations." Read as an algorithm, that sentence says: when choosing the next item, subtract the
already-reported ones from the competition. That is a different operation from "reject if identical,"
and the difference is observable in the engine: the current set path dedupes on **clause-token Jaccard
> 0.60** over clause *texts* (`BRAIN_SET_RETRIEVAL.md` §1.3), which merges "I've been painting a lot"
with "I've been swimming a lot" — genuinely different activities stated in one frame — while
permitting "painting" and "painting classes" to coexist. The failure is not the threshold; it is that
the similarity is computed on the wrong unit. **Suppression must operate on values, not on the clauses
that carry them**, and it must be two-tiered:

| Tier | Test | Effect | Why this tier exists |
|---|---|---|---|
| Identity | same lemma / same normalised head | hard mask | "pottery" twice is never right |
| Semantic | `sim(v, u) > θ_dup` for any emitted `u` | graded decay, recoverable | "painting" vs "oil painting" is a granularity choice, not a duplicate |
| Positional | rank in output | uniform decay with list length | Roediger & Schmidt (1980): output interferes |

The middle row must be *recoverable* (Usher & McClelland's leakage) because a legitimate member can be
semantically close to an emitted one: "camped at the beach" and "camped in the mountains" share a
frame and a verb and both belong. Hard-masking on similarity loses the second; identity-masking alone
admits "hiking" and "hiking trips."

---

## 4. Does production need a generative model? No — it needs a message and a grammar

**The staged model of production is the field's consensus architecture, and only the first stage is
generation.** Levelt, Roelofs & Meyer (1999, *Behavioral and Brain Sciences* 22:1–38) analyse word
production as **staged and feedforward**: conceptual preparation → lexical selection → morphological
and phonological encoding → phonetic encoding → articulation, with a monitoring loop for output
control, and the core implemented as WEAVER++. Note what is and is not a generative model in that
list. *Conceptual preparation* decides what to say — that is where a message comes from. Everything
after it is **retrieval plus rule application over retrieved material**. WEAVER++ is a computational
model of lexical access, not a language model, and it works. So the honest answer to "does answering
require a generative model?" is: **the message requires one; the sentence does not.**

**The stages are also fast and separable, which bounds how much machinery formulation can need.**
Indefrey & Levelt (2004, *Cognition* 92:101–144) meta-analysed 82 imaging experiments and assigned
distinct time windows to lexical selection, phonological code retrieval, syllabification, and
phonetic/articulatory preparation. Formulation is not a search; it is a pipeline of a few hundred
milliseconds. A program that concatenates lemmas and applies agreement is in the same regime.

**A spreading-activation model of production exists and localises its own weakness at the top.**
Dell (1986, *Psychological Review* 93:283–321) combined a spreading-activation retrieval mechanism with
linguistic and processing assumptions to account for speech-error patterns, and — unusually candidly —
acknowledged that "where the ad hoc assumptions are less in evidence (i.e., in the description of higher
level processes) the theory becomes fuzzier." This is the single most useful sentence in the production
literature for a systems designer: the well-specified part of production theory is **word-form
encoding**, and the under-specified part is exactly the message-construction step. Do not expect the
production literature to hand you a message builder. It hands you an encoder.

**An incremental procedural grammar is a demonstrated, hand-written answer to the realisation problem,
and it explicitly covers elliptical answers.** Kempen & Hoenkamp (1987, *Cognitive Science* 11:201–258)
built the Incremental Procedural Grammar: sentences assembled left-to-right by a team of syntactic
procedures communicating through a stack, with no central agency overlooking the whole sentence. Their
abstract lists the capabilities, and two are directly on point: it handles **coordination phenomena such
as gapping and conjunction reduction**, and it is "capable of generating self-repairs and **elliptical
answers to questions**." A set answer — a bare coordinated NP list, no main clause — is an elliptical
answer. IPG was implemented (in LISP) and is not a template system and not a learned model. **This is
the existence proof that the realisation half of the problem is solvable by code.**

**The counter-case is real and should be stated.** Chang, Dell & Bock (2006, *Psychological Review*
113:234–272) built a connectionist model that learns sequencing mechanisms from error-based learning
and derives syntactic representations from meaning–form mappings; it accounts for structural priming in
adults and for preferential-looking and elicited-production findings in children. So a *learned*
generative model of formulation demonstrably works too. The two accounts coexist in the dual-route
picture described in `BRAIN_LINEARIZATION_SPEC.md` §4: retrieved multi-word sequences on one route,
computed structure on the other. The consequence for a no-LLM design is a design choice, not a
refutation: **you may have the procedural route, and you must then write the grammar.** That is
roughly 200 lines of code, not a lookup table, and it is what "no templates" costs.

**One more honest limit on what §4 licenses.** Retrieval-and-realisation works because the *content* was
already determined upstream. Levelt's model does not explain how the speaker decided that "painting"
rather than "watercolours" was the right granularity for this questioner. That choice is in conceptual
preparation, and it is where §7's non-implementable items live. Formulation being cheap does not make
message construction cheap; it relocates the difficulty.

---

## 5. What the engine already has, and the one thing it is missing

Per the task framing the system holds four assets. Their role in composition is specific, and none of
them is the missing piece:

| Asset | Role in composition | What it cannot do alone |
|---|---|---|
| PMI frame→value | the schema prior `pmr(f,·)`; Resnik's selectional preference | rank a plausible stranger above an attested member (S2) |
| Induced verb inventory | maps surface predicates onto frame slots; licenses light-verb normalisation ("getting into pottery" → frame `activity`) | decide that pottery is an activity this speaker *does* |
| Learned noun class | the selectional restriction `κ(f)`; the test that an answer is the right *kind* of thing | distinguish two members of the same class (painting vs swimming) |
| Retrieval index | finds attestations; supplies `attested(·)` and session/date metadata | hold multiplicity (SET_RETRIEVAL §1.1: return type is one string) |

The missing piece is not a fifth store. It is a **procedure that consumes the four and returns a
sequence**: membership test → patchy enumeration under a switch budget → value-level suppression →
procedural realisation. §6 is that procedure.

---

## 6. Algorithm sketch

No stored answer strings. The only literal strings in the procedure are grammatical constants
(function words, punctuation) and the lemmas the store already contains. Every threshold is a named
parameter so it can be swept rather than guessed.

```
# ---- inputs already built ----
# pmr[(f, v)]        : float   PMI(frame, value), corpus-derived
# cnt[(f, v)]        : int     raw co-occurrence count (needed for §7.1 shrinkage)
# cls[v]             : symbol  induced noun class of value v
# verbframe[verb]    : frame   induced verb inventory
# index              : retrieval index over turns (BM25 or equivalent)
# slots[(spk, f)]    : list    attested values per (speaker, frame)  [SET_RETRIEVAL §8.1]

# ---- parameters ----
TAU_SCHEMA   = 1.5     # minimum PMI to count as schema-licensed
TAU_ATTEST   = 1       # minimum independent attestations
TAU_LOCAL    = 0.35    # within-patch continuation threshold
THETA_DUP    = 0.80    # semantic near-duplicate threshold (value space)
ALPHA,BETA,GAMMA = 0.5, 1.0, 0.3
DELTA, EPS   = 0.6, 0.15
SWITCH_BUDGET = 6      # from Unsworth et al. 2011: switching is capacity-limited
OUT_BUDGET    = 8

# =====================================================================
def membership_candidates(question, speaker):
    f, kappa = parse_frame_and_class(question)        # BRAIN_ANSWER_COMPOSITION.md §1
    out = []
    for v in slots.get((speaker, f), []):
        if cnt.get((f, v), 0) < TAU_ATTEST:           # gate 1: this speaker, this frame
            continue
        if pmr.get((f, v), 0.0) < TAU_SCHEMA:         # gate 2: schema-licensed (Resnik 1996)
            continue
        if kappa is not None and not class_compatible(cls[v], kappa):
            continue                                   # gate 3: selectional restriction
        out.append(v)
    return f, out

# =====================================================================
def patches(cands, f):
    # Hills et al. 2012/2015: local runs over a similarity space.
    # Patches are CLUSTERED FROM THE CANDIDATES, not looked up in a taxonomy
    # (Hills et al. 2015: search may not use categorical information).
    G = [(a, b) for a in cands for b in cands
         if a < b and value_sim(a, b, f) >= 0.5]
    return connected_components(cands, G, min_size=1)

# =====================================================================
def value_sim(a, b, f):
    # max over three independent signals; any one is sufficient.
    s_head  = 1.0 if normalise_head(a) == normalise_head(b) else 0.0
    s_class = 1.0 if cls[a] == cls[b] else 0.0
    s_dist  = cosine(ctx_vector(a, f), ctx_vector(b, f))   # distributional, corpus-derived
    return max(s_head, 0.7 * s_class, s_dist)

def suppressed(v, emitted):
    # two-tier: identity is absolute, semantic is graded and recoverable
    if any(normalise_head(v) == normalise_head(u) for u in emitted):
        return True
    return any(value_sim(v, u, None) > THETA_DUP for u in emitted)

# =====================================================================
def compose_set(question, speaker):
    f, cands = membership_candidates(question, speaker)
    if not cands:
        return compose_set_relaxed(question, speaker)   # ONE relaxation step, see below

    groups   = patches(cands, f)
    emitted  = []
    switches = 0

    while groups and switches < SWITCH_BUDGET and len(emitted) < OUT_BUDGET:
        # --- switch: pick the patch with the most remaining energy (the "global jump")
        g = max(groups, key=lambda p: sum(live_score(v, f, emitted) for v in p.members))
        groups.remove(g)

        # --- cluster: exhaust the patch, one item at a time (the "local run")
        while len(emitted) < OUT_BUDGET:
            live = [(live_score(v, f, emitted), v) for v in g.members
                    if not suppressed(v, emitted)]
            if not live:
                break
            s, v = max(live)
            if s < TAU_LOCAL:                # patch depleted -> break the inner loop only
                break
            emitted.append(v)
        switches += 1

    if not emitted:
        return compose_set_relaxed(question, speaker)
    return realise(emitted, f, speaker, question)

# =====================================================================
def live_score(v, f, emitted):
    # membership is a TERM in the score (McRae et al. 1998), not a post-filter
    s = ALPHA * tanh(pmr.get((f, v), 0.0))
    s += BETA  * log1p(cnt.get((f, v), 0))
    s += GAMMA * recency(v)                      # session metadata already on the record
    # lateral inhibition from already-emitted items (Usher & McClelland 2001),
    # plus output-position decay (Roediger & Schmidt 1980)
    s -= DELTA * sum(value_sim(v, u, f) for u in emitted)
    s -= EPS   * len(emitted)
    return s

# =====================================================================
def compose_set_relaxed(question, speaker):
    # Exactly one relaxation: drop the schema gate, keep attestation and class.
    # Rationale: an attested value with weak PMI is a real fact with a bad prior;
    # an unattested value with strong PMI is a plausible stranger (S2).
    # NOT a loop -- repeated relaxation degenerates to "return anything".
    ...

# =====================================================================
def realise(values, f, speaker, question):
    # IPG-style (Kempen & Hoenkamp 1987); NO stored answer strings.
    # 1. order: by salience descending, except keep patch-mates adjacent
    #    (clustering is visible in the surface order, per Troyer et al. 1997)
    seq = stable_order(values, key=lambda v: -live_score(v, f, []))
    # 2. head selection: bare plural unless the question selects a definite reading
    nps = [np_for(v, number=PLURAL) for v in seq]         # morphology, not a template
    # 3. coordinate: comma-separated with a conjunction before the last element
    #    (gapping/conjunction reduction are exactly IPG's stated coverage)
    return coordinate(nps, conjunction="and")
```

**Three design commitments inside that sketch, each traceable to §1–§4.**

1. *`membership` is computed before ranking, and appears again inside `live_score`.* Both, not one.
   The gate prevents plausible strangers; the term keeps membership gradient alive during the
   competition (McRae et al. 1998). The current engine uses neither.
2. *The switch is a separate function with its own budget.* `SWITCH_BUDGET` is Unsworth et al.'s
   capacity limit made explicit. Without it the loop is unbounded and, in practice, spends its budget
   inside the first patch — the "one winner returns" pathology in a new costume.
3. *Suppression is on values and is graded.* Identity masks; similarity decays. The clause-token
   Jaccard of the existing set path is removed because its unit (clause text) is wrong, not because
   its threshold is.

**Why the relaxation is one step and not a fallback ladder.** A relaxation ladder ending in "return the
top BM25 clause" reintroduces S2 by construction: strong PMI with weak attestation is precisely the
hiking case. Dropping the *schema* gate while keeping attestation is defensible because attestation is
the ground truth of personal semantics (Renoult et al. 2012). Dropping attestation is not defensible and
should fail loudly.

---

## 7. Failure modes expected at 438-turn scale

The corpus is ~438 turns per dialogue (`BRAIN_SET_RETRIEVAL.md` §8.1). That number drives every item
below; each is stated with the mechanism it breaks so it can be diagnosed rather than merely observed.

**7.1 PMI is undefined where the count is 1.** With ~438 turns, most `(f, v)` pairs occur once or twice.
Pointwise mutual information on n=1 is maximally high and maximally unreliable — the top of the PMI table
will be filled with hapax pairs. *Expected symptom:* the highest-scoring member is a one-off noun from an
unrelated turn. *Mitigation:* require `cnt ≥ 3` for the PMI term and back off to class-level association
below that; or shrink PMI toward the class prior (empirical Bayes). *Diagnostic:* report the count
distribution alongside every emitted item during development.

**7.2 Schema overgeneration — the hiking failure persists at the top of the ranking.** `pmr` for a
prototypical activity is high for *every* speaker, so the schema term cannot discriminate. Only the
attestation gate can. *Expected symptom:* a fluent, on-topic, false answer. *Diagnostic:* ablate
`TAU_ATTEST` to 0 and measure the delta on the cat-4 subset; if the delta is small, the gate is not
doing work and the slot table is not being populated (see SET_RETRIEVAL §1.4 — a `Dict[str, str]`
overwrites).

**7.3 Under-clustering: too few values to form patches, so the switch never fires.** At 438 turns a
speaker may have 3–6 attested values for a frame. With so few points, `patches()` either yields one
component (answer = a run of 1–2 items, then early stop) or one singleton per value (answer = arbitrary
order). *Expected symptom:* correct precision, low recall — the "one item" pathology, now with a budget
blame attached. *Mitigation:* `min_size=1` is already in the sketch; additionally, when
`len(cands) <= 3`, bypass clustering and emit in salience order. Small-set behaviour should be a
special case, not a degenerate case of the general algorithm.

**7.4 Over-clustering: shared predicates collapse distinct activities into one patch.** "I've been
painting a lot" and "I've been swimming a lot" share a frame, a light verb, and a syntactic shape. An
indicator whose dominant signal is `ctx_vector` will place them adjacent, after which `suppressed()`
removes one. *Expected symptom:* exactly one of two gold items returned, reproducibly.
*Diagnostic:* log the patch partition for the known S2/S4 questions; two gold members in one patch is
the signature.

**7.5 The dedupe threshold has no scale-free value.** `THETA_DUP = 0.80` in a value space whose distances
are corpus-derived will behave differently across frames: a frame with 4 attested values is dense, a
frame with 40 is sparse, and the same threshold means different things. *Mitigation:* calibrate
`THETA_DUP` per frame as a quantile of that frame's pairwise similarity distribution (e.g. the 90th
percentile), not as an absolute. Absolute thresholds over corpus-derived similarities are the single
most common source of silent regressions in this class of system.

**7.6 Ordering interacts with exact-substring scoring.** A correct set rendered `"camping, hiking and
painting"` fails an exact-substring match against a gold `"camping, hiking, painting"`; the conjunction
choice and the order are both arbitrary from the scorer's point of view. *Expected symptom:* a correct
answer scored wrong, and — worse — a system tuned toward the scorer's punctuation rather than toward
the question. *Mitigation:* report both exact-substring and set-F1 (order-insensitive, punctuation-
insensitive) so the formulation step's contribution is separable from the retrieval step's. This is a
measurement issue that will otherwise be misread as a mechanism issue.

**7.7 Stopping is by budget, and that is correct, but it must be *stated*.** 438 turns contain no
negative evidence: nothing says Melanie does *not* do something. So there is no proof of exhaustion
available, and Troyer (2000) / Unsworth et al. (2011) show humans also stop well short of the true set.
Stopping on `SWITCH_BUDGET` and `TAU_LOCAL` is therefore the *human* rule, not an approximation of a
better one. The failure to guard against is a caller that treats an empty or short list as "none" rather
than "not found in this corpus" — that distinction must be in the return type.

**7.8 The precision ceiling is set by salience, not by membership (§7's non-implementable item 1).**
Gold sets in this benchmark are subsets of the true sets. If a speaker mentions nine activities and gold
lists four, a correct-and-complete answer scores at most 4/9 precision. *Expected symptom:* recall looks
healthy, precision plateaus around 0.45 no matter how the thresholds are tuned. *Diagnostic:* compute the
precision ceiling from gold-vs-attested before tuning anything; if measured precision is at the ceiling,
the remaining gap is not a bug in §6.

**7.9 Verb inventory gaps break atomisation at ingest, and the failure surfaces at query time.** S4's
"dinosaurs and nature" is one value, so no membership test can recover "dinosaurs" and "nature"
separately. An induced verb inventory with ~438 turns of evidence will have poor coverage of light verbs
("getting into", "been doing", "took up"). *Expected symptom:* a compound value that fails the class
test and is silently dropped — a gap that looks like recall failure but is an extraction failure.
*Diagnostic:* count compound values per frame at ingest; anything joined by "and" that reaches the slot
table un-split is a known-miss.

**7.10 A possibilistic modal verb becomes a fact.** "She said she'd like to try camping" and "she camps"
produce the same frame. At 438 turns this is a handful of items, i.e. enough to move a small benchmark.
*Mitigation:* the induced frame must carry a modality/status feature from the verb inventory (desiderative
vs habitual); this is a data-schema change, not a scoring change, and it is item 3 in §7's
non-implementable list at the general case.

---

## 8. What is NOT implementable without an LLM

Stated as narrowly as the evidence allows, because a broad claim here would be a way of avoiding the
work.

1. **Salience selection — which true members the asker wants.** §7.8. Given nine attested activities and
   a gold set of four, choosing the four requires a model of what a person would consider the salient
   ones, which is a Gricean quantity judgement about the questioner (not the speaker). Nothing in the
   corpus supplies it. **Not implementable.** The maximum score on this benchmark is capped by this, and
   reporting the cap is the only honest move.
2. **Granularity choice — "painting" vs "oil painting" vs "art".** Levelt's conceptual preparation step,
   §4. Both are true; which is appropriate depends on the answerer's model of the asker's knowledge.
   **Not implementable without a user model.** Partially handlable by a fixed policy (prefer the most
   attested surface form); a policy is not a solution, and the policy's errors should be reported as
   such.
3. **Modality and attribution scope in the general case.** Distinguishing asserted from desired,
   hypothetical, reported or negated ("she wants to try", "her sister paints", "she quit pottery").
   §7.10 handles the common light-verb cases via the inventory; the general case is scope resolution
   over a parse, which at this corpus scale has too little supervision. **Partially implementable;
   the general case is not.**
4. **Paraphrase of an attested surface form into the answer's surface form.** "I've been getting into
   pottery lately" → "pottery" is a light-verb plus NP analysis and is in scope. "She's a real outdoors
   person" → "camping, hiking" is not: it requires inferring an entailment from a characterisation.
   **The first is implementable; the second is not.**
5. **Compositional membership for ad-hoc categories.** "What does she do to relax?" requires deciding
   that pottery and camping both satisfy *relaxes-her* — a property never stated. This is exactly the
   functional-competence / world-knowledge gap that Mahowald, Ivanova, Blank, Kanwisher, Tenenbaum &
   Fedorenko (2024, *Trends in Cognitive Sciences* 28:517–540) argue is dissociable from formal
   linguistic competence and typically requires "coupling with external modules." **Not implementable
   from a 438-turn corpus.**
6. **Self-monitoring that can detect a wrong answer.** Levelt's monitor (§4) evaluates produced speech
   against the message, which requires a comprehension model. `compose_set` can check *form* (agreement,
   non-empty, budget respected) and cannot check *truth*. **Form-checking is implementable; semantic
   monitoring is not.**
7. **Open-domain answers.** Cat-3 in the engine's own breakdown is 2/13; by definition the corpus
   contains nothing to retrieve. **Not implementable, and should not be attempted** — the correct
   behaviour is a distinct "not in memory" return (§7.7), not a guess.

Note what is *absent* from this list: enumeration, membership testing, duplicate suppression, and
sentence realisation. Those four are the whole of §1–§4 and §6, and all four are implementable. The
list above is about *deciding what the user wanted*, not about *composing the answer* — which is the
distinction this document exists to draw.

---

## 9. Settled, contested, and unverified

**Settled (convergent evidence, or mechanistically forced).**
- Fluency output decomposes into clustering and switching, and they dissociate by lesion site
  (Troyer et al. 1997; Troyer 2000; Troyer et al. 1998).
- LIFG supports selection among competitors, and switching in particular, with the stated difficulty
  being override of already-reported items (Thompson-Schill et al. 1997; Hirshorn & Thompson-Schill
  2006; Costafreda et al. 2006).
- A schema carries embedded response options and is built from multiple episodes without unit detail
  (Ghosh & Gilboa 2014).
- Production proceeds through separable stages, with word-form encoding well specified and message
  construction poorly specified (Levelt et al. 1999; Indefrey & Levelt 2004; Dell 1986).
- Retrieval-and-realisation is sufficient for elliptical answers: IPG does it with a hand-written
  grammar (Kempen & Hoenkamp 1987).

**Contested.**
- *Whether fluency search is optimal foraging or a random walk.* Hills et al. (2012, 2015) versus
  Abbott et al. (2015). The observable (patchy local-then-global search) is not in dispute; the
  optimality claim is. §6 implements the observable only.
- *Whether fluency search uses category information at all.* Hills, Todd & Jones (2015) argue it does
  not, which conflicts with the schema-constraint reading of §1. §6 resolves this by clustering
  candidates rather than trusting a taxonomy — a choice made for robustness under either reading, not
  because the dispute is settled.
- *Whether formulation requires a learned model.* Chang, Dell & Bock (2006) show a connectionist model
  captures priming; IPG shows a procedural grammar captures realisation. Both work; the dual-route
  picture in `BRAIN_LINEARIZATION_SPEC.md` §4 is the current accommodation.

**Unverified / caveats.**
- Abbott, Austerweil & Griffiths (2015), *Psychological Review* — author-year and journal confirmed via
  the Jones/Hills/Todd reply in the same volume (122(3):570–574); **volume and page range for the
  Abbott article itself are UNVERIFIED.**
- Troyer, Moscovitch, Winocur, Alexander & Stuss (1998) page range (36:499–504) is taken from
  `BRAIN_SET_RETRIEVAL.md`, where it is cited; the lesion dissociation itself is confirmed by the
  published abstract.
- Roediger & Schmidt is **1980**, not 2000; the 2000 date is a common miscitation and appears in
  circulated reference lists.
- Levelt (1989), *Speaking: From Intention to Articulation* (MIT Press), is cited here only for the
  architectural claim, which is fully covered by Levelt et al. (1999) and needs no separate verification.
- Nothing in §7's magnitudes is measured on this corpus yet; they are predictions to be tested, and are
  labelled as such.

---

## 10. References

Verified against publisher and PubMed records at the time of writing. Anything not fully confirmed is
marked **UNVERIFIED**.

1. Abbott, J. T., Austerweil, J. L., & Griffiths, T. L. (2015). Random walks on semantic networks can
   resemble optimal foraging. *Psychological Review*. doi:10.1037/a0038693. **[UNVERIFIED: volume,
   pages.]**
2. Anderson, M. C., & Bjork, R. A. (1994). Mechanisms of inhibition in long-term memory: A new taxonomy.
   In D. Dagenbach & T. H. Carr (Eds.), *Inhibitory processes in attention, memory, and language*
   (pp. 265–325). Academic Press.
3. Anderson, M. C., Bjork, R. A., & Bjork, E. L. (1994). Remembering can cause forgetting: Retrieval
   dynamics in long-term memory. *Journal of Experimental Psychology: Learning, Memory, and Cognition*,
   20(5), 1063–1087. doi:10.1037/0278-7393.20.5.1063.
4. Chang, F., Dell, G. S., & Bock, K. (2006). Becoming syntactic. *Psychological Review*, 113(2),
   234–272. doi:10.1037/0033-295X.113.2.234.
5. Costafreda, S. G., Fu, C. H. Y., Lee, L., Everitt, B., Brammer, M. J., & David, A. S. (2006). A
   systematic review and quantitative appraisal of fMRI studies of verbal fluency: Role of the left
   inferior frontal gyrus. *Human Brain Mapping*, 27(10), 799–810. doi:10.1002/hbm.20221.
6. Dell, G. S. (1986). A spreading-activation theory of retrieval in sentence production.
   *Psychological Review*, 93(3), 283–321. doi:10.1037/0033-295X.93.3.283.
7. Ghosh, V. E., & Gilboa, A. (2014). What is a memory schema? A historical perspective on current
   neuroscience literature. *Neuropsychologia*, 53, 104–114. doi:10.1016/j.neuropsychologia.2013.11.010.
   PMID 24280650.
8. Grindrod, C. M., Bilenko, N. Y., Myers, E. B., & Blumstein, S. E. (2008). The role of the left
   inferior frontal gyrus in implicit semantic competition and selection: An event-related fMRI study.
   *Brain Research*, 1229, 167–178. doi:10.1016/j.brainres.2008.07.017.
9. Hills, T. T., Jones, M. N., & Todd, P. M. (2012). Optimal foraging in semantic memory.
   *Psychological Review*, 119(2), 431–440.
10. Hills, T. T., Todd, P. M., & Jones, M. N. (2015). Foraging in semantic fields: How we search through
    memory. *Topics in Cognitive Science*, 7(3), 513–534. doi:10.1111/tops.12151.
11. Hirshorn, E. A., & Thompson-Schill, S. L. (2006). Role of the left inferior frontal gyrus in covert
    word retrieval: Neural correlates of switching during verbal fluency. *Neuropsychologia*, 44(12),
    2547–2557. doi:10.1016/j.neuropsychologia.2006.03.035. PMID 16725162.
12. Indefrey, P., & Levelt, W. J. M. (2004). The spatial and temporal signatures of word production
    components. *Cognition*, 92(1–2), 101–144. doi:10.1016/j.cognition.2002.06.001.
13. Kempen, G., & Hoenkamp, E. (1987). An incremental procedural grammar for sentence formulation.
    *Cognitive Science*, 11(2), 201–258. doi:10.1207/s15516709cog1102_5.
14. Levelt, W. J. M., Roelofs, A., & Meyer, A. S. (1999). A theory of lexical access in speech
    production. *Behavioral and Brain Sciences*, 22(1), 1–38. doi:10.1017/S0140525X99001776.
15. Mahowald, K., Ivanova, A. A., Blank, I. A., Kanwisher, N., Tenenbaum, J. B., & Fedorenko, E. (2024).
    Dissociating language and thought in large language models. *Trends in Cognitive Sciences*, 28(6),
    517–540. doi:10.1016/j.tics.2024.01.011. PMID 38508911.
16. McRae, K., Spivey-Knowlton, M. J., & Tanenhaus, M. K. (1998). Modeling the influence of thematic fit
    (and other constraints) in on-line sentence comprehension. *Journal of Memory and Language*, 38(3),
    283–312.
17. Norman, K. A., Newman, E. L., & Detre, G. (2007). A neural network model of retrieval-induced
    forgetting. *Psychological Review*, 114(4), 887–953. doi:10.1037/0033-295X.114.4.887.
18. Renoult, L., Davidson, P. S. R., Palombo, D. J., Moscovitch, M., & Levine, B. (2012). Personal
    semantics: At the crossroads of semantic and episodic memory. *Trends in Cognitive Sciences*,
    16(11), 550–558. doi:10.1016/j.tics.2012.09.003. PMID 23040159.
19. Resnik, P. (1996). Selectional constraints: An information-theoretic model and its computational
    realization. *Cognition*, 61(1–2), 127–159. doi:10.1016/S0010-0277(96)00722-6.
20. Roediger, H. L., & Schmidt, S. R. (1980). Output interference in the recall of categorized and
    paired-associate lists. *Journal of Experimental Psychology: Human Learning and Memory*, 6(1),
    91–105. doi:10.1037/0278-7393.6.1.91.
21. Thompson-Schill, S. L., D'Esposito, M., Aguirre, G. K., & Farah, M. J. (1997). Role of left inferior
    prefrontal cortex in retrieval of semantic knowledge: A reevaluation. *PNAS*, 94(26), 14792–14797.
    doi:10.1073/pnas.94.26.14792.
22. Troyer, A. K. (2000). Normative data for clustering and switching on verbal fluency tasks.
    *Journal of Clinical and Experimental Neuropsychology*, 22(3), 370–378.
    doi:10.1076/1380-3395(200006)22:3;1-V;FT370. PMID 10855044.
23. Troyer, A. K., Moscovitch, M., & Winocur, G. (1997). Clustering and switching as two components of
    verbal fluency: Evidence from younger and older healthy adults. *Neuropsychology*, 11(1), 138–146.
    PMID 9055277.
24. Troyer, A. K., Moscovitch, M., Winocur, G., Alexander, M. P., & Stuss, D. (1998). Clustering and
    switching on verbal fluency: A comparison of patients with focal frontal- and temporal-lobe lesions.
    *Neuropsychologia*, 36, 499–504.
25. Unsworth, N., Spillers, G. J., & Brewer, G. A. (2011). Variation in verbal fluency: A latent
    variable analysis of clustering, switching, and overall performance. *Quarterly Journal of
    Experimental Psychology*, 64(3), 447–466. doi:10.1080/17470218.2010.505292. PMID 20839136.
26. Usher, M., & McClelland, J. L. (2001). The time course of perceptual choice: The leaky, competing
    accumulator model. *Psychological Review*, 108(3), 550–592. doi:10.1037/0033-295X.108.3.550.

---

## Appendix: one paragraph for an implementer

Membership is a conjunction of three tests — schema licence (PMI, i.e. Resnik's selectional
preference), attestation by this speaker in this frame, and noun-class compatibility — and it must
appear both as a gate and as a term inside the ranking. Enumeration is a two-level loop: cluster the
surviving candidates into patches by corpus-derived similarity, exhaust one patch, then jump to the
patch with the most remaining energy, bounded by an explicit switch budget (Unsworth et al. 2011). Each
item, once emitted, inhibits its near-neighbours in proportion to similarity and decays the whole
remaining field slightly with output position (Usher & McClelland 2001; Roediger & Schmidt 1980;
Hirshorn & Thompson-Schill's "already reported" formulation). The survivors are handed to a procedural
realiser that inflects the lemmas and coordinates them — function words only, no stored answer strings
(Kempen & Hoenkamp 1987). Nothing on that path needs a language model. What needs one is knowing which
of the true members the asker wanted, at what granularity, and whether a sentence about her says what
she does or what she wishes she did.
