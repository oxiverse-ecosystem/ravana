# Repair and Grounding: A Cited Mechanism Memo

**Status:** research memo. Nothing here is implemented; no engine, store, or test was touched.
**Scope:** conversation-level repair, common ground, and cross-turn reference resolution for a
non-LLM symbolic conversational agent.
**Doctrine constraints assumed:** no hardcoded reply prose; mechanisms plus seed knowledge only;
every proposed mechanism must be computable from text and state already available to a symbolic
system. Nothing here requires a transformer, and nothing here is asserted about brains.

Citations are inline as (Author Year, venue). Where I could not verify a bibliographic detail I say
so in §7 rather than filling it in. §7 also lists every claim that rests on a source I read only
second-hand.

---

## 0. Purpose and constraints

Three questions, in order of how much they constrain the design:

1. **What is a repair, mechanically?** Not "an error message." It is a *segment* of talk with an
   initiation and an outcome, whose outcome becomes the operative version of the thing it repaired.
2. **What must an acknowledgment contain to count as grounding?** Not agreement. Evidence of
   understanding, at a criterion sufficient for current purposes — and evidence that is cheap.
3. **How does a pronoun inside a repair find its referent?** By a ranked salience ordering over
   entities already realized in the previous turn, with a hard constraint (the centering pronoun
   rule) that turns a preference into a test.

The design in §4 is the composition of those three answers. The single most important consequence:
**a repair is applied to the discourse model, not to the transcript.** "Sorry, I mean X" is a
restatement whose job is to change what the system now believes; the previous claim is superseded,
versioned, and its dependents invalidated — it is not "recalled" or "replayed."

---

## 1. What repair is

### 1.1 Other-initiated repair and the preference for self-repair

Schegloff, Jefferson & Sacks (1977, *Language* 53(2): 361–382) establish the organization this memo
builds on. Their claims, in the order they matter here:

- **"Repair" is deliberately broader than "correction."** Repair is "addressed to recurrent problems
  in speaking, hearing, and understanding" (1977: 361, abstract). It is "neither contingent upon
  error, nor limited to replacement" (1977: 363): word searches count as repair; hearable errors
  frequently pass unrepaired; repairs occur where there is no hearable error at all. Their
  conclusion is strong and useful for us: "nothing is, in principle, excludable from the class
  'repairable'" (1977: 363).
- **Initiation and outcome are separate dimensions.** A repair can be *initiated* by self or other
  and *completed* by self or other, and the two cross freely (1977: 363–365, examples 10–16). This
  is why "who noticed" and "who fixed it" must be two different fields in any data structure.
- **"Preference" is structural, not psychological.** They use the term "technically to refer not to
  motivations of the participants, but to sequence- and turn-organizational features of
  conversation" (1977: 362, fn. 4). Dispreferred actions are structurally delayed and marked. So
  "self-repair is preferred" is a claim about the *shape of the sequence*, not about what anyone
  wants. An agent that implements preference as a probability over intents has misread it.
- **Self-repair predominates, and the skew is produced by mechanism, not by choice.** They describe
  "a strong empirical skewing in which self-repair predominates over other-repair" and set out to
  explain it by "rules, and systems of rules, which operate on particular sequential environments"
  (1977: 361–362).
- **Four positions for self-initiated repair:** same turn, transition space, third turn, and the
  turn after that (1977: §4.12, "the same four positions (same turn, transition space, next turn,
  and third turn)"). Other-initiation, by contrast, occupies **one** main position: "the turn just
  subsequent to the trouble-source turn" (1977: §3.12).

The asymmetry in that last pair is the load-bearing fact for a turn-based agent. If the user's
trouble is *our* previous turn, there is exactly one structurally licensed place to raise it: their
immediately next turn. If the user's trouble is *their own* previous turn, they may raise it in the
same turn, in the transition space, or — crucially — two turns later.

### 1.2 Repair after next turn

Schegloff (1992, *American Journal of Sociology* 97(5): 1295–1345) addresses the case that a
turn-based agent will meet constantly: the misunderstanding is only *discovered* after the other
party has already responded to it. His framing: the organization of ordinary conversation "provides
for the routine display of participants' understanding of one anothers' conduct," and "this same
organization provides interactants the resources for recognizing breakdowns of intersubjectivity and
for repairing them" (1992: 1295, abstract).

A **third position repair** is a self-initiated self-repair by the producer of the trouble source,
triggered by the recipient's talk revealing that the producer was misunderstood (Schegloff 1992,
summarized in Mostovaia & Pfeiffer 2023, *Encyclopedia of Terminology for CA and IL*, ISCA). Two
kinds of trouble are repaired this way: problematic **references** and problematic **sequential
implicativeness** — the latter meaning the recipient treated the turn as doing a different action
than the speaker intended (Schegloff 1992: 1306; see also Sacks & Schegloff 1973, cited there).

Schegloff identifies **four components** of third-position repair (1992: 1304–1317; enumerated in
Mostovaia & Pfeiffer 2023):

1. a **repair initiation** — *no*, *oh*, *well*;
2. an **agreement with or acceptance of** the recipient's response (e.g. *I know*), which matters
   when the recipient's response was itself reasonable given their reading;
3. a **rejection of the recipient's understanding** — *I don't mean X* (reference trouble) or
   *I'm not X-ing* (action trouble);
4. the **repair proper** — repetition of a modified trouble-source turn, or a reformulation,
   specification, or explanation, "often prefaced by *I mean*."

Schegloff calls this "the last structurally provided defense of intersubjectivity in conversation"
(1992: 1304) because it is the last position at which a divergence of understanding can still be
caught before it propagates.

**Why this is the right model for a chat agent and not the "user error" model:** the four components
are ordered and each does a different job. Component 3 *negates a specific candidate understanding*
— it presupposes that a wrong reading exists and is on the table. Component 4 supplies the correct
version. There is no component that says "re-read your last message." The sequence is
**diagnose-the-wrong-reading → replace it**, which is exactly the diff-and-merge operation in §4.

### 1.3 Why "sorry, I mean X" is a restatement, not a request to recall

Three independent arguments, from three different parts of the literature. They converge, which is
why I treat the conclusion as safe.

**(a) The outcome replaces the repairable; it does not annotate it.** SJS treat the repair segment as
having its own internal organization with an initiation and an outcome (1977: §2.2). The outcome is
what the participants thereafter treat as having been said — that is what "the repair is successful"
means operationally. Nothing in their account requires the original to be preserved as the operative
version. The transcript is evidence; the repairable is the current commitment.

**(b) The misunderstanding is already downstream.** In third-position repair the whole point is that
the recipient has *already acted* on their reading (1992: 1304–1317). Repairing therefore cannot
consist of undoing a record; it must consist of correcting a state — the recipient's model, and any
action predicated on it. Schegloff's component 3 (*I don't mean X*) is addressed to that state.

**(c) The grounding criterion is about the current state of understanding, not about fidelity.**
Clark & Brennan (1991, in Resnick, Levine & Teasley eds., *Perspectives on Socially Shared
Cognition*, APA, 127–149) define the target as: "The contributor and his or her partners mutually
believe that the partners have understood what the contributor meant to a criterion sufficient for
current purposes" (1991: 127, the *grounding criterion*). "Understood what the contributor meant" is
satisfied by a corrected model. It is not satisfied by, and does not require, an accurate history of
what was meant before.

**What this forbids in the implementation:** an ack that says "got it, you previously said P and now
say Q" is not wrong because it is verbose. It is wrong because it treats the repair as a *revision of
the log* rather than a *revision of the model*. The second is the only one that changes behaviour.

### 1.4 What this licenses for a symbolic agent

- Model repair as a **segment**: `{initiation_position, trouble_source_ref, wrong_reading, outcome}`.
- Keep **initiation** and **outcome** as separate fields, each with a self/other value.
- Keep **every** claim versioned; mark the superseded version `superseded_by` rather than deleting
  it, because component 3 of a third-position repair needs to name *what was misunderstood*.
- Let a repair arrive **two turns late**. Any design that only accepts a correction in the turn
  immediately after the claim will miss exactly the case the literature says is most important.
- Do not infer "the user wants a recall." There is no such move in the cited organization.

---

## 2. Grounding and common ground

### 2.1 Grounding as a collaborative process

Clark & Brennan (1991) decompose every contribution into two phases:

- **Presentation:** A presents utterance *u* for B to consider.
- **Acceptance:** B accepts *u* by giving evidence *e* that she believes she understands what A
  means by *u*.

"It takes both phases for a contribution to be complete" (1991: 128). A turn that is presented and
never accepted has not been contributed. This is a direct design constraint: an agent that emits a
turn and moves on has, in this framework, not completed a contribution — it has only performed half
of one.

They also give the four **states of understanding** an acceptor can be in (1991: 128):

| State | Description |
|---|---|
| 0 | B didn't notice that A uttered any *u* |
| 1 | B noticed that A uttered some *u* (but not state 2) |
| 2 | B correctly heard *u* (but not state 3) |
| 3 | B understood what A meant by *u* |

For a text agent, states 0–2 collapse: we always "hear" perfectly. **Every grounding failure we can
have is a state-3 failure** — a failure of meaning, not of signal. That is a useful simplification
and also a warning: none of the acoustic/phonetic machinery in this literature transfers, and the
prosodic cues that carry much of repair detection in speech (§5) are simply absent.

The governing economy is the **principle of least collaborative effort**: "In conversation, the
participants try to minimize their collaborative effort — the work that both do from the initiation
of each contribution to its mutual acceptance" (Clark & Brennan 1991: 129, attributed there to Clark
& Wilkes-Gibbs 1986). It replaces a speaker-side least-effort principle, because effort is shared:
a formulation that costs the speaker more can save the pair more. Clark & Brennan use this to
explain SJS's two repair preferences directly — speakers prefer to repair their own utterances and
to initiate their own repairs because, among other things, doing so "minimize[s] collaborative
effort" (1991: 129). This is the only place in the cited literature where a quantitative-sounding
objective function is stated plainly enough to implement.

### 2.2 Reference as a collaborative process

Clark & Wilkes-Gibbs (1986, *Cognition* 22(1): 1–39) show that a definite reference is not produced
by the speaker and then decoded by the addressee. It is **installed by mutual acceptance**: "A and B
must mutually accept that B has understood A's references before they let the conversation go on,"
and they do so "through an acceptance process" whose two basic elements are a presentation and an
acceptance (1986: 5–6). The process is iterative: a first full noun phrase is typically too long or
too short, the partner proposes a refashioning, and the pair converges on a shortened form over
successive trials — the classic tangram result where descriptions shrink from many words to a
definite short form across repetitions.

Two consequences for us:

- **A referring expression is a hypothesis, not a fact.** The first encoding of an entity should be
  treated as provisional, with the accepted encoding stored as the shared name for that entity.
- **Convergence is measurable.** Description length for a given referent should decrease across
  repetitions if grounding is working; if it does not, grounding is not happening. This is a cheap,
  non-LLM diagnostic.

Brennan & Clark (1996, *JEP: Learning, Memory, and Cognition* 22(6): 1482–1493) name the result:
pairs form **conceptual pacts** — once a term is accepted for a referent they keep using it even when
a better term is available, and they incur cost when a partner breaks the pact. For a symbolic agent
this is a strong argument for a per-interlocutor lexical cache keyed by entity id, and for treating a
partner's switch away from an established term as evidence of a *different* referent until proven
otherwise.

### 2.3 What a minimal acknowledgment consists of

Clark & Brennan (1991: 129–130) list the forms of **positive evidence** of understanding, in
increasing cost:

1. **Acknowledgments** — back-channel: continuers (*uh huh*, *yeah*, *m*), assessments, nods.
   Continuers, following Schegloff (1982, in Tannen ed., *Analyzing Discourse: Text and Talk*,
   Georgetown UP), signal "that they are passing up the opportunity to initiate a repair on the turn
   so far and, by implication, that they think they have understood the turn so far" (1991: 129).
2. **Initiation of the relevant next turn** — answering the question, complying with the request.
3. **Continued attention** — staying engaged.

And the reason acknowledgments must be *minimal*: if every acceptance required a full presentation of
its own, acceptance would require acceptance, and "the process would spin out to infinity" (1991:
130). The mechanism that stops the regress is that some forms of evidence — the relevant next turn,
continued attention — "do not have separate presentations" (1991: 130).

So a minimal acknowledgment is **not** a paraphrase and **not** a summary. It is the cheapest
evidence that discriminates "I understood you" from "I did not." Its content requirement is
**diagnosticity**, not completeness: it must be specific enough that a *wrong* understanding would
have produced a visibly different ack. An ack that would be identical under every reading of the
prior turn carries no evidence and is therefore not an acknowledgment at all — it is a receipt.

This is the single sharpest design criterion in the memo. It gives a computable test: **an ack is
minimal-and-sufficient iff (i) it is generated from the resolved claim, and (ii) changing any one
slot of the resolved claim would change the ack.** If the ack is invariant under slot substitution,
it is noise.

### 2.4 What this licenses for a symbolic agent

- Two-phase turn handling: `present()` then `accept()`, with the accepted state recorded. A turn
  whose acceptance never arrives is *open*, not done.
- A minimal acknowledgment is a **render of the resolved claim in the system's own frame**, focused
  on the slot(s) that changed. Not a template, not a paraphrase of the user's words — the system's
  own linearizer applied to its own structure. This keeps the doctrine (no hardcoded prose): the
  *content* is computed, the *form* comes from the existing generator.
- Cost is a real objective: prefer the cheaper of two acks that are equally diagnostic (least
  collaborative effort, 1991: 129).
- Persist accepted encodings per entity (conceptual pacts, 1996).

---

## 3. Anaphora and ellipsis across turns

### 3.1 Centering theory

Grosz, Joshi & Weinstein (1995, *Computational Linguistics* 21(2): 203–225) give the only
widely-used *ranked* model of local discourse salience, and it is entirely symbolic — it needs a
parse and a discourse model, nothing else.

Vocabulary (as stated in Walker, Joshi & Prince 1998, *Centering Theory in Discourse*, Oxford
University Press, ch. 1):

- **Cf(Uᵢ)** — the *forward-looking centers*: the set of discourse entities evoked by utterance Uᵢ,
  **ranked** by salience. The ranking is "a partial order" determined by "the grammatical role in
  which the entity is realized, surface order of realization, and information status."
- **Cp(Uᵢ)** — the *preferred center*: the highest-ranked member of Cf(Uᵢ). "A prediction about the
  Cb of the following utterance."
- **Cb(Uᵢ)** — the *backward-looking center*: "a special member of the Cf, which represents the
  discourse entity that the utterance Uᵢ most centrally concerns, similar to what is elsewhere called
  the 'topic'." It "links the current utterance to the previous discourse."

Constraints (GJW 1995, as restated in Walker et al. 1998: ch. 1 §2):

1. There is **precisely one** Cb per utterance (in practice: at most one — see their fn. 2).
2. Every element of Cf(Uᵢ) must be **realized** in Uᵢ.
3. **Cb(Uᵢ) is the highest-ranked element of Cf(Uᵢ₋₁) that is realized in Uᵢ.**

Rules:

1. **The pronoun rule.** "If some element of Cf(Uᵢ₋₁) is realized as a pronoun in Uᵢ, then so is
   Cb(Uᵢ)." Corollary given explicitly: "if there is only one pronoun, then that pronoun must be the
   Cb."
2. **Transition ordering.** CONTINUE ≻ RETAIN ≻ SMOOTH-SHIFT ≻ ROUGH-SHIFT, where the state is
   determined by whether Cb(Uᵢ) = Cb(Uᵢ₋₁) and whether Cb(Uᵢ) = Cp(Uᵢ).

Constraint 3 plus Rule 1 is the machinery this memo needs. Constraint 3 says the candidate set for an
anaphor is not "everything mentioned" but **Cf of the previous utterance, ranked**. Rule 1 says a
pronoun in the current turn *must* pick the Cb — a hard filter, not a soft preference. Rule 2's
ordering supplies a **tiebreaker**: among candidate antecedents that both satisfy the filter, prefer
the reading that yields the more coherent transition.

The algorithm that makes this runnable is Brennan, Friedman & Pollard (1987, *Proceedings of ACL*,
P87-1022), which specifies the Cf ranking (grammatical role hierarchy, then surface order) and the
search procedure over candidate Cb assignments. Strube & Hahn (1999, *Computational Linguistics*
25(3): 309–344) revise the ranking to use **information structure** (given/new, theme/rheme) rather
than raw grammatical role, which behaves better on languages and genres where word order is not a
reliable proxy for salience — worth noting because a symbolic agent's parse may not have reliable
grammatical-role labels.

### 3.2 Accessibility

Ariel (1990, *Accessing Noun-Phrase Antecedents*, Routledge) supplies the complementary half: which
*surface form* is appropriate to which degree of accessibility. Her Accessibility Marking Scale
(1990: 73) orders referring expressions from least to most accessible — roughly:

> full name + modifier > full name > long definite description > short definite description >
> last name > first name > distal demonstrative (+NP) > proximate demonstrative (+NP) >
> stressed pronoun > unstressed pronoun > clitic pronoun > person inflection > zero

with the governing generalization that **the more accessible the entity, the less lexical material
the expression needs** (Ariel 1990; restated in von Heusinger's handbook treatment of accessibility
and definite NPs). Two uses for us:

- **Diagnostic, not generative.** If the user uses a *full name* where the model says the entity is
  maximally salient, that is evidence the user does not believe it is in common ground — i.e. a
  grounding problem, not an anaphora problem. Mismatch between expected and actual form is a cheap
  signal available without any semantics.
- **A ceiling on what a pronoun may resolve to.** A pronoun is licensed only for high-accessibility
  antecedents. An antecedent whose last mention is many turns back, or whose mention was in a
  subordinate clause, is *below the pronoun's licensing threshold* — which is a principled reason to
  abstain rather than guess, and it is exactly the case where a symbolic resolver usually guesses
  wrong.

Ariel's scale is a claim about *codification* — which forms languages reserve for which degrees of
accessibility — not a claim about processing time in milliseconds. See §5.

### 3.3 The centering programme

Walker, Joshi & Prince (1998) is the consolidated statement: cross-linguistic tests of centering as a
universal, information-structure reformulations, and — importantly for honesty — a long list of
**open issues**, including whether Rule 2 applies utterance-by-utterance or over longer stretches,
whether the Cb relation should be identity or something weaker (functional dependency, poset
relations), and how center *instantiation* works when an utterance evokes entities it does not
explicitly name. Their existence is the reason §5 is not empty. Centering is a framework with
well-defined machinery and contested predictions, not a solved algorithm.

### 3.4 What makes an entity salient: recency, subject position, parallelism

Pulling the three named factors out of the above, with their provenance:

- **Recency.** Not a primitive in GJW 1995 — it enters through the *utterance-local* scope of Cf
  (only the previous utterance's centers are ranked) and through Rule 1's restriction to Cf(Uᵢ₋₁).
  Anything older than the previous utterance is, by construction, not a licensed pronoun antecedent
  unless it was re-realized. This is a much sharper statement than "recency matters": **the window
  is one utterance wide, and it is re-opened only by re-mention.**
- **Subject position.** GJW/BFP rank Cf by grammatical role with subject highest; Strube & Hahn
  (1999) replace this with information structure. Either way, the effect is the same: the entity in
  the most prominent structural position is the default antecedent. In a role-frame representation
  (AGENT/PREDICATE/PATIENT) the analogue is direct: **AGENT of the previous turn outranks PATIENT.**
- **Parallelism.** Centering captures this as role-parallelism between the current slot and the
  previous realization of the candidate. If a pronoun occupies the PATIENT slot of the repair turn
  and candidate *e* was the PATIENT of the previous turn, *e* is boosted. This is the mechanism
  behind the familiar "same role, same referent" default, and it is the factor that most often
  decides between two candidates that recency and subjecthood leave tied.

Rule 2 supplies a fourth, weaker factor: **coherence preservation** — prefer the reading that keeps
the same Cb (CONTINUE) over one that shifts it (SHIFT).

### 3.5 Pronoun resolution inside a repair turn

This is the specific composition the design needs, and it is worth stating as a sequence because each
step is a filter, not a score:

1. The repair turn contains a pronoun *p* in slot *s*.
2. Candidate set := **Cf(previous turn)**, ranked by the Cf ordering — *not* all entities in the
   discourse model. (Constraint 3.)
3. Apply **Rule 1**: if *p* is the only pronoun in the turn, it must be the Cb; the Cb is the
   highest-ranked candidate realized in the current turn. If the highest-ranked candidate is not
   realized (i.e. the pronoun is the only realization and it is not the top candidate), that is a
   *conflict* — the parse and the salience model disagree. Do not resolve. (See A3 in §4.7.)
4. **Tiebreak** remaining candidates by Rule 2: choose the assignment yielding the better transition
   state.
5. **Threshold** on the margin between the top two candidates. Below margin, abstain.

Step 3 is the part that is usually skipped, and it is the part that produces abstentions where a
scoring resolver would produce a confident wrong answer.

Note what is *not* in this list: world knowledge, plausibility, selectional restrictions. Adding
them is tempting and is a different mechanism with a different evidence base; if added, they must be
a separate, separately-ablatable stage, or the abstention behaviour in §4.7 becomes untestable.

**Ellipsis.** A repair is very often a fragment: "no, the *other* one", "I meant Tuesday." Merchant
(2001, *The Syntax of Silence*, Oxford University Press) argues that elided material is recovered
from a **linguistic antecedent** under an identity condition — the elided clause is a full clause
whose unpronounced parts are copies of the antecedent, subject to a semantic identity requirement.
The engineering consequence is narrow but firm: **an elliptical repair is not a new claim with
missing arguments; it is the previous claim with one argument replaced.** The unmentioned slots are
inherited, not unknown. That is the default, and departures from it need evidence.

The complement is Merchant's other point: identity is required for *recovery* to be possible at all.
Where no antecedent satisfies it, ellipsis resolution fails rather than degrading — which is another
abstention trigger (§4.7, A6).

### 3.6 What this licenses for a symbolic agent

- Cf is computed from **one** previous turn. No long-range salience decay function is needed; the
  one-utterance window does the work.
- A pronoun is a **hard constraint**, not a feature. If the constraint fails, the correct output is
  an abstention, not a lower-confidence binding.
- A fragment inherits unmentioned roles from the previous turn by default (Merchant 2001).
- The ack's focus should be the **changed slot** — the contrastive constituent (Rooth 1992, *Natural
  Language Semantics* 1(1): 75–116, for the semantics of focus/contrast). Emitting the whole resolved
  claim when one slot changed is more expensive and no more diagnostic.

---

## 4. A computable design

Assumed available, all from existing state: the previous turn's role-frame parse; a discourse model
of entity ids with mention records (turn index, grammatical role, surface form, pronominalization);
a closed-class pronoun table; a closed-class repair-cue lexicon; the existing linearizer.

### 4.1 Inputs

```
TurnRecord = {
  id, speaker, text, frame,                 # frame: {AGENT, PREDICATE, PATIENT, LOC?, TIME?}
  spans:        {slot -> (char_start, char_end)},
  claim_id,                                  # versioned claim in the belief store
  pronominalized: {slot -> bool},
}
Entity = { id, mentions: [(turn_id, role, surface, was_pronoun)], lexeme, pact_label? }
RepairCue = closed class: {"no","i mean","i meant","sorry","correction","rather","not","actually"}
Pronoun   = closed class: {"it","they","them","that","this","he","she","him","her","one","those"}
```

The cue lexicon and pronoun table are **seed knowledge**: closed-class, finite, and part of the
language, not part of any reply. Nothing in the design below emits a sentence chosen from a list.

### 4.2 Data structures

```
Claim = {
  id, turn_id, frame, status ∈ {active, superseded, retracted},
  superseded_by: ClaimId?, presupposes: [ClaimId], derived: [ClaimId]
}
RepairEvent = {
  trouble_claim, initiation_position ∈ {same_turn, next_turn, third_turn},
  initiator ∈ {self, other}, wrong_reading: Frame?, outcome: Claim, confidence
}
```

`presupposes` / `derived` are what make §1.3(b) implementable: when a claim is superseded, every
claim that `derived` from it is marked **stale** and re-checked. That is the mechanical content of
"the misunderstanding is already downstream."

### 4.3 Step A — classify the incoming turn

Classify by **cue presence and structural evidence**, never by intent inference.

```
def classify(cur, prev, dm):
    toks = cur.tokens
    has_cue  = any(cue_match(toks, c) for c in REPAIR_CUES)
    has_neg  = negates_prior_predication(toks, prev.frame)      # "no, not X" / "X isn't right"
    is_cand  = starts_with(toks, "you mean") or (ends_with_q(toks) and repeats(prev))
    if is_cand:               return CANDIDATE_UNDERSTANDING   # strongest other-initiation
    if has_cue and has_neg:   return REPAIR
    if has_cue:               return REPAIR_POSSIBLE           # weaker evidence
    return NEW_CLAIM
```

`REPAIR_POSSIBLE` is a distinct class on purpose: *I mean* also prefaces elaboration and
self-explanation, not only correction. Treating the cue as sufficient will misfire on ordinary
elaboration. The disambiguator is Step B — an elaboration has an **empty diff**.

**Self vs. other.** Both "I mean X" (user fixing their own claim) and "no, you mean X" (user fixing
ours) look similar. Decide by which claim the diff aligns with:

```
target = argmax_over(claims) alignment(cur.frame, claim.frame)
initiator = self  if target.owner == cur.speaker else other
```

This distinction is not cosmetic. A self-repair supersedes the user's claim; an other-repair
supersedes *ours*, and the acknowledgment for it must be an acceptance (component 2 of Schegloff's
structure), not a self-correction. Conflating them produces the worst failure mode in §4.10.

### 4.4 Step B — bind anaphora and compute the diff

```
def bind_and_diff(cur, prev, dm):
    cf = rank_forward_centers(prev.frame, dm)        # Cf(prev), partial order
    cb = cf[0] if cf else None                       # Constraint 3
    filled = {}
    for slot in SLOTS:
        v = cur.frame.get(slot)
        if v is None:
            filled[slot] = INHERIT                   # ellipsis: Merchant 2001
        elif is_pronoun(v):
            cands = [e for e in cf if compatible(e, v)]           # Constraint 3 window
            if len(pronouns_in(cur)) == 1 and cb in cands:
                cands = [cb]                                        # Rule 1, hard
            if len(cands) == 0:  return ABSTAIN(A5)
            if margin(cands) < TAU_REF:  return ABSTAIN(A3)
            filled[slot] = cands[0].id
        else:
            filled[slot] = v

    changed   = [s for s in SLOTS if filled[s] not in (INHERIT,)
                 and not equivalent(filled[s], prev.frame.get(s))]
    inherited = [s for s in SLOTS if filled[s] is INHERIT]
    return changed, inherited, filled
```

`rank_forward_centers` is the salience function. Named features, tunable weights, no magic:

```
sal(e) = w_rec  * 1/(1 + turn_gap(e, prev.turn_id))
       + w_subj * (1 if e.role_in(prev) == AGENT else 0)
       + w_par  * (1 if e.role_in(prev) == slot_being_filled else 0)
       + w_men  * normalized_mention_mass(e)
       + w_dem  * (1 if e.mentioned_in_subordinate_clause(prev) else 0)
```

Ranking must reproduce the GJW/BFP role hierarchy as its default (AGENT > PATIENT > other), so
`w_subj` dominates when turns are adjacent. `w_rec` decays fast because the window is one utterance:
anything not realized in `prev` is not in Cf at all, and `turn_gap > 0` only arises for entities
carried in `presupposes`.

### 4.5 Step C — build the resolved claim

```
def resolve(prev, changed, inherited, filled):
    if len(changed) == 0 and len(inherited) == 0:  return NOT_A_REPAIR
    if len(changed) != 1:                          return ABSTAIN(A2)   # ambiguous substitution
    slot = changed[0]
    frame = {**prev.frame, **{s: filled[s] for s in SLOTS if filled[s] is not INHERIT}}
    # NB: inherited slots keep prev's values -> the claim is prev's claim with ONE slot replaced
    c = Claim(id=new_id(), frame=frame, status=active,
              presupposes=[prev.claim_id], derived=[])
    return c
```

Then commit, which is the part §1.3 insists on:

```
def commit(c, prev, dm):
    prev.status      = "superseded"
    prev.superseded_by = c.id
    for d in prev.derived:          # downstream invalidation
        d.status = "stale"; queue_recheck(d)
    dm.claims.add(c)
```

Note `presupposes: [prev.claim_id]`: the new claim *depends on* the old one's structure and only
replaces one slot. So the old claim is retained for provenance but can never be used as the current
answer. That satisfies both §1.3(a) (the outcome is operative) and §1.2 (component 3 needs to name
what was misunderstood).

### 4.6 Step D — build a minimal acknowledgment

Target, per §2.3: cheapest render that is **diagnostic** — one that would differ under a different
resolution.

```
def acknowledge(c, changed_slot, dm):
    # content selection, not template selection
    focus  = changed_slot                          # the contrastive constituent (Rooth 1992)
    ctx    = minimal_distinguishing_context(c, changed_slot)
    frame  = restrict(c.frame, keep={focus} | ctx) # drop roles that add no diagnosticity
    text   = linearize(frame, focus=focus)         # EXISTING linearizer, system's own frame
    assert diagnostic(text, c, changed_slot)       # mutating changed_slot must change text
    return text
```

Three properties worth being explicit about:

- **The ack is generated from *our* frame, not theirs.** That is what makes it evidence of state 3
  understanding rather than of hearing (Clark & Brennan 1991: 128). Echoing their surface form
  proves only state 2, which we never fail anyway.
- **`restrict()` is the minimality mechanism.** Drop any role whose inclusion does not change the
  ack under counterfactual substitution. This is the least-collaborative-effort economy (1991: 129)
  applied as a set-cover on roles.
- **`diagnostic()` is a real test, not a hope.** Render the claim, then re-render with `changed_slot`
  perturbed; if the strings are identical, the ack carries no evidence and must be regenerated with
  more context. This one assertion catches the most common symbolic-agent failure: fluent, correct,
  and completely uninformative acknowledgments.

The ack deliberately does **not** contain: a restatement of the wrong reading, a mention of the
correction as an event, or an apology. Component 3 of a third-position repair (*I don't mean X*)
exists in human talk because a *specific wrong reading* is on the table from the recipient's
response. If the system has no evidence of a specific wrong reading, it has nothing to negate, and
negating a guess is worse than not negating.

### 4.7 Step E — when to abstain

Abstain means: **emit no resolved claim, and escalate.** It does not mean silence, and it does not
mean a hedge. It means move up the *initiator strength* ordering that SJS describe, choosing the
weakest initiator that still targets the trouble.

The ordering (SJS 1977: §3.22 and fn. 15) runs from weakest to strongest by "their capacity to
'locate' a repairable": open-class initiators (*huh?*, *what?*) → question words (*who*, *where*,
*when*) → partial repeat + question word (*the who?*) → partial repeat (*one ten?*) → *you mean* +
candidate understanding. Their empirical support for the ordering: "there is a preference for
stronger over weaker initiators, such that weaker ones get self-interrupted in mid-production to be
replaced by stronger ones," and when several initiations are needed they are "used in order of
increasing strength" (1977: fn. 15).

```
def abstain(reason, cur, prev, dm):
    slot = located_slot(cur, prev)          # which slot is at issue, if identifiable
    if slot is None:            return initiate(OPEN_CLASS)          # "which part?"
    if value_ambiguous:         return initiate(CANDIDATE_UNDERSTANDING,
                                                alternatives=top2(cur, slot))
    return initiate(PARTIAL_REPEAT_PLUS_QUESTION_WORD, slot=slot)
```

Triggers, all mechanical:

| ID | Trigger | Why abstain rather than guess |
|---|---|---|
| A1 | No repair cue, but the parse of `cur` is unbound | Nothing to repair yet |
| A2 | `len(changed) != 1` | Two simultaneous substitutions is not a substitution; it is a new claim or a misunderstanding of the whole turn |
| A3 | Top-2 antecedent margin < `TAU_REF` | Centering's Rule 1 was violated by the parse; the two models disagree |
| A4 | Resolved claim contradicts a committed fact | The correction may be a rejection of our fact, not a restatement |
| A5 | Pronoun with no antecedent in Cf(prev) | New referent problem, not repair — different mechanism entirely |
| A6 | No role overlap at all with `prev` | Alignment failed; elided material has no antecedent (Merchant 2001) |
| A7 | `initiator == other` (user correcting us) | Different repair: supersede **our** claim, and accept rather than self-correct |
| A8 | Accessibility mismatch: pronoun used for an antecedent below the pronoun's licensing threshold (Ariel 1990) | The form tells us the user does not think it is shared — a grounding problem |

A4 deserves a note. If the user says "no, it's Tuesday" and our store says Monday, the correct
reading may be either (i) they are restating their earlier claim (repair) or (ii) they are disputing
our stored fact (a different speech act). The mechanism cannot decide from one cue, so it asks —
which is exactly what the strength ordering is for.

### 4.8 End-to-end pseudocode

```
def handle_turn(text, prev, dm):
    cur = parse(text)                       # existing parser
    kind = classify(cur, prev, dm)

    if kind == NEW_CLAIM:
        c = assert_claim(cur); ack = acknowledge(c, changed_slot=None, dm); return c, ack

    if kind == CANDIDATE_UNDERSTANDING:
        # user is offering a reading of OUR turn -> accept or correct it
        if equivalent(cur.frame, prev.frame): return accept(prev)      # evidence, cheapest
        return repair_other(prev, cur)                                 # supersede our claim

    b = bind_and_diff(cur, prev, dm)
    if isinstance(b, Abstention): return abstain(b.reason, cur, prev, dm)

    changed, inherited, filled = b
    c = resolve(prev, changed, inherited, filled)
    if isinstance(c, Abstention): return abstain(c.reason, cur, prev, dm)
    if c is NOT_A_REPAIR:         return handle_elaboration(cur, prev, dm)

    commit(c, prev, dm)
    ack = acknowledge(c, changed[0], dm)
    return c, ack
```

### 4.9 Worked traces

**T1 — plain self-repair, one slot.**
```
U1: "the router rebooted at nine"          frame: AGENT=router PREDICATE=reboot TIME=nine
U2: "sorry, I mean the switch"
    cue=sorry, changed=[AGENT], inherited=[PREDICATE, TIME]
    resolved: AGENT=switch PREDICATE=reboot TIME=nine
    U1.claim -> superseded_by(U2.claim); dependents -> stale
    ack focus=AGENT -> "the switch rebooted at nine"        [system frame, not user words]
```

**T2 — pronoun inside the repair, Rule 1 applies.**
```
U1: "I moved the sensor to the loft and it stopped reporting"
    Cf ranked: [sensor(AGENT,sub), loft(PATIENT), speaker(AGENT,sub)]
U2: "no, it's in the cellar"
    pronoun "it", single pronoun -> must be Cb = sensor.  compatible -> resolved.
    changed=[LOC]; PREDICATE inherited from prev.
    ack -> "the sensor is in the cellar"   (focus=LOC)
```

**T3 — abstain, then escalate.**
```
U1: "Dana met Priya at the depot"
U2: "she didn't"
    pronoun "she": candidates {Dana, Priya} both AGENT-compatible, both in Cf, margin < TAU_REF
    -> A3
    escalate: located_slot=AGENT, value ambiguous -> CANDIDATE_UNDERSTANDING with top2
    emit: "Dana, or Priya?"        [rendered by the linearizer from the two candidate frames]
```
Note what T3 does *not* do: it does not pick the more likely one. Rule 1 could not break the tie,
so the system asks — and the form of the question is the *strongest* initiator in the SJS ordering,
reserved for exactly this case.

**T4 — other-repair (A7).**
```
SYS: "the gateway is offline"
U1: "no, I mean it's the gateway's DNS"
    target aligns with SYS's claim, not the user's -> initiator=other
    -> supersede SYS claim; ack = acceptance of the correction, focused on the changed slot
```
This is where a naive implementation inverts roles and "corrects" the user.

### 4.10 Failure modes of this design

- **Cue-driven false positives.** *I mean* prefaces elaboration. Mitigated by the empty-diff check
  (§4.3), not eliminated.
- **Diff over a wrong parse.** If `prev.frame` is wrong, the diff is wrong and the resolved claim is
  wrong in a *confident* way — the worst outcome. Mitigation: the `diagnostic()` assertion at least
  ensures the ack is informative about the wrong claim, so a user can catch it.
- **Pronoun rule too strict.** Rule 1 as implemented is a hard filter. In dialogue with speaker
  change, the "one Cb" assumption is contested (§5), so this will abstain more than a human would.
  That is the intended direction of error.
- **Inheritance is silent.** Every `INHERIT` is an unchecked assumption. If repairs habitually change
  more than one slot, A2 will abstain constantly — which is a signal that the frame schema is too
  coarse, not that the algorithm is wrong.
- **No prosody.** See §5.

---

## 5. LIMITS: what the cited evidence does NOT support

This section is the point of the memo as much as §4 is.

**On repair.**

1. **The evidence is qualitative and corpus-based, without effect sizes.** SJS (1977) report a
   "strong empirical skewing" from a corpus of audio and video recordings of naturally occurring
   conversation, with no sampling frame, no coding reliability statistics, and no quantitative model.
   Nothing in it licenses a *rate* — e.g. "self-repair is X% of repairs" — or a probability you can
   put in a config file. The preference is a structural claim, and it is only as strong as the
   analysts' exemplars.
2. **Preference is not a preference ordering over outcomes.** SJS are explicit that they mean
   sequence-organizational features, not participant motivations (1977: 362 fn. 4). Any
   implementation that turns "preferred" into a utility weight has changed the claim. There is no
   evidence here for a numeric preference strength.
3. **The four-component structure of third-position repair is a description of *English* materials.**
   Schegloff 1992: 1304–1317 is a single-analyst account of a corpus. The components are not claimed
   to be necessary, ordered universally, or complete. Cross-linguistic work on repair initiation
   (e.g. Drew 1997, *Journal of Pragmatics* 28(1): 69–101, on open-class initiators) shows the
   *forms* vary considerably; Drew's paper also argues open-class initiators respond to *sequential*
   sources of trouble, not only to problems of reference — a caution against treating "huh?" as a
   pure signal-detection failure.
4. **Nothing here is a processing model.** CA deliberately resists encoding participants' cognitive
   states; the analysis is of observable conduct. Using it to specify a machine's internal data
   structures is an **analogy**, and a CA researcher would reasonably object that the analogy
   psychologizes claims that were designed to avoid psychology. The design in §4 borrows the
   *sequential* structure, not a mental architecture. It should not be described as "how humans
   repair" in any mechanistic sense.
5. **Prosody carries much of repair detection, and text has none of it.** SJS's self-initiation cues
   are non-lexical: "cut-offs, sound stretches, 'uh's" (1977: §3.21). Computational work on repair
   detection relies heavily on prosody and intonational phrasing (Shriberg 1994, PhD dissertation,
   UC Berkeley; Heeman & Allen 1999, *Computational Linguistics* 25(4), who model repair using
   intonational phrases and discourse markers). **A text-only system is missing the primary cue
   class.** Every claim in §4 about repair detection is therefore weaker than the corresponding claim
   about spoken dialogue, and the cue lexicon is a *substitute*, not an equivalent.

**On grounding.**

6. **"A criterion sufficient for current purposes" is undefined.** Clark & Brennan (1991: 127) state
   the grounding criterion with that phrase and never operationalize "sufficient." There is no
   measure, no threshold, and no evidence that speakers compute one. §4's `diagnostic()` test is my
   construction, consistent with the criterion, not derived from it.
7. **Least collaborative effort is a principle, not a measured cost function.** Clark & Brennan
   (1991: 129) attribute it to Clark & Wilkes-Gibbs 1986 and use it to explain repair preferences
   qualitatively. No units, no fits, no independent estimate. Using it to choose between two acks is
   an extrapolation.
8. **The referential-communication evidence is from a narrow task.** Clark & Wilkes-Gibbs 1986 and
   Brennan & Clark 1996 are lab studies of pairs matching tangram figures — a task with a small,
   visible, repeatedly-referrable set of objects. Conceptual pacts in open-domain conversation are
   plausible by extension, not established by those experiments.
9. **The three forms of positive evidence are an ordered list, not a validated taxonomy.** Clark &
   Brennan (1991: 129–130) present acknowledgments, relevant next turn, and continued attention as
   "the three most common forms," illustrated from the London-Lund corpus. Frequency and
   substitutability are not measured; the no-infinite-regress argument (1991: 130) is an argument,
   not a result.

**On centering and accessibility.**

10. **Centering's own authors list the open problems.** Walker, Joshi & Prince (1998) devote the
    volume to contested issues: whether Rule 2 applies per utterance or per segment, whether the Cb
    relation must be identity, how centers are instantiated, and how far the model transfers across
    languages and genres. Centering is a framework with precise machinery and unsettled predictions.
11. **The evidence base is largely written monologue.** The classic centering results are on
    newspaper text and essays, where Cf ranking by grammatical role is well-behaved. **Dialogue —
    especially dialogue with speaker change and short fragments, i.e. exactly our case — is where
    centering is least tested.** The "one Cb per utterance" constraint is, in the applied literature,
    weakened to "at most one" (Walker et al. 1998: ch. 1 fn. 2) precisely because instantiation is
    unclear. Treating Rule 1 as a hard filter in a chat agent is an extrapolation well beyond the
    tested domain.
12. **Rule 1 has counterexamples even in its home domain.** The pronoun rule is a strong claim about
    form-salience correspondence; the centering literature contains competing formulations (BFP 1987
    vs. GJW 1995 vs. Strube & Hahn 1999) that disagree about ranking and about what counts as the
    realization of a center. There is no single agreed algorithm to implement.
13. **Ariel's scale is about codification, not processing.** Ariel (1990) claims languages
    grammaticalize degrees of accessibility into form distinctions. This is a typological/functional
    claim. It is **not** a claim that accessibility is computed in a particular order, in particular
    time, or by particular machinery. Using the scale to set a licensing threshold (§4.7, A8) is my
    engineering choice; the scale itself provides an ordering, not a cutoff.
14. **No psycholinguistic timing claims are used here, and none should be inferred.** The
    reading-time and ERP literature on pronoun resolution is where processing claims would come from;
    it is not cited in this memo, and nothing above should be read as a claim about comprehension
    speed.

**On brains, explicitly.**

15. **Nothing in this memo is a brain fact.** Centering (GJW 1995) is a computational/discourse model
    of attentional state; accessibility (Ariel 1990) is a linguistic theory of form-function
    mapping; grounding (Clark & Brennan 1991) is a psychological account of joint action; repair
    (SJS 1977; Schegloff 1992) is an interactional analysis of conduct. No neural measurement,
    lesion study, or imaging result is cited, and none of these frameworks is presented by its
    authors as a neural theory. Any sentence in downstream documents that renders these as
    "the brain does X" is a misattribution and should be removed.

**On the design itself.**

16. **It has not been run.** No benchmark, no ablations, no error rates. The claims in §4 are
    internal-consistency claims (the mechanism is computable and follows from the cited structure),
    not performance claims. §4.9's traces are hand-worked illustrations, not outputs.
17. **Abstention rates are unknown.** A design with eight abstention triggers may abstain
    constantly. Until measured, the honest statement is that it is *conservative*, not that it is
    *calibrated*.
18. **The frame schema is an assumption.** AGENT/PREDICATE/PATIENT with optional LOC/TIME is a
    coarse approximation of argument structure. Several limits above (A2, A6) are artifacts of this
    coarseness rather than properties of repair.

---

## 6. References

Verified against the publisher, ACL Anthology, or a hosted copy unless marked otherwise.

- Ariel, M. (1990). *Accessing Noun-Phrase Antecedents*. London/New York: Routledge. (Scale at p. 73,
  verified via a secondary source quoting it — see §7.)
- Brennan, S. E., & Clark, H. H. (1996). Conceptual pacts and lexical choice in conversation.
  *Journal of Experimental Psychology: Learning, Memory, and Cognition*, 22(6), 1482–1493.
- Brennan, S. E., Friedman, M. W., & Pollard, C. J. (1987). A centering approach to pronouns.
  *Proceedings of the 25th Annual Meeting of the ACL* (P87-1022).
- Clark, H. H., & Brennan, S. E. (1991). Grounding in communication. In L. B. Resnick, J. M. Levine &
  S. D. Teasley (Eds.), *Perspectives on Socially Shared Cognition* (pp. 127–149). Washington, DC:
  American Psychological Association.
- Clark, H. H., & Wilkes-Gibbs, D. (1986). Referring as a collaborative process. *Cognition*, 22(1),
  1–39.
- Drew, P. (1997). 'Open' class repair initiators in response to sequential sources of troubles in
  conversation. *Journal of Pragmatics*, 28(1), 69–101.
- Ginzburg, J. (2012). *The Interactive Stance: Meaning for Conversation*. Oxford: Oxford University
  Press. (Cited for the general programme of treating clarification as a first-class dialogue move;
  no specific page claim is made from it.)
- Grosz, B. J., Joshi, A. K., & Weinstein, S. (1995). Centering: A framework for modeling the local
  coherence of discourse. *Computational Linguistics*, 21(2), 203–225.
- Heeman, P. A., & Allen, J. F. (1999). Speech repairs, intonational phrases, and discourse markers:
  Modeling speakers' utterances in spoken dialogue. *Computational Linguistics*, 25(4).
- Jefferson, G. (1972). Side sequences. In D. N. Sudnow (Ed.), *Studies in Social Interaction*
  (pp. 294–338). New York: Free Press.
- Jefferson, G. (1987). On exposed and embedded correction in conversation. In G. Button & J. R. E.
  Lee (Eds.), *Talk and Social Organisation*. Clevedon: Multilingual Matters.
- Merchant, J. (2001). *The Syntax of Silence: Sluicing, Islands, and the Theory of Ellipsis*.
  Oxford: Oxford University Press.
- Mostovaia, I., & Pfeiffer, M. (2023). Third position repair. In A. Gubina, E. M. Hoey & C. W.
  Raymond (Eds.), *Encyclopedia of Terminology for Conversation Analysis and Interactional
  Linguistics*. International Society for Conversation Analysis (ISCA).
- Pomerantz, A. (1984). Agreeing and disagreeing with assessments: Some features of
  preferred/dispreferred turn shapes. In J. M. Atkinson & J. Heritage (Eds.), *Structures of Social
  Action*. Cambridge: Cambridge University Press. **[UNVERIFIED — bibliographic details from memory;
  the same point is cited as "Pomerantz 1975" in Schegloff, Jefferson & Sacks 1977: 362 fn. 4,
  which I did verify.]**
- Purver, M., Ginzburg, J., & Healey, P. G. T. (2001). On the means for clarification in dialogue.
  *Proceedings of the Second SIGdial Workshop on Discourse and Dialogue* (W01-1616).
- Rooth, M. (1992). A theory of focus interpretation. *Natural Language Semantics*, 1(1), 75–116.
- Sacks, H., Schegloff, E. A., & Jefferson, G. (1974). A simplest systematics for the organization of
  turn-taking in conversation. *Language*, 50(4), 696–735.
- Schegloff, E. A. (1982). Discourse as an interactional achievement: Some uses of 'uh huh' and other
  things that come between sentences. In D. Tannen (Ed.), *Analyzing Discourse: Text and Talk*.
  Washington, DC: Georgetown University Press. (Details via Clark & Brennan 1991: 129, who cite it
  for continuers; pages not verified.)
- Schegloff, E. A. (1992). Repair after next turn: The last structurally provided defense of
  intersubjectivity in conversation. *American Journal of Sociology*, 97(5), 1295–1345.
- Schegloff, E. A. (2000). When 'others' initiate repair. *Applied Linguistics*, 21(2), 205–243.
- Schegloff, E. A., Jefferson, G., & Sacks, H. (1977). The preference for self-correction in the
  organization of repair in conversation. *Language*, 53(2), 361–382.
- Shriberg, E. E. (1994). *Preliminaries to a Theory of Speech Disfluencies*. PhD dissertation,
  University of California, Berkeley.
- Strube, M., & Hahn, U. (1999). Functional centering: Grounding referential coherence in information
  structure. *Computational Linguistics*, 25(3), 309–344.
- Walker, M. A., Joshi, A. K., & Prince, E. F. (Eds.) (1998). *Centering Theory in Discourse*.
  Oxford: Clarendon Press / Oxford University Press.

---

## 7. Verification log

**Verified from the source text or publisher record:**

- Schegloff, Jefferson & Sacks 1977: read the full article (JSTOR-hosted copy). Verified abstract
  wording (p. 361), the repair/correction distinction and "nothing is, in principle, excludable"
  (p. 363), the technical definition of preference (p. 362 fn. 4), the four positions for
  self-initiation (§4.12), other-initiation's single position (§3.12), the initiator-type inventory
  and its strength ordering (§3.22 and fn. 15, including the two quoted passages on weaker
  initiators being replaced by stronger ones and on increasing strength across attempts), and the
  non-lexical self-initiation cues (§3.21).
- Schegloff 1992: publisher record (University of Chicago Press, DOI 10.1086/229903) confirms
  volume 97, number 5, pages 1295–1345 and the abstract wording quoted in §1.2. The four-component
  structure and its page range (1304–1317) come via Mostovaia & Pfeiffer 2023, which cites those
  pages; **I did not read the 1992 article's body text.**
- Clark & Brennan 1991: read the chapter text. Verified the grounding criterion, presentation/
  acceptance phases, states 0–3, the three forms of positive evidence, the infinite-regress
  argument, the least-collaborative-effort principle and its attribution to Clark & Wilkes-Gibbs
  1986, and the explanation of the two repair preferences.
- Clark & Wilkes-Gibbs 1986: publisher record (PMID 3709088, DOI 10.1016/0010-0277(86)90010-7)
  confirms *Cognition* 22(1): 1–39; read portions of the text confirming mutual acceptance and the
  presentation/acceptance process. **The "least collaborative effort" phrasing appears in Clark &
  Brennan 1991, not in the portion of the 1986 paper I read** — I attribute it to both, as C&B do,
  but the 1986 coinage is second-hand.
- Grosz, Joshi & Weinstein 1995: ACL Anthology record (J95-2003) confirms *Computational
  Linguistics* 21(2): 203–225. Constraints, rules and transition states verified from Walker, Joshi
  & Prince 1998 ch. 1, which restates them with page-level fidelity; **I did not read GJW 1995
  itself.**
- Walker, Joshi & Prince 1998: read ch. 1 ("Centering in Naturally-Occurring Discourse: An
  Overview"), which is the source of every centering quotation in §3 and §5.
- Ariel 1990: Routledge/Taylor & Francis records confirm the book, 1990, 280 pp. **The Accessibility
  Marking Scale ordering at p. 73 was verified only through secondary sources quoting
  "Ariel (1988, 1990, 73)"** — the full ordered list in §3.2 is compressed and should be checked
  against the book before being used as a specification.
- Brennan & Clark 1996: Stanford-hosted PDF confirms *JEP:LMC* 22(6): 1482–1493.
- Drew 1997: ScienceDirect record confirms *Journal of Pragmatics* 28(1): 69–101. **I read only the
  abstract/snippet, not the article.** My memory had the first page as 49; the record says 69, and
  the record wins.
- Heeman & Allen 1999: ACL Anthology (J99-4003) confirms *Computational Linguistics* 25(4); page
  range not verified.
- Strube & Hahn 1999: dblp confirms *Computational Linguistics* 25(3): 309–344.
- Brennan, Friedman & Pollard 1987: ACL Anthology record (P87-1022) confirms the paper and venue.
- Merchant 2001, Rooth 1992, Ginzburg 2012, Purver/Ginzburg/Healey 2001, Shriberg 1994, Schegloff
  2000, Jefferson 1972, Jefferson 1987: publisher/archive records confirm title, year, venue.
  Jefferson 1972's page range (294–338) comes from the Jefferson publications archive listing; one
  secondary listing rendered it as "294–33", which is a typo in that listing.

**Claims I could not verify, and how they are handled:**

| Claim | Status |
|---|---|
| Pomerantz 1984 exact chapter/pages for preferred/dispreferred turn shapes | **[UNVERIFIED]** — flagged in the reference list. The underlying point (preference as sequential structure, dispreferreds delayed) is verified from Schegloff, Jefferson & Sacks 1977: 362 fn. 4, which cites "Pomerantz 1975". |
| Goodman/Goodwin 1986 on continuers vs. assessments | **Not cited as a standalone reference.** Clark & Brennan 1991: 129 cite "Goodwin, 1986" for assessments; I refer to it only as cited there. |
| Schegloff 1982 page range | **Not verified.** Venue and editor confirmed only indirectly, via Clark & Brennan's citation of it for continuers. |
| "I mean" also prefaces elaboration, not only correction | **Stated as an observation, not a citation.** I did not find a source that quantifies the split; §4.3 treats it as a design risk (A1/§4.10) rather than a finding. |
| The exact ordered list of Ariel's Accessibility Marking Scale | **Compressed, second-hand.** Verify against Ariel 1990: 73 before implementation. |
| Any quantitative rate of self- vs. other-repair | **Deliberately absent.** SJS 1977 give no numbers I could responsibly quote. |
| The claim that centering is untested on multi-party dialogue | **My assessment**, inferred from the open-issues list in Walker et al. 1998, not a claim those authors make in those words. |

**Not verified because I did not attempt it:** the internal arguments of Schegloff 1992 beyond its
abstract and the ISCA summary; the full text of Drew 1997; GJW 1995's own wording (I relied on
Walker et al.'s restatement, which is the standard one but is still a restatement).
