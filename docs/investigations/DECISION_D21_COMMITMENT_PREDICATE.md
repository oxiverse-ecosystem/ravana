# Decision D21 — the commitment predicate, decided by brain research

**Question:** should RAVANA's "is this reply supported?" test be P1 (post-generation
claim coverage), P2 (claim budget tied to commitment count), or P3 (require ≥2
admissible targets)?

**Decision: P1 — post-generation claim coverage.** P2 and P3 are rejected as
non-brain-faithful. P1 is scoped narrowly (below) because the literature also says
the post-hoc semantic monitor is *leaky*, so P1 is a filter, not a guarantee.

## 1. Why P1: the protection against unsupported assertion is an evaluator on produced content

The confabulation literature is unusually explicit that generation is spared and
*evaluation* fails:

> "Once a memory is recovered, strategic processes operate at output to monitor
> the recovered memory and determine if it is consistent with the goals of the
> memory task and with other knowledge, thereby verifying whether the recovered
> memory is probably true or false."
> — Gilboa & Moscovitch (2006), *Brain* 129:1399, "Mechanisms of spontaneous
> confabulations: a strategic retrieval account"

> "Post-retrieval monitoring has at least two components: one is early, rapid and
> pre-conscious and the other is conscious and elaborate. **Failure of at least
> the former is necessary and sufficient for confabulation.**"
> — same source

And the two-factor account names the evaluator as a *separate* process applied to
claims that were already produced:

> "We propose that an unconscious process is responsible for tagging suspect
> content which needs to be checked for veracity by a separate set of conscious
> evaluative processes. Failure of these monitoring processes would allow ideas
> which ought to be checked and rejected to instead be uncritically accepted."
> — Turner & Coltheart (2010), *Cognitive Neuropsychiatry* 15:346–376

The mechanism is also described as an editorial stage over generated output:

> a "Memory Editor… continuously involved in checking that the outputs of the LT
> storage systems fit" prior elements and task requirements
> — Burgess & Shallice (1996), *Memory* 4:359–411

This maps onto RAVANA's failure exactly. "It is linked to a wood" is a generated
claim; the graph does not support it; and nothing evaluates it because
`committed` was already true from an unrelated proposition. The brain's answer to
that situation is the editor, not a budget.

## 2. Why not P2 — a claim budget has no neural analogue

Nothing in the literature proposes that the number of assertions is capped by the
number of supported facts. Brains generate fluently and *then* evaluate. A count
cap is an engineering convenience, and it would produce truncated output without
addressing whether the surviving claims are true — the actual failure.

## 3. Why not P3 — evidence quantity is not the variable

Confabulation occurs with intact generation and intact *amount* of evidence;
what fails is evaluation (Gilboa & Moscovitch 2006; Schnider & Ptak 1999). Raising
the number of required targets is a proxy for "more evidence", and the lesion data
say more evidence would not have saved the patient.

## 4. The caveat that scopes P1 — the semantic monitor is leaky, so P1 is a filter

Speech-production research says content verification is the *weakest* link:

- The pre-articulatory inner loop samples the **phonological** code, so it catches
  form errors and is structurally blind to truth (Levelt 1989; Indefrey & Levelt
  2004, *Cognition* 92:101–144: monitoring "involves an internal loop, taking as
  input the phonological word").
- Content checking runs mostly through **hearing what you said** — "auditory
  feedback provides us with a channel for high-level, semantic
  'self-comprehension'" — and it demonstrably fails: in Lind et al.'s data more
  than two-thirds of semantic substitutions went undetected (Lind et al. 2014,
  *Front. Hum. Neurosci.* 8:166).
- Modern accounts replace the perceptual loop with a **conflict** monitor, where
  "an error is signaled by the presence of high conflict between various options
  at the time of selection" (Nozari, Dell & Schwartz 2011, *Cognitive Psychology*
  63:1–33).

**Engineering consequence:** P1 must reject-and-escalate on unsupported claims,
but it must not be described as a correctness guarantee. It reduces fabrication;
it does not eliminate it. That is what the brain does too.

## 5. The part P1 alone misses — pre-emission suppression of irrelevant traces

The confabulation literature has a second, *earlier* mechanism that P1 does not
cover, and it is the closest match to "frost → a wood":

> spontaneous confabulators "detected target items as accurately as
> nonconfabulating amnesics, but increasingly failed to suppress false-positive
> responses… the anterior limbic system represents 'now' in human thinking by
> suppressing currently irrelevant mental associations."
> — Schnider & Ptak (1999), *Nature Neuroscience* 2:677–681

> "the orbitofrontal cortex, through subcortical connections, suppresses presently
> irrelevant memories even before their content is consciously recognized"
> — Schnider (2003), *Nature Reviews Neuroscience* 4:662–671

Note the word *irrelevant*, not *unsupported*: this is a relevance filter at the
point where associations enter the stream. RAVANA's commitment gate is the
structure that could host it, but `suppress` was measured ineffective
(`BOOST_STRENGTH_NOT_THE_LEVER.md`) — because token-level suppression acts after
the word is already chosen. The brain-faithful version filters the **candidate
associations fed to generation**, which is a different intervention point.

## 6. Scoping: two different questions, two different mechanisms

The research separates them, and RAVANA should too:

| question | brain mechanism | RAVANA |
|---|---|---|
| should I answer at all? | familiarity/conflict gate, ACC, pre-response (Reder 1987; Carter et al. 1998) | **already works** — commitment + escalation, 4/15 → 1/15 fabrication |
| is what I just said supported? | post-retrieval editor (Burgess & Shallice; Turner & Coltheart) | **missing — this is P1** |

So the decision is explicitly **not** to replace the gate with a post-hoc check.
The gate stays; P1 is added on top as the editor.

## 7. What to implement, and how it will be judged

**P1:** after generation, extract the reply's claims as (subject, relation, object)
and require each to be graph-supported; on any unsupported claim, discard and
escalate to honest uncertainty. The repo already has edge→words (`verb_lexicon`);
this needs the inverse for the specific reply.

Two metrics, reported together, computed independently of the engine's coherence
score (which has the phrase-subject floor defect):

- **unsupported-claim rate** — fraction of emitted claims with no supporting edge
- **answer-preservation rate** — on queries where the template *answers*, does
  composition still produce something?

Abstain-always wins the first trivially; generate-always wins the second. Only
both together mean anything.

## 8. What would falsify this decision

- If, with a validated claim extractor, P1 drives answer-preservation to near zero
  while unsupported-claim rate stays high, then the extractor is not tracking
  support and P1 is unimplementable as specified → fall back to P2.
- If P1 changes nothing on `what causes frost` **and** the surviving claim is
  graph-supported, then the error is in the graph, not the monitor, and the next
  work is graph quality, not gating.

## 9. Confidence and limits

The confabulation/monitoring consensus is strong and directly on point (multiple
independent groups, lesion + fMRI + ERP). The speech-production evidence is
contested (Nozari et al. 2011 vs Levelt's perceptual loop), which is why §5's
pre-emission filter is stated as a second mechanism rather than a competing one.
Quotes are from publisher pages and author-hosted PDFs; Levelt 1983/1989 originals
are paywalled and were verified second-hand through Hartsuiker & Kolk (2001) and
Gauvin & Hartsuiker (2020).
