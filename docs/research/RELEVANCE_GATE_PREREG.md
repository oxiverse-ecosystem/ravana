# Pre-registration — why-question relevance gate (Phase 21)

Written before implementation, so the guard cannot be tuned after the fact.

## The defect (measured 2026-12-16)

```
U: why do rivers flood?
A: Drainage divides keep rivers separated from other courses of water and causes
   upstream water within the confines of the divide to fall into the downhill
   stream.
```

True, sourced, and not an explanation of flooding. The accepted evidence shares
the SUBJECT (`rivers`) and never names the EVENT (`flood`). Phase 20 fixed the
direction defect in the same path; this is the remaining one.

## What the guard must decide

For a WHY question, accept a candidate answer only if it **mentions the event**:

* lexically (stem match on the event term), **or**
* by similarity to the event term above the bar the store already uses for
  lexical-semantic neighbourhoods.

Reject when the candidate mentions only the subject. Rejecting means the
sub-answer stays unanswered and the turn falls through to the honest decline
(never to a different wrong answer).

## Pre-registered measurements (all four must hold before the guard ships)

| # | case | required outcome |
|---|---|---|
| P1 | `why do rivers flood?` with the drainage sentence | **rejected** (subject-only) |
| P2 | `why do rivers flood?` with "heavy rainfall makes rivers overflow" | **accepted** (paraphrase positive) |
| P3 | `why do we sleep?` (no cause in the store) | honest decline, no fabricated cause |
| P4 | `why does ice melt?` with "heat makes ice turn to water" | **accepted** |

P2 and P4 are the ones a lexical-only guard fails. If a similarity bar cannot
pass P2/P4 while rejecting P1, the guard is NOT shipped: an honest decline is
better than a confident non-answer, but a lost correct answer is worse than
either.

## Falsifiers that stop the work

* If P1 passes under every candidate bar that also passes P2/P4, the event term
  is being extracted wrongly (measure the extracted event first, do not tune the
  bar).
* If the event extractor returns a closed-class word or a fragment for any of
  the four questions, fix extraction before scoring anything.
* If a bar that passes all four also rejects a known-good why-answer from the
  existing suite, the bar is measuring length or overlap, not relevance — stop.

## Instrument rules inherited from the harness skill

* Print the extracted event, the candidate's best matching token and its
  similarity beside every verdict; a guard whose per-case numbers are not printed
  cannot be audited.
* Run the four cases in one process, same store state, before/after in an A/B.
* No threshold change to any existing gate; this is a new precondition on one
  answer type.
