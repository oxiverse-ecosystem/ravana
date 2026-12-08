# Proposal — make commitment cover the claim, not licence the reply

**Status:** design proposal. Nothing implemented, nothing enabled. Needs sign-off
because it changes generation gating, not a threshold.

## The defect, precisely

`response_gen.py:2072` sets `_cpg_committed = _cpg.committed`, and
`committed_proposition.py:138` defines:

```python
@property
def committed(self) -> bool:
    return bool(self.admissible_targets)
```

So **one** admissible proposition licenses the whole reply. Escalation
(`:2197-2205`) then only fires when there are *zero*. Measured consequence
(`CPG_ESCALATION_RESULT.md`): `what causes frost` commits frost↔rainfall and then
also asserts "is linked to a wood" and "guides a love rain" — two claims nothing
covers — and escalation cannot fire because something committed.

Three threshold/weight levers have been measured negative against this
(`theta_base`, boost/suppress, `relation_words`). That is expected: they all
adjust *how strongly* the one committed proposition is expressed. None of them
asks whether the *other* claims are supported.

## Candidate predicates

### P1 — Post-generation claim coverage (recommended)
After generating, extract the reply's claims as (subject, relation, object)
triples and require each to be graph-supported. Any unsupported claim → discard
the reply and escalate to honest uncertainty.
- **Fixes the observed failure directly**: "wood" and "love rain" have no
  supporting edge, so the reply is rejected.
- **Cost**: needs a claim extractor. The repo already produces typed edges
  (`relation_type`, `weight`, `confidence`) and has `verb_lexicon` for relation
  surface forms, so the mapping direction already exists (edge → words); this
  needs the inverse (words → edge) for the specific reply.
- **Failure mode**: a bad extractor rejects good replies and the engine abstains
  on everything. Must be validated by measuring the abstention rate on a corpus
  where the template path *answers*, not only where it declines.

### P2 — Claim budget tied to commitment count
Allow at most *k* claims for *k* committed propositions: one thing said per thing
supported.
- **Attractive** because it is brain-faithful (you assert what you can support)
  and needs no claim extractor — just a cap on emitted clauses.
- **Failure mode**: truncation produces fragmentary replies. "It is linked to a
  wood." removed still leaves the reply short and possibly still wrong if the
  *order* of claims is wrong rather than the count.

### P3 — Require N ≥ 2 admissible targets before generating
Cheapest possible change (one comparison).
- **Rejected as primary**: it blocks legitimate single-fact answers and does not
  address coverage at all. Included only because it is a five-minute experiment
  that would bound how much of the problem is "too little commitment".

## Measurement design

Reuse the four-arm harness (`scratch/m11_cpg_escalate.py`) unchanged, so results
are comparable with the numbers already recorded.

Add one metric, computed independently of the engine's own coherence score
(which has the phrase-subject floor defect from `CPG_ESCALATION_RESULT.md`):

- **unsupported-claim rate** — fraction of emitted claims with no supporting
  graph edge. This is the quantity the whole thread is about, and nothing
  currently measures it.
- **answer-preservation rate** — on queries where the template path *answers*
  (not abstains), does the composition path still produce something? A gate that
  abstains on everything would otherwise look like a success.

Both must be reported together. Optimising either alone is trivially gameable:
abstain always → zero unsupported claims; generate always → high preservation.

## Recommended order

1. **P3 first** (5 min) purely to bound the problem size — if requiring 2 targets
   changes nothing, commitment quantity is not the variable.
2. **P1 next**, with the claim extractor validated on 10 hand-checked replies
   before any aggregate number is reported. Precedent: the m6b first run scored
   `None` on all 15 queries because it used the wrong entry point; the harness
   lied before the engine did.
3. **P2 only if P1's extractor proves unreliable** — it works without one.

## Guardrail

Whichever predicate is adopted, the promotion rule is unchanged: `use_linggen`
stays `False` until the decoder wins on shared-reference CE **and** coherence.
This proposal is about making composition *correct* enough to be worth measuring,
not about promoting it.
