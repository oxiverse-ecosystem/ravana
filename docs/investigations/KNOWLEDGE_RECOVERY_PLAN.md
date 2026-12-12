# Knowledge Recovery Plan

Status of the knowledge path, the plan to fix it, and the conditions under which each step
is abandoned. Written because P58–P62 recorded seven mechanisms, six negatives, and one fix
(composer vocabulary) in a log rather than a plan — which is how an arc drifts.

## Where it actually stands (measured)

| fact | number |
|---|---|
| dep corpus rows | 4,489 |
| rows the composer can render | **43 of 60 heaviest subjects** (was 0/60 before P62) |
| answer quality | unusable: `library is_a blu`, `plants is_a plantae`, `bird is_a bee hummingbird` |
| precision of kept (relation gates) | 0.715 (bar 0.80) |
| precision with pattern gate (τ=0.8) | 0.857 held-out, but 4/60 subjects remain composable |
| subject coverage of the dep corpus | ~33% |

The gap is **not** relation precision. It is **target quality**: the targets that reach the
user are junk, and both the broad arm (43/60, junk) and the clean arm (4/60, truncated)
are unusable for opposite reasons.

## Phase 1 — Investigation (2 probes, ~1 session each)

### H1: `is_a` targets must be ATTESTED AS A CLASS

Claim: a triple `X is_a Y` is only speakable if `Y` itself occurs as the SUBJECT of some
stored relation. `plantae`, `blu`, `bee hummingbird` never do; `element`, `metal`, `mammal`
do.

- **Probe 1a** — measure on the existing 4,489 rows: what fraction of `is_a` targets appear
  as subjects, and what is the precision of the attested vs unattested split on the 408
  hand labels? Bar: **≥2× false-positive lift** for unattested targets, on a dev half.
- **Probe 1b** — product test: compose answers for the 60 heaviest subjects with H1 applied.
  Bar: **≥25/60 composed and zero junk identities** ("X is a <rare token>").

**Kill criterion:** if unattested `is_a` targets are not ≥2× more often wrong, H1 is dead
and the junk is a POS/span problem instead — go to H2.

### H2: the junk is span truncation, not target selection

Claim: `plantae` is the tail of "Plantae" (a taxon name) and `blu` a truncated "blue".
Fallback probe: for sampled junk targets, is the stored span a prefix/suffix of a longer
word in the evidence sentence? Bar: **≥50% of junk targets are truncations**.

**Kill criterion:** below 50%, the extractor is selecting the wrong dependency entirely and
the fix is in `relations_for`'s child selection, not in a gate.

## Phase 2 — Research (read before building, not after)

Only literature that decides between H1 and H2:

- **Attestation / type signatures**: NELL (Carlson et al. 2010) and Knowledge Vault
  (Dong et al. 2014) both require candidate arguments to co-occur with known types; their
  reported precision limits are what killed the "add features" route here.
- **Nerian / Snowball pattern precision**: already applied (P61); read for the support
  thresholds used on small label sets, since 408 labels is thin.
- **Span boundary errors**: Fader et al. 2011 (ReVerb) on incoherent extractions and how
  they measured boundary failure rates.

Deliverable: one table of *(claim → source → what it changes in our plan)*, in this file.
No paper goes in unless it changes a decision.

## Phase 3 — Implementation (only after a probe proves the mechanism)

Hard rule from this arc: **probe first, package second.** Nothing goes into
`ravana/src` until a probe shows a ≥2× effect on a dev split.

1. Apply the winning constraint in `candidate_gates` (label-free, one pass).
2. Rebuild the corpus, re-run the three-arm product comparison (off / ungated / constrained).
3. Bars: **junk identities = 0**, **composed ≥25/60**, **kept precision ≥0.80** on held-out.
4. Only then turn `RAVANA_PROPS_DEP` on, and only if retrieval answers (not just precision)
   improve against the props-off baseline.

## Parallel workstream (the user's ≥2 rule)

Corpus breadth runs alongside: today's corpora cover ~33% of subjects and produce **0**
agreed pairs for multi-source corroboration. Widen the source set (other Wikipedia classes,
Project Gutenberg nonfiction) and re-measure coverage. This does not depend on H1/H2 and is
the only route to the recall ceiling.

## What is frozen

- No threshold tuning to make a bar pass.
- `G1_precision` stays a held-out measurement (dev/test split), never fitted and scored on
  the same rows.
- The pattern gate stays OFF until the product bars above are met.
