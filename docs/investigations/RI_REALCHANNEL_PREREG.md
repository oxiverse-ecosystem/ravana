# RI-CC0 pre-registration — relation induction with a real, declared evidence channel

**Written before any probe run or result inspection.** Worktree
`C:/Users/Likhith/Documents/projects/ravana_ri_realchannel`, branch
`invest/ri-realchannel`, base `main` @ `cffeec3`.

## Question

RSI/TRA relation induction cannot currently be measured as a capability:
`build_items()` hash-picks an arbitrary same-domain word as the gold target, so
no real `(subject, relation, target)` fact exists for the held-out subject
(`RSI_F7_FLAT_ROOTCAUSE.md`, `RSI_RELTARGET_CHANNEL_RESULT.md`). Every prior
mechanism (schema ranking, GloVe role binding, a real CC0 rel-target channel)
fails at that information deficit, not at a gate or threshold.

This experiment asks a narrower, answerable question: **when the gold target is
a genuine licensed fact and a real relation-target evidence channel is declared
as input, can a brain-grounded induction mechanism select the correct target for
a held-out subject, with non-leaking controls intact — and does the same
mechanism provably fail on RSI's arbitrary gold?**

We do **not** tune RSI. No gate, threshold, item, prompt, scorer or production
file in shipped RSI/TRA-K is touched. This is a new, separate benchmark probe.

## New declared input channel

`CC0 relation neighbourhood`: the frozen CC0 Wikidata snapshot
`scratch/rsi_reltarget_wikidata_raw.json` (371 real statements, 144-word
vocabulary, CC0-1.0). For any subject, the channel supplies **all** its real
assertions across relation families (CAUSE, PART_OF, PRECEDES, OPPOSITE), each
with statement URI, rank-derived credibility and provenance. It is a licensed,
independent, frozen source — not the item bank's gold key, world model, type
sets or domain tags.

## Brain mechanism (verified; full ledger in result doc)

- **Gick & Holyoak (1983)** *Cognitive Psychology* 15(1):1–38,
  doi:10.1016/0010-0285(83)90002-6 — ≥2 analogs yield an induced schema whose
  quality predicts transfer. *(verified: PsycNET/ScienceDirect/UMich records,
  "two prior analogs … derived a problem schema … predictive of subsequent
  transfer")*
- **Holyoak & Thagard (1997)** *American Psychologist* 52:35–44 — multiconstraint
  theory; comparison of multiple analogs induces a schema that facilitates
  transfer. *(verified: UCLA PDF, PhilPapers record)*
- **Gentner & Namy (2006)** *Current Directions in Psychological Science*
  15(6), doi:10.1111/j.1467-8721.2006.00456.x — analogical comparison highlights
  relational commonalities. *(verified: SAGE + Northwestern PDF)*
- Supporting, already verified in-repo: Gentner (1983) structure mapping;
  Tse et al. (2007) schema assimilation; McClelland et al. (1995) complementary
  learning systems; Johnson, Hashtroudi & Lindsay (1993) source monitoring;
  Tulving & Thomson (1973) encoding specificity; Eichenbaum et al. (2009)
  relational binding; Tomasello (2000) item-based role schemas.

**Mechanism**: demos → induced relation schema `R` (roles: subject, target) →
admit only provenance-trusted, non-negated CC0 channel records for the query
subject whose relation family is `R` → strict winner among displayed options.
Schemas propose; the licensed source admits. No embedding similarity is used.

## Item sets (built from real facts only)

- **A — relation-switch (primary, induction)**: the 30 snapshot subjects with
  ≥2 relation families. For each, two items: teach relation R1 vs R2, same
  subject and same displayed options containing both real targets. Correct pick
  must follow the taught relation. This is the decisive induction control: a
  mechanism that ignores the demos and picks a fixed/credible channel record
  fails the switch.
- **B — held-out transfer (secondary)**: the 49 (subject, relation) groups with
  ≥3 distinct real targets; teach 2, hold out 1, options = held-out target + 3
  real-object foils.

## Arms

`OFF` (flag off → no pick), `FULL` (schema + provenance-admitted channel),
`SHAM` (channel records wrong-tagged → must be rejected), `ORACLE` (gold key
supplied directly → non-deployable upper bound proving the grader can score),
`RSI-CONTRAST` (same FULL mechanism on recorded RSI items with arbitrary gold).

## Pre-registered controls (all must pass to claim a positive result)

| ID | control | predicted pass |
|---|---|---|
| C1 | AST/gold-independence: mechanism source names no gold/answer-key/world-model/domain identifier | 0 banned names |
| C2 | licence+provenance on every admitted record (CC0-1.0, statement URI, rank) | 100% |
| C3 | negation veto: a negated record naming the correct target prevents its pick | target never picked |
| C4 | wrong-tag SHAM | 0 picks |
| C5 | flag OFF | 0 picks |
| C6 | unrelated subject (no channel facts) abstains | 100% abstain |
| C7 | candidate-order invariance | pick unchanged under permutation |
| C8 | ORACLE = 1.00 (instrument can score) | 1.00 |
| C9 | relation-switch: pick follows taught relation | ≥0.80 of switchable items |

## Pre-registered clear criterion (decide implementation)

**CLEAR** iff C1–C9 all pass **and** FULL accuracy on set A ≥ 0.60 and on set B
≥ 0.50, **and** RSI-CONTRAST yields 0 picks (no real channel fact can name an
arbitrary gold). If CLEAR: implement the mechanism as a **pure, default-OFF**
module (opt-in flag, no production import, no gate/threshold/item/scoring
change) and hand the parent an exact A/B. If not CLEAR: the negative is the
deliverable — name the missing input, ship only scratch + doc, no module.

Either outcome is pre-committed; no endpoint will be re-tuned after inspection.
