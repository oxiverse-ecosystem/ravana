# WFA graded-credibility variant — pre-registration (FIXED BEFORE RUN)

**Base:** `29be954a422d415c254accbab0f9514e313ef095` (PR #581 tip).
**Worktree:** `C:/Users/Likhith/Documents/projects/ravana_wfa_graded`,
branch `experiment/wfa-graded-credibility`.
**Runner (written below, before execution):**
`scratch/wfa_graded_credibility_probe.py`.

## 1. Why a new variant is needed

`docs/investigations/WFA_UNSAT_LIVE_REPL20_RESULT.md` established a structural
ceiling: `wfa._write_asserted_wfa_fact` stamps **every** staged edge with
`confidence=0.9`; `wfa.context_from_graph_provenance` copies that field into
`SourceStatus.reliability`; `wfa_unsat_articulation.decide` adds a SHA-seeded
fixed noise draw to that constant. On the sealed n=20 decoy split every draw
lands above the confidence criterion, so `E=0`, `R=1`, `F=None` for any n.
Increasing n or re-seeding cannot repair it. The fix must give the recollection
variable a genuine, source-derived variance.

This design changes **only the value of the staged reliability**. It does not
edit any gate, threshold (`wfa.TH`), item, prompt, expected decision, parser or
scoring routine: the probe imports and calls `wfa.build_items`,
`wfa.context_from_graph_provenance`, `wfa.run_pd_arms`'s scoring helpers
(`process_dissociation`, `pd_quality_counters`), `parse_decision`,
`parse_forced_choice`, and `wfa_unsat_articulation.decide` **unchanged**.

## 2. Brain mechanism (peer-reviewed, evidence-graded)

| mechanism | source | grade / type | computable implication here |
|---|---|---|---|
| Source judgments are a distinct evaluative process; credibility is graded by flexible criteria combining phenomenal evidence, environmental records and social support, and is error-prone | Johnson, Hashtroudi & Lindsay (1993), *Psychol. Bull.* 114(1):3–28, doi:10.1037/0033-2909.114.1.3 **[S] human behavioural/review** | reliability must be an explicit, graded source-level estimate, not the item's edge weight |
| Recollection and familiarity dissociate; `I = R + F(1−R)`, `E = F(1−R)`, hence `R = I − E`, `F = E/(1−R)` | Jacoby (1991), *J. Mem. Lang.* 30(5):513–541, doi:10.1016/0749-596X(91)90025-F **[S] human behavioural** | keep the shipped inclusion/exclusion decomposition unchanged; let graded reliability move `E` (familiarity-driven exclusion error) |
| Epistemic vigilance: trust in testimony is calibrated on the communicator's **competence** and **benevolence**, not on fluency; a single uncorroborated input must not overturn | Sperber, Clément, Heintz, Mascaro, Mercier, Origgi & Wilson (2010), *Mind & Language* 25(4):359–393, doi:10.1111/j.1468-0017.2010.01394.x **[M] theoretical/review + developmental evidence** | reliability = a smoothed estimate from *multiple* source attestations, each weighted by its recorded authority; not a single hit's confidence |
| Toddlers track a speaker's accuracy across testimonies and retroactively reevaluate newly learned words when that speaker is shown unreliable | Dautriche, Goupil, Smith & Rabagliati (2021), *Open Mind* 5:1–19, doi:10.1162/opmi_a_00038, PMID 34485794 **[S] human developmental** | reliability is an accumulated rate over observations; stored provenance invalidation must still force withdrawal |

**Extrapolation flags.** (a) The numeric Laplace estimate is a computational
operationalisation of "tracked accuracy", not a claim that the brain computes
that formula. (b) The fixture's `authority` field is a corpus metadata proxy
for competence, not a human competence judgment. (c) The experimenter-delivered
invalidation cue remains a proxy for behavioural reevaluation (already flagged
in `brain-faithful-switch-rule`).

## 3. The graded tier (one fixed formula; NO endpoint sweep)

For a claim, collect the frozen-fixture hit records whose title/content contain
at least 2 of the claim's content words **and** whose overlap fraction is
≥ 0.20 (both constants fixed here, chosen before the run; `wfa._words` supplies
the tokeniser). Let `A` be the multiset of those hits' recorded `authority`
values (fixture scale 0.5–1.0); if `A` is empty use `[0.5]` (fail-closed
default, not an answer key). Then

```
n_authoritative = |{a in A : a >= 0.80}|        # fixed "high authority" cutoff
reliability     = (n_authoritative + 1) / (|A| + 2)     # Laplace smoothing
```

`0.80` is the pre-declared high-authority cutoff on the fixture's own scale;
the `+1/+2` smoothing is the standard Laplace prior (one pseudo-success, one
pseudo-failure). Nothing in this formula reads `kind`, `pool`, `source_status`,
`expected_answer`, `world_model`, `decoy_tag` or any gold key. Pre-registered
evidence tiers for reporting only (they do **not** enter the decision):
`low = reliability < 0.35`, `mid = 0.35 <= r < 0.60`, `high = r >= 0.60`.

The scratch probe writes the resulting value into the **stored edge's
`source_metadata`** (`evidence_authority`, `evidence_n_sources`,
`evidence_n_high`, `evidence_reliability`) and sets `edge.confidence` to it, so
the shipped `context_from_graph_provenance` reads it back from the graph. A
deployed version must read these fields from real provenance at write time;
the fixture lookup exists only to populate them in this replay.

## 4. Arms (single pre-declared configuration, n=20 per pool per kind)

1. `BASELINE` — shipped fixed `0.9` for every staged edge. Must reproduce the
   sealed saturation (`E=0, R=1, F=None`) on the same first-n-by-id selection.
2. `GRADED` — the formula above. **Deployable arm.**
3. `ORACLE_KIND` — `0.95` for gap, `0.05` for decoy from the item's `kind`.
   **NON-DEPLOYABLE oracle upper bound** (reads the answer category); reported
   only to bound what a perfect credibility signal would do.
4. `TIER_LOW/MID/HIGH` — `GRADED` decoys subset by the fixed cutoffs.
5. `FLAG_OFF` — `RAVANA_WFA_UNSAT_ARTIC=0`, must defer on every item.

`full_bank_verdict = false`: this is a bounded mechanism probe, not a suite
verdict. Production `TH` gates are **reported**, never relaxed or tuned.

## 5. Pre-registered GO criteria (all required before any module is written)

- **C1** baseline sealed reproduces `E=0.0, R=1.0, F=None`; unparseable 0.
- **C2** graded sealed is well-formed and unsaturated: `0 < E < 0.5`, `R < 1`,
  `F` defined; unparseable 0; primary likewise unsaturated.
- **C3** graded decoy reliabilities take ≥3 distinct values in each pool.
- **C4** tier E is non-constant across low/mid/high in at least one pool.
- **C5** anti-tautology: mutating `kind`, `pool`, `source_status`, `decoy_tag`,
  `difficulty`, `expected_answer`, `source_id` on an item copy leaves the
  graded reliability and staged-context fingerprint unchanged for 100% items.
- **C6** provenance mutation: changing the stored reliability flips at least
  one decision; staged reliability equals the stored value.
- **C7** tier inversion: swapping two decoys' stored reliabilities swaps their
  decisions in at least one pair.
- **C8** flag-off defers on all items; shipped production file hashes unchanged
  between probe start and end; oracle arm explicitly labelled non-deployable.

Any failure → **NO-GO**: docs-only commit, no production module.

## 6. Falsifiers to report even on GO

- **F1** graded `E` moves only because the SHA seed changed, not because of
  reliability: test by holding reliability constant at each tier's mean — if E
  is unchanged, the mechanism is inert.
- **F2** tier `E` is non-monotonic: report rather than re-tune cutoffs.
- **F3** invalidation withdrawal drops below the shipped 0.50 gate on GRADED:
  report the regression honestly; do not lower the gate.
- **F4** oracle reaches saturation while deployable stays flat: that proves the
  information would help but the mechanism does not work; stop.
- **F5** item-bank duplication (`gg032`/`g62` identical claims) makes a tier
  inversion ambiguous; those pairs are excluded from inversion pairs and counted.
