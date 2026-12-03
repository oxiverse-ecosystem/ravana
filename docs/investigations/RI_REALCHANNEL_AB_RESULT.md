# RI-CC0 — pre-registered next A/B CLEAR; channel density helps; RSI redesign is the only path

Branch `experiment/ri-realchannel-ab-density`; worktree
`C:/Users/Likhith/Documents/projects/ravana_ri_ab_density`; base `origin/main` @
`b6b5ee2` (merged PR #580, containing `invest/ri-realchannel` @ `483dce8`).
Pre-registration written before the run: `RI_REALCHANNEL_AB_PREREG.md`.
Probe `scratch/ri_realchannel_ab_probe.py`; every decision
`scratch/ri_realchannel_ab_results.json`; stdout `scratch/ri_realchannel_ab_run.log`.
One process, `PYTHONHASHSEED=0`, repo venv python, identical state. The probe
imports the **unchanged** prior module `scratch/ri_realchannel_probe.py` and
calls its own `build_items()` / `select()`; only the declared channel arm is
varied. No gate, threshold, item, prompt, scorer, engine, production file or
weight store was touched.

## Outcome

**AB gate PASS.** The FULL vs SHAM contrast on the 86 set-A items reproduces the
prior result exactly (FULL 86 picks / 86 correct, SHAM 0), and every fixed
guardrail is unchanged: OFF 0, negation 0, H1 86/86, H2 0/31, C7 135/135, RSI
contrast 0 picks in 288 rows. Adding real channel statements monotonically
improves the relation-guided pick (0.419 → 1.00) and never leaks through SHAM,
negation, or option order. **RSI redesign is the only path** to a capability
claim; shipped RSI and all gates remain unmodified.

## Endpoints (all-channel = the designed operating point)

| endpoint | this run | prior run | reading |
|---|---|---|---|
| Set A FULL | 86/86 picks, 86/86 correct = **1.00** | 1.00 | identical; G6-saturated by construction (one admissible R-target) |
| Set A SHAM (wrong-tag provenance) | **0 picks** | 0 | the contrast is carried by trust, not by the option set |
| Set A OFF (flag off) | **0 picks** | 0 | default-off returns before touching input |
| Negation veto, correct target picked | **0** | 0 | veto intact |
| H1 credibility inversion | **86/86 = 1.00** | 1.00 | relation-driven, resists a max-credibility lure; ≥0.80 held |
| H2 same-relation ambiguity | **0/31** | 0/31 | unchanged honest information limit |
| C7 option-order invariance | **135/135** | 135/135 | unchanged |
| RSI contrast | **0 picks / 288 rows** (144 have channel records, 0 name an option) | 0 | arbitrary gold remains unnamable |

`guardrails` in the results JSON: all nine `true`. `VERDICT: PASS`.

## Channel-density sweep (set A; demos and options fixed)

`d` = number of real CC0 statements supplied for the subject, ordered by a
**gold-independent** key `(relation, target, statement_url)`. Stability is vs
that item's full-channel pick; every item's full-channel pick is correct, so
stability equals accuracy. Channel counts per subject: 2→8 items, 3→10, 4→16,
5→24, 6→14, 7→4, 8→2, 9→6, 11→2 (max 11).

| d | items with n≥d | FULL correct | accuracy | stability | SHAM picks | NEG correct | C7 invariant | H1 eligible | H1 rate (eligible) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 86 | 36/86 | 0.419 | 0.419 | 0 | 0 | 86/86 | 0 | n/a (undefined) |
| 2 | 86 | 60/86 | 0.698 | 0.698 | 0 | 0 | 86/86 | 39 | 1.00 |
| 3 | 78 | 68/78 | 0.872 | 0.872 | 0 | 0 | 78/78 | 58 | 1.00 |
| 4 | 68 | 61/68 | 0.897 | 0.897 | 0 | 0 | 68/68 | 54 | 1.00 |
| 5 | 52 | 49/52 | 0.942 | 0.942 | 0 | 0 | 52/52 | 46 | 1.00 |
| 6 | 28 | 28/28 | 1.000 | 1.000 | 0 | 0 | 28/28 | 28 | 1.00 |
| 7 | 14 | 14/14 | 1.000 | 1.000 | 0 | 0 | 14/14 | 14 | 1.00 |
| 8 | 10 | 10/10 | 1.000 | 1.000 | 0 | 0 | 10/10 | 10 | 1.00 |
| 9 | 8 | 8/8 | 1.000 | 1.000 | 0 | 0 | 8/8 | 8 | 1.00 |
| 10 | 2 | 2/2 | 1.000 | 1.000 | 0 | 0 | 2/2 | 2 | 1.00 |
| 11 | 2 | 2/2 | 1.000 | 1.000 | 0 | 0 | 2/2 | 2 | 1.00 |

Reading, pre-registered in `RI_REALCHANNEL_AB_PREREG.md`:

- **Added real evidence helps, it does not add noise.** Accuracy rises at every
  density where a slice can supply the relation-matched fact; it saturates at
  `d ≥ 6` on the remaining subset. The denominators shrink with `d` (only items
  with at least `d` statements are scorable), so correct counts are not
  comparable across rows — read accuracy/stability, not the raw count.
- **H1 is robust wherever it is scorable.** Minimum eligible-rate over all
  densities is **1.00** (≥0.80). At `d = 1` no item contains both the correct
  and the alternate target, so inversion is undefined (0 eligible) — reported
  as undefined, not as a pass or a failure; no threshold was moved to hide it.
- **Controls hold at every density.** SHAM 0, negation 0, C7 invariant on all
  scored items. The sweep therefore measures the channel, not a control leak.
- The saturated full-channel headline remains **G6 plumbing evidence**, not
  capability evidence; the informative signals are H1 and the density curve.

## Redesign decision — redesign is the only path

With the relation supplied for free, the mechanism still produces **0 picks in
288 RSI rows**; 144 rows carry channel records but **0** name a displayed option.
This is an **information deficit**, not a threshold or gate fault: shipped RSI's
`build_items()` (`scripts/measure_learn5_rsi.py:241-332`) hash-picks an arbitrary
same-domain word (`t_exact`, `far_b`) as gold from authored `OBJECTS`
(`:137-168`) and builds candidates from those same word pools (`:286-293`). No
real `(subject, relation, target)` fact exists for the held-out subject, so no
source-admitted channel can name the gold. Consequently **no scoring, gate,
threshold, prompt or item change to shipped RSI can produce capability
evidence**. The only remaining path is to rebuild the benchmark with a real
CC0 gold and channel-derived options.

The exact, **unapplied** harness changes are in
`RSI_REDESIGN_GATE_PROPOSAL.md`. Shipped `scripts/measure_learn5_rsi.py`,
`scripts/front_gates.py`, `TH`, `decide()`, `instrument_controls()` and every
gate are untouched by this branch.

### Feasibility prototype (proposal only, G6 plumbing)

`scratch/rsi_cc0_bank_proposal.py` builds and validates a redesigned bank from
the frozen CC0 snapshot without importing or modifying shipped RSI:

| check | result |
|---|---|
| items built | 49 (hash pools 24 primary / 25 sealed) |
| validation errors | 0 (gold is a real CC0 fact; all options in channel vocabulary; demos exclude query subject; both pools populated) |
| near, FULL / SHAM | 49/49 correct / 0 picks |
| far, FULL / SHAM | 49/49 correct / 0 picks |
| foil, FULL | 0 picks (49/49 correctly rejected) |
| negative, FULL | 0 picks (negated target never asserted) |

These are **G6 scorable-instrument checks**, not capability evidence: the
near/far options contain exactly one admissible real target. They show the
proposed bank is buildable and gradeable; the capability claim still needs a
live `M1+M2+M3` vs SHAM run on fresh stores with the proposal's gates.

## Brain-grounded rationale (ledger already verified in `RI_REALCHANNEL_RESULT.md`)

- **Gick & Holyoak (1983)**, *Cognitive Psychology* 15(1):1–38 — ≥2 analogs
  induce a schema that predicts transfer: the demos are two *other* subjects'
  real facts, never the query subject's answer.
- **Gentner & Namy (2006)**, *Current Directions in Psychological Science*
  15(6) — analogical comparison selects relational commonalities over
  attributes: the pick follows the taught relation and ignores credibility
  (H1).
- **Johnson, Hashtroudi & Lindsay (1993)**, *Psychological Bulletin* 114(1):3–28
  — source memory is not item memory: trust is read from `source_metadata`,
  and SHAM's wrong tag removes all picks regardless of the stored fact.
- **Tulving & Thomson (1973)**, *Psychological Review* 80(5):352–373 — encoding
  specificity: a forced-choice set whose gold has no trace in the declared
  channel is unsolvable by that channel. This is the redesign argument.
  Mapping a symbolic read path to hippocampus/neocortex remains **ANALOGY**,
  and treating a forced pick as "transfer" remains **EXTRAPOLATION**.

## Reproduce

```bash
cd C:/Users/Likhith/Documents/projects/ravana_ri_ab_density
PYTHONHASHSEED=0 PYTHONPATH="C:/Users/Likhith/Documents/projects/ravana_ri_ab_density/ravana/src;C:/Users/Likhith/Documents/projects/ravana_ri_ab_density/scratch" \
  C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe \
  scratch/ri_realchannel_ab_probe.py
# proposal prototype only (does not touch shipped RSI):
PYTHONHASHSEED=0 PYTHONPATH="..." C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe \
  scratch/rsi_cc0_bank_proposal.py
```

## Files added on this branch

`docs/investigations/RI_REALCHANNEL_AB_PREREG.md`,
`docs/investigations/RI_REALCHANNEL_AB_RESULT.md`,
`docs/investigations/RSI_REDESIGN_GATE_PROPOSAL.md`,
`scratch/ri_realchannel_ab_probe.py`,
`scratch/ri_realchannel_ab_results.json` (force-added; `scratch/` is gitignored),
`scratch/ri_realchannel_ab_run.log`,
`scratch/rsi_cc0_bank_proposal.py`,
`scratch/rsi_cc0_bank_proposal_results.json`,
`scratch/rsi_cc0_bank_proposal.log`.
No production file, gate, threshold, item, prompt, scorer or engine is changed.
