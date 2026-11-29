# RI-CC0 next A/B — pre-registration (written before any run)

Branch `experiment/ri-realchannel-ab-density`; worktree
`C:/Users/Likhith/Documents/projects/ravana_ri_ab_density`; base `origin/main` @
`b6b5ee2` (merged PR #580, which contains `invest/ri-realchannel` @ `483dce8`).
Probe: `scratch/ri_realchannel_ab_probe.py`. It imports the **unchanged** prior
module `scratch/ri_realchannel_probe.py` and calls its own `build_items()` and
`select()`; only the declared channel arm is varied. No production file, gate,
threshold, item, prompt, scorer, engine or weight store is touched.

## Question

Does the pre-registered next A/B hold when the channel is FULL vs SHAM and when
the amount of real CC0 channel evidence is varied from one statement to all
statements per subject — with every prior control and guardrail held fixed?

## Fixed guardrails (must equal the prior run; never re-tuned)

Replayed in this probe on identical state, one process, `PYTHONHASHSEED=0`:

| endpoint | required value (prior run) |
|---|---|
| set A FULL picks / correct | 86 / 86 (1.00) |
| set A SHAM picks | 0 |
| set A OFF picks | 0 |
| negation veto, correct target picked | 0 |
| H1 credibility inversion | 86/86 = 1.00, and **≥ 0.80** |
| H2 same-relation ambiguity | 0/31 (unchanged) |
| C7 option-order invariance | 135/135 |
| RSI contrast | 0 picks in 288 rows |

`AB_gate = PASS` iff **all** guardrails match. Any mismatch aborts the run before
the sweep is reported — the sweep is never used to explain away a moved guardrail.

## Channel-density sweep (set A only; 86 items)

For each item the subject's real CC0 statements are ordered by a
**gold-independent** key `(relation, target, statement_url)`. For density
`d = 1 .. max statements per subject`, only the first `d` statements are
supplied to `select()`. Demonstrations, options, the induced-relation routine,
`_is_trusted_edge`, `CONGRUENCE_FLOOR` (0.20) and `STRICT_MARGIN` (0.10) are
identical at every `d`; the only changed input is the number of channel records.

Measured at each `d`: FULL picks/correct/accuracy; pick **stability** vs that
item's full-channel pick; SHAM picks; negation picks of the negated target; C7
option-order invariance; and H1 inversion on two denominators — all items with
`n_channel ≥ d`, and the eligible subset where *both* the correct and the
alternate-relation target are actually present in the `d`-statement slice.

**Pre-registered reading of H1(d):** the primary H1 guardrail is at the FULL
channel (the mechanism's designed operating point). `H1(d)` at smaller `d` is a
characterisation of the minimum channel evidence needed; **no pass threshold is
attached to it**. A dip there is an information-density observation, not a gate
failure, and is never a reason to relax a threshold or change an item. SHAM=0,
negation=0 and C7 invariance **do** apply at every `d`.

## Redesign-gate criterion (decision, not a measurement)

The RSI contrast gives the mechanism the relation for free and still produces 0
picks in 288 rows; 144 rows have channel records but **0** name any displayed
option. If the replay here reproduces that, then no scoring/gate/threshold
change to shipped RSI can constitute capability evidence — the gold is an
arbitrary hash-picked word with no real `(subject, relation, target)` fact,
so the required information is absent from the declared channel
(an information deficit, not a threshold fault). In that case the redesign is
the **only** path: rebuild the bank so gold is a real CC0 fact and options come
from the channel. The shipped `scripts/measure_learn5_rsi.py` and its gates are
**not modified**; exact harness changes are supplied as a separate, unapplied
proposal in the result doc.

## Falsifiers / abort rules

1. Any guardrail above moves in this replay → `AB_gate = FAIL`, no sweep.
2. Any `d` with SHAM > 0 or a negated target picked → control leak; report as a finding, do not claim the sweep is clean.
3. C7 non-invariant at any `d` → instrument defect; discard that density's picks.
4. If the `d=all` aggregate differs from the replayed baseline FULL → the two probes disagree; report both, do not silently prefer one.

Either outcome is pre-committed; no endpoint will be re-tuned after inspection.
