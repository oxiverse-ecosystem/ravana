# Decoder promotion — diagnostic plan

**Status:** plan written 2026-12-07, not yet executed. Nothing here requires
running the engine until T1, and T1 must not run while another engine is live.

## Why this document exists

Composition is disabled by four flags, all hardwired off (`engine.py:1283-1301`):
`use_linggen`, `_rg_switch_enabled`, `_cpg_enabled`, `_cpg_escalate`. The stated
promotion rule is written in the comment:

> OFF until the grounded training pass proves decoder-CE <= template-CE on a
> held-out set (distribution-fit promotion, not a hand switch).

The decision that keeps it off cites `docs/LINGGEN_CE_COMPARISON.md`:

```
decoder-CE  3.0897      template-CE 2.4257      decoder_le_template: False
decoder coherence 0.5416  template 0.5727
Decision: use_linggen = False
```

## Finding D20 — that decision rests on a metric the code now rejects

`scripts/measure_linggen_ce.py:8-15` states, in its own docstring, that the
self-scored comparison **is not a valid comparison**:

> Each path's surface forms are scored by the SAME decoder. This is NOT a valid
> comparison and is reported only for transparency: a model always scores its
> own samples higher, so `decoder_ce` measures how well the decoder predicts the
> decoder and `template_ce` how well it predicts the template.

And `:414-422` replaces it:

> The promotion decision now rests on the SHARED-REFERENCE comparison, not on
> the self-scored one... Requiring the decoder to win on the shared reference
> AND on coherence is the honest bar.

`LINGGEN_CE_COMPARISON.md` contains `decoder_ce`/`template_ce`/coherence and no
`decoder_ref_ce`/`template_ref_ce` at all. **It predates the fix.** So the flag
is off on the strength of a number the harness has since declared uninformative.

This is the same class of error as a probe whose numbers were reported before
the probe was validated. The precedent in this repo is explicit: validate the
instrument before believing the measurement.

## Hypotheses, in test order

Each is falsifiable and each names the observation that kills it.

### H10 — the decoder was held back by the invalid metric
The decoder may already win the honest comparison; the self-scored gate
penalised it for not being a template.
- **Test:** re-run `scripts/measure_linggen_ce.py`; read `decoder_ref_ce` vs
  `template_ref_ce` and `decoder_le_template_shared_ref`.
- **Kill:** if `decoder_ref_ce > template_ref_ce` by a margin outside the
  sample noise, H10 is false and the decoder genuinely loses.
- **Confirm:** `ref_ok == True` **and** `coherence_ok == True`. A pass on CE
  with a coherence loss is not a pass (the script already requires both).

### H11 — N=10 makes every number here noise
Ten probes cannot distinguish 2.43 from 3.09, let alone a 0.04 coherence gap.
- **Test:** raise the probe set to N>=100 and report a confidence interval, not
  a mean. Bootstrap over probes is sufficient.
- **Kill:** if the intervals overlap, every previous promotion decision —
  including the `False` — was undetermined, and that must be stated as such
  rather than resolved in favour of the template.

### H12 — the decoder is genuinely worse (representation or objective)
Only relevant if H10 and H11 leave the decoder losing.
- **Test:** teacher-forced CE on held-out *human-shaped* text, then inspect what
  the decoder does with a graph walk alone: does it realise the walk's content
  words at all, or does it emit high-frequency filler?
- **Discriminator:** token-level recall of the conditioning content. If the
  decoder cannot place the content words from its own conditioning, the problem
  is representational, not a matter of training volume — no further epochs fix it.

### H13 — conditioning is too sparse to decode from
The decoder is conditioned on graph walks; if walks are shallow or noisy the
decoder is being asked to generate from almost nothing.
- **Test:** measure walk depth and content density per probe, correlate with CE.
- **Kill:** if CE is flat across walk quality, conditioning is not the lever.

### H14 — CE is the wrong ruler for generation
Teacher-forced NLL rewards predictability, not good sentences. Formulaic text
wins by construction.
- **Test:** a decode-time evaluation — does the decoder produce a usable string
  at all (the current run reports 6/10 produced), and does an independent
  criterion prefer it?
- **Note:** this does not rescue a decoder that fails H12. It only bounds how
  much of the loss is the ruler.

## Ordered execution

| step | action | cost | gate |
|---|---|---|---|
| T1 | Re-run `measure_linggen_ce.py`, N=10, read shared-reference fields | ~10 min | none — establishes whether the current doc is even about the right number |
| T2 | Same at N>=100 with bootstrap CIs | ~1 h | only when no other engine is running |
| T3 | Only if still losing: H12 content-recall probe | ~2 h | needs a walk dump |
| T4 | Only if H12 passes: H13 walk-quality correlation | ~1 h | needs T3's data |
| T5 | Promotion | — | `ref_ok and coherence_ok and trained > 0` |

## Guardrails

- **Never set `use_linggen = True` by hand.** The comment forbids it and a hand
  flip makes the number unfalsifiable. Promotion goes through the script's own
  rule or not at all.
- **One engine at a time.** T1/T2 boot the engine; running them beside another
  benchmark inflates per-item time and, if anything is thread-timing dependent,
  corrupts the measurement.
- **Report the interval, not the mean.** With N=10 a mean is a rumour.
- **If T2's intervals overlap, say "undetermined".** Do not convert an
  undetermined comparison into a decision in either direction.

## What this does and does not fix

It answers whether composition is off for a good reason. It does **not** by
itself make the engine learn language: `learned_lexicon.py` is 92 lines against
3,735 for facts and 3,149 for web. A decoder that wins the CE comparison and a
decoder that acquires grammar are different achievements, and this plan only
addresses the first.
