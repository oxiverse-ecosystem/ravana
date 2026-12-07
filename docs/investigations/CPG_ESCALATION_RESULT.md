# CPG escalation — does it turn fabrication into abstention?

Measured 2026-12-07. 15 queries, three arms, **fresh engine per arm** so learning
from one arm cannot leak into the next. Flags set on the instance only —
nothing enabled in production, nothing written back.

## Result

| arm | fabrication | abstention |
|---|---|---|
| **A** baseline (`_cpg_enabled=False`) | 4/15 | 8/15 |
| **B** CPG only (`_cpg_enabled=True`, escalate off) | **4/15** | **8/15** |
| **C** CPG + escalate (both on) | **1/15** | **13/15** |
| **D** CPG + escalate + relation gating (`relation_words`) | **1/15** | 12/15 |

Coherence means: A/B/C 0.2069, D 0.1747 — the metric's floor (below) makes these
uninformative, so they are reported for completeness, not as evidence.

Arm B is **byte-identical to A on every query**. Turning on the commitment gate
alone changes nothing — the gate commits to propositions, but when it fails the
caller generated anyway, exactly as the comment at `response_gen.py:2187-2196`
describes.

Arm C removes 3 of 4 fabrications and raises abstention by 5.

Before:
> "It seems to me that ocean waves are linked to a wind. Moreover, it seems to
> me that it kind of resul…"

After:
> "honestly, that is a bit outside what i know right now let's dig into it —
> what's your first instinct"

## The one that survives — and why it matters

`what causes frost` still fabricates in all four arms:

> "It is linked to a wood. It is opposite to a rainfall. It partly intrinsically
> guides a love rain."

**Arm D was the documented "remaining lever"** — `BOOST_STRENGTH_NOT_THE_LEVER.md`
concludes *"neither suppression nor a stronger boost moves the decoder. The
remaining lever is where relations are selected, not how words are biased"*, and
`CPGConfig.relation_words` (`committed_proposition.py:96`) is that lever. I
populated it with the map already shipped in
`scripts/eval_decoder_groundedness.py:1039-1047` (the `--cpg-relation` flag) and
re-ran.

**It made no difference to this query — the reply is byte-identical to arm A.**
Same 1/15 fabrication, abstention 12/15 instead of 13/15.

So three levers have now been tried on this failure and none of them touch it:

| lever | status |
|---|---|
| raise `theta_base` | measured — coverage knob, not conservatism (`THETA_LOWER_IS_BETTER.md`) |
| strengthen boost / enable suppression | measured — no improvement (`BOOST_STRENGTH_NOT_THE_LEVER.md`) |
| gate the committed relation (`relation_words`) | **measured here — byte-identical output** |

Why: escalation gates on `committed`, which is `bool(admissible_targets)`. **One**
plausible proposition (frost ↔ rainfall) is enough to license free association
for every other claim in the reply ("a wood", "a love rain"). Relation gating
constrains which words realise the *committed* relation; it does not constrain
claims that no proposition covers.

The defect is therefore not in the criterion's strictness, in word biasing, or in
relation surface forms. It is that **partial commitment is treated as full
licence**. Any fix has to change that predicate, not the numbers feeding it.

## A defect in the coherence metric, found on the way

In arm C the coherence mean was identical to arm A **to four decimal places**
across all three arms, while 14/15 replies differed. That was not a coincidence.

`_snippet_topic_max_coherence` (`engine_reasoning.py:544`) takes the max GloVe
cosine between the *topic* and any content word in the reply. It resolves the
topic with `_ground_query`, which returns **phrases** for some queries:

| query | resolved subject | mentions subject | doesn't |
|---|---|---|---|
| what causes frost | `frost` | 1.0 | 0.289 |
| why do we need sleep | `sleep` | 1.0 | 0.324 |
| what is gravity | `gravity` | 1.0 | 0.176 |
| describe the ocean | `ocean` | 1.0 | 0.312 |
| why do ocean waves form | `ocean waves fo` | **0.0** | **0.0** |
| how does gps determine location | `gps determine` | **0.0** | **0.0** |

`_glove_vector` cannot embed a multi-word string, so the topic vector is None and
the function returns a hard 0.0 **regardless of the reply**. Verified directly:
2 of 6 sampled queries never respond to the reply at all.

Implication for the promotion gate: the coherence comparison is floor-limited on
multi-word subjects. That floor applies equally to both paths, so the *direction*
of the T2 comparison still stands, but the magnitude is compressed by an
artefact rather than by the decoders — and any future gate that uses this
metric must either embed the phrase or drop those queries explicitly.

## What this licenses

1. Escalation is worth pursuing: 4 → 1 fabrication is a real behaviour change,
   and it is the kind the template path already exhibits.
2. Do **not** enable `_cpg_escalate` in production yet — n=15, one corpus, and
   the surviving fabrication shows the commit criterion needs work first.
3. Next experiment: same three-arm design with a stricter commit criterion, not
   a larger n on the same one. The failure being studied is *accepting a false
   proposition*, so more samples of the current gate will only measure that
   failure more precisely.
