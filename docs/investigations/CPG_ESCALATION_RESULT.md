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

`what causes frost` still fabricates in all three arms:

> "It is linked to a wood. It is opposite to a rainfall. It partly intrinsically
> guides a love rain."

Escalation did not fire because a proposition **committed**. So the CPG criterion
accepted a link between frost and "a wood". That is not an escalation bug: it is
the commitment gate committing to something untrue.

Consequence for the repair plan: escalation alone is not sufficient. The pairing
required is **escalation + a commit criterion that rejects ungrounded
propositions**. Otherwise the path that fabricates most confidently is the one
the gate waves through.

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
