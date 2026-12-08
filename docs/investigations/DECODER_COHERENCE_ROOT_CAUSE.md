# Decoder coherence — root cause

Measured 2026-12-07, 15 queries from `scratch/bounded_A_probes.jsonl`, both paths
per query, replies captured verbatim (`scratch/m6b_rows.json`).

## The question

T2 established the decoder's coherence is lower than the template's
(0.1988 vs 0.2376, 95% CI on the delta [−0.0631, −0.0171], n=101). This asks
**what the gap is**.

## Result

| | decoder | template |
|---|---|---|
| replies using `"it seems to me that … is linked to"` | **6/15** | 0/15 |
| replies with MORE THAN ONE such clause | **7/15** | 0/15 |
| replies that are honest uncertainty | **8/15** | **15/15** |
| mean content-word recall | 0.53 | 0.26 |
| mean coherence | 0.267 | 0.267 |
| coherence == 0.0 | 11/15 | 11/15 |
| corr(coherence, recall) | **−0.20** | **+0.64** |

## Root cause: the decoder does not abstain

The template path declines on **15/15** of these factual queries — "honestly,
Frost is a bit outside what i know right now". The decoder declines on 8/15 and
on the other 7 fabricates association chains:

```
Q: how does the tongue detect taste
   decoder: "It seems to me that tongue detect taste is linked to an explain.
             It seems to me that it seemingly parallels a cool. It ..."
Q: how does gps determine location
   decoder: "It seems to me that gps determine location is linked to an affect.
             It seems to me that it likely is opposite to a defini..."
```

That is a single authored frame — `"It seems to me that <query phrase> is
linked to a <head noun>"` — with the question spliced in and a head noun drawn
from the graph. The head nouns (`explain`, `cool`, `affect`, `definition`) are
unrelated to the question. It is not composition; it is fill-in-the-blank.

## The recall trap

The decoder's content-word recall is **double** the template's (0.53 vs 0.26),
which looks like better topical grounding. It is the opposite. The correlations
disagree in sign:

- template: coherence vs recall **+0.64** — mentioning the subject is what makes
  a reply coherent.
- decoder: coherence vs recall **−0.20** — the more of the query it repeats, the
  *less* coherent it is, because the repetition is the signature of the splice.

A naive reading of "recall" would have declared the decoder better grounded. The
sign of the correlation is what exposes the echo.

## Why this matters for promotion

The decoder is not losing on fluency or on perplexity (shared-ref CE differs by
0.043 on a 3.35 base). It is losing because **it answers questions it should
refuse**, and it refuses questions it could answer. The template wins on these
queries by being right about what it does not know.

## The cheapest viable repair

`engine.py:1298-1301` already defines the mechanism:

```python
# Escalation: when no proposition clears the criterion, decline to compose
# and fall back to honest uncertainty instead of generating unguided.
# OFF by default; measured separately.
self._cpg_escalate = False
```

That is exactly the missing behaviour. The decoder needs a grounding/abstention
gate, not more training and not a new frame. The sequence to test:

1. Enable `_cpg_enabled` + `_cpg_escalate` **only inside the probe**, measure
   whether fabricated `"is linked to"` chains are replaced by abstentions.
2. If they are, re-run the T2 comparison — coherence should converge toward the
   template's, and the CE gap should narrow.
3. Only then consider the promotion rule.

## Caveats

- **n = 15.** The pattern is unambiguous (6/15 vs 0/15, 7/15 multi-clause) but
  this is a single sample, not an interval. The direction is safe; the rate is
  not.
- **The coherence metric has a quirk**: an abstention scored 1.0 on one query.
  A metric that rewards declining needs scrutiny before it is used to grade a
  composer.
- Mean coherence came out equal here (0.267 both) while T2's 120-query run found
  a decoder deficit. Different corpora, different n — this document explains the
  *mechanism*, and the magnitude should come from the T2-style interval.
