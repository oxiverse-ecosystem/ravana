# cat-4 analysis: the largest remaining gap, and the two cheap retrievers that do not close it

Status 2026-12-22. Sources: `scratch/f0_replay2.jsonl` (baseline), `scripts/measure_cat4_oracle.py`,
`scripts/probe_cat4_semantic.py`, `data/benchmarks/locomo/locomo10.json`.

## The category

cat-4 is the largest block: **70 questions, 34 correct (exact 0.486), token F1 0.3147.** The 36 misses
carry F1 **0.0928**, and **25 of them are near-zero** — the engine is not answering them at all, not
answering them badly.

Question shapes: `What did Melanie realize after the charity race?`, `What motivated Caroline to pursue
counseling?`, `Why did Caroline choose the adoption agency?`, `How did Melanie feel after the accident?`,
`What did Melanie do after the road trip to relax?`.

## The information is present — more than in any other category

Gold tokens present in the transcript: **34 of 36 misses have ≥80 % of the gold's words in the
transcript, 26 at 100 %.** That is the opposite of cat-1, where 33 % of golds do not appear at all.

Extractive ceilings on the same 36 misses (`scripts/measure_cat4_oracle.py`):

| scoring of an oracle-chosen span | token F1 |
|---|---|
| engine's actual answer | 0.0928 |
| best whole TURN against gold | 0.3314 |
| best CLAUSE of the best turn | 0.2475 |
| **best SENTENCE anywhere in the transcript** | **0.5236** |

So a perfect extractor could roughly **5.6×** the engine's F1 on these questions, and the whole-turn
ceiling (0.331) shows that even quoting the right turn verbatim would triple it. This is the largest
measured headroom left in the benchmark.

## But the retriever cannot find the turn

BM25 rank of the oracle turn, over all 438 transcript turns:

| retriever | @1 | @5 | @10 | @20 |
|---|---|---|---|---|
| BM25 (engine's own scorer) | 0.11 | 0.19 | 0.19 | 0.28 |
| GloVe mean-cosine | 0.03 | 0.14 | 0.14 | 0.22 |
| rank-sum fusion of the two | 0.11 | 0.19 | 0.22 | 0.25 |

For comparison, cat-1's evidence-turn recall is **53 % @5**. cat-4 is at 19 % @5 — the retriever is the
bottleneck, not the answer formatter.

**The obvious semantic fix fails, measurably.** Mean-of-GloVe cosine is *worse* than BM25 at every k, and
rank-fusion buys nothing at @1 and loses at @20. This is the second time a frozen embedding has failed to
beat lexical matching on this data (the first was the verb-class expansion on cat-1), so "add GloVe" is now
falsified twice rather than assumed.

Why lexical matching fails here is visible in the pairs: the question says *"What motivated Caroline to
pursue counseling?"* and the answer turn says *"my own journey and the support I received, and how
counseling…"* — one shared content word. The questions are **type-conditioned** (`what did X do / feel /
realize / say`) and the answers are arbitrary spans of narrative; there is no lexical bridge to rank on,
and mean-pooled word vectors are too coarse to supply one.

## What the misses are made of

Classified from the replay rows:

| failure | count | example |
|---|---|---|
| wrong turn (gold turn is retrievable but not ranked) | ~24 | q96 `What did Melanie and her family do while camping?` answered from the *previous year's* camping turn |
| right turn, wrong span inside it | ~6 | q106, q84, q129, q142 — engine quotes a neighbouring clause |
| caption leaked as the answer | 2 | q100 → `a family posing for a picture in a yard`; q135 → `a sign with a picture of a guinea pig` |
| why-question refused | 3 | q88, q116, q123 → `don't know why that happens` |
| aggregation / arithmetic | 2 | q91 `married 5 years` → `Since 2019 — 4 years now`; q133 `7 years` → `2 days` |

**Caption guard measured as a null.** `RAVANA_CAPTION_HEAD=1` was run on the 78 misses: exact unchanged
(5/78), token F1 0.1470 → 0.1443. It removes the two leaks above but costs more elsewhere, so it stays
off — recorded rather than adopted.

## Conclusion

cat-4 is a **retrieval** problem with a high ceiling (0.09 → 0.52) and no cheap fix: both BM25 and frozen
GloVe are far below what the extractive ceiling shows is available, and the two scorers do not
complement each other. Closing it needs a retriever that can bridge the type-conditioned question to a
narrative span — the candidates are a learned sparse expansion or a type-conditioned scorer fit on the
corpora already on disk (SQuAD's 218 k question→answer pairs, PersonaChat's 38,922 Q→A turns), not another
similarity function.

That is a build, not a probe, and it should be scoped as one. What must **not** be repeated: adding
another frozen embedding, or tuning BM25 constants — both are now measured dead ends on this data.

---

## Correction and the failed retriever build

### Correction: the retriever had been measured over the wrong pool

The BM25 numbers above rank the gold turn over **all 438 transcript turns**. The engine never searches that
pool — participant recall scores only the named participant's own turns. Measured inside the real pool
(`scripts/measure_cat4_pool_rank.py`, 36 cat-4 misses):

| pool | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| owner-only (what the engine actually ranks) | **0.23** | 0.31 | 0.31 | 0.40 | 0.49 |
| all records | 0.11 | 0.19 | 0.19 | 0.19 | 0.28 |

So retrieval is better than the earlier table implied, and the failure splits into two populations:
**~23 % of misses have the gold record at rank 1 and are still answered wrongly** (a selection/phrasing
failure, not retrieval), while ~half sit beyond rank 20 (a retrieval failure). The single-bottleneck claim
in the section above was therefore too strong, and this table is the one to quote.

### The learned association retriever, built and measured — no usable gain

`scripts/build_qa_assoc.py`: fit P(answer term | question term) over 188,646 SQuAD pairs (support floor
`c >= 5`, `df(a) >= 50`), expand the question with the top-8 associated terms, add their evidence to the
BM25 score with weight λ.

Two defects were found and fixed while measuring, both of which produced *silent nulls*:

1. **Sparse PMI ranked rare proper nouns first** — `counsel -> sallet, richert, oppenheim` — because one
   co-occurrence of a very rare answer term yields an enormous ratio. Replaced with conditional
   probability plus a support floor.
2. **The expansion was numerically inert**: weights were divided by 10 inside the loop, so every λ gave
   byte-identical ranks. That identity is what exposed the bug; after normalising to the max weight, λ
   becomes a real parameter.

Result at the best setting (λ=2), all-records pool:

| | @1 | @5 | @10 | @20 |
|---|---|---|---|---|
| BM25 | 0.11 | 0.22 | 0.22 | 0.36 |
| BM25 + learned expansion | 0.14 | 0.25 | 0.25 | 0.33 |

**+1 case at @1/@5/@10, −1 at @20.** With n=36 one case is 0.028, so this is noise, not a gain. It was not
wired into the engine.

PersonaChat contributed **0 pairs**: its `history` field splits on `\n` with `speaker:` prefixes, and the
cached file does not match that shape. Recorded rather than fixed, because SQuAD alone already showed the
approach does not clear the bar.

### Where this leaves cat-4

Three retrievers have now been measured and all three fail: BM25 (0.31 @5 in the real pool), frozen GloVe
mean-cosine (worse at every k), and SQuAD-fitted conditional-probability expansion (noise). The honest
statement is that cat-4's gap is **not** a similarity-function problem, and that ~23 % of its misses are not
retrieval failures at all.

Before another retriever is attempted, the 8-ish rank-1-but-wrong cases should be diagnosed, because they
show the same evidence being retrieved and then discarded — and that is a far cheaper fix than a new scorer.
