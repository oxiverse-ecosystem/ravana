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
