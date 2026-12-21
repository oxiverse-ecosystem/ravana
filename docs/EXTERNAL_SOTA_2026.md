# External SOTA on LoCoMo and LongMemEval (brief current to Dec 2026)

Research only. Nothing here was produced by running our engine; no benchmark was re-executed locally. Every number carries its source URL and its metric.

**Read this first.** Four axes move a LoCoMo score more than architecture does:

| Axis | What varies | Evidence |
|---|---|---|
| Metric | token-F1 (LoCoMo's scorer) vs LLM-judge (binary) vs accuracy | https://arxiv.org/html/2402.17753v1 ; https://arxiv.org/html/2504.19413v1 |
| Question set | 1,986 all vs 1,540 (no adversarial) vs 1,762 (open-domain + audited items dropped) | https://supermemory.ai/research/runs/locomo/ ; https://www.cognee.ai/benchmarking-cognee-on-locomo |
| Answer model | gpt-4o-mini vs gpt-4o vs gpt-5 vs Claude Sonnet 5.5 | https://supermemory.ai/research/runs/locomo/ |
| Judge prompt | strict date match vs ±14-day tolerance vs "same period" | https://www.cognee.ai/benchmarking-cognee-on-locomo (§5) |

Judge tolerance is the biggest hidden variable: Cognee documents that Mem0's *current* judge accepts dates within 14 days, while the legacy Mem0/Zep/Supermemory "topical match" prompt accepts any answer naming the same period (same URL, §5). A 5–10 point spread between two "LoCoMo scores" is routine and usually not architecture.

---

## 1. LoCoMo (Maharana et al., ACL 2024)

https://arxiv.org/abs/2402.17753 · https://aclanthology.org/2024.acl-long.747 — 10 conversations, 1,986 QA: 841 single-hop, 282 multi-hop, 321 temporal, 96 open-domain, 446 adversarial.

### 1.1 Human ceiling and the paper's own baselines — metric: token-F1

| System | S-hop | M-hop | Temp | Open | Adv | Overall | Source |
|---|---|---|---|---|---|---|---|
| **Human** | 95.1 | 85.8 | 92.6 | 75.4 | 89.4 | **87.9** | https://arxiv.org/html/2402.17753v1 (T2) |
| GPT-3.5-16k @16k ctx | 56.4 | 42.0 | 20.3 | 37.2 | 2.1 | 37.8 | same |
| GPT-4-turbo @4k | 23.4 | 23.4 | 10.4 | 24.6 | 70.2 | 32.1 | same |
| RAG observation, k=5 | 44.3 | 30.6 | 41.9 | 40.2 | 44.7 | 41.4 | same (T3) |
| RAG dialog, k=5 | 42.9 | 19.4 | 21.3 | 35.8 | 31.9 | 31.7 | same |
| RAG summary, k=2 | 34.6 | 15.7 | 26.9 | 26.5 | 36.2 | 29.9 | same |

### 1.2 Systems, metric-labelled

| System | Overall | Metric | Answer/judge | Source | Status |
|---|---|---|---|---|---|
| GPT-4o-mini full-context | 72.90 ±0.19 | LLM-judge | gpt-4o-mini | https://arxiv.org/html/2504.19413v1 (T2) | primary, Mem0 harness |
| **Zep re-run (correct config)** | **75.14 ±0.17** | LLM-judge | gpt-4o-mini | https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/ | vendor response |
| Zep (as run by Mem0) | 65.99 ±0.16 | LLM-judge | gpt-4o-mini | https://arxiv.org/html/2504.19413v1 (T2) | disputed |
| Mem0-g (graph) | 68.44 ±0.17 | LLM-judge | gpt-4o-mini | same | primary |
| Mem0 | 66.88 ±0.15 | LLM-judge | gpt-4o-mini | same | primary |
| LangMem | 58.10 ±0.21 | LLM-judge | gpt-4o-mini | same | primary |
| OpenAI memory | 52.90 ±0.14 | LLM-judge | gpt-4o-mini | same | primary |
| A-Mem (re-run, temp 0) | 48.38 ±0.15 | LLM-judge | gpt-4o-mini | same | primary re-run |
| MemGPT | 26.65/9.15/41.04/25.52 per type | token-F1 | gpt-4o-mini | same (T1) | primary; no overall |
| A-Mem (original) | 27.02/12.14/44.65/45.85 per type | token-F1 | — | same (T1) | primary; no overall |
| Supermemory | 93.0 | LLM-judge | Claude Sonnet 5.5 | https://supermemory.ai/research/runs/locomo/ | self-reported, 4,760 tok/q |
| Memobase | 93.1 | own judge | gpt-4.1-mini | https://membase.com/blog/longmemeval-locomo | self-reported |
| Mem0 (2026) | 92.5 | LLM-judge | not disclosed | https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026 | self-reported |
| Mem0 v3 (own run) | 91.6 | LLM-judge | gpt-5 | mem0ai/memory-benchmarks, cited on supermemory page | self-reported |
| Cognee | 91.3 / 85.6 | LLM-judge | gpt-5-mini | https://www.cognee.ai/benchmarking-cognee-on-locomo | 1,762 q / all 1,986 |
| Honcho | 89.9 | own | Claude Haiku 4.5 | https://honcho.dev/evals | self-reported |
| Letta | 74.0 | LLM-judge | not stated | https://arxiv.org/html/2601.00821v3 (cites Letta AI 2024) | secondary citation |
| Zep "94.7" | 94.7 | unknown | unknown | https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026 | **UNVERIFIED**; Mem0's own page flags third-party re-tests at 75.1 |

Two facts to hold onto: in Mem0's *own* harness the full-context baseline (72.90) beats every memory system they tested; Zep's corrected re-run (75.14) beats full-context. LoCoMo conversations are 9–26K tokens — they fit a modern context window, which is why the ceiling is contested.

### 1.3 Per-question-type, judge metric (the only comparable breakdowns)

| System | S-hop (841) | M-hop (282) | Temp (321) | Open (96) | Source |
|---|---|---|---|---|---|
| Supermemory | 95.0 | 95.0 | 90.3 | 78.1 | https://supermemory.ai/research/runs/locomo/ |
| Mem0 v3 | 92.3 | 93.3 | 92.8 | 76.0 | same |
| Honcho | 93.2 | 84.0 | 88.2 | 77.1 | same |
| Cognee | 92.5 | 89.8 | 90.1 | excluded | https://www.cognee.ai/benchmarking-cognee-on-locomo |
| Membase | 94.6 | 93.6 | 91.6 | 83.3 | https://membase.com/blog/longmemeval-locomo |
| Mem0 (gpt-4o-mini) | 67.13 | 51.15 | 55.51 | 72.93 | https://arxiv.org/html/2504.19413v1 (T1) |
| Mem0-g | 65.71 | 47.19 | 58.13 | 75.71 | same |
| Zep (Mem0 run) | 61.70 | 41.35 | 49.31 | 76.60 | same |
| LangMem | 62.23 | 47.92 | 23.43 | 71.12 | same |
| A-Mem (re-run) | 39.79 | 18.85 | 49.91 | 54.05 | same |

Open-domain is the floor for everyone (75–83 vs 92+ elsewhere); multi-hop is where the 2025→2026 generation separated (41–51 → 84–95).

---

## 2. LongMemEval (Wu et al., ICLR 2025)

https://arxiv.org/abs/2410.10813 · https://arxiv.org/html/2410.10813v2 — 500 q; SS-user 70, SS-assistant 56, SS-preference 30, multi-session 133, knowledge-update 78, temporal 133 (30 abstention spread across types). Metric: GPT-4o judge accuracy.

### 2.1 Oracle vs retrieval — the benchmark's core result

| Setting | Model | Oracle | LME_S (115K history) | Drop | Source |
|---|---|---|---|---|---|
| No chain-of-note | GPT-4o | 0.870 | 0.606 | 30.3% | https://arxiv.org/html/2410.10813v2 (Fig. 3b) |
| With chain-of-note | GPT-4o | 0.924 | 0.640 | 30.7% | same |
| No CoN | Llama-3.1-70B | 0.744 | 0.334 | 55.1% | same |
| No CoN | Phi-3-128k (14B) | 0.702 | 0.380 | 45.9% | same |
| Offline reading (paper's own ref.) | GPT-4o | — | 0.9184 | — | same (Fig. 3a) |
| ChatGPT memory | GPT-4o | — | 0.5773 | — | same |
| Coze | GPT-4o | — | 0.3299 | — | same |

GPT-4o's oracle→retrieval gap is **~26–28 pts**. Anything above ~0.87 on LME_S is beating the paper's own oracle reading or using a looser judge — check which.

### 2.2 Systems

| System | Overall (LME_S) | Metric | Answer model | Source | Status |
|---|---|---|---|---|---|
| Supermemory | 94.0 | GPT-4o judge | Claude Sonnet 5.5 | https://supermemory.ai/research/runs/longmemeval/ | self-reported, 5,012 tok/q |
| Mem0 (2026 claim) | 94.4 | GPT-4o judge | not disclosed | https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026 | self-reported; **no per-type** |
| Mem0 v3 | 93.4 | own judge | gpt-5 | mem0ai/memory-benchmarks, cited by supermemory | self-reported |
| Membase | 92.6 | benchmark judge | gpt-5.5 | https://membase.com/blog/longmemeval-locomo | self-reported |
| Honcho | 90.4 | own | Claude Haiku 4.5 | https://honcho.dev/evals | self-reported |
| LazyMem-4B | 85 | LLM-judge | 4B compressor + reader | https://arxiv.org/abs/2607.22690 | paper; 213 ctx tokens |
| AgentOS | 85.6 | judge | gpt-4o + gpt-5-mini | https://agentos.sh/blog/agentos-memory-sota-longmemeval/ | vendor |
| Zep | 71.2 (gpt-4o) / 63.8 (4o-mini) | GPT-4o judge | gpt-4o | https://arxiv.org/html/2501.13956v1 (T2) | primary |
| GPT-4o full-context | 60.2 / 64.0 | GPT-4o judge | gpt-4o | Zep T2 / LME Fig. 3 | primary |
| GPT-4o-mini full-context | 55.4 | GPT-4o judge | gpt-4o-mini | https://arxiv.org/html/2501.13956v1 | primary |
| HippoRAG-2 | — | — | — | https://arxiv.org/html/2502.14802 | **UNVERIFIED**; paper evaluates NQ/PopQA/2Wiki/HotpotQA/MuSiQue/TimeQA/TempQuestions, not LME |
| SeCom | — | — | — | — | **UNVERIFIED** — no primary paper or reproducible result found |

### 2.3 Per-type (GPT-4o judge, LME_S)

| System | SS-user 70 | SS-asst 56 | SS-pref 30 | Multi 133 | K-update 78 | Temporal 133 | Source |
|---|---|---|---|---|---|---|---|
| Supermemory | 94.3 | 98.2 | 100.0 | 88.7 | 94.9 | 95.5 | https://supermemory.ai/research/runs/longmemeval/ |
| Mem0 v3 | 97.1 | 100.0 | 96.7 | 86.5 | 96.2 | 93.2 | same |
| Honcho | 94.3 | 96.4 | 90.0 | 85.0 | 94.9 | 88.7 | same |
| Membase | 98.6 | 85.7 | 100.0 | 88.0 | 97.4 | 92.5 | https://membase.com/blog/longmemeval-locomo |
| Zep (gpt-4o) | 92.9 | 80.4 | 56.7 | 57.9 | 83.3 | 62.4 | https://arxiv.org/html/2501.13956v1 (T3) |
| Full-context (gpt-4o) | 81.4 | 94.6 | 20.0 | 44.3 | 78.2 | 45.1 | same |

Zep's table is the cleanest controlled comparison published (same answer model, judge, questions): preference +36.7, temporal +17.3, multi-session +13.6, SS-user +11.5, knowledge-update +5.1, **SS-assistant −14.2**. That last row is the honest failure mode of write-time extraction: it loses what the *assistant* said.

---

## 3. What separates top systems from weak ones

### (a) Write-time triple/fact extraction + entity resolution
- Zep: entity extraction with n=4 messages of context, LLM entity resolution against cosine + full-text candidates, Cypher writes, edges carry validity intervals — https://arxiv.org/html/2501.13956v1 §2.2.
- Mem0: extract → compare against top-s memories → emit ADD/UPDATE/DELETE/NOOP — https://arxiv.org/html/2504.19413v1 §2.1.
- Retrieval-only payoff (LME, T3): key=value 0.706 recall@5 → key=value+extracted facts 0.732 (session values, Stella V5); end-to-end GPT-4o top-5 0.670 → 0.714 (**+4.4 pts**) — https://arxiv.org/html/2410.10813v2. Fact-augmented keys are worth ~4 points, not 20.

### (b) Temporal validity + time-aware ranking
- Zep bi-temporal model (event time T vs ingest time T′), facts invalidated not deleted — T1 §2.1.
- LongMemEval time-aware query expansion on the temporal subset — https://arxiv.org/html/2410.10813v2 (T4).
- Observable payoff: Zep vs full-context temporal 45.1 → 62.4 (+17.3); knowledge-update 78.2 → 83.3 (+5.1) — https://arxiv.org/html/2501.13956v1 (T3).
- Counter-example: LangMem collapses on LoCoMo temporal (23.43 vs 62.23 single-hop judge) — no valid-time on facts means temporal questions go unanswered — https://arxiv.org/html/2504.19413v1 (T1).

### (c) Hybrid retrieval (BM25 + dense) + graph traversal
- Cognee's winning config is explicitly 3-channel hybrid: passages + entities-with-relationships + a standalone fact channel, 20 results each → 91.3% (1,762 q) — https://www.cognee.ai/benchmarking-cognee-on-locomo §2.2.
- Graph alone is not the win: Mem0 → Mem0-g = +1.56 overall (66.88 → 68.44) for 2× tokens (1,764 → 3,616) and 3× search latency (0.148 → 0.476s p50) — https://arxiv.org/html/2504.19413v1 (T2). Gains concentrate in temporal (+2.6) and open-domain (+2.8).
- Sparse is competitive when keys are built well: BM25 recall@5 0.683 vs dense 0.732 at K=V+fact — hybrid is cheap insurance, not a large multiplier — https://arxiv.org/html/2410.10813v2 (T9).

### (d) Answer layer: span/attribute extraction instead of raw-context quoting
- Supermemory: 4,760 LoCoMo / 5,012 LME tokens per question at 93.0 / 94.0, vs 26,031 for full-context at 72.9 — https://supermemory.ai/research/runs/locomo/.
- Zep: 1.6K tokens per LME question at 71.2 vs 115K at 60.2 — https://arxiv.org/html/2501.13956v1 (T2).
- Membase: 3.05× / 11.46× token reduction, right session reached for 99.95% of LME_S questions — https://membase.com/blog/longmemeval-locomo.
- Interpretation: on these benchmarks the answer layer buys *cost*; correctness comes from what reaches the reader. No published ablation isolates answer-layer formatting — **UNVERIFIED**.

### (e) Conflict / update handling
- Add/update/delete of contradictory facts is Mem0's write path raison d'être (§2.1) and Zep's edge invalidation (§2.2).
- Where it shows: knowledge-update. Full-context 78.2 → Zep 83.3 (+5.1, Zep's *smallest* gain); 2026 systems at 94.9–97.4 (pages above). Full context is already decent at KU because the newest utterance is simply present — the category rewards ordering, not deletion.
- LoCoMo has **no** knowledge-update category at all; that is Zep's main published criticism of it — https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/.

### (f) How much is the extractor vs the structure? (the uncomfortable ablation)
Controlled: one fixed retrieve→rerank→reason pipeline, only the stored representation swapped.

| Representation | LoCoMo acc. | LME-S acc. | Source |
|---|---|---|---|
| Verbatim chunks | **43.9** | **67.4** | https://arxiv.org/html/2601.00821v3 |
| LLM-extracted typed artifacts | 28.0 | 45.4 | same |
| chunks ∪ artifacts | ≈ chunks | ≈ chunks | same |
| artifacts + 1-hop semantic graph | gap not recovered | same | same |

- Gap **15.9 pts LoCoMo, 22.0 LME-S** with model/retriever/reranker/judge held constant; reproduces under 5 confound controls (graph off, zero overlap, matched evidence budget, dense-only, session-level extraction); a 9-config/12-run GraphRAG grid stays below verbatim chunks.
- Synthetic probe: summarization-based memory 14.0% exact match on constraint questions vs 91.0% when verbatim wording is retrieved — 77-point gap, same paper.
- Reconciliation the paper offers: near-verbatim, provenance-preserving units (EMem 78.0) sit near the chunk end and do fine; heavily abstracted artifacts do not. Same paper's related-work cross-check of extraction-heavy systems: EverMemOS 92.3, Letta 74.0, EMem 78.0 (all self-reported, different harnesses).

Design bottom line: structure pays off **as an index over text**, not as a replacement for text.

---

## 4. What a no-LLM / classical-IR system is actually competing against

| Baseline | Benchmark | Number | Metric | Source |
|---|---|---|---|---|
| BM25, key=value, session values | LME-M | recall@5 0.634 / NDCG 0.516 | retrieval | https://arxiv.org/html/2410.10813v2 (T9) |
| BM25, key=value+facts | LME-M | recall@5 0.683 / NDCG 0.560 | retrieval | same |
| Contriever, key=value+facts | LME-M | recall@5 0.762 / NDCG 0.632 | retrieval | same |
| Stella-V5-1.5B, key=value+facts | LME-M | recall@5 0.732 | retrieval | same |
| Dense RAG, chunk 256, k=2 | LoCoMo | 60.97 ±0.20 | LLM-judge | https://arxiv.org/html/2504.19413v1 (T2) |
| Dense RAG, chunk 8192, k=2 | LoCoMo | 60.53 ±0.16 | LLM-judge | same |
| Dense RAG, chunk 128, k=1 | LoCoMo | 47.77 ±0.23 | LLM-judge | same |
| Full context, 26,031 tok | LoCoMo | 72.90 ±0.19 | LLM-judge | same |
| RAG dialog k=5 | LoCoMo | 31.7 | token-F1 | https://arxiv.org/html/2402.17753v1 (T3) |

1. **BM25 is ~5 points behind dense on retrieval** (0.683 vs 0.732) once keys carry extracted facts. Most of the "sparse loses" gap people quote is a *key-design* gap.
2. **Naive dense RAG at small k scores ~61 on LoCoMo** (judge) — within 6 points of Mem0's published 66.88 and above LangMem's 58.10. A tuned BM25 + windowing + reader is a legitimate 2025-era competitor.
3. **Full-context is the baseline to beat** (72.90 LoCoMo; 60.2–64.0 LME_S). Below those numbers, complexity has not paid for itself on these benchmarks.
4. Pure IR with **no reader LLM** has no published end-to-end QA number on either benchmark — **UNVERIFIED**. LME scores are reader-dependent by construction; "no-LLM" is a retrieval-only claim.

---

## 5. Category breakdowns and what Cat-1 / Cat-3 / Cat-4 require

**Correction that matters for anything we publish.** The integer `category` field in `locomo10.json` does not follow the paper's ordinal list:

| `category` ID | Actual type | Questions |
|---|---|---|
| 1 | Multi-hop | 282 |
| 2 | Temporal | 321 |
| 3 | Open-domain | 96 |
| 4 | Single-hop | 841 |
| 5 | Adversarial | 446 |

Sources: https://github.com/snap-research/locomo/issues/6 (shows `task_eval/evaluation.py` scoring [2,3,4] as plain F1 and [1] as sub-answer-split F1) and https://github.com/dial481/locomo-audit/blob/main/AUDIT_REPORT.md (tabulates the same mapping). The brief's assumption "Cat-3 = multi-hop, Cat-4 = single-hop-open" is inverted: **Cat-1 is multi-hop, Cat-3 is open-domain, Cat-4 is single-hop.**

### 5.1 Who publishes per-category
Supermemory (all four, judge, https://supermemory.ai/research/runs/locomo/); Membase (all four, https://membase.com/blog/longmemeval-locomo); Cognee (single/multi/temporal/adversarial, open-domain excluded, https://www.cognee.ai/benchmarking-cognee-on-locomo); Mem0's 2025 paper (all four, judge, https://arxiv.org/html/2504.19413v1). Mem0's current 92.5 claim publishes no breakdown → **UNVERIFIED by category**.

### 5.2 Architectural requirements implied by each category
**Cat-1 multi-hop (282).** Link ≥2 evidence units with no lexical overlap with the query, then aggregate. What is reported to work: entity/triple graph traversal (Zep entity + community tiers), query decomposition with multi-channel retrieval (Cognee's entity and relationship channels), and the reader seeing *both* hops. Spread across generations is ~50 pts (Zep 41.35 → Mem0 51.15 → 84–95), the largest of any category. Note Mem0-g's graph *lowers* multi-hop vs base Mem0 in Mem0's own table (51.15 → 47.19): a graph alone does not buy multi-hop, the retrieval-to-reader path does.

**Cat-3 open-domain (96).** Memory facts **plus** parametric knowledge, and the system must not treat "not in memory" as "not answerable". Weakest category everywhere: human 75.4 F1; 2026 systems 72.9–78.1 judge; Zep 76.60; Cognee excluded it and scored 52–55% on the ones it attempted. This is an answer-layer requirement, not a storage one — the reader needs licence to fuse retrieved facts with its own knowledge, which is exactly what extraction-first pipelines suppress.

**Cat-4 single-hop (841, 55% of the set).** Verbatim span retention and precise attribute matching ("when did X happen", "where did Y move from"). Highest scores everywhere (92–95) because it is retrieval-solvable, and where the extractor-vs-chunks ablation bites hardest: any lossy distillation of a date or name costs Cat-4 directly (33/99 score-corrupting audit errors are hallucinated facts, 26 are wrong date arithmetic).

### 5.3 Noise floor — quote beside any score
Independent audit of the answer key: **99 of 1,540 questions are score-corrupting (6.4%)**, capping a perfect system at **~93.6%** (Cat-1 90.1, Cat-2 91.9, Cat-3 90.6, Cat-4 95.7); 57 more have wrong evidence citations that do not affect grading — https://github.com/dial481/locomo-audit/blob/main/AUDIT_REPORT.md. Any LoCoMo claim above ~93.6 on 1,540 questions implies a different question set, a looser judge, or tuning on the test conversations — Supermemory and Cognee both disclose prompt tuning on a subset (152 questions; all 10 conversations).

---

## 6. Not verified — do not cite
- **SeCom**: no primary paper or reproducible LongMemEval result found.
- **HippoRAG-2** on LME or LoCoMo: paper reports 7 standard QA datasets instead.
- **Mem0 94.4 (LME) / 92.5 (LoCoMo)**: self-reported; no per-category breakdown, no harness path in the summary.
- **Zep 94.7 (LoCoMo)**: aggregator-only; Zep's own published figure is 75.14.
- **Answer-layer-only ablation** (span extraction vs raw quoting): no published one on either benchmark.
- **LongMemEval data revision**: original vs cleaned files both circulate; scores that do not name the file are not comparable (https://membase.com/blog/longmemeval-locomo).

## 7. Sources (primary first)
1. LoCoMo, ACL 2024 — https://arxiv.org/abs/2402.17753 · https://arxiv.org/html/2402.17753v1
2. LongMemEval, ICLR 2025 — https://arxiv.org/abs/2410.10813 · https://arxiv.org/html/2410.10813v2
3. Mem0, 2025 — https://arxiv.org/abs/2504.19413 · https://arxiv.org/html/2504.19413v1
4. Zep / Graphiti, 2025 — https://arxiv.org/abs/2501.13956 · https://arxiv.org/html/2501.13956v1
5. Zep response to Mem0 — https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/
6. Verbatim-chunks ablation, 2026 — https://arxiv.org/html/2601.00821v3
7. LazyMem, 2026 — https://arxiv.org/abs/2607.22690
8. Nano-Memory, 2026 — https://ar5iv.labs.arxiv.org/html/2604.11628
9. HippoRAG-2 — https://arxiv.org/html/2502.14802 (no LME/LoCoMo numbers)
10. Supermemory runs — https://supermemory.ai/research/runs/locomo/ · .../runs/longmemeval/
11. Cognee LoCoMo report — https://www.cognee.ai/benchmarking-cognee-on-locomo
12. Membase guide + results — https://membase.com/blog/longmemeval-locomo
13. Mem0 benchmark library (2026 claims) — https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026
14. LoCoMo category-ID issue — https://github.com/snap-research/locomo/issues/6
15. LoCoMo ground-truth audit — https://github.com/dial481/locomo-audit/blob/main/AUDIT_REPORT.md
16. AgentOS LongMemEval note — https://agentos.sh/blog/agentos-memory-sota-longmemeval/
