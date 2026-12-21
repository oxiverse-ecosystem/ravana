# Which memory benchmark to measure against in 2026

**Question this answers:** "we are seeing 2024 — check the web for 2026." Written
2026-12-18 from a survey of the 2025–2026 literature; the details below are cited so the
stale ones can be re-checked.

---

## 1. Status of the benchmarks RAVANA uses

| Benchmark | Status | Why |
|---|---|---|
| **LoCoMo** (ACL 2024) | **Stale as a headline number** | No official judge script and no official leaderboard, so every vendor reports a different "J score" over a different context budget (documented by Zep's 2025 teardown and by LOCOMO-Plus, ACL 2026). The MemoryArena authors (ICML 2026) state that agents show "near-saturated performance on existing long-context memory benchmarks like LoCoMo" while collapsing on agentic tasks. Also short: ~16K tokens, 28 sessions, 50 conversations. |
| **LongMemEval v1** (ICLR 2025) | **Usable, but date it** | The dataset was **re-cleaned in Sept 2025**, so any score published before then (including the meme-tier `MemOS 77.8 / Mem0 66.4 / Zep 63.8` table) is not comparable to a current run. Superseded in May 2026 by LME-V2. Keep it as a cheap chat-memory regression suite. |
| TimeDial / LogiQA / MemFail | Fine as capability probes | Not memory benchmarks; unchanged by the 2026 shift. |

**Do not put a LoCoMo "J score" (75–94 %) in the same table as a programmatic SR of
0.20.** Different task, different grader, different saturation point.

## 2. The 2026 landscape (memory benchmarks, newest first)

| Benchmark | Year / venue | Measures | Protocol |
|---|---|---|---|
| **LongMemEval-V2** ([arXiv 2605.12493](https://arxiv.org/abs/2605.12493), [leaderboard](https://xiaowu0162.github.io/longmemeval-v2/)) | 2026 May, **live leaderboard** | Agent *experience* memory over long multimodal trajectories: state recall, dynamic tracking, workflow knowledge, environment gotchas | `Insert(h)` / `Query(q)→context` with a **fixed reader** — memory quality isolated from generator quality by construction; scores accuracy *and* memory-query latency (LAFS Gain). 451 questions, 1,870 trajectories |
| **MemoryAgentBench** ([arXiv 2507.05257](https://arxiv.org/abs/2507.05257)) | 2025-07 → v4 2026-06 | Four competencies: accurate retrieval, test-time learning, long-range understanding, **selective forgetting** | History streamed in; reports **long-context / simple RAG / embedding RAG / structure-augmented RAG / agentic memory** under one harness — published rows a no-LLM system can be compared against directly. 2,071 questions |
| **MemoryArena** ([arXiv 2602.16313](https://arxiv.org/abs/2602.16313), ICML 2026) | 2026 | Whether memory improves later **actions** (multi-session tasks: shopping, travel, progressive search, formal reasoning) | Memory-Agent-Environment loop, fresh session per subtask; **programmatic** Task Success / Progress (no LLM judge). 701 tasks |
| **StateMemBench** ([arXiv 2608.19652](https://arxiv.org/abs/2608.19652), AAAI-27) | 2026 | **State tracking** — answers must reflect the *current* state, not a superseded one | Closed-pool grading: current / superseded / other → current-state accuracy. 234 scenarios |
| **BEAM** ([arXiv 2510.27246](https://arxiv.org/abs/2510.27246), ICLR 2026) | 2026 | 10 abilities incl. abstention, contradiction resolution, event ordering, instruction following | Nugget-based rubric (0/0.5/1 per atomic claim); scales 128K → 10M tokens. 100 conversations / 2,000 questions |
| **StructMemEval** ([arXiv 2602.11243](https://arxiv.org/abs/2602.11243)) | 2026 | Whether memory is **organised** into ledgers, trees, counts — explicitly the thing plain RAG cannot do | 207 scenarios; LLM judge |
| **EverMemBench** ([arXiv 2602.01313](https://arxiv.org/abs/2602.01313)) | 2026 | Multi-party / multi-group collaborative memory, attribution | Retrieval into reader **plus an oracle-evidence condition**. 2,400 QA over >1M tokens |
| **LOCOMO-Plus** ([ACL 2026](https://aclanthology.org/2026.acl-long.1150.pdf)) | 2026 | Cognitive memory under cue-trigger disconnect (implicit user constraints never re-queried) | Constraint-consistency judge; argues F1/BLEU/EM are misaligned with this |
| PersonaMem / v2 ([arXiv 2504.14225](https://arxiv.org/abs/2504.14225)) | COLM 2025 | Dynamic user profiling, current-vs-outdated preference | 4-way MCQ — cheap, exact, backbone-agnostic; frontier LLMs ≈50 % |

## 3. The comparability rule

> Only numbers produced under a protocol that **holds the reader fixed and varies only
> the memory subsystem** can be compared to a retrieve-and-compose, no-LLM architecture.

Published numbers that qualify, and that RAVANA could be measured against today:

| Benchmark | Published baseline to beat | Score |
|---|---|---|
| LongMemEval-V2 (small) | RAG, query-to-slice only | **42.8 %** @ ~0.1 s |
| LongMemEval-V2 (small) | RAG, query-to-slice + notes | **51.0 %** @ ~0.2–0.3 s |
| MemoryAgentBench | **BM25** | **41.5 %** overall |
| MemoryAgentBench | Text-Embedding-3 (dense) | 38.0 % |
| MemoryAgentBench | Contriever | 29.8 % |
| MemoryArena | best method overall (embedding-RAG agent) | **SR 0.20** |
| StateMemBench | dense retrieval | **0.205** current-state accuracy |

Note what this table says: **BM25 (41.5) beats several neural memory systems on
MemoryAgentBench.** That is the realistic bar for a small cognitive architecture — not
LoCoMo's 0.88 human ceiling and not an LLM's 0.606 under an LLM judge.

## 4. Recommendation — three targets, in this order

1. **MemoryAgentBench** (first). Only mature benchmark that scores four distinct
   competencies in one harness *and* publishes BM25 / dense / RAG rows under the same
   backbone, so a no-LLM system has a like-for-like baseline. Its
   **FactConsolidation-MH** split sits at 5–28 % for every system — the most headroom
   anywhere.
2. **LongMemEval-V2** (second). The only memory benchmark with a real hosted
   leaderboard, and its Insert/Query + fixed-reader protocol is exactly
   retrieve-and-compose: it isolates memory quality from generator quality by
   construction, reports latency alongside accuracy, and publishes a pure-RAG floor
   (42.8–51.0 %) to beat.
3. **MemoryArena** (third). The correctness check that memory helps *actions*, graded
   programmatically (no judge). Its best overall method is an embedding-RAG agent at
   SR 0.20 — precisely the regime a small architecture competes in.

Keep **LongMemEval v1** as a regression suite (post-Sept-2025 cleaned data only). Keep
**LoCoMo** only for continuity with earlier writeups, clearly labelled
non-comparable — and always alongside the BM25 and ORACLE rows
(`scripts/baseline_lexical.py`) so the reader can see what the ceiling is.

## 5. What this does not fix

Switching benchmarks does not improve RAVANA. On the 2026 targets the same
capabilities decide the score — answer formulation, episode scoping, event counting,
interval arithmetic, provenance. See `RESEARCH_HUMAN_GAP.md`.
