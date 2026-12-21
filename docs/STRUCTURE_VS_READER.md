# Structure vs Reader: what a memory index is worth once the answerer is held fixed

Research only. No benchmark was re-run locally; nothing here is a RAVANA result except where marked `repo:`. Every external number carries its source URL. Anything I could not confirm is marked **UNVERIFIED** rather than estimated.

**The measurement rule.** A number only tells you about *structure* if reader, retriever family, token budget and judge are all held constant while the stored representation changes. Almost nothing on LoCoMo/LongMemEval satisfies that, and the studies that do satisfy it mostly find **small or negative** deltas. The large published gaps (60.97 dense RAG → 93.x vendor systems) are dominated by reader tier, judge tolerance and token budget, not by index shape.

---

## 0. The one-line answer to each question

| Q | Answer | Strongest evidence |
|---|---|---|
| 1. Does structure help at fixed reader? | Sometimes, and when it does the mechanism is *abstention* or *date resolution*, not retrieval quality | §1 rows 6, 8; §1 rows 5, 3 for the null/negative |
| 2. What is actually in the prompt? | Mostly verbatim turns. Top systems are **hybrids**: >40% of Supermemory's payload is raw chunks | §2 |
| 3. Where do systems lose? | Multi-hop (bounded top-k cannot supply 4 scattered turns), adversarial (nobody can decline), open-domain (needs parametric knowledge) | §3 |
| 4. Bi-temporal vs turn timestamps | Large gains are real but *not isolated*; the transferable part is "resolve absolute event dates at write time" | §4 |
| 5. Non-LLM composer on these benchmarks? | **None published.** That absence is the finding | §5 |

---

## 1. Structure ablations with the answerer held fixed

Direction is "structured store minus the flat/verbatim control". Negative = structure lost.

| # | Study | Structure varied (all else fixed) | Measured Δ | Property that did it | Reader |
|---|---|---|---|---|---|
| 1 | An, EACL 2027 [2601.00821](https://arxiv.org/abs/2601.00821v5) | LLM-extracted typed artifacts vs verbatim chunks — same pipeline, model, retriever, reranker, judge | LoCoMo cat1–3 **43.9 vs 28.0** (−15.9); LongMemEval-S **67.4 vs 45.4** (−22.0). Cat-4 open-domain gap *widens*: 82.6 vs 49.3 (−33.3). Cat-5 adversarial **reverses**: 6.5 vs 15.0 (+8.5) | Lossy write-time distillation. "Accuracy tracks how much source text survives in the store." Adding artifacts *alongside* chunks costs nothing; substituting forfeits the gap. Abstention is the one skill sparsity buys | LLM |
| 2 | Si et al. [2608.23568](https://arxiv.org/html/2608.23568) RENDER | Same conversation, 4 renderings: raw turns / ChatGPT-style NL entries / LangChain summaries / MemGPT typed records. 500 LME-S q, 9 models | Best–worst spread **24.6–48.8 pp per model**. LangChain summaries **4.4–10.6%**; MemGPT typed records **14.8–33.0%**. NL > raw on 7/9 point estimates. Matched-budget resolved packets beat recency-truncated raw by **42.4–72.6 pp** | Two things: (a) *resolved current-state value present in body* (P2), not metadata around it (±2 pp); (b) *natural-language surface*. Typed records **trigger refusal** — 3 models score **0%** on formal ledger packets but **45.4–53.4%** on the same facts as NL | LLM (9 commercial) |
| 3 | von Helmolt [2612.28614](https://arxiv.org/html/2612.28614v1) RQ3 | Flat verbatim k=26 vs session-summary index used *only* to expand origin facts to k=26. Same reader, same budget, ~same tokens (2,735 vs 2,773) | Evidence recovery **exactly tied** 409/438 (p=1.00); LoCoMo overall 76.94 vs 76.74; LME-S multi-session **−7.52 pp** (p=0.0213) under Haiku. The apparent +2.28 pp was a **20-slot vs 26-slot budget artifact**. Sonnet: 92.80 vs 91.80 (flat wins) | A hierarchy used as an *index* adds nothing that equal-budget flat search does not already get. "Walking from session summaries swaps in different candidate turns, not better ones." | LLM (Haiku 5.5, Sonnet 5.5) |
| 4 | Sarthi et al. [2401.18059](https://arxiv.org/html/2401.18059) RAPTOR | Recursive summary tree vs SBERT/BM25/DPR flat, reader fixed at UnifiedQA-3B | **+0.5 to +4.4 pp** on QuALITY/QASPER/NarrativeQA — small but consistent. Clustering ablation: 56.6 vs 55.8 for a contiguous recency tree, i.e. **summaries are the win, clustering is not** | Multi-resolution nodes let a *short-context* reader do whole-document synthesis | non-LLM reader (UnifiedQA 3B) |
| 5 | Laitenberger et al. [2506.03989](https://arxiv.org/html/2506.03989) | Vanilla RAG implemented as an **exact ablation of RAPTOR** (generated summaries excluded). GPT-4o reader, long-context | Vanilla RAG "consistently outperforms RAPTOR across datasets and retrieval sizes." ∞Bench-10k 82.4 vs 86.0; QuALITY-8k 84.9 vs 85.9 — *secondary* [picosnews](https://www.picosnews.com/articles/raptor-agent-memory/), **UNVERIFIED exact** | Structure is **compensation for a weak reader**. Once the reader fits the document, the summaries are lossy overhead | LLM (GPT-4o) |
| 6 | Fang et al. [2611.05636](https://arxiv.org/html/2611.05636) | HaluMem-Medium cumulative representation, one reader: ground-truth points vs extracted memory vs raw dialogue | **63.7% > 57.6% > 54.2%** (structure **helps**). Mechanism is localized: the win is *entirely* Memory Boundary/abstention, **46.6 → 72.6**; on every other category extraction slightly **loses** to raw dialogue. LoCoMo port: raw dialogue 39.1 vs extracted text 46.4 | A clean extracted list makes "unknown" sayable; a raw transcript invites a hallucinated answer. This localizes compression's win (abstention) and its loss (fine detail) | LLM |
| 7 | Gautam & K.C., preprint 20 Aug 2026 [10.20944/preprints202608.1369.v1](https://www.preprints.org/frontend/manuscript/05ee2711cebcc1f5f3772edad42a993d/download_pub) | 7 strategies, one harness/synthesizer/judge: full context, truncation, running summary, append-only notes, latest-value fact slots, BM25, slots+BM25 | LoCoMo: BM25 **39.4 vs 30.6** full-context (p=0.09, n.s.). Fact slots = **weakest method on both benchmarks**; LME knowledge-update **37.5 (slots) vs 73.6 (BM25)**. Then an **extractor-size ablation**: 8B→70B slots **+29.2 pp** (23W/2L, p<1e-4) | **The writer, not the schema, is the bottleneck.** Structure alone contributes little when a cheap model writes it. And the stronger extractor costs 1.8× full context — the cheap-cascade premise itself fails | LLM (llama-3.1-8b writer, llama-4-scout-17b reader) |
| 8 | Li, Pine AI [2606.16707](https://arxiv.org/html/2606.16707) | Same harness, 4 retrieval architectures | Basic 3-tier **56.7** → append-only flat facts **75.7** (**+19.0**) → incremental code overwrite **65.7** (−10.0) → two-phase **78.0**. Channel ablation: −fact-vectors **−9.3 pp** (p=0.0008), −raw archive **−7.3 pp** (p=0.008). Aggregate queries: retrieval **6–43%** vs executable state **99%** | "Append-only, never discard" + a periodic typed checkpoint. Append-only alone captures most of the +19. Structure that *overwrites* annually destroys recall. Both channels are load-bearing — the archive preserves verbatim phrasing, the facts carry the long tail | LLM |
| 9 | Chhikara et al. [2504.19413](https://arxiv.org/html/2504.19413v1) Mem0 vs Mem0-g | Vector store → same store + entity graph. Same gpt-4o-mini, same judge | **66.88 → 68.44** (+1.56) for **2× tokens** (1,764→3,616) and 3× p50 latency (0.148→0.476 s). Gains concentrate: temporal +2.6, open-domain +2.8 | Graph helps *relational* questions only; per-token it loses | LLM |
| 10 | An, CogCanvas ablation [2601.00821v2](https://arxiv.org/html/2601.00821v2) | Remove components from one system on LoCoMo cat1–3 | Full **32.4** → −reranking **20.9** (−11.5) → −graph expansion **25.8** (−6.6) → graph only **14.3** | **Ranking > structure.** The largest single contributor is the reranker, not the graph | LLM |
| 11 | Midas [BENCHMARKS.md](https://github.com/vornicx/Midas/blob/main/BENCHMARKS.md) | Distilled facts *replacing* raw turns vs *augmenting* them vs raw turns. BEAM-100K, reader gpt-4.1-mini, judge gpt-4o | Raw **0.37** → distilled-replace **0.08** (−0.29) → distilled+keep_raw **0.32** | Distilling *to replace* is catastrophic: lossy summaries drop temporal sequence and changed values. Augmentation recovers the categories but adds noise | LLM |
| 12 | Bao et al. [2610.30755](https://arxiv.org/html/2610.30755) Raw-RAG | Naive dense+rerank over raw history vs agentic memory systems | Raw-RAG ranks **first in 6 of 7** benchmark–model settings, beating the strongest agentic system by **0.13–5.53 pp**. "Even complete access to transformed memory stores leaves an accuracy gap relative to raw evidence" | Higher evidence *coverage* offsets lower *utilization*. Transformed stores lose the relation/dependency paths needed to derive an answer | LLM |

**Reading of the table.** Six of twelve ablations are null or negative for structure. Of the positive ones, three (1, 6, 8) gain through *abstention* or *append-only fidelity*, one (4) gains only with a weak reader, one (9) gains +1.56 pp for 2× tokens, and one (8) gains by *not overwriting*. **No study reports a large positive delta from index topology alone at fixed reader.** The largest honest structural win in this set is +19 pp (row 8), and its content is "stop discarding turns", not "build a graph".

Every row's answerer is an LLM except row 4, which is UnifiedQA 3B — a small non-generative encoder-decoder, and the only case where structure's gain is systematically positive. That is the single most suggestive fact in this section: **the weaker the reader, the more the structure is worth.**

---

## 2. What the retrieved context actually contains

| System | What reaches the prompt | Tokens / question | Source |
|---|---|---|---|
| Supermemory | 19.6 memory entries (**1,724 tok**) + 10.4 raw chunks (**2,473 tok**) + 564 prompt/question = **4,760**; one hybrid search, 30 results, question unchanged | 4,760 (24% of a 20,082-token conversation) | [supermemory.ai/research/runs/locomo](https://supermemory.ai/research/runs/locomo/) |
| Honcho | not published in detail | ~9,600 | [supermemory.ai/research](https://supermemory.ai/research/) |
| Zep / Graphiti | bi-temporal graph episodes + entity/edge summaries | ~1,600 (vs 115,000 full-context); latency 2.58 s vs 28.9 s | [ar5iv 2501.13956](https://ar5iv.labs.arxiv.org/html/2501.13956) |
| Cognee | **20 passages + 20 entities + 20 facts**, 10 relationships per entity, from 6-turn windows with a dated header | not published in tokens | [cognee.ai/benchmarking-cognee-on-locomo](https://www.cognee.ai/benchmarking-cognee-on-locomo) §2.2, App. A.2 |
| Mem0 / Mem0-g | extracted facts only | 1,764 / 3,616 | [2504.19413](https://arxiv.org/html/2504.19413v1) |
| Proxiima | k verbatim turns, chronological | 2,274 (k=20) / 2,735 (k=26) / 4,546 (k=50) vs **40,620** full transcript | [2612.28614](https://arxiv.org/html/2612.28614v1) §5.1 |

**The structure claim of the top scorer is mostly "we also keep the chunks."** Supermemory at 93.0 spends 1,724 tokens on memories and **2,473 on verbatim chunks** — 52% of the payload is raw text. Cognee allocates a third of its retrieval slots to passages. This is the same "augment, don't replace" prescription the ablation in [2601.00821v5](https://arxiv.org/abs/2601.00821v5) derives: "Adding artifacts alongside chunks costs no detected accuracy, while substituting them forfeits the gap."

**Published serialization formats — these *are* the structural claim:**

- RENDER's deployed-surface templates (verbatim from [2608.23568](https://arxiv.org/html/2608.23568) §1): ChatGPT-style entry `"User lives in Denver (moved from Boston)"`; MemGPT-style record `user.city = "Denver"`; LangChain-style paragraph summary. Same fact, scores 24.6–48.8 pp apart.
- Cognee's window header: each 6-turn window "starts with a header naming the session, its date and time, and the two speakers, **so the date stays next to the events it dates**" ([cognee](https://www.cognee.ai/benchmarking-cognee-on-locomo) §3.1). That sentence is the entire temporal-structure argument in one line.
- Proxiima: "each conversation unit … is stored once as an append-only Fact with **zero LLM calls at ingest** … retrieved top-k Facts, presented in **chronological order**" ([2612.28614](https://arxiv.org/html/2612.28614v1) §1).
- MemGPT-style typed records are the *worst* deployed-style artifact measured (14.8–33.0%) and can induce 0% refusal. A JSON schema in the prompt is a liability, not a structure.

---

## 3. Failure analyses: where memory loses to full context and to humans

| Finding | Number | Source |
|---|---|---|
| Multi-hop evidence coverage, BM25 top-5 | **13%** of gold evidence turns; only **3%** of questions fully covered; **70%** have *none*. top-10 → 20% / 6% | [preprints 202608.1369](https://www.preprints.org/frontend/manuscript/05ee2711cebcc1f5f3772edad42a993d/download_pub) §6.3 |
| Why multi-hop fails (3 modes) | (i) lexical–semantic gap — abstract question, concrete evidence; (ii) **evidence fragmentation** — "pottery, camping, painting, swimming" needs 4 turns across sessions, a bounded top-k structurally cannot supply them; (iii) inference gap — answer implied, not stated | same |
| Retrieval is only worth it when it hits | complete evidence (n=1,133, 73.8%): **+15.98 / +18.18 pp** over full context; missed evidence (n=407): **−12.29 pp**, full context wins | [2612.28614](https://arxiv.org/html/2612.28614v1) §5.1 |
| Adversarial is a floor for everyone | raw dialogue 2.5 · extracted text 3.4 · MemOS 4.7 · SFT-in-weights 11.7 · VtR 73.1 | [2611.05636](https://arxiv.org/html/2611.05636) App. A.15 |
| Structure helps preferences, hurts single-session | Zep vs full-context (LME-S): single-session-preference **20.0 → 56.7**; single-session-assistant **94.6 → 80.4** | [ar5iv 2501.13956](https://ar5iv.labs.arxiv.org/html/2501.13956) T3 |
| Whole-conversation abilities cannot be reached by top-k | Midas on BEAM-10M: instruction-following **0.00**, event-ordering **0.02**, summarization **0.03** — "need *the whole conversation*, not the top-k turns" | [Midas BENCHMARKS](https://github.com/vornicx/Midas/blob/main/BENCHMARKS.md) |
| Open-domain needs parametric knowledge | Cognee **excluded** all 96 open-domain questions by design; the ones it attempted scored **52.1–55.2%** | [cognee](https://www.cognee.ai/benchmarking-cognee-on-locomo) §3.3, §4.1 |
| Per-category claims are underpowered | n ranges 96–841 (8.8×). Open-domain needs a **14–17 pp** gap to separate two systems; multi-hop 8–10 pp. 5 of 16 adjacent per-category comparisons are statistically indistinguishable | [locomo-audit](https://github.com/dial481/locomo-audit/blob/main/results-audit/STATISTICAL_VALIDITY.md) |
| The adversarial category is unscoreable as shipped | 444 of 446 adversarial questions have **no gold `answer` field** — only `adversarial_answer`. No published LoCoMo result evaluates them | [locomo-audit](https://github.com/dial481/locomo-audit) |
| 99 gold answers are wrong | by type: HALLUCINATION 33, TEMPORAL_ERROR 26, ATTRIBUTION_ERROR 24, AMBIGUOUS 13, INCOMPLETE 3. Open-domain has the highest error rate (9/96 = 9.4%) *and* the widest CIs | [locomo-audit](https://github.com/dial481/locomo-audit) |
| Artifact, not knowledge, causes failure | LoCoMo (200 q): every model **≤0.5%** when only witness addresses are visible; recovers to **32.0–97.0%** at P2 (value written into the body) | [2608.23568](https://arxiv.org/html/2608.23568) |

**Our own case, for comparison** (`repo:` [docs/PARTICIPANT_RECALL.md](PARTICIPANT_RECALL.md) line 30, 257): cat-3 open-domain is **0/13** and the *ORACLE* — gold occurs verbatim in one turn — is also **0/13**. There is no quote-only path for open-domain at all: the answer is not in the conversation. Cat-1 (multi-hop) needs a mean of **3.13** evidence turns per question vs cat-4 (single-hop) **1.07**. Note the id mapping is inverted from the common assumption: **1 = multi-hop, 2 = temporal, 3 = open-domain, 4 = single-hop, 5 = adversarial** — see [EXTERNAL_SOTA_2026.md](EXTERNAL_SOTA_2026.md) §7.3 and [locomo issue #6](https://github.com/snap-research/locomo/issues/6).

---

## 4. Temporal structure: what bi-temporality actually buys

Zep's model ([2501.13956](https://ar5iv.labs.arxiv.org/html/2501.13956) §2.1): timeline **T** = event time, timeline **T′** = transaction/ingest time, "T′ serves the traditional purpose of database auditing".

| Category (LME-S) | Full-context gpt-4o | Zep gpt-4o | Δ | Source |
|---|---|---|---|---|
| temporal-reasoning | **45.1** | **62.4** | +38.4% rel | [ar5iv T3](https://ar5iv.labs.arxiv.org/html/2501.13956) |
| temporal-reasoning (gpt-4o-mini) | 36.5 | 54.1 | +48.2% rel | same |
| multi-session | 44.3 | 57.9 | +30.7% rel | same |
| knowledge-update | 78.2 | 83.3 | +6.5% rel | same |
| single-session-assistant | **94.6** | **80.4** | **−15.0 rel** | same |
| overall | 60.2 | 71.2 | +18.3% rel | same |

**The 45.1 → 62.4 result replicates directionally, not in mechanism.** Independent groups all report the same temporal lift over full-context on the same benchmark: Supermemory **76.69** with `documentDate` + `eventDate` + `forgetAfter` TTL ([supermemory.research mirror](https://github.com/Lin-Guanguo/llm-memory-research/blob/main/supermemory.research.md)); Hindsight **82.0** with Gemini-3 / 81.2 with GPT-5 ([2512.12818](https://arxiv.org/html/2512.12818) §7.4); ByteRover **97.8** on LoCoMo temporal ([2604.01599](https://arxiv.org/html/2604.01599)). None of these isolates the two timelines from the rest of their stack, so this is corroboration of the *direction*, not a replication of the *claim*.

**Direct contradiction of the mechanism.** In a fixed-reader port of LoCoMo, raw full-context scores **7.2%** on temporal against **61.7%** for a store of extracted sentences that each carry a timestamp ([2611.05636](https://arxiv.org/html/2611.05636) App. A.15). A +54.5 pp temporal swing from a representation that has only *one* date per sentence and no second timeline. The cheapest explanation is not bi-temporality but **date resolution at write time**: relative expressions ("last year", "yesterday") converted to absolutes while the session date is still in context.

Cognee's own evidence for that reading: their additional experiment "annotates relative dates before ingestion" against the session date, and bundles it with prompt adaptation and a global context index — a single run, so "the result doesn't show what depth alone does" ([cognee](https://www.cognee.ai/benchmarking-cognee-on-locomo) §5, App. A.2). **UNVERIFIED** which of the three changes produced the movement.

**Ranking by recency vs by event time.** Recency is near-useless as a ranking signal: a recency window retrieves **0.01–0.05** of gold supporting turns on the full LongMemEval-S / LoCoMo sets, and **0.00 across every category** at BEAM's 1M–10M tiers ([Midas](https://github.com/vornicx/Midas/blob/main/BENCHMARKS.md)). Event time parsed from session timestamps (regex + relative-date math, no LLM) lifts LongMemEval temporal recall@k **0.86 → 0.95** (n=40) with fact recall moving 0.92 → 0.89 (inside n=13 noise). So the measurable gain from event time is real but lives at *retrieval*, not at *answering*.

**Not found.** No published head-to-head that holds reader, retriever, budget and judge fixed while swapping "bi-temporal store" for "turn timestamps only". **UNVERIFIED / absent.** Any claim that the second timeline is worth anything beyond the first is currently unsupported by an isolated experiment.

---

## 5. The non-LLM reader question

**Plainly: there is no published result on LoCoMo or LongMemEval where the answer composer is not a language model.** No rules engine, no template filler, no extractive span selector, no graph query language, scored end-to-end on either benchmark. The absence is the finding, and it has a consequence: **every Δ in §1 is a delta measured through an LLM's preferences**, so "structure helps" and "an LLM likes reading this rendering" are not separable in the current literature. RENDER demonstrates exactly this — the same facts, three surfaces, a 24.6–48.8 pp spread, and 0% vs 45.4–53.4% purely from artifact-triggered refusal ([2608.23568](https://arxiv.org/html/2608.23568)).

Closest artefacts, and why none of them closes the gap:

| Work | What is non-LLM | Score | Why it is not the thing | Source |
|---|---|---|---|---|
| Midas `--dumb-reader` | Deterministic **extractive composer**: picks the single retrieved turn with the most content-word overlap; verbatim hit = 1.0, else token-F1. Cannot combine turns or paraphrase | synthetic-v0 **1.00** vs baseline 0.38; conflicts-v1 **0.82** vs 0.49 | Only on *synthetic* and *conflicts* suites, not LoCoMo/LongMemEval. Its scope is single-turn answers by construction, so it cannot express multi-hop at all | [Midas](https://github.com/vornicx/Midas/blob/main/BENCHMARKS.md) |
| RENDER rule-based scorer | lowercase → strip punctuation → drop articles → token containment both directions → reject abstention tokens. The NL *surface* is rule-based extraction of supporting-fact sentences (no LLM in the loop) | — | A **judge** and a **renderer**, not a composer. The answering step is still nine LLMs | [2608.23568](https://arxiv.org/html/2608.23568) App. E |
| "Auditing Long-Term Memory Evaluation" | Every stage before the answer is **deterministic code**: hybrid retrieval, cross-encoder rerank, packet compiler, mechanical reasoning scaffolds; the LLM appears once, as a replaceable reader | 479 / 475 of 500 LME-S under an adapted GPT-4o rubric | The closest "structure does the work" evidence published. But the final step is still an LLM | [2609.38021](https://arxiv.org/html/2609.38021) |
| ProgMem (Findings AACL 2026) | "Programmatic belief-state memory", pattern-rule routing | Avg F1 29.47 → 25.73 without two-stage verification | The answerer is a 4B/14B **LLM**; "programmatic" describes the belief state, not the composer | [aclanthology 2026.findings-aacl.120](https://aclanthology.org/2026.findings-aacl.120.pdf) |
| RuleMem | "rule-based memory framework" inducing logical rules | +27.47 pp over baseline average on LoCoMo | `gpt-4o-mini` generates the answer; rules scaffold the prompt | [2609.03915](https://arxiv.org/pdf/2609.03915) |
| EdgeMem | **LLM-free construction and retrieval** via multi-anchor hypergraph; returns source evidence | LoCoMo **61.01** strict-judge vs 58.70 for the best reproduced system, same prompt | Reader is an LLM at temperature 0, 128 output tokens. Structure only; composer conventional | [2609.05553](https://arxiv.org/html/2609.05553v1) |
| MemPursuit / Raw-RAG | training-free selection rules | — | Selection is non-LLM; composition is not | [2610.15642](https://arxiv.org/html/2610.15642), [2610.30755](https://arxiv.org/html/2610.30755) |

The nearest non-LLM-reader datapoint in the whole literature is RAPTOR's UnifiedQA-3B controlled comparison (§1 row 4), where a 3B encoder-decoder with a summary tree gains **+0.5 to +4.4 pp**. That is the only measurement of "structure helps a fixed, weak, small reader", and it is the only one whose conclusion is not contaminated by a frontier model's rendering preferences.

---

## 6. What follows, stated as rules

1. **Report the reader tier next to any structure claim.** Midas states the arithmetic directly: public LongMemEval SOTA moves "~39% → ~83% from the memory system but ~83% → ~91% from *just a larger reader*" — most of the headline is the reader ([Midas methodology](https://github.com/vornicx/Midas/blob/main/BENCHMARKS.md)). A structure claim without a fixed reader is not a structure claim.
2. **Match the budget before crediting the index.** Proxiima's hierarchy "won" +2.28 pp at 26 slots vs 20 and tied exactly at 26 vs 26 ([2612.28614](https://arxiv.org/html/2612.28614v1) §5.3). Any hierarchical result that does not equalise slots is suspect.
3. **Keep the verbatim substrate; add structure beside it.** Three independent results converge: artifacts alongside chunks cost nothing, substituting them forfeits 15.9–22.0 pp ([2601.00821v5](https://arxiv.org/abs/2601.00821v5)); distilled-replace costs −0.29 judged accuracy while `keep_raw` recovers it ([Midas](https://github.com/vornicx/Midas/blob/main/BENCHMARKS.md)); removing the raw archive from UaC costs −7.3 pp (p=0.008) ([2606.16707](https://arxiv.org/html/2606.16707)).
4. **Structure buys abstention and dates; retrieval quality buys nothing.** The positive mechanism in every clean ablation is either "the reader can see that the store is empty" (46.6 → 72.6 at the Memory Boundary, [2611.05636](https://arxiv.org/html/2611.05636)) or "the date is written next to the event" ([cognee](https://www.cognee.ai/benchmarking-cognee-on-locomo) §3.1). If a proposed structure does not add one of those two, the literature predicts a null.
5. **The honest gap to measure is the non-LLM composer.** Nobody has published one on LoCoMo/LongMemEval. A deterministic composer scored on either benchmark — even at 40% — would be the first datapoint in that cell, and every published Δ in §1 would then have a reference point that is not "an LLM's taste in prompt formats".

---

### Scope caveats

Judge tolerance is the largest hidden variable on LoCoMo: Mem0's current judge accepts dates within 14 days while the legacy topical-match prompt used by Mem0/Zep/Supermemory accepts any answer naming the same period ([cognee](https://www.cognee.ai/benchmarking-cognee-on-locomo) §5). Question sets differ too: 1,986 all / 1,540 without adversarial / 1,762 with open-domain and 143 audited items dropped. A 5–10 point spread between two "LoCoMo scores" is routine and is not architecture. Metric labels, per-system, are in [EXTERNAL_SOTA_2026.md](EXTERNAL_SOTA_2026.md) §1.
