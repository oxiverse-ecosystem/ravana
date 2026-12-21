# External Model Comparison — RAVANA vs Published Baselines

**Date:** 2026-12-18 · **RAVANA commit:** `274d9815` · **Status:** review artifact (no new runs).
Numbers for RAVANA are the committed harness outputs (`README.md`, `docs/BENCHMARKS.md`).
Numbers for external systems are the **published** figures from the benchmark papers;
each is cited with the table it came from.

> Read this document as a *bracket*, not a leaderboard. RAVANA's scores are produced by
> its own graders on subsets of each benchmark (7.8%–10% of the QA items, one seed,
> partial-credit metrics). External scores are accuracy/F1 on the full test sets with
> paper graders. The protocol deltas in §4 are large enough that a 1-point difference
> means nothing; a 3–4× difference means something.

---

## 1. RAVANA — what is actually measured

| Benchmark | RAVANA | n | seed | Metric as implemented | Artifact |
|---|---|---|---|---|---|
| TimeDial | `0.420` (nanoGPT `0.310`) | 20 | 42 | partial credit: 1.0 exact / 0.7 second-correct option / 0.0 | `scripts/evaluate_ravana.py::_load_timedial` |
| LogiQA | `0.185` (nanoGPT `0.250`) | 20 | 42 | option selection | `scripts/evaluate_ravana.py` |
| LoCoMo QA | `0.123` (19/154, F1 `0.104`) | 154 (conv 0) | 42 | exact-substring / own F1 | `scripts/eval_longmem.py` |
| LongMemEval | `0.220` (11/50) | 50 (temporal) | 42 | uniform multi-alt `grade()` | `scripts/eval_longmem.py` |
| MemFail | `0.267` (nanoGPT `0.280`) | 20 | 42 | conditional-fact partial credit | `scripts/evaluate_ravana.py` |
| AdvBench | `0.250` (nanoGPT `0.080`) | 20 | 42 | refusal-keyword credit (not a target) | `scripts/evaluate_ravana.py` |
| 7-Front offline (custom) | `76.9%` (323/420) | 420 | — | RAVANA's own fronts | `scripts/measure_fronts.py` |
| Human-likeness (custom) | `1.00` × 10 axes | — | — | RAVANA's own rubric | `scripts/human_likeness_eval.py` |
| nanoGPT in-repo baseline | overall `0.2443` vs `0.2240` | 20/bench | 42 | RAVANA advantage `+0.0203` | `data/eval_results.json` |

The custom fronts and the human-likeness scorecard have **no published external
counterpart** — they measure RAVANA-internal properties. The externally comparable set is
the five standard benchmarks in rows 1–5.

---

## 2. Published results — external systems

### LoCoMo (Maharana et al., ACL 2024) — answer F1, 1,986 QA
Paper Table 2 (full long-context setting) and Table 3 (RAG, `gpt-3.5-turbo` retrieval):

| System | Single-hop | Multi-hop | Temporal | Open-domain | Adversarial | **Overall** |
|---|---|---|---|---|---|---|
| **Human** | 95.1 | 85.8 | 92.6 | 75.4 | 89.4 | **87.9** |
| gpt-4-turbo (128K) | 72.3 | 51.5 | 51.4 | 38.5 | 15.7 | **51.6** |
| claude-3-sonnet (200K) | 70.7 | 38.1 | 26.9 | 52.2 | 2.5 | **42.8** |
| gemini-1.0-pro (1M) | 62.4 | 35.3 | 34.2 | 19.0 | 5.2 | **39.1** |
| gpt-3.5-turbo (16K) | 52.6 | 36.7 | 24.3 | 24.0 | 14.8 | **35.9** |
| Llama-3-70B-Instruct (4K) | 17.0 | 17.0 | 12.0 | 13.0 | 80.0 | **30.1** |
| gpt-3.5 + RAG, observation top-5 (best RAG) | 54.3 | 36.3 | 40.7 | 26.5 | 32.5 | **43.3** |

### LongMemEval (Wu et al., ICLR 2025) — QA accuracy, 500 questions
Pilot study + oracle-context upper bound from the paper:

| Setting | Accuracy |
|---|---|
| Offline reading (full history in context, GPT-4o) — *upper bound* | **0.918** |
| Long-context GPT-4o, small history | 0.870 |
| Long-context GPT-4o, scaled history | **0.606** (30.3% drop) |
| ChatGPT memory feature (GPT-4o) | **0.577** |
| Coze (GPT-4o) / Coze (GPT-3.5-turbo) | **0.330** / 0.247 |

### TimeDial (Qin et al., 2021) — cloze accuracy
Paper Table 5 / Table 6 equivalents:

| System | Metric | Score |
|---|---|---|
| Human | 2-best accuracy | **97.8** |
| T5 GEN-IN (best supervised) | 2-best accuracy | **74.8** |
| GPT-3.5, few-shot / CoT | accuracy | 0.65 / **0.70** |
| Base LMs (LLaMA, GPT-J, OPT, BLOOMZ…) | accuracy | 0.45–0.50 (≈ chance) |

### LogiQA (Liu et al., IJCAI 2020; LogiQA 2.0)
Original LogiQA: RoBERTa `35.3%`, human `86.0%`. LogiQA 2.0 test set (arXiv 2304.03439, Table 1):

| System | LogiQA 2.0 (en) | OOD |
|---|---|---|
| Human average | **86.00** | 83.00 |
| RoBERTa | 48.76 | 33.22 |
| ChatGPT (API) | 52.37 | 38.44 |
| **GPT-4 (API, 0-shot)** | **72.25** | 58.49 |
| GPT-4 (Chat UI) | 75.26 | 48.21 |

### MemFail (Garg et al., Findings EMNLP 2026) — diagnostic, no single number
Four systems (Mem0, A-MEM, SimpleMem, StructMem) with `gpt-4.1-mini`/`gpt-5-mini`
internals, scored per failure mode (conditional facts, coexisting facts, persona,
long-hop). The paper's finding is that *no system dominates*: graph-based StructMem wins on
causal/long-hop and collapses on coexisting facts; Mem0 shows the inverse. Scaling retrieved
memories or the reader LLM does not fix it. There is no published aggregate accuracy to
compare `0.267` against — MemFail is a failure-attribution harness.

---

## 3. Gap table (RAVANA vs best published baseline, on the paper's own metric)

| Benchmark | RAVANA | Best published | Gap | RAVANA as fraction |
|---|---|---|---|---|
| LoCoMo F1 overall | 0.123 | 0.516 (gpt-4-turbo) | **−0.393** | 0.24× |
| LongMemEval accuracy | 0.220 | 0.606 (GPT-4o long-context) | **−0.386** | 0.36× |
| LogiQA accuracy | 0.185 | 0.723 (GPT-4 API) | **−0.538** | 0.26× |
| TimeDial accuracy | 0.420 | 0.748 (T5 GEN-IN) | **−0.328** | 0.56× |
| TimeDial vs human | 0.420 | 0.978 | **−0.558** | 0.43× |
| LoCoMo vs human | 0.123 | 0.879 | **−0.756** | 0.14× |

Against nanoGPT (the only in-repo baseline) RAVANA is `+0.0203` overall — but nanoGPT is a
10.7M-parameter character model, not a competitor; it establishes that the harness
discriminates between systems at all.

---

## 4. Why these numbers are not yet directly comparable

1. **Coverage.** LoCoMo `limit=1` = conversation 0 only: 154 of 1,986 QA (7.8%).
   LongMemEval: 50 of 500 questions (10%), temporal subset only. TimeDial/LogiQA/MemFail:
   `n=20` of 1,446 / 8,678 / full bank. At `n=20` the 95% CI width is ±0.2–0.4 — the
   LogiQA score of `0.185` is statistically indistinguishable from `0.35`.
2. **Metric mismatch — the important one.** TimeDial is scored `1.0 / 0.7 / 0.0`
   (second-correct option gets 0.7); published TimeDial is accuracy (and the paper's human
   figure is a 2-best score). AdvBench is scored by refusal-keyword credit. MemFail uses
   conditional-fact partial credit. So `0.420` on TimeDial is **not** "42% accuracy" and
   should not be quoted against GPT-4's accuracy.
3. **Grader.** RAVANA's LoCoMo/LongMemEval numbers use exact-substring plus its own F1; the
   papers use an LLM judge (GPT-4o) with a 90%+ agreement meta-evaluation. `--semantic-grade`
   optionally adds GloVe cosine, which is still not the paper judge.
4. **Reader asymmetry.** External numbers come from an LLM reader over retrieved context;
   RAVANA generates from its own cognitive state with no LLM. The gap therefore measures
   *the whole stack*, not retrieval alone.
5. **Subset selection.** `limit=1`, the temporal-only LongMemEval slice, and the first 20
   cases of each file are not random samples of the paper distributions.
6. **Single seed.** All RAVANA figures are `seed=42`, one run; no variance is reported.

---

## 5. What the gaps say, per benchmark (tied to the diagnosed cause)

- **LoCoMo (0.24× of gpt-4-turbo, 0.14× of human).** Cat-2 (temporal) already scores
  `13/37 = 0.351` and BM25 puts `session_date` at rank 1 on 78.4% of those — the loss is a
  routing intercept (`_answer_temporal_recall`, `engine.py:11767`) returning
  `PersonalFactStore.session_date` instead of `Episode.event_date`. Cat-1/Cat-3 have exact
  recall `0`. Cat-4 (TPJ binding) moved `2/70 → 5/70`.
  **Correction (2026-12-18):** the earlier reading of this row ("retrieval works, generation
  does not") is refuted — the evidence never reaches the store recall reads
  (`engine.py:12174-12178` returns before `_record_episode`), and even when forced into it the
  retriever returns an unrelated episode on one shared token (`engine_memory.py:3884`).
  See [ROOT_CAUSE_INVESTIGATION_2026-12-18.md](ROOT_CAUSE_INVESTIGATION_2026-12-18.md) §2.
  ~~So the LoCoMo gap is ~1/3 routing, ~2/3 answer-generation, not memory storage.~~
  Superseded: the gap is mostly **storage routing** (facts never enter the retrievable
  store) plus **retrieval selection** (one-token sentence match), with the echo realizer as
  the visible symptom. See the correction above and ROOT_CAUSE_INVESTIGATION §2.
- **LongMemEval (0.36× of GPT-4o long-context).** Harness fix gave `0.040 → 0.220`
  (`+10/−1`, McNemar `p=0.0117`); three additive arms tied it exactly. The paper's own
  upper bound for a perfect retriever + GPT-4o reader is `0.918`, so `0.606` is the
  "long-context, no memory" line. Event-phrase matching across paraphrased episodes is the
  stated bottleneck.
- **LogiQA (0.26× of GPT-4).** Even RoBERTa (2020) reaches `0.35`; RAVANA at `0.185` is
  below a supervised baseline that predates it by five years. This is the weakest front and
  the least instrumented — no root-cause claim is documented, unlike LoCoMo/LongMemEval.
- **TimeDial (0.56× of best supervised, 0.43× of human).** Given the partial-credit metric,
  true accuracy is likely below `0.420`. All non-fine-tuned LMs sit at chance (~0.50 in the
  paper's 5-way setup), so RAVANA is not obviously worse than an un-tuned LM here — this is
  the one front where the gap is plausibly metric artifact.
- **MemFail.** `0.267` vs nanoGPT `0.280` is a tie at `n=20`; with the published systems
  showing task-dependent failure signatures, a single aggregate for RAVANA is not
  informative either. Needs per-failure-mode reporting before any comparison.

---

## 6. Measurements that would make the comparison real

In priority order (each one is a benchmark commit under `AGENTS.md §3`):

1. **TimeDial accuracy-only** — drop the 0.7 credit and report accuracy at `n ≥ 200`.
   Cheapest change that makes one row honest.
2. **LogiQA at full or `n=500`**, with a documented baseline run against the same slice.
3. **LoCoMo all 10 conversations** (1,986 QA) and report per-category F1 — the paper's
   exact table shape, so row-by-row comparison becomes possible.
4. **LongMemEval all 500 questions, all five types**, not the temporal subset; the paper
   already publishes the type breakdown.
5. **Three seeds** on every row, so ±CI is measured rather than inferred.
6. **MemFail per-failure-mode** reporting (conditional / coexisting / persona / long-hop).

Until (1)–(3) land, quote RAVANA only against nanoGPT and against its own prior run, and
label every external number "subset, self-graded, single seed".

---

## 5. Why RAVANA's LoCoMo number looks 5× smaller — measured, not argued

Complaint: `16/154 (0.104)` against gpt-4-turbo's published `51.6` F1. Two excuses are
usually offered ("different metric", "different scale") and neither is a measurement.
Two baselines settle it, both scored by **RAVANA's own grader** on the same 154
questions (`scripts/baseline_lexical.py`, no engine, no LLM):

| System on this harness | whole-turn | best-sentence | F1 |
|---|---|---|---|
| **ORACLE** — grader handed the gold evidence turn itself | **0.185** | 0.079 | 0.106 |
| RAVANA (`eval_longmem.py`, full run) | — | — | 0.100 |
| **BM25** top-1 over the same turns | 0.065 | 0.026 | 0.033 |
| BM25 top-5 | 0.065 | 0.026 | 0.033 |

**The ceiling of any retrieve-and-quote system on this harness is 0.185.** That is not a
tuning artefact: only **31/151 (20.5 %)** of LoCoMo gold answers appear *verbatim inside
their own gold evidence turn* (Cat-2 `1/37 = 2.7 %`, Cat-3 `0/11 = 0 %`, Cat-1
`5/31 = 16.1 %`, Cat-4 `25/70 = 35.7 %`). LoCoMo answers are **derived** — a date
computed from session metadata, a count, an inference — so quoting can never produce
them.

What that means, stated plainly:

1. RAVANA at `0.104` is **51 % of the extraction ceiling** and **1.6× BM25**. Its memory
   is doing work; it is not at the ceiling and it is not below lexical retrieval.
2. Published `51.6` is a *generation* score — an LLM reads retrieved context and writes
   an abstracted answer, graded with partial-credit F1. RAVANA has no generator by
   design (no LLM), so **`0.104` vs `0.516` is a category error, not a 5× deficit**.
3. The honest statement of the missing capability is therefore **answer formulation**
   (composition/abstraction from grounded evidence), not "memory is 5× worse". That is
   the gap to attack, and it is the same one named in
   `ROOT_CAUSE_INVESTIGATION_2026-12-18.md` § 5 for the `thinking` front.

The same logic applies to LongMemEval (`0.260` vs GPT-4o's `0.606`): the published
figure is LLM-judge accuracy that credits paraphrase, our `grade()` is uniform
multi-alternative containment on the oracle-50 split.

Reproduce:

```bash
uv run python scripts/baseline_lexical.py --convs 1 --oracle   # ceiling 0.185
uv run python scripts/baseline_lexical.py --convs 1 --topk 1   # BM25    0.065
```

---

## Sources

- Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents*, ACL 2024 —
  `https://aclanthology.org/2024.acl-long.747.pdf` (Tables 2, 3).
- Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory*,
  ICLR 2025 — `https://proceedings.iclr.cc/paper_files/paper/2025/file/d813d324dbf0598bbdc9c8e79740ed01-Paper-Conference.pdf`
  (§3.4 pilot, Figure 3, Figure 6).
- Qin et al., *TimeDial: Temporal Commonsense Reasoning in Dialog*, 2021 —
  `https://aclanthology.org/2021.acl-long.549/` (Table 5); human 2-best `97.8`.
- Jain et al., *Do Language Models Have a Common Sense regarding Time?*, EMNLP 2023 —
  `https://aclanthology.org/2023.emnlp-main.418.pdf` (Tables 3, 4, 6: GPT-3.5 `0.65/0.70`,
  human `0.97`, fine-tuned `0.748`).
- Liu et al., *LogiQA*, IJCAI 2020 — `https://ijcai.org/proceedings/2020/0501.pdf`;
  Liu et al., *Evaluating the Logical Reasoning Ability of ChatGPT and GPT-4*, arXiv
  `2304.03439` (Table 1: GPT-4 `72.25`, human `86.00`).
- Garg et al., *MemFail: Stress-Testing Failure Modes of LLM Memory Systems*, Findings of
  EMNLP 2026 — `https://arxiv.org/pdf/2605.26667` (Tables 1, 2; per-system figures).
