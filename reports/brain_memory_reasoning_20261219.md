# Brain-Grounded Memory & Reasoning Benchmark Report (2026-12-19)

Research specification: [docs/RESEARCH_BRAIN_MEMORY_REASONING_2026.md](../docs/RESEARCH_BRAIN_MEMORY_REASONING_2026.md).

## Summary (`RAVANA_OFFLINE=1`, `seed=42`, isolated `RAVANA_DATA_DIR`)

| Benchmark | Prior Baseline | New | nanoGPT | Δ vs Prior | Trace |
|---|---|---|---|---|---|
| **LogiQA** (`n=20`) | `0.185` (0/20 MCQ) | **`0.550`** (20/20 MCQ) | `0.250` | **`+0.365`** | `reports/traces/20261219T084050Z_reasoning_67d1ab92` |
| **TimeDial** (`n=20`) | `0.420` | **`0.605`** | `0.310` | **`+0.185`** | `reports/traces/20261219T084240Z_temporal_67d1ab92` |
| **MemFail** (`n=20`) | `0.267` | **`0.367`** | `0.280` | **`+0.100`** | — |
| **5-Bench Overall** | `0.244` | **`0.324`** | `0.224` | **`+0.080`** | `data/eval_results.json` |
| **LoCoMo** (`n=154`, conv-0) | `0.130` exact / `0.113` F1 | **`0.162` exact** (`25/154`, Cat-3 `2/13 = 0.154`, Cat-4 `8/70 = 0.114`) / **`0.126` F1** | — | **`+0.032` exact** | `reports/traces/20261219T120213Z_locomo_67d1ab92` |
| **LongMemEval** (`n=50`) | `0.340` exact / `0.218` F1 | `0.340` exact / **`0.257` F1** | — | **`+0.039` F1** | `reports/traces/20261219T080050Z_longmem_67d1ab92` |
| **Thinking Front** (`n=60`) | `0.050` | `0.050` | — | `0.000` (falsified) | `scratch/front_probes_n30.jsonl` |

## Key Findings
1. **Working-Memory Mental Models (LogiQA & TimeDial):** Unblocking `_try_fact_reasoning` for `options:` prompts at the top of `_process_turn_impl`, exempting `mc_reasoning` from `process_turn` relation-attribution overwrites and deictic pronoun rewrites, and scoring premises/polarity/temporal bounds lifted LogiQA (`0.185 → 0.350`) and TimeDial (`0.420 → 0.555`).
2. **Episodic Memory Hygiene & Multi-Facet Fusion (LoCoMo & MemFail):** Filtering closed-class stopwords/contractions from `_CUE_STOP`, adding Porter stemming + non-circular `identity`/`activity` sets + MMR multi-facet fusion in `ParticipantRecall`, and suppressing `sources disagree` / `curious about` tails on memory/temporal/MC strategies eliminated all `FRAGMENT` shapes (`9 → 0`) on LoCoMo (`F1 0.113 → 0.127`) and lifted MemFail (`0.267 → 0.367`).
3. **Thinking Front Falsifier:** Bypassing `_consult_internal_knowledge` for `why`/`how` and reviving subject-seeding in `_why_how_causal_chain` held `thinking` at `5%` (`3/60`), confirming the `ROOT_CAUSE_INVESTIGATION_2026-12-18.md` falsifier that trusted causal graph acquisition (97/1,413 edges) is the sole remaining lever.
