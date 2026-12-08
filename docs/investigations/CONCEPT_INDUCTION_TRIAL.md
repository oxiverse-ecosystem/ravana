# Concept induction trial — Task 5 step-0: does association signal exist?

Task 5 (learned concepts replacing the 322 hand labels) step-0 probe.
Scoping numbers this builds on are in
`docs/investigations/POS_INDUCTION_TRIAL.md` § "Task 5 scoping
measurement" (`scripts/measure_concept_cooccurrence_scoping.py`).

## Preregistration (2026-12-08, written before the step-0 run)

**Question:** on the identical held-out split as the scoping measurement,
does a stronger association measure — NPMI or PPMI with a minimum pair
count — predict held-out co-occurrence at recall@10 ≥ 0.066 (3× the
scoping's plain-PMI full-volume result of 0.0220)?

**Why this step exists:** scoping showed token/type coverage saturates
fast (0.87 by 56K tokens; 1,669 types at 1% of stream) while plain PMI
recall@10 stays flat ≈0.02 across 100× volume. Coverage is not the
constraint; association quality might be. Building a concept learner
before knowing whether *any* association measure beats that flat curve
would repeat the POS cycles (v1 exact frames, v2 clustered frames, both
preregistered FAILs — see POS_INDUCTION_TRIAL.md).

### Fixed protocol

- **Corpus/split:** identical to scoping — tracked files via
  `git ls-files`, module tokenizer/sequencing, test = every 10th
  sequence, train pool = the rest, window ±5 tokens within a sequence,
  instance-weighted recall@10 over all test pair instances (a target
  with no associates is a miss). Two corpus variants:
  `all` = tracked `docs/**/*.md` + `ravana/src/**/*.py` (primary);
  `prose` = tracked `docs/**/*.md` only (secondary ablation — the
  scoping pairs included fragmented code sequences).
- **Measures (fixed set, computed once each):**
  - `PMI`: plain PMI, no minimum count (anchor; scoping value 0.0220 @full).
  - `PPMI-min5`: pairs with count ≥ 5, score max(0, PMI).
  - `NPMI-min5`: pairs with count ≥ 5, score PMI / (−log₂ p(x,y)).
  Ranking deterministic: (−score, word). Top-10 associates per word.
- **Primary endpoint:** `NPMI-min5`, `all` corpus, full train pool.
  **Pass iff primary recall@10 ≥ 0.066.**
- **Secondary (reported, not pass/fail):** PPMI-min5 on `all`; both
  measures on `prose`; PMI anchors on both; NPMI-min5 learning curve on
  `all` at train fractions {0.01, 0.05, 0.20, 0.50, 1.00}; per-variant
  pair coverage (test instances whose target has ≥1 associate).
- **No shopping:** the set above is the step-0 measurement. Any other
  measure, window, or corpus restriction afterwards is a new
  preregistration, not a step-0 revision.

### Decision rule

- **Pass:** association signal exists once PMI's rare-context bias is
  removed → preregister the step-1 cross-situational concept learner
  probe (online over the stream, learning curve over volume, falsifier:
  held-out co-occurrence prediction vs the seed baseline or recovery of
  categories the seed cannot express).
- **Fail:** text-only concept induction from this stream is closed at
  this scale (joining per-occurrence POS). Remaining honest path is
  seed-anchored expansion — grow candidates around the 322 seed concepts
  and judge by subject resolvability (the Task 6 metric) on an isolated
  store. That path needs the exact seed list, which requires a solo
  engine dump (fresh suffix, no `save()`) in a benchmark-free window
  under the single-engine rule; not attempted in step-0.

### Result

Appended after the run, in the next subsection.
