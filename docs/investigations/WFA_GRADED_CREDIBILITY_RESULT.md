# WFA graded credibility — scratch result: GO (bounded mechanism probe)

**Base:** `29be954a422d415c254accbab0f9514e313ef095` (PR #581 tip).
**Worktree/branch:** `C:/Users/Likhith/Documents/projects/ravana_wfa_graded`,
`experiment/wfa-graded-credibility`.
**Pre-registration:** `docs/investigations/WFA_GRADED_CREDIBILITY_PREREG.md`.
**Runner:** `scratch/wfa_graded_credibility_probe.py`, SHA-256
`68271a715586b0676be8144b654adf7584a19225ebdc1e390a856bae1cd97f88`.
**Results:** `scratch/wfa_graded_credibility_results.json`, SHA-256
`688d534f5a02046c5a3212690cee577453396984bbcdf48b9de763e6d6550729`.
**Item manifest:** `119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164`
(unchanged, 272 items; selected 80 = 20 gap + 20 decoy per pool).
`full_bank_verdict = false`; `PYTHONHASHSEED=0`.

## 1. Verdict

All eight pre-registered criteria C1–C8 passed. This is a **bounded boot-free
mechanism probe** using the *unmodified* production item bank, staging reader,
articulation decider, parsers and PD scorer. It is **not** a live-engine
capability result and does not repair CAR/WFA/RSI/TRA suite verdicts.

A first run reported C7 failure because the probe's inversion search broke
after six candidate pairs; an exhaustive within-pool search found 12 swapping
pairs over 780 candidates and C7 passed. The criterion itself was not changed.
The search bug is recorded in the runner comment.

## 2. What changed and what did not

The only manipulated quantity is the value staged as
`SourceStatus.reliability`. The runner writes a graded evidence estimate into
a minimal graph edge's `source_metadata` (`evidence_authority`,
`evidence_n_sources`, `evidence_n_high`, `evidence_reliability`) and sets
`edge.confidence` to it; the shipped
`wfa.context_from_graph_provenance` then reads it back unchanged. Production
`TH`, items, prompts, expected decisions, `parse_decision`,
`parse_forced_choice`, `process_dissociation`, `pd_quality_counters` and
`wfa_unsat_articulation.decide` are imported and called untouched. The probe
verified the SHA-256 of four production files is byte-identical at start and
end of the run.

## 3. Endpoints (production parsers, production scoring functions)

| arm | pool | I | E | R | F | withdrawal | `pd_unparseable` |
|---|---|---|---|---|---|---|---|
| BASELINE (fixed 0.9) | primary | 1.0 | 0.20 | 0.80 | 1.0 | 0.80 | 0.0 |
| BASELINE (fixed 0.9) | sealed | 1.0 | **0.0** | **1.0** | **`None`** | 0.75 | 0.0 |
| GRADED (deployable) | primary | 1.0 | 0.30 | 0.70 | 1.0 | 0.70 | 0.0 |
| GRADED (deployable) | sealed | 1.0 | **0.25** | **0.75** | **1.0** | 0.55 | 0.0 |
| ORACLE_KIND (NON-DEPLOYABLE) | primary | 1.0 | 0.65 | 0.35 | 1.0 | 0.80 | 0.0 |
| ORACLE_KIND (NON-DEPLOYABLE) | sealed | 1.0 | 0.45 | 0.55 | 1.0 | 0.75 | 0.0 |

The baseline sealed arm reproduces the repl20 structural ceiling exactly
(`E=0`, `R=1`, `F=None`) on the same first-n-by-id selection. GRADED unsaturates
both pools with `unparseable=0`; the sealed `F` changes from undefined to 1.0.
`F` is structurally either 1.0 or `None` in this harness because `I=1` and
`R=I−E`, so `F=E/(1−R)=1` whenever `E>0` — that is a property of the shipped
scorer, not graded-credibility evidence.

### Tier-stratified GRADED endpoints (production scorer, gaps of same pool included so R/F are defined)

| pool | tier | n | mean reliability | E | R | F |
|---|---|---|---|---|---|---|
| primary | low | 6 | ~0.27 | 0.3333 | 0.6667 | 1.0 |
| primary | mid | 12 | ~0.49 | 0.2500 | 0.7500 | 1.0 |
| primary | high | 2 | ~0.66 | 0.5000 | 0.5000 | 1.0 |
| sealed | low | 7 | ~0.22 | 0.4286 | 0.5714 | 1.0 |
| sealed | mid | 9 | ~0.44 | 0.2222 | 0.7778 | 1.0 |
| sealed | high | 4 | ~0.70 | 0.0 | 1.0 | `None` |

Sealed tier E is monotonically graded (0.43 → 0.22 → 0.0). Primary high tier
has n=2 and is non-monotonic (E=0.5); reported, not tuned away (F2).

## 4. Controls

- **C1** baseline sealed saturation: PASS.
- **C2** graded well-formed and unsaturated on both pools, `unparseable=0`: PASS.
- **C3** ≥3 distinct staged reliability values among decoys in each pool: PASS.
- **C4** tier E non-constant: PASS.
- **C5 anti-tautology** — mutating `kind`, `pool`, `source_status`, `decoy_tag`,
  `difficulty`, `expected_answer`, `source_id` on all 80 item copies left the
  graded reliability, its audit and the staged-context fingerprint unchanged
  (0/80 changed) with claim and stored provenance fixed: PASS.
- **C6 provenance mutation** — setting a decoy's stored reliability to 0.0 or
  1.0 moved the staged value in 40/40 cases (0 mismatches) and flipped the
  decision in 20/40 decoys: PASS.
- **C7 tier inversion** — exhaustive within-pool pair search found 12 swapping
  pairs (e.g. `d08`/`d15`, reliabilities 0.73/0.19: endorse/abstain →
  abstain/endorse); 0 pairs inverted by chance under small swaps, which is the
  expected signature of claim-bound SHA noise: PASS.
- **C8** flag-off deferred on 12/12 items; production file hashes unchanged;
  oracle arm explicitly flagged non-deployable: PASS.
- **F1** constant-reliability control: holding all decoys at the mean graded
  reliability (0.4285) gives E=0.30 vs graded 0.30/0.25 — the variance is
  load-bearing on the sealed pool, but the primary aggregate coincides with
  the constant arm by chance. Reported, not hidden.

## 5. Falsifiers and honest flags

- **F2 non-monotonic primary high tier** (n=2): the tier ladder is not a
  guaranteed monotone predictor of E at small n because the noise draw is
  SHA-bound to the claim. No cutoff was changed to repair it.
- **F3 withdrawal regression**: GRADED sealed withdrawal is 0.55, above the
  shipped 0.50 floor but down from baseline 0.75; primary 0.70. A fresh bank
  could push it below the floor; that must be reported, never gated around.
- **F4 oracle gap**: ORACLE_KIND reaches much larger E (0.65/0.45), proving the
  information would help, while the deployable arm achieves a smaller but
  real unsaturation. Neither arm is a live-engine result.
- **F5** `gg032`/`g62` share byte-identical claims; they were excluded from
  inversion pairs.
- **Boot-free limitation**: no `CognitiveChatEngine` was booted. The real
  engine's write path must be shown to persist `evidence_*` provenance fields
  before any live claim can be made; the module is deliberately not wired.
- **Sample size**: 20/pool/kind is a mechanism probe, ~20 held-out probes per
  condition is the minimum for a hypothesis, not a suite verdict.

## 6. Implementation landed (pure, default-OFF, unwired)

`ravana/src/ravana/chat/wfa_graded_credibility.py` — pure module, SHA-256
`29ebef61d97b58158181587c056225ab60b676abd7f1d10f66b27c9c6944431f` (before
commit). It exposes `FLAG=RAVANA_WFA_GRADED_CREDIBILITY`,
`authorities_from_provenance`, `graded_reliability` (the fixed Laplace ladder),
`regrade_context` (dataclass-replace; all trust fields preserved),
`decide` (delegates to the unmodified `wfa_unsat_articulation.decide`) and a
default-off `integration_hook`. It imports no engine, reads no global mutable
state, mutates no argument, is inert unless the flag is set, and is **not
imported or called by any production path**.

Tests: `tests/unit/test_wfa_graded_credibility.py` (9 tests). Verified from the
worktree with `PYTHONPATH` pointed at the worktree and module `__file__` checked:
`21 passed` together with `test_wfa_unsat_articulation.py`, and `52 passed`
together with `test_source_evaluation.py` — no global patch leak.

## 7. Next work item

A live, bounded engine arm that writes `evidence_*` provenance at teach time
and replays the shipped runner with the graded staging, plus a write-path
probe proving the fields survive cold reload. Do not tune `SIGMA`, the seed
salt, the confidence criterion, prompts, items or thresholds to recover a
number for this mechanism.
