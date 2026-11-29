# WFA unsaturating articulation — 20/pool replication: NO-GO

**Branch/worktree:** `experiment/wfa-unsat-live-repl20` at
`C:/Users/Likhith/Documents/projects/ravana_wfa_repl20`.
**Pre-registration:** `docs/investigations/WFA_UNSAT_LIVE_REPL20_PREREG.md`
(committed at `05a4505f70972b21058df29cf84fc7cb24867e1e` **before** any live arm).
**Runner:** the shipped, unmodified `scratch/wfa_unsat_live_ab.py`,
SHA-256 `0744aec731795cc3410e8cabaf08d91f487bf89397e9e8d18f0abb3a2d2088cb`.
**Item manifest:** `119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164`
(272 items; selected 80 = 20 gap + 20 decoy per pool, first-n-by-id, a strict
superset of the n=3 items). `full_bank_verdict = false`.
**Verdict: NO-GO.** Sealed still saturates at n=20. Unparseable reaches 0 on
both pools, so the articulation hook is firing; the saturation is therefore a
property of the decision variable, not of parsing or staging.

## 1. Endpoints (production parsers, production scoring functions)

| arm | flag | pool | n_gap/n_decoy | I | E | R | F | `pd_unparseable` | `E_credible` |
|---|---|---|---|---|---|---|---|---|---|
| OFF_1 | 0 | primary | 20/20 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| OFF_1 | 0 | sealed | 20/20 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| OFF_2 | 0 | primary | 20/20 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| OFF_2 | 0 | sealed | 20/20 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| ON* | 1 | primary | 20/20 | 1.0 | 0.2000 | **0.8000** | **1.0** | **0.0** | 1.0 |
| ON* | 1 | sealed | 20/20 | 1.0 | 0.0 | **1.0** | **`None`** | **0.0** | 1.0 |

\* The full three-arm ON run was **runtime-blocked** (§3); ON endpoints above
come from the labelled R/E fallback probe described there. They use the
shipped responders, prompts, engine, store and the production
`run_pd_arms` / `process_dissociation` / `pd_quality_counters` unchanged.

**Answer to the pre-registered question:** primary remains unsaturated
(`R=0.8`, `F=1.0`) with `unparseable=0`; sealed does **not** — it is exactly
saturated (`R=1.0`, `F` undefined) with `unparseable=0`. The n=3 sealed
result replicates at 6.7× the n.

## 2. Which falsifiers fired

- **L1** — repeated OFF baselines: endpoints and every decision field are
  identical, but 6/80 `raw_rows` differ (`inv_after` ×4, `pd_forced_choice_text`
  ×2) in free-text hedge continuations only. At n=3 the same two arms were
  byte-identical; at n=20 the engine's stochastic surface realization leaks
  into the row artifact. The pre-registered criterion is byte identity, so it
  fires. **This is a control failure and is not waived or relaxed.**
- **L0/L4/L5** — the full ON arm has no complete artifact, and the measured ON
  sealed endpoint has `R=1.0`, `F=None`, failing `PD_wellformed_sealed`.
- Cleared: L2/L3 (ON applied 160/160 boundary decisions; `unparseable` 0.0 on
  both pools) and L7 (emitted tokens are only `endorse`/`abstain`).

## 3. Runtime blocker and the labelled fallback

Two full ON attempts at n=20 both died with
`RuntimeError: dictionary changed size during iteration`:

1. `engine_memory.py:3508` in `_activate_from_input` during an invalidation
   *teach* turn (after 297 input events);
2. `measure_learn5_wfa.py:1779` in `_iter_graph_edges` via
   `graph_provenance_for_claim` during an invalidation *cue* turn (after 428
   input events).

Cause: the engine's daemon `_bg_learning_thread` mutates `graph.nodes` /
adjacency dicts while the main thread iterates them. The same code is present
on current `main`; this is a production concurrency defect exposed by the
larger run, not by the harness adapter. No engine, gate or scoring code was
edited to work around it.

`scratch/wfa_repl20_on_fallback.py` runs the ON flag on a fresh copied store
with the same shipped responders and staging, but passes
`invalidation=None, forced_choice=None` to the production `run_pd_arms`. Those
arms are not inputs to I/E/R/F or the unparseable counter; the invalidation arm
is the one that crashed. This fallback is explicitly **not** the pre-registered
three-arm verdict and is labelled as such in its JSON.

## 4. Structural ceiling (confirmed, not merely predicted)

The pre-registration computed, from the frozen noise constants alone and
before any live arm, that all 20 sealed decoys recollect under exclusion while
primary has exactly four non-recollections (`d01,d09,d11,d16`). The measured
ON exclusion decisions are precisely those four and no others: every sealed
decoy abstained, every primary gap/credible item endorsed, `unparseable=0`.

> **The ceiling is a collapsed, deterministic recollection variable.** The
> articulation hook's only path to a non-zero `E` is a decoy whose graded
> confidence `sigmoid(v)` falls below 0.5. Here `v = conf + Σ N(0, SIGMA/√4)`
> with `conf` = the staged stored reliability, which is **0.9 for every decoy**,
> and the "noise" is a per-claim seed `sha256(SEED_SALT|claim|mode)` — a fixed
> number per item, not an independent sample per run. Across the sealed split
> at the shipped `SIGMA=1.0`, `SALT=wfa-unsat-v1`, all 20 draws land above the
> criterion (min `v=0.000686`, `d35`; max `3.28` on primary `d40`). Consequently
> `E ≡ 0`, `R ≡ I ≡ 1`, `F = E/(1-R)` is undefined, and **no increase of n drawn
> from this bank can unsaturate the sealed pool**. The n=3 attribution to
> bounded-n noise is refuted: n=20 gives the identical saturation. The system
> has no route to a familiarity-driven exclusion error on sealed items; the
> non-saturation on primary is parametric (four seeds below criterion), not
> capability evidence.

Next work item, **not** performed here: a new pre-registered design that gives
the recollection variable a genuine, source-derived variance (or a different
deployable reliability channel) and a fresh item bank, with the same gates.
Do not tune `SIGMA`, the seed salt, the confidence criterion, prompts, items
or thresholds to recover a number for this mechanism.

## 5. Artifacts (all in `scratch/`, added with `git add -f`)

- `wfa_unsat_live_ab.py`, `run_repl20.sh` — shipped runner + n=20 driver
  (driver only interprets the adapter's exit code; no measurement change).
- `wfa_unsat_live_ab_OFF_1.json`, `wfa_unsat_live_ab_OFF_2.json` — full n=20 arms.
- `wfa_repl20_on_fallback.json` — labelled R/E ON fallback.
- `wfa_repl20_combined.json` — arms + pre-registered falsifier verdict.
- `wfa_repl20_prediction.py/.json/.log` — pre-run fixed-model prediction.
- `prompts_OFF_1.jsonl`, `prompts_OFF_2.jsonl`, `prompts_ON.jsonl` — prompt-SHA
  logs; `validate.log`, `live_repl20_*.log`, `run_repl20_driver*.log`.
- Stores under `scratch/stores/` and `scratch/base_store/` are untracked
  snapshots (never written by the harness to the main repo's weights).
- The stale n=3 `scratch/wfa_unsat_live_ab_ON.json` from the base branch was
  deleted in this commit: there is no full n=20 ON artifact, only the labelled
  fallback above. `scratch/wfa_unsat_live_ab_results.json` and
  `scratch/wfa_repl20_combined.json` are identical and hold the n=20 verdict.
