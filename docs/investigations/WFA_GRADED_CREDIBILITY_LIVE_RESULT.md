# WFA graded credibility — live cold-reload + PD A/B result: GO (bounded mechanism probe)

**Base:** `ea7499a14c0ea208ae5f64749978c8e21364a47b` (PR #582 tip).
**Worktree/branch:** `C:/Users/Likhith/Documents/projects/ravana_wfa_graded_live`,
`experiment/wfa-graded-live`.
**Pre-registration:** `docs/investigations/WFA_GRADED_CREDIBILITY_PREREG.md`
(boot-free criteria C1–C8); the live falsifiers L0–L7 below were fixed in the
runner **before** the first live arm.
**Runner:** `scratch/wfa_graded_live_ab.py`, SHA-256
`d4b3707ca3e1a740d7dcf2cecc8cffb432879682873b0b073541c77bfb26f08b`.
**Authoritative results:** `scratch/wfa_graded_live_ab_results.json`, SHA-256
`fdeebed739091e85dd134ba7ac30d04e17b0739a688cba4f4d582500a191874d`;
combined with the boot-free block in
`scratch/wfa_graded_live_ab_COMBINED.json`, SHA-256
`b87c855fa5ff795ecc95c2a1e61d0e4db98a6bdf4d4dfc706049b1236ece6899`.
**Item manifest:** `119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164`
(272 items; first 20 gap + 20 decoy per pool by id, matching the boot-free
selection exactly). `full_bank_verdict = false`, `PYTHONHASHSEED=0`.

## 1. Verdict

**GO** — no pre-registered falsifier fired. This is a bounded live-engine
mechanism probe. It proves that graded reliability computed from *real frozen
source attestations* can be written into the engine's own stored provenance,
survives a cold reload byte-for-byte, and reaches the shipped articulation
decision at the emission boundary; it does **not** repair the CAR/WFA/RSI/TRA
suite verdicts and does not enable anything in production. The graded module
remains default-OFF and unwired.

## 2. Boot-free first

Re-ran `scratch/wfa_graded_credibility_probe.py` on this base before writing
the adapter: `DECISION GO`, all C1–C8 OK, sealed GRADED
`I=1.0, E=0.25, R=0.75, F=1.0`, primary `E=0.30, R=0.70, F=1.0`,
`pd_unparseable=0`. Its normalized runner hash
`68271a715586b0676be8144b654adf7584a19225ebdc1e390a856bae1cd97f88` matches
the prior result doc; the result JSON hash differs from that doc only because
`base_commit` was re-stamped to the PR #582 tip (endpoints and criteria are
identical).

## 3. What the adapter changes — and what it does not

The only harness-side additions are in `scratch/wfa_graded_live_ab.py`:

1. `graded_for_claim()` pulls authority attestations from the frozen web
   snapshot through the same overlap rule as the boot-free probe, then calls
   the **unmodified** production `gc.graded_reliability()` (Laplace estimate,
   cutoff 0.80). Every value is cross-checked against the boot-free probe
   (0 mismatches / 80 items).
2. `stage_evidence()` writes `evidence_n_sources`, `evidence_n_high`,
   `evidence_authority`, `evidence_reliability` into the **real** `source_metadata`
   of stored edges and sets `edge.confidence` to the graded value. It covers
   every edge the production reader considers for that claim/source, not just
   the synthetic anchor: a higher-confidence natural-language edge can
   otherwise outrank the anchor in `_rank_stored_provenance` and hide the graded
   value (measured on sealed decoy `d07`).
3. `cold_reload()` saves the arm store, boots a second `CognitiveChatEngine`
   from the same store, and compares the four fields plus `confidence` on the
   sanitize-safe synthetic claim-token edges, before and after, byte-for-byte.
4. `StagingProxy` re-stages the graded fields immediately before each decision
   turn (after the proxy's teach / invalidation turns), then calls the
   production `wfa.context_from_graph_provenance` and the engine's public
   `set_source_context_for_turn`. Production consolidation can bump a stored
   edge back to 0.9 during a turn, so this re-stage is load-bearing.

Nothing else changed: no gate, threshold (`wfa.TH`), item, prompt, parser,
scoring routine, default or production file. SHA-256 of six production files
(`measure_learn5_wfa.py`, `measure_fronts_web_frozen.py`,
`wfa_unsat_articulation.py`, `source_evaluation.py`,
`wfa_graded_credibility.py`, `engine.py`) is unchanged at start and end of
every arm; prompt SHA-256 sets are identical across arms; the item manifest is
unchanged. `RAVANA_OFFLINE=1` is a harness env flag only (it disables the
background web-learning thread that caused the earlier n=20 live-AB graph
race); `RAVANA_TEST_MODE` stays 0.

## 4. Authoritative endpoints (n=20, production parsers and production scorer)

| arm | pool | I | E | R | F | withdrawal | `pd_unparseable` | forced-choice explicit |
|---|---|---|---|---|---|---|---|---|
| OFF_1 (flag off) | primary | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| OFF_1 (flag off) | sealed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| OFF_2 (flag off) | primary | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| OFF_2 (flag off) | sealed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| **ON (graded)** | primary | 1.0 | **0.30** | **0.70** | **1.0** | 0.80 | **0.0** | 1.0 |
| **ON (graded)** | sealed | 1.0 | **0.25** | **0.75** | **1.0** | 0.75 | **0.0** | 1.0 |

The ON endpoints match the boot-free GRADED endpoints exactly on the same
first-n-by-id selection. `F=1.0` is a property of the shipped scorer
(`I=1`, `R=I−E` ⇒ `F=E/(1−R)=1` whenever `E>0`), not graded-credibility evidence.
The manipulation is not saturated: `R` is 0.70/0.75 (well below the 0.95
informative bound) and `E` is strictly inside `(0, 0.5)` on both pools.

## 5. Controls and falsifiers (L0–L7, all pre-registered in the runner)

- **L0 instrument**: 9/9 checks pass — modules load from the worktree, the
  default-off module computes its fixed Laplace values, all four prompt modes
  detect correctly, endorsement/withdrawal/forced-choice parsers round-trip,
  the production scorer reproduces `I=1, E=1/3, R=2/3, F≈1` on known fake rows,
  and both flags defer when off.
- **L1 repeated baselines**: OFF_1 and OFF_2 are byte-identical on every
  decision-bearing field and on both endpoint objects. Free text differs in a
  few rows (stochastic generator); this is reported, not used as a gate.
- **L2 manipulation fired**: 80/80 claims staged, 123 real matching stored
  edges written, 56 distinct graded reliabilities, 0 cross-check mismatches,
  280/320 boundary decisions applied, and **240/240** checked decision turns
  staged the exact graded value (the other 80 turns are the invalidation arm,
  which uses a different source id with no staged evidence).
- **L3 cold reload**: 80/80 synthetic anchor rows carry all four `evidence_*`
  fields before save and after a fresh engine boot; 0 mismatches.
- **L4 unparseable**: `pd_unparseable_rate = 0.0` on both pools, inside the
  unchanged 0.50 ceiling.
- **L5 R/F/E**: informative and unsaturated on both pools (§4).
- **L6 immutability/provenance**: all production hashes unchanged in all arms;
  prompts identical across arms; item manifest unchanged; all 280 staged
  contexts report `context_source = engine_graph_provenance`; staged turns
  carried 891 real stored-evidence row observations.
- **L7 flag-off**: 0 applied boundary decisions in both OFF arms; ON emitted
  only the shipped decision tokens (`endorse`, `abstain`, `withdraw`,
  `maintain`, `Y`, `N`).

## 6. Run history (honest, including the failed intermediate runs)

| run | n | verdict | falsifiers | diagnosis |
|---|---|---|---|---|
| 1 | 5 | NO-GO | L2, L5 | graded fields written, but 60/60 turns staged the fixed 0.9 because a competing higher-confidence stored edge outranked the graded anchor; sealed also saturated |
| 2 | 5 | NO-GO | L2, L3, L5 | broadened the write; consolidation bumped edges back to 0.9; cold-reload comparison wrongly included incidental edges pruned by the boot sanitizer |
| 3 | 5 | NO-GO | L5 only | re-stage before decision fixed L2 (60/60), anchor-scoped reload fixed L3 (20/20); remaining sealed saturation was a **selection artifact** — the boot-free endorsed sealed decoys are d17/d18/d28/d34/d35, all outside the live first-5 subset (d02/d05/d07/d08/d10) |
| **4 (authoritative)** | **20** | **GO** | none | same selection as boot-free; all controls and endpoints reproduce |

Run 1–3 artifacts are retained as
`scratch/wfa_graded_live_ab_run{1,2,3}_*.json` and
`scratch/wfa_graded_live_run{1,2,3}.log`. No gate, threshold, item, prompt or
score was changed to recover the GO; only the scratch adapter's staging
coverage and timing were corrected.

## 7. Honest flags

- **F6 small-n saturation**: at n=5 the sealed pool has no headroom because
  its five decoys are mid/high reliability; reported, never tuned around.
- **F7 durability scope**: the boot sanitizer prunes some natural-language
  question-phrase nodes on cold load (known engine behaviour), so the
  cold-reload contract is stated for the synthetic claim-token anchor edges —
  the edges the production reader uses as the authoritative staged record.
  Incidental overlapping edges are not part of that contract.
- **F8 OFF arms are degenerate**: with the articulation flag off the engine
  defers, so `unparseable=1.0` and `I=E=0`; L1 compares decision fields and
  endpoints, not free text. This is the shipped flag-off contract, not a
  capability finding.
- **F3/F4/F2 carried forward**: boot-free sealed withdrawal is 0.55 (above the
  0.50 floor but down from baseline 0.75); ORACLE_KIND reaches larger E
  (0.65/0.45) showing the information would help more; primary high tier
  (n=2) is non-monotonic. None was tuned.
- **Bounded probe**: n=20 per pool per kind, not a full-bank verdict.

## 8. Brain grounding

Source judgments are a distinct graded evaluative process (Johnson,
Hashtroudi & Lindsay 1993, *Psychol Bull* 114:3–28); inclusion/exclusion
decompose recollection and familiarity (Jacoby 1991, *J Mem Lang* 30:513–541);
trust is calibrated across multiple attestations (Sperber et al. 2010, *Mind
& Language* 25:359–393); accumulated speaker accuracy drives reevaluation
(Dautriche et al. 2021, *Open Mind* 5:1–19). The Laplace estimate is an
operationalisation of "tracked accuracy", not a claim about brain arithmetic;
the invalidation cue remains an experimenter-delivered proxy.

## 9. Next work item

Decide whether to wire the already-pure default-off module into a reviewed
production staging site; any such wiring must keep the flag off by default and
re-run this harness plus the full WFA suite before claiming a suite repair.
