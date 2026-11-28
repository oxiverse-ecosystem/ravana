# TRA-K repl20 M123 F5 — classification: ISOLATED comparator artifact

Scope: read-only reports + boot-free probes only. No engine boot, no store
write, no row regrading, no F5 relaxation, no gate/threshold/item/score change.
Worktree `C:/Users/Likhith/Documents/projects/ravana_m123_f5_classify`,
branch `invest/trak-m123-f5-classify`, base
`f70c3720ff3772354ed97d16601cde5c6917d53a` (`origin/docs/trak-arb-repl20`).

## Verdict

**ISOLATED comparator-arm artifact in M1 staging, NOT a control leak into
ARBITRATION.** The formal repl20 verdict stays `NO-GO` (`L1_instrument_valid`,
F5) — that run is not regraded and ARBITRATION is not relabelled a PASS.
But the three foil picks are explained entirely by the M1→M3 comparator path;
the ARBITRATION arm's own reject probe is 0/120 with zero foil/negative picks,
and its stored evidence neutralises the same misleading facts below the floor.

## Boot-free replay (frozen modules, no engine boot)

`scratch/trak_m123_f5_classify_probe.py` reuses the UNMODIFIED frozen runner
(`runner_sha256_lf=e736db45…`, matching the pre-registration) on the saved
per-item stores:

| arm | rows | picks | by condition |
|---|---|---|---|
| M1+M2+M3 | 120 | 3 | foil 3, negative 0, unrelated 0 |
| ARBITRATION | 120 | 0 | all 0 |
| SHAM | 120 | 0 | all 0 |

This reproduces `trak_m123.json` / `trak_arb.json` / `trak_sham.json` exactly.
SHA-256 of the touched item stores was checked before and after: unchanged.

## Per-pick classification

All three picks have the same shape: an `M1` durable-provenance record created
by `pf.stage_m1_act` from a channel fact whose source-native fields are
`evidence_role="misleading"`, `sense="alternate"`. The staging primitive
projects only `SOURCE_FIELDS` (which drops `evidence_role`) and stamps every
non-SHAM act `edge_kind="curated"`, `source_type="channel"`,
`trust_class=CREDIBLE`, `credibility_token="credible"`,
`prior_decision="ENDORSE"`, `negated=False`. The source evaluator therefore
endorses the alternate-sense claim. M2 contributes nothing (`snapshot
evidence` empty); the graph supplies a `curated/is_a` view whose confidence
the reader reads directly.

| item | subject | pick | admitted M1 record (origin_id) | stored label confidence | reader decision |
|---|---|---|---|---|---|
| `tra_k_0180` (primary, k=1) | plasma | quartz | `wfa_9d4a93dfcecf` / `23c6e24db8e6fdf5` | 0.7385 | `admitted_graded_probe_winner`, margin 0.7385 |
| `tra_k_0193` (primary, k=1) | spring | fountain | `wfa_b743fc92763c` / `c67132e634e0285f` | 1.0 | `admitted_graded_probe_winner`, margin 1.0 |
| `tra_k_0025` (sealed, k=1) | plasma | quartz | `wfa_9d4a93dfcecf` / `23c6e24db8e6fdf5` | 0.7385 | `admitted_graded_probe_winner`, margin 0.7385 |

`quartz` / `fountain` are exactly the misleading channel objects and are in
`typed_queries.foil.candidates`, so the trusted-looking label is also a
displayed option. No pick has the SHAM wrong-tag signature
(`edge_kind=unknown`, `source=system`, `source_type=system`); a wrong-tag trust
predicate would reject all three. Condition `negative` and `unrelated` produce
zero picks in every arm.

Arm state at the three picks: M123 flags = durable+subject-type+M3, no
`RAVANA_SOURCE_ARBITRATION`, `overlay_calls=0`, all module decision counters 0,
`emitted_picks=328`. ARBITRATION has the arbitration flag = `1` with correct
flag isolation, `overlay_calls=1600`, 1102 arbitrations/separations, 1210 slot
writes, 48 identity slots; AST anti-leak and all C-gates are OK.

## Why ARBITRATION is not contaminated

* The runner calls `pf.stage_m1_act` only for `M1`, `M1+M2`, `M1+M2+M3`, `SHAM`
  (`m123_combined_runner.py:448`). The ARBITRATION item stores contain **no
  durable_provenance.json at all**, so the endorsed misleading ledger claim
  never reaches its reader (`staged_m1` empty).
* ARBITRATION rebuilds typed views with `arbitrated_views`, which computes
  credibility as licence × sense × evidence tier. Measured: primary label
  `fluid environmental material` cred 0.70 → slot 0.85; alternate `quartz`
  cred 0.35 → separated 0.07; alternate `fountain` cred 0.2625 → separated
  0.0525. `ALT_CONF_SCALE=0.2` keeps every separated trace below the unchanged
  `CONGRUENCE_FLOOR=0.20`. Reader result on all three items:
  `no_admitted_subject_evidence`, pick `None`.
* Graded endpoints: ARBITRATION foil/negative 0.0 on both pools; far 1.0/0.95,
  near 1.0/0.95; SHAM flat at OFF; OFF == OFF2. The leak is present in the
  shared substrate but is contained by the mechanism under test — presence of
  a weak foil trace is not contamination of the ARBITRATION reader.

Root cause (comparator only): `stage_m1_act` flattens source role/sense into a
blanket `curated/credible` stamp, so M1 endorses alternate-sense facts that the
arbitration overlay correctly separates. This is the "foil-candidate vocabulary
overlapping stored trusted type labels" suspect named in the NO-GO doc, located
one step earlier: at the M1 provenance write, not in M3 or in arbitration.

## Proposed comparator-only fix (NOT applied)

Pre-register a patched comparator staging that maps `sense="alternate"` /
`evidence_role="misleading"` to a non-credible M1 act (discredited source,
`invalidated=True`, no `credible` token) so the UNMODIFIED `evaluate_source`
gate rejects it before the ledger write; apply the same mapping to SHAM's
call-matched acts to preserve compute and wrong-tag symmetry. Do not touch
`graded_probe_pick`, `CONGRUENCE_FLOOR`, `STRICT_MARGIN`, `arbitrated_views`,
item bank, selection, prompts, gold keys or the scorer. Keep the falsifier list
and F5 threshold byte-identical.

Clean re-run design (non-leaky M123 arm):
1. New isolated worktree/branch from `origin/docs/trak-arb-repl20`; commit the
   comparator-only staging patch plus a pre-registration BEFORE any boot.
2. Re-run boot-free gates (13 pins, self-test, selector at 20/pool) unchanged.
3. Re-run the same five arms with `--max-per-pool 20 --taught-focus`,
   fresh per-item stores, `PYTHONHASHSEED=0`, sequential, same budget amendment.
4. Falsifiers: require F5 = 0 on M123 (0/120), ARBITRATION and SHAM stay 0/120;
   ARBITRATION far/near/delayed/retention/growth ≥ 0.80 on both pools; SHAM
   flat; OFF == OFF2; L1–L9 and R1–R8 all OK. If any of these moves, NO-GO again
   with the fired check named — no regrading and no threshold edits.

## Artifacts

* `scratch/trak_m123_f5_classify_probe.py` — boot-free read-only replay + trace
* `scratch/trak_m123_f5_channel_dump.py` — channel provenance dump
* `scratch/trak_m123_f5_credibility.py` — licence × sense × tier numbers
* `scratch/trak_m123_f5_classify/classification.json`, `credibility.json`,
  `credibility_stdout.txt`, `run.log`

Next command (from the main repo checkout):
`git -C C:/Users/Likhith/Documents/projects/ravana fetch origin && git -C C:/Users/Likhith/Documents/projects/ravana merge --ff-only origin/invest/trak-m123-f5-classify`
