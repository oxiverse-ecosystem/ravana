# RSI redesign gate — exact harness changes (SEPARATE PROPOSAL, NOT APPLIED)

**Decision: redesign is the only path.** Evidence:
`RI_REALCHANNEL_AB_RESULT.md` — RSI contrast 0 picks in 288 rows (relation given
free), 144 rows with channel records, 0 naming a displayed option; shipped
`build_items()` hash-picks an arbitrary gold. No scoring/gate/threshold change
can add information that is absent from the declared channel.

**This document is a proposal only.** This branch does **not** modify
`scripts/measure_learn5_rsi.py`, `scripts/front_gates.py`, `TH`,
`decide()`, `instrument_controls()`, `gate_saturation()`, or any item, prompt,
scorer, engine, gate or threshold. The prototype that exercises the proposed
bank lives in `scratch/rsi_cc0_bank_proposal.py` and imports nothing from the
shipped harness. Apply these changes only in a **new** branch/worktree, after
the gate below is accepted.

## 1. The gate the redesigned benchmark must clear (pre-register before running)

All items are built from `scratch/rsi_reltarget_wikidata_raw.json` (CC0-1.0,
statement URIs, frozen). The gold is a real CC0 `(subject, relation, target)`
fact; options come from that same channel's target vocabulary.

| id | criterion | pass condition |
|---|---|---|
| G-R1 | bank realism | for every near/far item, gold ∈ real CC0 facts for `(subject, relation)` with a statement URI and licence; every candidate ∈ channel target vocabulary; 0 items with gold from an authored pool |
| G-R2 | answer-key independence | mechanism source names no `gold` / `answer_key` / `world_model` / `type_sets` / `domain` identifier (AST self-proof, as in `ri_realchannel_evidence.py`); `world_model` exists for scoring only and is never passed to the engine |
| G-R3 | hash split | `sha256("RSI-CC0"|relation|subject)` assigns primary/sealed; ≥40 item-families per pool; manifest pins the CC0 snapshot digest and statement URLs, hashed over newline-normalised bytes |
| G-R4 | instrument controls | C1–C8 shape/selectivity/retention controls pass on the **fake/oracle-shaped arm**, which must still fail anti-fake and backend-live gates; live arm supplies capability endpoints only (never routes a capability rate into a control gate) |
| G-R5 | provenance contrast | FULL near/far > 0 on **both** pools; SHAM (wrong-tag channel records) = 0 picks; flag-off = 0 picks; negation/foil = 0 picks |
| G-R6 | source monitoring | credibility inversion (wrong target at max credibility, correct at min) ≥ 0.80 on near items — H1 from the prior experiment, unchanged |
| G-R7 | honest limit | same-relation-ambiguous diagnostic reported (expect ~0, as H2 = 0/31), **never** used to relax a threshold; G6 FLAG recorded if near/far = 1.00 |
| G-R8 | gates unchanged | `TH` values, `decide()`, `instrument_controls()`, `grade()`, `run_sweep()`, `summarize()`, `statistics()`, `front_gates.py` byte-identical; no threshold moved to make the bank pass |

Verdict rule: if G-R1..G-R8 pass, report a **scored PASS with G6 caveat** for
plumbing; a live `M1+M2+M3` vs SHAM run on fresh stores is still required before
any capability claim. If a gate fails after the bank change, report `OVERALL:
FAIL` (exit 1) with instrument controls OK — never `INSTRUMENT INVALID`. Until
then, shipped RSI stays FAIL, not invalid.

## 2. Exact harness changes (apply in a NEW file; shipped file stays byte-identical)

Create `scripts/measure_learn5_rsi_cc0.py` as a copy of
`scripts/measure_learn5_rsi.py` at base `b6b5ee2`, then make **only** these edits.
Line numbers refer to the shipped file at that commit.

### 2.1 Keep byte-identical (do not edit these regions)

| shipped lines | symbol | why |
|---|---|---|
| 65 | `import front_gates` | shared Tier-0 gates; unchanged |
| 80–97 | `TH` | pre-registered thresholds; G-R8 |
| 179–215 | `_digest`, `_hash_pick`, `_hash_sort`, `item_manifest_hash` (body; see 2.2 for inputs) | deterministic splitting |
| 377–637 | `_parse_engine_answer`, `RealBackend` / `FakeBackend` | graded observation seam; do not re-split emitted strings |
| 648–735 | `RSIComponent.run_item` | answer shape, arms, live-vs-fake grading |
| 738–752 | `grade` | grader fixed vectors |
| 756–788 | `run_sweep` | sweep loop |
| 790–847 | `summarize` | by-k rates, monotonicity, graded drop, chance |
| 850–912 | `instrument_controls` | C1–C8 |
| 915–942 | `decide` | rules |
| 955–974 | `statistics` | Wilson intervals |
| 978–1098 | `main` control flow | only its **bank builder + manifest label** change (2.2) |

### 2.2 Replace the authored word bank with the CC0 bank

1. **Replace `OBJECTS` (`:137-168`) and the authored `world_model` construction
   (`:281-289`) with a loader over the frozen CC0 snapshot.** Reuse the pure
   `load_snapshot()` from `scratch/ri_realchannel_evidence.py` (or its probe twin
   `ri_realchannel_probe.load_snapshot`); keep `RELATIONS` (`:101-126`) as the
   *surface phrase* vocabulary for teaching turns, and map Wikidata properties
   with the existing `P2F` (`P828/P1542→CAUSE`, `P361/P527→PART_OF`,
   `P155/P156→PRECEDES`, `P461→OPPOSITE`). Do **not** add `RESEMBLES`/`SUPPORTS`
   items: the channel has no real facts for them.
2. **Replace `build_items()` (`:241-332`) with `build_items_cc0()`** whose body
   is the proposal prototype `scratch/rsi_cc0_bank_proposal.py:build_redesigned_bank()`:
   - gold `= targets[-1]` for a real `(subject, relation)` group with ≥3 real
     targets and ≥2 *other* subjects teaching the relation;
   - `near.options = [gold] + 3` foils drawn from **other subjects' real targets
     of the same relation** (channel vocabulary), excluding this subject's
     other real targets;
   - `far` uses another real subject/target pair, with demos drawn from subjects
     other than the far query subject;
   - `foil` uses a subject with no `(subject, relation)` channel record;
   - `negative` uses a real target negated in the demonstration and requires
     rejection;
   - `pool` assigned by `sha256("RSI-CC0|relation|subject")`, preserving the
     existing primary/sealed split loop shape (`:321-331`).
   Keep `difficulty`, `item_id`, `k_levels`, `conditions` fields so the untouched
   `item_manifest_hash()` and `main()` continue to work.
3. **Replace `validate_items()` (`:335-374`)** with a validator that, in
   addition to the existing duplicate/gold-in-candidates/no-demo-reuse checks,
   asserts G-R1 and G-R2: gold has a CC0 statement URL and licence; every
   candidate is in `ALL_TARGETS`; demo subjects ≠ query subject; both hash pools
   non-empty. Keep the fixed grader-vector checks in `instrument_controls()`.
4. **Pin the snapshot in `item_manifest_hash()` (`:207-215`)** by adding the
   CC0 snapshot digest (normalise `\r\n`/`\r` to `\n` before hashing, per the
   Windows CRLF trap) and the sorted statement URLs to the hashed payload. No
   commit SHA in the hashed payload.
5. **Add a boot-free comparator probe, not new arms in the live harness.** Copy
   `scratch/ri_realchannel_ab_probe.py` and point it at the new bank; it supplies
   `SHAM`, `OFF`, `NEG`, `H1`, `H2` and the density sweep without changing
   `ARMS` (`:77`) or `run_item()` (`:648-735`). This keeps `decide()` and the
   fake/oracle control routing byte-identical (G-R8).

### 2.3 Wiring (separate, later, default-OFF — not part of this gate)

Only after G-R1..G-R8 pass on both pools: wire
`ri_realchannel_evidence.select_relation_target` behind
`RAVANA_RI_REALCHANNEL=1` at the answer-emission boundary, with a fake-based
flag-equivalence test (unset ⇒ `None` before touching input) and regression
tests run in the same pytest process as two unrelated modules. Do **not** route
the live capability rate into a control gate, and do not wire the reader into
shipped RSI scoring.

## 3. Tests to add in the new branch (proposal)

- bank validation: 0 errors; both pools ≥40 families; gold ∈ CC0 facts; options ⊆ channel vocabulary; newline-normalised manifest hash equal under LF/CRLF copies of the snapshot;
- no answer-key leakage: AST proof on the new module; `world_model` never reaches `FakeBackend.present()` / `RealBackend.present()`;
- provenance contrast: SHAM 0 picks, flag-off 0 picks, negation 0 picks, H1 ≥ 0.80, same-relation-ambiguous number reported (not gated);
- grader regression: the fixed vectors at `:901-906` unchanged and still discriminate;
- run the new tests together with two unrelated existing test modules in one pytest shard to catch global-patch leaks; shipped RSI's own tests must still pass byte-identically.

## 4. What this proposal explicitly does NOT authorize

- No change to `TH`, `decide()`, `instrument_controls()`, `grade()`, `front_gates.py`, or any shipped gate/threshold/prompt/scorer.
- No claim that the 49-item G6 smoke in `scratch/rsi_cc0_bank_proposal.py` is a capability result.
- No wiring of the default-OFF evidence module into production.
- No re-labelling of shipped RSI as `INSTRUMENT INVALID`: it is a valid instrument measuring an unsolvable arbitrary-gold task, and stays FAIL.
