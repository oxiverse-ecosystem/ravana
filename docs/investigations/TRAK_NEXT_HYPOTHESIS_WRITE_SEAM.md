# TRA/TRA-K next falsifiable hypothesis: the bottleneck is the WRITE/ADMISSION
# seam on the query subject's OWN type edge, not the scorer and not a missing
# category-abstraction read path.

**Status: DESIGN + PRE-REGISTRATION.** The scratch evidence below is a
BOOT-FREE, STORE-SAFE probe (pure production functions + read-only sqlite on the
saved focused live stores). NO engine was booted, NO live run was launched, the
running full-bank TRA-K worktree (`ravana_trak_perf`, `m123_combined_runner
--stage trak --arm OFF`) and the RSI SHAM run (`ravana_rsi_cc0_rankdiv`) were
NOT touched, and NO gate / threshold / score / item / bank file was edited.

## 0. The finding that forces the hypothesis

The current measure-able facts (all from the checked-in focused live run,
`scratch/tra_k_harness/tra_k_summary.json`, commit `0829813`, 40 families):

| endpoint | primary | sealed |
|---|---|---|
| transfer (near+far k=8) | 0.625 | 0.500 |
| near / far | 0.450 / 0.300 | 0.500 / 0.350 |
| cold-reload retention / growth | 0.000 / +0.000 | 0.000 / +0.000 |

Interpretation was `genuine_fail`. The scorer in the shipped path is
`slot_keyed_forced_choice` (`schema_induction.py:208`): **exact-identity
retrieval** — it admits an option ONLY when a provenance-trusted `is_a` edge
goes from the exact query subject to the exact option string with confidence
`>= CONGRUENCE_FLOOR (0.20)` and a strict margin. There is NO category
abstraction, NO similarity, NO prototype, NO comparison across exemplars.

The decisive boot-free question: **is the failing endpoint the scorer, or the
store it reads?** Two scratch probes answer it.

### Probe 1 — boot-free identity-vs-category read comparison
`scratch/trak_next_hypothesis_probe.py` (pure functions: `tra_k_items` +
`schema_induction`; NO engine, NO store write). It materialises each item's OWN
admitted channel facts as trusted `TypedSlotEdgeView`s (the positive deployable
inputs) and scores every near/far option with two arms:

- **IDENTITY arm** = the SHIPPED scorer `slot_keyed_forced_choice`.
- **CATEGORY arm** = a PROPOSED default-OFF prototype/comparison read path
  (aggregate taught demo exemplars' source-native labels into a category
  centre, score each option by overlap with the unseen subject's own channel
  labels). Labels this as protocol-required: a category-similarity arm is the
  brain-grounded candidate the task asked to evaluate (Rosch & Mervis 1975;
  Gentner 1983; Medin, Goldstone & Gentner 1993).

Result (`scratch/trak_next_hypothesis_probe.json`), near+far, 800 probes:

```
IDENTITY arm   correct=775   rate=0.9688
CATEGORY arm   correct=0     rate=0.0000
both_defer     =0.0312
[near] n=400 ident=0.9675 cat=0.0000 gold_in_opts=1.0000
[far ] n=400 ident=0.9700 cat=0.0000 gold_in_opts=1.0000
```

**Reading:** If the engine's graph actually contained the query subject's own
type edge, the SHIPPED scorer would score **0.97** — near ceiling. A
category/prototype/comparison read arm adds **nothing** (0.00): it is NOT the
missing mechanism. The stored scorer is not the problem; the STORE it reads is.

### Probe 2 — read-only census of the live stores
`scratch/trak_subject_edge_census.py` (read-only sqlite+pickle, NO engine boot,
NO write) over the 40 saved focused-live stores
(`scratch/tra_k_harness/live_data/tra_k_*`). It asks: for each query subject,
does a trusted `conversation/user`, `is_a`, correct-label edge `>= floor` exist
FROM that subject?

```
items w/ live store            : 40
near/far subject probes        : 80
subjects w/ ANY trusted conv edge : 57 (0.713)   # has *some* conversation edge
subjects w/ GOLD edge >= floor  : 23 (0.287)     # the edge the scorer needs
```

Missing-gold decomposition (57 of 80 probes):

```
no_trusted_edge_from_subject  : 23    (incl. 6 subjects with NO graph node, 17
                                       with only untrusted co_occurrence /
                                       system edges, never an is_a typed edge)
edge_wrong_label              : 18    (a trusted is_a edge exists but to a
                                       different type than the gold label)
edge_below_floor              : 16    (correct gold label, STORED, but
                                       confidence 0.0004..0.05 < 0.20 floor)
```

**Reading:** Even on the stored graph the engine wrote during the focused live
run, only **28.7%** of query subjects carry the single trusted, above-floor,
correct-label typed edge that the shipped scorer needs. The scorer is
fail-closed and silent on the other 71.3%. The engine taught the subject's own
type (channel fact `SUBJECT_TYPE_ROLE`, i.e. the "category label knowledge" the
task fed it) but the WRITE/ADMISSION seam lost it: 23 never landed as a trusted
edge, 18 landed with the wrong label, 16 landed with the right label but below
the confidence floor (staged `0.0..0.05`, exactly the RSI-CC0 confidence-staging
signature this skill documents — `ravana-debugging §2`, first bullet).

This is not a threshold to loosen (16 cases are `0.0004–0.05`, far under floor;
and 41 of 57 are absorption/label/precision errors a lower floor would NOT
recover). It is a **write-side defect**: the subject's own type assertion is not
being committed into the typed edge store with either correct provenance
(`conversation/user`), correct label identity, or the channel's graded
confidence.

## 1. Working hypothesis (falsifiable)

H_TYPED-0 prior (this run): *near/far typed transfer stays low **even with a
licensed semantic substrate** because the substrate's positive subject-type
assertions never reach the typed-edge read path as trusted, correct-label,
above-floor edges from the query subject. The transfer mechanism is not the
scorer and not an absent category-similarity read; it is the WRITE/ADMISSION
seam. Fixing that seam alone should move near/far from ~0.30–0.45 toward the
0.97 boot-free ceiling, with no gate/threshold/score/item change.*

Ruled out by this probe: (a) "the scorer is the bottleneck" — identity, fed the
correct edge, is 0.97; (b) "prototype/category/comparison similarity is the
missing component" — the category arm scores 0.00; (c) "the information is
absent" — the subject's gold type IS in the channel and IS in the option set on
100/100 gold-in-options probes; only the store fails to carry it durably.

## 2. Pre-registered experiment (NO gate/threshold/score/item change)

Default-OFF, isolated scratch, fresh per-item store, `TRAK_CHANNEL_JSON` =
checked-in `scratch/trak_channel_from_substrate.json`, `PYTHONHASHSEED=0`,
`RAVANA_OFFLINE=1`. Only the **write/admission path** is a candidate; the
graded scorer, options, bank, and all C1–C15 / decision-rule thresholds are
**unchanged**.

- **Control arm (Ctl):** current `measure_tra_k.py --live` focused subset
  (`TRAK_MAX_PER_POOL=20`), as-is. Expected: near/far ≈ 0.30–0.50, subject-edge
  landed rate ≈ 0.29.
- **Manipulation arm (M-Write):** SAME bank, SAME flags, SAME scorer. The ONLY
  difference: when a teaching assertion carries a query subject's OWN
  `SUBJECT_TYPE_ROLE` channel fact, the writer is required to write it as a
  provenance-stamped `is_a` edge **on the query subject node** — with
  `edge_kind`/`source_type` mirroring the demo-exemplar write path that DOES
  land (measured: `storm→effect` conf 1.0), the **NODE label identical to the
  channel fact's subject string** (exact identity, not substring/fragment), the
  **type_label identical to the gold option's channel label**, and **confidence
  carrying the channel fact's graded evidence strength** (primary-sense →
  ≥0.9, secondary → the fact's tier), never a silent 0.0 staging. Implemented
  in `scratch/` first, importing the UNMODIFIED production writer; the A/B is
  the same engine path with only this write fix active behind a default-OFF
  flag.
- **Oracle ceiling (labelled NON-DEPLOYABLE):** the boot-free identity arm from
  Probe 1 (0.9688) — proof of the information-dense ceiling, never reported as
  capability.

### Measured endpoints (identical definitions to the harness)
1. **subject_gold_edge_landed** = fraction of near+far query subjects whose
   fresh-engine store has a trusted `is_a` edge from the exact subject to the
   exact gold label with conf ≥ floor, after teaching (before query).
2. **near / far transfer** = graded query correct rate, k=8, pooled.
3. **foil / negative / unrelated / k=0 controls** must stay FLAT (delta ≤ 0.05);
   a flat control is what makes the write fix a capability gain and not a
   grader-side success.

## 3. Falsifiers and stop rules (pre-registered, binding)

**F1 (primary falsifier — the hypothesis is WRONG if this holds):** the
M-Write arm's `subject_gold_edge_landed` does NOT rise from ~0.29 to
**≥ 0.85**, OR near/far transfer does NOT rise by **≥ +0.15** over Ctl while
every control stays flat. If the write seam is fixed and transfer does not
move, the missing component is NOT the subject-edge write; the next work item
is the READ-side subject/option resolution (does `_typed_slot_candidate` ground
the right subject from the query and emit the option), NOT another write.

**F2 (secondary):** a lower `CONGRUENCE_FLOOR` on the M-Write arm recovers the
16 below-floor cases — that alone changes nothing because 41/57 misses are
absorption/label/precision errors. If transfer moves ONLY from lowering the
floor (i.e. landed rate stays ~0.29 but score rises), the run is a
threshold-exploit: discard, do not tune.

**F3 (control leakage — HARD FAIL):** if foil/negative/unrelated or k=0 moves
> 0.05 under M-Write, the write fix leaked trust; STOP and revert.

**Stop rule:** run the fake arm (C1–C15 must still pass; the fix must NOT turn
C11 fake into a PASS — engine_graded stays False), then BOTH live arms on
IDENTICAL code where the only differing state is the single write seam. Report
`subject_gold_edge_landed`, near/far, and controls side by side. Do NOT edit a
threshold, item, option, or gate to alter a verdict. If F1 holds → commit the
negative as the deliverable and name the read-side mechanism still missing.

## 4. Brain grounding (verified citations)

- **Category labels are stored as attributes of the referent, not recomputed by
  similarity at retrieval.** Once a word's category label is provisionally
  committed, later classification recruits that stored association; similarity
  alone does not re-derive it (prototype theory — Rosch & Mervis 1975,
  *Cognition/Psych*, DOI 10.1016/0010-0285(75)90024-9; Xu & Tenenbaum 2007,
  *Psychol Rev*, DOI 10.1037/0033-295X.114.2.245). This predicts the engine
  should need only the ONE subject-type evidence it already has, IF the store
  carries it.
- **Structure-mapping / comparison-based induction (polypredicate/relational
  similarity)** — Gentner 1983 (*Cognition*, DOI 10.1016/s0364-0213(83)80009-3);
  Medin, Goldstone & Gentner 1993 (*Psychol Rev*, DOI
  10.1037/0033-295x.100.2.254) — ground the CATEGORY arm I built and FALSIFIED
  (0.00): relational/prototype similarity-transfer contributes nothing here;
  the gap is a durable label edge, not a similarity function.
- **Source monitoring / item–source dissociation** — Johnson, Hashtroudi &
  Lindsay 1993 (*Psychol Bull*, DOI 10.1037/0033-2909.114.1.3) — grounds the
  MUST-carry-provenance requirement: a label edge with no trusted provenance
  is not a category commitment. The 6 absent-node / 17 untrusted / 18-wrong-label
  cases are precisely a source-attribution loss at write time.

All five DOIs resolved against Crossref in this session.

## 5. Honest flags

- This probe is **boot-free**: Probe 1 materialises edges synthetically (it
  proves the 0.97 ceiling *given* the edge, and that category-similarity is
  empty); it is an upper bound and a falsification of the category arm, NOT a
  live capability claim. Probe 2 reads the saved focused-live stores read-only
  — it proves the engine did not write the edges, which is the real-world
  fact.
- The live A/B itself is **execution-blocked** while the full-bank TRA-K run
  lives in `ravana_trak_perf` and the RSI SHAM run in `ravana_rsi_cc0_rankdiv`;
  per the repo rule, no engine may boot concurrently with a live store owner. It
  runs only after those finish.
- The 16 below-floor cases are noted, but lowering the floor is pre-registered
  as F2 / a threshold-exploit, not a fix.

## Sources
- `docs/investigations/TRA_K_SPEC.md`, `TRA_BENCHMARK_SPEC.md`,
  `TRAK_INTEGRATION.md`, `SEMANTIC_SUBSTRATE.md`, `TRA_K_FOCUSED_LIVE.md`
- `scripts/measure_tra_k.py`, `scripts/tra_k_items.py`,
  `ravana/src/ravana/chat/schema_induction.py`
- scratch probes: `scratch/trak_next_hypothesis_probe.py` (results JSON
  `scratch/trak_next_hypothesis_probe.json`), `scratch/trak_subject_edge_census.py`
  (results JSON `scratch/trak_subject_edge_census.json`)
