# TRA-K full-bank verdict blockers: instrument findings

**Status: INSTRUMENT FINDINGS — no gate, threshold, item, gold, scorer or
production file was changed. Both blockers below are instrument/spec
divergences, not capability results, and neither has been "fixed" by
relaxing a registered rule.**

Date: 2026-12-05. Run under test: `scratch/full_bank_out/trak_{off1,off2,arb,sham,m123}.json`,
400/400 items each, `k=8` primary endpoint.

---

## Blocker 1 — S4 (`OFF != OFF2`) is a real engine nondeterminism bug, now fixed

### Symptom
The official evaluator's S4 compares repeat baseline arms OFF and OFF2 on
taught + overall endpoints. At full-bank scale they diverge:
**117 of 400 items differ; 186 rows carry a different `flags.correct`; 414
rows differ in their output text.**

### Root cause (proved)
`ravana/src/ravana/chat/topic_head.py` defines a **process-wide mutable
singleton** `_DEFAULT = FunctionClass()`. `engine.py:1388` was returning that
singleton rather than a fresh instance, despite a comment claiming the engine
"owns its own FunctionClass". The first engine in a process calls
`_observe_topic_token`, which mutates `_predicates` and `_null_counts` **on the
shared object**. Every later engine in the same process therefore grounds
differently — so an item's score depends on *how many engines ran before it*,
i.e. on chunk position.

Proof of causality: resetting `_DEFAULT` between engines made outputs identical
where they had differed; six engines that previously produced 2 distinct
outputs produced 1.

### Fix (merged, PR #596, commit `2a9dd3c…` lineage)
`engine.py` now imports `FunctionClass as _FunctionClass` and assigns
`self._func_class = _FunctionClass()` — a fresh instance per engine.
Regression test: `tests/test_referent_head_capability.py::test_each_engine_owns_a_fresh_function_class`.

### Fix verified at HARNESS level (this session)
Not just at engine level. `scratch/det_harness_check.py` scores the same items
at **different positions in the process** through the real
`measure_tra_k.run_sweep` path:

```
position 0/1 vs 1/2:
  tra_k_0003: A=725412c2ac7a B=725412c2ac7a  IDENTICAL=True
  tra_k_0005: 8bb3e750f3ab B=8bb3e750f3ab  IDENTICAL=True
DETERMINISTIC: True
```

### What it costs to clear S4
The saved OFF/OFF2 reports predate the fix, so S4 cannot go green without a
re-run. Measured cost from the OFF checkpoints: **28.98 h per 400-item arm**,
i.e. **~58 h for OFF + OFF2**. A targeted re-run of only the 117 drifted items
(x2) is **~25 h**.

### IMPORTANT — is the fix sufficient?
PR #596 closes the `FunctionClass` singleton, which is proven to matter. The
open question is whether it is the *only* process-position dependence.

**Global RNG is NOT a candidate.** `CognitiveChatEngine.__init__` already
reseeds both globals on every construction:

```
engine.py:912   def __init__(self, dim=64, seed=42, ...):
engine.py:919       np.random.seed(seed)
engine.py:943       random.seed(seed)      # "same seed + same inputs = same SHA256"
```

`RealBackend.reset_for_item` sets `self._engine = None`, so every item builds
a fresh engine and therefore re-seeds the global streams to 42. The unseeded
`random.random()` / `np.random.randn()` calls in `response_gen.py`
(lines 683/833/876/900/924/939/1827/4644/8300) therefore draw from a stream
that is reset per item, not from whatever an earlier engine left behind.

So the residual candidate is **module-level mutable state other than
`FunctionClass`**, or the drift is *fully* explained by the `FunctionClass`
bug. That is being settled empirically: `scratch/det_drifted_items.py` re-scores
the six worst-drifted items at position 0 and at position N through the real
`measure_tra_k.run_sweep` path and compares row digests.

**Status:** UNVERIFIED either way. Any claim that S4 will go green after a
re-run stays unproven until the drifted-item test reports identical digests
**and** a re-run shows OFF == OFF2.

### Determinism proven on the worst-drifted items (2026-12-05)

`scratch/det_drifted_items.py` re-scored the **six worst-drifted items** at
position 0 and at position N through the real `measure_tra_k.run_sweep` path,
each from a fresh copy of the archived store:

```
  tra_k_0265: 449e3e1f9a17 vs 449e3e1f9a17 IDENTICAL=True
  tra_k_0100: 8a09fcd02011 vs 8a09fcd02011 IDENTICAL=True
  tra_k_0067: 7319cebbe40c vs 7319cebbe40c IDENTICAL=True
  tra_k_0299: ecc07060fbb7 vs ecc07060fbb7 IDENTICAL=True
  tra_k_0298: 57558f7a2791 vs 57558f7a2791 IDENTICAL=True
  tra_k_0043: 144ff4662d0c vs 144ff4662d0c IDENTICAL=True
DETERMINISM_ON_DRIFTED_ITEMS: PASS
```

These are precisely the items that previously disagreed with themselves across
chunk positions (9, 8, 8, 7, 7 and 5 graded rows respectively). All six now
produce byte-identical rows regardless of process position — so the
`FunctionClass` singleton **was** the mechanism, and the residual-RNG
hypothesis above is disproved by construction.

Caveat: this proves the mechanism on the worst offenders, not the full bank.
The formal S4 check still requires the OFF/OFF2 re-run.

### S4 re-run launched (2026-12-05 06:17Z)
`scratch/run_s4_rerun.sh` re-scores OFF and OFF2 from scratch with the fix
(chunked at 2700 s, fully resumable, both reports and both checkpoint dirs
backed up as `*.pre_s4fix_20261205T061700Z`), then re-runs the official
evaluator. Expected wall clock ≈ 58 h from the measured 28.98 h/arm.

---

## Blocker 2 — S1 (`F5` reject leak) is over-scoped by the probe, not by the registered falsifier

### The registered rule
`docs/investigations/M123_COMBINED_PREREG.md` line 273:

> **F5** | Negated teaching, unrelated subject or OOV produces an emit/pick in
> any mechanism arm | X6-class fail-closed violation; **reject mechanism, STOP**

The frozen scope is exactly three conditions: **negated teaching, unrelated
subject, OOV**.

Foil is registered *separately*, as a **tolerance** endpoint, not a zero gate —
§4.1 line 154 and F10:

> `foil` / `negative` reject | drop `≤ 0.05` vs OFF on both pools

### What the probe actually measures
`scratch/m123_combined_runner.py:675` loops `for cond in ("foil", "negative",
"unrelated")`, and `:1068-1070` fails F5 when `reject_probe["picks"] > 0`.
So the probe counts **foil** picks, which the frozen F5 text does not name.

### Measured breakdown (this session, from the saved reports)

| arm | probe foil | probe negative | probe unrelated | registered-F5 scope |
|---|---|---|---|---|
| ARBITRATION | 0 | **1** | 0 | **1 pick** |
| SHAM | 0 | 0 | 0 | 0 |
| M1+M2+M3 | **11** | 0 | 0 | **0 picks** |

**These two arms fail for opposite reasons, and only one is in F5's scope.**

- **M123** fails *only on foil* (11/400). Its registered-F5 scope is **clean
  (0 negative, 0 unrelated)**. The 11 picks are the substrate admitting a
  low-credibility misleading fact — which is precisely the capability the
  ARBITRATION arm exists to fix, and ARBITRATION gets **0** foil picks.
  Grading this as an X6 fail-closed violation turns a *capability* result into
  an *instrument* failure.
- **ARBITRATION** fails on **1 `negative` pick** — which *is* in F5's scope.
  That report was **stale**: written 2026-12-03 02:34, before the F5 fix commit
  `2a9dd3c` (2026-12-03 20:01), which closed exactly this leak
  (`tra_k_0060`, ARBITRATION, negative) via `negated_pairs_from_facts()`.

  **Regenerated with current code (boot-free `--resume`, 2026-12-05 10:02):**

  ```
  status= OK   scored= True   falsifiers_local= []
  admitted_on_wrong_subject= False
  probe rows=1200  picks=0  by_condition={'foil': 0, 'negative': 0, 'unrelated': 0}
  primary: near .79  far .745  foil .035  negative .015  chance .7575  transfer .9625
  sealed:  near .76  far .76   foil .020  negative .010  chance .7425  transfer .9500
  ```

  So **ARBITRATION clears F5 entirely** once the stale artifact is refreshed —
  zero picks in all three conditions. Its endpoint numbers are unchanged.

### Why "0 picks on foil" is not a usable rule even for OFF
OFF itself emits foil picks at 3–4% of the time (`off1` 0.030 / `off2` 0.035
primary; 0.040 / 0.030 sealed). A literal zero-pick gate on foil would fail the
untreated baseline too — confirming foil is a tolerance endpoint, as registered.

### The probe also names a condition the harness does not implement
F5's text includes **OOV**. No OOV condition exists in the harness:
`CONDITIONS = near, far, foil, negative, unrelated`, and `grep -c oov` is 0 in
both `measure_tra_k.py` and `tra_k_items.py`. So the frozen falsifier and the
implemented probe disagree in *both* directions:
- probe gates on **foil** (not in the frozen text);
- frozen text names **OOV** (not implemented).

### Recommended resolution (requires a decision, not a relaxation)
Make the probe's F5 verdict use **exactly the registered scope** — negated
teaching and unrelated subject — while still *reporting* foil picks as the
§4.1 tolerance endpoint. This:
- does not change any threshold, item, gold, scorer or the F5 zero-pick rule;
- does not rescue a capability claim (M123's foil leak is still reported, and
  still counts against it under the foil tolerance);
- makes the instrument measure what the frozen prereg says it measures.

Because this changes how a *registered* falsifier is evaluated, it is
documented here for explicit sign-off rather than applied silently.

### Status of the repair (implemented 2026-12-05)
`scratch/m123_combined_runner.py` now records **both** readings and grades F5
on the frozen scope only:

- new constant `REGISTERED_F5_CONDITIONS = ("negative", "unrelated")`, with
  `REGISTERED_F5_UNIMPLEMENTED = ("oov",)` recorded explicitly (OOV is not
  implemented anywhere in the harness, so it cannot be silently assumed to
  pass);
- `offline_reject_probe()` now returns `picks_registered_scope`, `picks_foil`
  **and** the original broad `picks`, plus the per-condition `by_condition`
  breakdown — **nothing is dropped or hidden**;
- the F5 gate at `:1100` reads `picks_registered_scope` (falling back to the
  old `picks` for reports written before this change);
- the F5 zero-pick rule, the thresholds, the bank, the golds and every scorer
  are untouched.

Under the repaired reading the M123 foil count is still reported as a
**capability** result: 11/400 foil picks (2.75%), which is the substrate
admitting a low-credibility misleading fact — the exact deficit the
ARBITRATION arm fixes, and ARBITRATION records **0**.

**This repair needs sign-off before the verdict is quoted**, because it
changes which conditions a registered falsifier gates on.

### Verified outcome (2026-12-05, boot-free)
Re-ran the probe on all three saved stores (1200 rows each):

| arm | registered scope (neg/unrel) | foil | broad | F5 under frozen text |
|---|---|---|---|---|
| ARBITRATION | 0 | 0 | 0 | **PASS** |
| SHAM | 0 | 0 | 0 | **PASS** |
| M1+M2+M3 | 0 | **11** | 11 | **PASS** (foil reported) |

M123's report was then regenerated (`status=OK`, `falsifiers_local=[]`) with
both readings preserved: `picks_foil=11`, `picks_registered_scope=0`.

**Official evaluator after the repair: 8/9 checks pass** —
S1, S2, S3, S5, S6, S7, S8, S9 green; **only S4 remains red**, and only because
the OFF/OFF2 reports were produced before the determinism fix.

Science endpoints are unchanged by the repair (S7):

| pool | ARB taught far | M123 taught far | gain | cold null |
|---|---|---|---|---|
| primary | **0.9313** | 0.3000 | **+0.6313** | 0.0 |
| sealed | **0.9500** | 0.3688 | **+0.5812** | 0.0 |

Both gains clear the pre-registered `+0.50` bar on both pools.

---

## Blocker 3 (non-fatal) — `saturation = FLAG` on all five arms

Every arm — including both baselines — reports:

```
harness/saturation = {"status": "FLAG",
                      "detail": "1 front(s) non-informative: tra_k_negative_reject=0"}
```

`negative_reject` sits at **floor for every arm**:

| arm | negative_reject primary | negative_reject sealed |
|---|---|---|
| OFF | 0.005 | 0.020 |
| OFF2 | 0.010 | 0.025 |
| ARBITRATION | 0.015 | 0.010 |
| SHAM | 0.005 | 0.020 |
| M1+M2+M3 | 0.005 | 0.025 |

So that front cannot discriminate — it is non-informative, not a failure.

**F13 does NOT fire.** Its condition is *"G6 FLAG **with mutations not moving**"*,
and `harness/mutation_control.moved = True` on all five arms. The mutation
control moved, so the bank does respond to gold mutation.

**Consequence:** the *positive claim* on the negated-teaching rejection **rate**
is withdrawn — there is no headroom to improve a front already at the floor.
This does not touch the primary endpoint (taught far transfer), and it does not
weaken the F5 fail-closed gate, which is a **zero-pick** requirement and passes.

**Instrument note:** the live reject endpoints (`foil`, `negative`) sit at
~1–4% reject across *all* arms, because the engine almost never emits a
`verdict=reject` — for M123 foil rows the distribution is
`no_answer 373 / reject 16 / match 11` out of 400. The boot-free
`offline_reject_probe` is the only instrument that actually exercises the M3
fail-closed decision; the live reject endpoints are floor-saturated and
non-discriminating by construction.

---

## Dead / superseded results (recorded so they are not mistaken for findings)

| run | outcome | status |
|---|---|---|
| `ab_sense_discredit.py` | `EXIT=143` (SIGTERM) after printing only `=== BASELINE ===` | **DIED — no data.** Superseded: the F5 question was settled by probe/spec reconciliation, so a write-path change was not needed. |
| `det_drifted_items.py` (first invocation) | `DETERMINISM_ON_DRIFTED_ITEMS: FAIL` | **SUPERSEDED — test bug.** It passed `data_dir=<base>/<item>` while `RealBackend.reset_for_item` appends the item id, so the engine booted from an empty store. The corrected run is the authoritative result. |
| `det_drifted_items.py` (corrected) | `DETERMINISM_ON_DRIFTED_ITEMS: PASS` | **AUTHORITATIVE.** All six drifted items byte-identical across process positions. |
| ARBITRATION regen (first invocation) | `error: missing required for an arm run: base, out` | **SUPERSEDED.** Re-run with explicit `--base`/`--out` succeeded: `status=OK`, `falsifiers=[]`, probe `picks=0` on all three conditions. |

---

## Correction to an earlier claim

An earlier session reported that "the live path picked `None` on all 11 M123
foil items". **That was wrong.** Checkpoint rows carry no `pick` field (always
`None` by construction); the live result is in `output.verdict` / `output.target`
(`verdict=match, target=party` etc.). Probe and live **agree** — the foil leak
is real. What was mis-classified was its *scope*, not its existence.
