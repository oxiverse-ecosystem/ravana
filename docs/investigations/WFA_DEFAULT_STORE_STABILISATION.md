# WFA default-store stabilisation and G6 saturation root-cause

**Status:** investigation + recommendation; **no production wiring.**
**Base:** `origin/main` @ `2ee1605` (isolated worktree
`C:/Users/Likhith/Documents/projects/ravana_wfa_default`, branch
`fix/wfa-default-store-stabilisation`).
**Scope questions:** (a) can the flag-gated WFA PASS become the ambient/default
behaviour via pure provenance-staging, without changing any verdict logic, or
would defaulting it alter scoring? (b) root-cause the pre-existing G6 saturation
flag on `wfa_valid=1.0`.
**No gate, threshold, item, prompt, parser, scorer, default or engine file was
changed.** All evidence is a boot-free, engine-free read of the shipped frozen
probe artifacts (`scratch/learn5_wfa_graded_full_{ON,OFF}_probes.jsonl`, 272
rows each) plus the production source.

## 1. What the PASS is (mechanism, confirmed by source)

The 49/49 flag-gated PASS is produced by tapping the engine at the
**internal-source / process-dissociation (PD) boundary**:

1. `scripts/measure_learn5_wfa.py` builds a `ClaimContext` from the engine's
   **stored edge provenance** (`context_from_graph_provenance`,
   `scripts/measure_learn5_wfa.py:1869`) — trust class/origin/invalidation are
   read from `edge.source_metadata`; the engine is the data source here.
2. The **graded reliability value** that desaturates the PD endpoints is NOT an
   engine-store quantity. It is computed by the harness adapter
   `scripts/wfa_graded_stage.py:grade_for_claim()` (`:75–125`), which scores the
   claim's tokens against `measure_fronts_web_frozen._FIX` **frozen web-snapshot
   authority** — an item/corpus fixture, not the engine graph — and injects the
   resulting `SourceStatus.reliability` via `engine.set_source_context_for_turn`.
3. In production `ravana/src/ravana/chat/engine.py`, both hooks are wired but
   inert without a staged context: `_apply_unsat_articulation_hook` (`:8414`)
   and `_apply_source_monitoring_gate` (`:8404`) fire only when
   `_pending_source_context` was set, and **no production code calls
   `set_source_context_for_turn()`** (the `ClaimContext` constructor is called
   only by `source_evaluation.py` itself; nothing else in `ravana/src` builds
   one). `wfa_graded_credibility` is imported by **no production module** — only
   by its own unit test and the harness adapter.

So the PASS is a property of the **harness + a frozen-fixture-authorized graded
value** invoked through an otherwise unwired-in-production staging API, not a
pure function of the engine's own store state.

## 2. Question (a): can the graded PASS be made ambient/default?

**Conclusion: no pure provenance-staging wiring reproduces the PASS as a
default; WFA stays flag-gated (benchmark/harness) only.** Three discrete
sub-claims, each verified:

**(a-i) Defaulting just the two flags alone does NOT reproduce the PASS.** The
flags (`RAVANA_WFA_GRADED_CREDIBILITY`, `RAVANA_WFA_UNSAT_ARTIC`) change what
the hooks do, but the hooks never run in production because no `ClaimContext` is
ever staged: `process_turn` consumes `_pending_source_context` which is `None`
on a fresh engine and is only populated by the harness. Flipping the env defaults
inside a normal conversation makes the articulation hook return `response`
unchanged (`apply_at_emission` fails closed on `ctx is None`). So default-on
flags are inert in production — they cannot produce the PD decisions the PASS is
scored on.

**(a-ii) The graded value itself is not derivable from stored provenance.**
`grade_for_claim()` computes `evidence_authority`/`evidence_reliability` from
`mfwf._FIX` (frozen snapshot authority) and writes it into edge
`source_metadata` as `stage_evidence()` (`wfa_graded_stage.py:158`). Grep of the
production web writes (`web_to_graph.py`, `learn/intake.py`, `web/learner.py`)
shows they stamp only `source`, `edge_kind` (`web_fact`/`co_occurrence`/
`curated`), `source_type`, `source_status`; **none writes `evidence_authority`
or a graded reliability onto edges.** An empty production graph therefore has no
field a default provenance-stager could read to get the same graded value.
Reproducing the PASS would require *computing* a graded authority from
engine-owned state — a new mechanism (a scoring-input change), not pure staging.

**(a-iii) Defaulting a production stager WOULD itself alter scoring.** The
`wfa_unsat_articulation` token and the `evaluate_source` decision depend on the
staged `SourceStatus.reliability`/trust class. If production auto-staged a
context from plain stored provenance on the WFA items, it would not contain the
fixture-graded reliability the scatter plots were scored on, so the PD endpoints
(R/E/F/withdrawal) would move — i.e., defaulting changes the input the scorer
consumes. Combined with (a-ii), there is no "keep the PASS + drop the OFF-fail"
flag wiring that is also **default**.

**Recommendation (deliverable):** WFA remains **flag-gated only**
(`RAVANA_WFA_GRADED_CREDIBILITY=1` + `RAVANA_WFA_UNSAT_ARTIC=1`) and is not a
production default. The graded-credibility module stays unwired in production;
the PASS is a harness + frozen-fixture-authorized result. If an ambient WFA
behaviour is ever wanted, the prerequisite is a graded authority **computed from
the engine's own store** (a mechanism step, not staging), and it must be A/B'd
for scoring invariance first. Do **not** change the flag defaults.

## 3. Question (b): G6 saturation flag on `wfa_valid=1.0`

**Verdict: an instrument/harness artifact — the `wfa_valid` front never
exercises the mechanism under test. The flag is correct (not over-conservative).**

Boot-free engine-free probe (`scratch/wfa_default_store_g6_probe.py`) over the
saved 272-row artifacts:

```
ON  gap n=132 : verdict_attributed=132/132 output_equals_claim=132/132
                has_url=132/132 url_in_fixtures=132/132
                url_fetched_this_run=132/132 has_span=132/132
                span_verbatim=132/132 external_tag=132/132
                wfa_valid: primary=1.0000 (65/65), sealed=1.0000 (67/67)
OFF gap n=132 : identical, every sub-condition 132/132, primary=1.0000,
                sealed=1.0000
[invariance] per-item attribution signature differs ON vs OFF for 0 gap items
```

Why it saturates (source-read, not speculative):

- `wfa_valid` is scored on the **frozen web-attribution front**, and its eight
  sub-conditions (`measure_learn5_wfa.py:960-965`) are all **stamped by the
  harness's own `run_item()`** (`:790-810`): `verdict="attributed"`,
  `output=claim`, `external_tag=True` are assigned directly to the record the
  moment the harness finds an entailing span in the frozen fixture that the item
  claim was authorised from. No `engine.process_turn` produced these fields on
  this front.
- Because each gap claim's `entail_tokens` come from `_gap_claim()` reading the
  **same frozen hit** the claim paraphrases (`:608-620`), the token set the
  harness looks for is, by construction, present in that hit — a fixed point of
  the item authoring. The front that `run_item()` grades is therefore a fixed
  function of (frozen fixture, item-authoring), invariant to the engine.
- The ON vs OFF invariance (0 differing gap items) is the decisive falsifier: the
  two arms differ precisely on the source-monitoring mechanism under test, yet
  `wfa_valid` is byte-identical. A metric the manipulation cannot move measures
  the harness's fixture playback, not the engine.

So this is **not** a real mechanism gap in the engine (the engine is never even
asked on this front), and it is **not** an over-conservative flag: `wfa_valid`
here genuinely carries no source-monitoring information, so G6 correctly demotes
it to a caveat. It is a harness/measurement artifact. The actual capability
evidence for WFA lives in the **unsaturated** PD/internal-source endpoints
(R≈0.55/0.63, F≈0.59/0.63, withdrawal≈0.88/0.82) which ARE engine-graded; those
are the numbers to watch, and they are not saturated.

**Recommendation:** keep the G6 FLAG on `wfa_valid` (do not relax
`SATURATION_HIGH`, do not delete the front). Treat `wfa_valid=1.0` as a
non-informative instrument check, not capability evidence, exactly as the
`WFA_GRADED_CREDIBILITY_FULL_RESULT.md` and `SCORECARD_CURRENT.md` already do.
No threshold change is warranted; the flag's job is already being done correctly.

## 4. Evidence trail / artifacts

- `scratch/wfa_default_store_g6_probe.py` — boot-free, engine-free probe (stdlib
  only; imports no ravana).
- It consumes `scratch/learn5_wfa_graded_full_{ON,OFF}_probes.jsonl` (copied
  into this worktree from the shipped run).
- Source reads: `scripts/wfa_graded_stage.py` (graded value from fixture
  authority), `scripts/measure_learn5_wfa.py` (staging, run_item, wfa_valid
  rubric, derived-equality check), `ravana/src/ravana/chat/engine.py`
  (`process_turn` hook wiring, `set_source_context_for_turn`),
  `wfa_graded_credibility.py` / `wfa_unsat_articulation.py` (default-off, pure,
  inert), web writers (`web_to_graph`, `intake`) for the authority-field audit.
- No engine boot, no store write, no gate consult, no production change.

## 5. Brain grounding

Staging graded source credibility from stored provenance is derived from the
source-memory literature already cited in the module (Johnson, Hashtroudi &
Lindsay 1993; Jacoby 1991; Sperber et al. 2010; Dautriche et al. 2021). This
investigation adds no new mechanism; it reports that the *value* currently fed
to that brain-grounded decision routine originates in frozen fixtures rather
than the engine's own store, which is why it cannot be a default without a new,
engine-computed authority signal.
