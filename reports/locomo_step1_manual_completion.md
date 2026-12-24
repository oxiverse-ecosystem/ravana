# LoCoMo Step 1: complete manual target-cohort audit

2026-12-23. **This assigned audit slice is complete; overall Step 1 remains
blocked on the previously reported replay/ingestion gates.** JSON companion:
[`locomo_step1_manual_completion.json`](locomo_step1_manual_completion.json).

## Coverage and preservation

| Item | Prior → current |
|---|---|
| Total manually reviewed rows | 12 → 108 |
| Target coverage | **74/74 misses + 32/32 low-F1 passes** |
| Other reviews retained | q64 and q140; not counted in the 106 targets |
| Full ledger membership | 154 → 154 |
| Legacy exact | 80/154 (51.948%) → identical retained trace |
| Token-set F1 | 0.3597793486762869 → identical retained trace |
| New answer measurements | **0** |
| Manual case/source links checked | 252; no unknown IDs |
| Annotation joins | 0 missing IDs; q31/q47 remain explicitly empty |

The threshold is frozen at **exact = 1 and F1 < 0.5**, not <= 0.5. Every target
has a dialogue-grounded review, stage classification, confidence, diagnostic
hypothesis and explicit unresolved internal-cause/candidate flag. Observational
confidence is not confidence that an internal mechanism has been causally proven.
Mixed stages deliberately remain mixed when the historical trace cannot separate
selection, binding, inference and realization. No unresolved default target rows
remain; the remaining uncertainty is stated rather than hidden.

This is manual model-assisted qualitative review, not independent human
adjudication. It does not create an alternate semantic score. Legacy lenient and
strict exact remain substring-based, not equality; token-set F1 is unchanged.
One exposed conversation does not support a conversation-level generalization CI.

## Evidence and findings

- Authoritative notes: [`locomo_step1_reviews.json`](locomo_step1_reviews.json),
  bound to the exact supplied trace hash. The full joined
  [`audit JSON`](locomo_step1_audit.json) contains scores, categories, confidence,
  hypotheses, cited dialogue and reconstructed retrieval spans; its
  [`Markdown`](locomo_step1_audit.md) provides readable per-case reviews. The
  generated local `locomo_step1_audit.jsonl` remains a complete measurement ledger,
  not a replacement evaluator.
- **Source conflicts:** q6 gold says Sunday but D2:1 says Saturday (20 May).
  q95's birthday bowl belongs to Caroline in D4:5, not Melanie. q139's specific
  abstract wall painting/blue streaks belong to Melanie in D17:14/D17:16; Caroline's
  separate abstract-art interest in D17:13 does not repair ownership. q145's
  frightened children are reassured about **their brother** in D18:7, not evidence
  that the injured son had that reaction. q136 also distinguishes an injury
  reported in October from its explicitly September event time.
- **Offsets and alternative support:** D1:14 resolves sunrise and last-year
  timing despite the D1:12 sunset caption; D17:13 supports Caroline's abstract art;
  D5:8 and D12:4/D12:5 establish Melanie's bowls. D17:4 answers the adoption-time
  question, D16:8 answers art duration, and D17:19 answers q140's poetry question.
  D18:15–D18:17 support the post-road-trip walk. These are evaluator-side links,
  not newly observed runtime retrieval IDs.
- **Scoring is not correctness:** q84 and q106 preserve the supported proposition
  despite exact failure. q108, q129 and q152 contain supported answers with
  different wording or poor realization. q96's unqualified camping question
  admits a real alternative episode. These rows remain misses in the frozen ledger.
- **Real defects remain:** q35 and q79 relabel another speaker's experience;
  q53 retrieves all pet names but adds unrelated clauses; q61 omits violin;
  q89 selects conference excitement instead of adoption excitement; q147 loses
  the parent/child role distinction. Low-F1 passes include genuine pollution and
  unsupported rationales (q15/q65), not just verbose correct answers.
- **Evidence limits:** q24/q27's inspected book text/caption does not name
  *Nothing is Impossible*. q57's transgender-symbol label occurs in image-search
  query metadata, not the inspected caption/text. Raw images were not downloaded
  or adjudicated. Do not copy gold or image-search metadata into runtime memory.
  q31 cannot establish identity from absence; q47 has alternative supportive
  dialogue despite an empty annotation. Religion, politics, counterfactual
  necessity and future preferences require uncertainty, not topical certainty.

All 106 target entries were read individually against the joined question,
gold, response, cited turn and available selected-span reconstruction. Surrounding
dialogue was inspected for ambiguous ownership, ellipsis, time and caption cases.
The two existing non-target reviews were preserved. No other conversation's
content was used for the manual review. Full candidate rankings, temporal anchors
and semantic-premise telemetry are still unavailable; this audit cannot recover
unlogged retrieval behavior or identify every earliest internal cause.

## Reproduction and integrity checks

Run from the repository root in PowerShell. Exact timed invocations, source
revision and environment are in the JSON companion; the tree was already dirty.

```powershell
$env:RAVANA_OFFLINE='1'
$env:RAVANA_DATA_DIR="$PWD\scratch\locomo_manual_audit"
$env:PYTHONHASHSEED='42'
uv 'run' 'python' 'scripts\locomo_failure_audit.py' '--trace' 'reports\traces\20261222_full_replay_final\cases.jsonl' '--reviews' 'reports\locomo_step1_reviews.json' '--out' 'reports\locomo_step1_audit.json'
uv 'run' 'python' '-m' 'pytest' 'tests\unit\test_no_silent_dead_code.py' 'scripts\validate_locomo_manual_audit.py' 'tests\unit\test_locomo_replay_integrity.py' '-q' '-s'
```

- Audit regeneration: **0.37082 s**, 60 s cap; 108 reviews attached.
- Final serial validation: **16 passed in 8.59 s**, 9.612 s wall, 120 s cap.
  Includes four local artifact checks plus the existing dead-code and harness suites.
- Checks reject duplicate JSON keys, validate full dataset membership and hashes,
  compare **every original field** in all 154 report/ledger rows to the supplied
  trace, assert target coverage and uncertainty fields, verify annotation sources
  and literal retrieved spans, and resolve all manual source IDs. ID resolution
  alone is not semantic adjudication; that is the purpose of the written review.
- The validator is explicitly invoked from `scripts/`, not auto-discovered by CI:
  the source dataset and trace are local-only. Missing required inputs fail loudly.
  Its initial unit-test location also passed (16 tests, 8.73 s) before relocation;
  no assertions were removed or skipped.

No runtime mechanism, replay implementation, source dataset, raw trace, snapshot,
grader or acceptance bar was changed by this pass. No re-ingestion, answer replay,
new chat probe or template audit was needed for this artifact-review-only scope;
the prior pass's probe/template results remain historical, not rerun evidence.
The earlier [`integrity report`](locomo_step1_integrity.md) is preserved as the
record of the first pass; its 12-review/incomplete-audit status is superseded here.
Resource inventory, fresh ingestion, real-engine isolation/order independence,
ingestion/replay equivalence and subsequent score-bearing cohorts remain pending
outside this assigned slice. No capability promotion or human-level claim follows.