# Step 1 evidence integrity — partial / blocked

Source revision `a31b3c0a0a6cb94a278121d9c30b70323e291661`, dirty working tree.
Pre-existing runtime edits were retained, not authored by this pass.

## Results, not a capability claim

| Measure | Supplied baseline | New answer run |
|---|---:|---:|
| Legacy exact, n=154 | 80/154 (51.948%) | unmeasured |
| Token-set F1 | 0.359779 | unmeasured |
| Remaining misses | 74 | not replayed |
| Passes with F1 < 0.5 | 32 | not replayed |

Seed 42; exposed conversation 0. No meaningful conversation-level 95% CI can be
estimated from one exposed conversation. Partial-subset averages do not replace
full-suite scores. Strict exact is still substring containment, not equality.
No official compatibility, human-level or continual-learning claim is made.

The [complete audit](locomo_step1_audit.md) joins all 154 rows to dataset evidence,
including composite annotations; two annotations are empty, none reference
missing turns. It preserves original scores and diagnoses missing provenance as
unresolved. Twelve manual notes are trace-hash-bound in `locomo_step1_reviews.json`.
They are evaluation artifacts only and never enter runtime memory. This is **not
an exhaustive manual causal audit** of the 74 misses.

Key reviewed distinctions: q89 selects conference excitement rather than adoption;
q53 contains all pet names but also irrelevant clauses; q65 passes lenient exact
with an unsupported hiking explanation; q139 relabels Melanie's first-person
statement as Caroline's, while the question/annotation themselves conflict.
q95 and q145 also have source/referent conflicts. q140 demonstrates valid support
outside its annotation, so annotation mismatch must not be called retrieval failure.

## Reproducible PowerShell invocations actually run

From the project root (native arguments quoted). `PYTHONHASHSEED=42` was set before
the final probe and retained for subsequent commands. Engine seed is 42.

```powershell
$env:RAVANA_OFFLINE='1'
$env:RAVANA_DATA_DIR="$PWD\scratch\locomo_step1_audit"
uv 'run' 'python' 'scripts\locomo_failure_audit.py' '--trace' 'reports\traces\20261222_full_replay_final\cases.jsonl' '--reviews' 'reports\locomo_step1_reviews.json' '--out' 'reports\locomo_step1_audit.json'
```

Audit: exit 0, **0.386 s**, 60-second command cap. Outputs JSON/Markdown and a
complete `reports/locomo_step1_audit.jsonl` ledger (JSONL may be gitignored).

```powershell
Copy-Item 'scratch\locomo_snap' 'scratch\locomo_step1_snapshot_copy' -Recurse -ErrorAction Stop
$env:RAVANA_OFFLINE='1'
$env:RAVANA_DATA_DIR="$PWD\scratch\locomo_step1_snapshot_copy"
uv 'run' 'python' 'scripts\locomo_replay.py' '--ask' '--data-dir' 'scratch\locomo_step1_snapshot_copy' '--failed-from' 'reports\traces\20261222_full_replay_final\cases.jsonl' '--out' 'reports\traces\locomo_step1_failed\cases.jsonl' '--limit' '1'
```

Replay: exit 1, **8.991 s**, 120-second cap; rejected schema/source/dataset identity.
Earlier attempt before blocked-trace support also rejected in 9.196 s. Baseline
`scratch/locomo_snap` was not edited or re-signed. Final attempt leaves `meta.json`,
empty `cases.jsonl` and `summary.json` with `status=blocked`; **n=0 is not a score**.

```powershell
$env:RAVANA_OFFLINE='1'
$env:RAVANA_DATA_DIR="$PWD\scratch\locomo_step1_tests"
uv 'run' 'python' '-m' 'pytest' 'tests\unit\test_no_silent_dead_code.py' 'tests\unit\test_locomo_replay_integrity.py' '-q'
```

Final serial run: **12 passed in 8.58 s** (wall **9.658 s**, 120-second cap),
including explicit truncated-tail recovery. Earlier serial run: 11 passed in
9.50 s; initial focused nine-test run: 0.71 s. Harness tests use controlled
engines/process fixtures; they do not certify real-engine ingestion/replay equivalence.

```powershell
New-Item -ItemType Directory -Path 'scratch\locomo_step1_probe_temp' -Force | Out-Null
$env:TEMP="$PWD\scratch\locomo_step1_probe_temp"
$env:TMP=$env:TEMP
$env:RAVANA_OFFLINE='1'
$env:RAVANA_DATA_DIR="$PWD\scratch\locomo_step1_probe_final"
$env:PYTHONHASHSEED='42'
uv 'run' 'python' 'scripts\chat_probe.py' '--isolated' '--out' 'reports\locomo_step1_probe.txt' '--json-out' 'reports\locomo_step1_probe.json'
uv 'run' 'python' 'scripts\template_audit.py' '--top' '3'
```

Commands were separate calls, not concurrent. Probe: exit 0, **45.956 s**,
120-second cap. The probe overrides DATA_DIR with its own fresh temp directory
under the declared TEMP root. Transcript reviewed: correct Pip recall; malformed
bee sentence, unjustified "back to hello", and three template hits remain.
20 turns: repeat-shape 0, thread diagnostic 0.900, one echo, no empty replies or
leaks. These diagnostics are not an answer-quality benchmark or a measured delta.
Static template audit: exit 0, **5.368 s**, 60-second cap; 614 authored-prose
literals / 57,869 literals (434 reply, 164 question, 16 slot). No runtime mechanism
was changed to alter these counts.

After the final functional edit, repeated the probe command with output paths
`reports\locomo_step1_probe_final.txt` and `reports\locomo_step1_probe_final.json`:
exit 0, **44.364 s**. Reviewed the final transcript: the same listed defects and
diagnostic counts remain (template 3 → 3, thread diagnostic 0.900 → 0.900).
Repeated `uv 'run' 'python' 'scripts\template_audit.py' '--top' '3'`: exit 0,
**6.596 s**, counts unchanged (614 → 614). `git diff --check` on the changed
tracked harness/documentation files exited 0.

## Remaining work / promotion blockers

- Complete manual source audit of every miss and relevant low-F1 pass; candidate
  absence and temporal provenance cannot be reconstructed from old trace excerpts.
- Audit semantic resource and learned-cache dependencies, supply a complete
  resource-file manifest, then ingest into a **new empty isolated directory**.
  No new valid snapshot was produced. Conservative invalidation is deliberately
  more expensive than the old narrow signature.
- Validate all persistent state coverage and absolute-path references in restored
  objects; fresh-process/store-copy unit tests are not proof of hidden-state isolation.
- Run real-engine order controls, failure-first replay, low-F1 cohort, retained
  passes and same-code independent-ingestion equivalence. There is no new LoCoMo
  score and no justified old→new capability delta in this pass.
- Comparability and broader membership remain unverified. Keep LoCoMo active;
  unchanged objectives are ≥85% frozen local exact and ≥87.9 comparable F1.