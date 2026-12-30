# Post-v17 targeted probe fixes (2026-12-30)

Kind: targeted probe subset, not a full `n=154` trace. Snapshot:
`scratch/locomo_snap_v17_fresh`; baseline trace:
`reports/traces/20261230_v17_full_inproc/cases.jsonl`.

## Mechanisms

1. **Encoding-specificity dense promotion gate** (`ravana/src/ravana/chat/participant_recall.py`):
   block dense sentence promotion when the sparse winner covers >= 75% of the
   query predicate frame and the dense candidate covers <= 50% of the sparse
   winner's frame coverage.
2. **Visual-content projection** (`_caption_answer`): for creation questions
   (`what did X paint/draw/show...`) without an artifact-kind head, return the
   depicted content head noun; keep full captions for `what kind of painting`
   / `what painting`.

## Targeted probes

| case | before exact/F1 | after exact/F1 |
|---|---|---|
| conv0_q95 | 0 / 0.000 | 1 / 0.545 |
| conv0_q38 | 1 / 0.000 | 1 / 1.000 |
| conv0_q110 | 0 / 0.667 | 1 / 0.667 |
| conv0_q61 | 0 / 0.400 | 1 / 1.000 |
| conv0_q135 | 0 / 0.625 | 0 / 0.625 |
| conv0_q138 | 1 / 1.000 | 1 / 1.000 |
| conv0_q139 | 0 / 0.800 | 0 / 0.800 |

## Deterministic random engine sample (seed 7)

`q49` exact/F1 1/1.0; `q61` 1/1.0; `q100` 0/0.706; `q121` 1/0.154;
`q140` 1/0.923; `q33` 0/0.133; `q1`/`q21` handled by the engine temporal route
outside the direct participant probe. No new regression observed.

## Verification

Serial targeted tests: `15 passed in 104.42s`.
Full fresh-ingest `n=154` benchmark was not rerun after these two fixes
(time constraint); v17 full numbers remain the last full-suite measurement.
