# LoCoMo evidence integrity specification (2026-12-23)

This is evaluation engineering, not a cognitive mechanism or a neuroscience claim.
No answer-path change is authorized by this document. The inspected primary local
sources are `scripts/eval_longmem.py`, `scripts/locomo_replay.py`, the supplied
154-row trace, and conversation 0 in `locomo10.json`.

## Frozen protocol

Development membership: all conversation-0 QA entries with non-null question and
answer, numbered in dataset order (including categories 1–5). Seed 42, dim 64,
baby mode, offline. Preserve historical grade and all three diagnostics: lenient
and strict are substring containment, not equality; F1 uses token sets. No
official-comparability or human-level claim follows from these numbers. Broader
split and prior exposure remain unverified; do not inspect other conversations.

## Computation and falsifiers, specified before changes

Audit: join each case ID to dataset QA, validate question/gold/category, then
resolve every annotated `Dsession:turn` (including semicolon composites) to
speaker, full text, caption and session date. Missing annotations are explicit.
Trace excerpts can locate candidate source spans by literal containment only;
this is an evaluator-side provenance reconstruction, never semantic support or
runtime inference. Ambiguous matches remain ambiguous. Annotation mismatch is
not proof of retrieval failure. Missing candidate/time diagnostics imply an
unresolved cause, not a guessed stage. Cost O(cases * dialogue turns).

Ledger update: L_new[id] = measured[id] when present, otherwise L_old[id], with
measurement-source provenance retained. Reject duplicates, unknown IDs and
question/gold/category drift. Do not label carried rows as newly measured.

Trace durability: exclusive-create output, flush and fsync every completed row;
write metadata before execution and a running summary after each row. Abrupt
interruption may leave a partial final line, never discard earlier complete rows.
Equivalence requires identical membership, question/gold/category, responses and
scores; regression diff reports matched gains/losses/F1 decreases and unmatched
membership separately, without treating improved wording as failed equivalence.

Controls: composite/empty/missing evidence, duplicate/drift rejection, interrupted
trace recovery, compare with output, partial-ledger preservation. Snapshot guards
must reject missing version metadata; do not upgrade old snapshots by re-signing.
Independent QA must not reuse mutable query state. A fresh process and copied
store per case is the conservative reference, at higher startup/disk cost.

## Limitations

The legacy trace lacks temporal provenance and most ranked candidates. An
exhaustive evidence join is not an exhaustive causal diagnosis. Manual review and
new instrumentation are still necessary before corresponding mechanism changes.
Snapshot resource dependency discovery and fresh-ingestion equivalence must be
validated before promotion; no gate is relaxed to avoid ingestion cost.

## Observed storage routing control (2026-12-23)

Python file-access instrumentation found source-root writes to `case_dist.json`
and `definitions.jsonl`, even with `RAVANA_DATA_DIR`. Before further ingestion,
the harness must seed byte-for-byte copies into its isolated store, redirect
these existing stores there before engine construction, and reject writes to
shared project state. The algorithms and seed content are unchanged. Copies
become part of the frozen store, not live semantic dependencies. Falsifiers:
shared file bytes change, a query reads another query's updates, or an attempted
shared write is swallowed by a runtime exception handler. A BaseException guard
must stop the measurement; denying a write and continuing is not valid evidence.
File-access observation does not cover native-library writes or unexecuted paths.