# RAVANA autonomy directive — failed benchmarks

Standing instruction from Likhith (2026-11-29):

Do not stop working on failed benchmarks because one experiment returned FAIL,
NO-GO, or a falsifier. A negative result means: record it, then open the next
distinct hypothesis.

## Rules

1. Always keep **at least two parallel workstreams** active on failed benchmarks
   while any failed benchmark remains. Do not idle just because one long run is
   in flight.
2. Treat every negative result as information: root-cause it, then dispatch or
   start a new scratch experiment. Never report “blocked” while a new falsifiable
   hypothesis exists.
3. Scratch first. Implement behind a default-off flag only if the experiment
   clears pre-registered controls. Never change a gate, threshold, rubric, item,
   prompt, or scoring rule to manufacture a verdict.
4. PR/merge/documentation work is bookkeeping, not progress. Do not let it
   replace starting the next experiment.
5. A benchmark is closed only when it PASSES under shipped controls, or when no
   remaining falsifiable hypothesis exists and that is explicitly documented.
6. Give consolidated reports at milestones or when asked; do not ask for
   decisions that research or a scratch experiment can settle.
7. If the user says “continue”, resume from this directive without re-asking.

## Active failed benchmarks

- WFA: FAIL (PD/forced-choice gates; source attribution fixed but articulation unresolved).
- RSI: FAIL (arbitrary hash-picked gold target; needs new relation-induction or benchmark-safe input).
- TRA: FAIL (flat transfer under combined M1+M2+M3).
- TRA-K: mechanism replication PASS at 20/pool; full-bank run pending.

No threshold or gate was changed to obtain any verdict.
