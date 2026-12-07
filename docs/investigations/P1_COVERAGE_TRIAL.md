# P1 coverage trial — and the reason it cannot be built yet

Trialled 2026-12-08, implementing D21's P1 (post-generation claim coverage).
Probe code: `scratch/claim_extractor.py`, `scratch/m17_p1_coverage.py`,
`scratch/m17b_lookup_check.py`, `scratch/m17c_subject_correlation.py`.

## What was built

1. **Claim extractor** (`claim_extractor.py`, pure functions, no engine). Maps
   surface verb phrases to relation types using `VerbLexicon.get_phrases()` plus
   the `CPGConfig.relation_words` map — no new authored lexicon.
2. **Support check** (`m17_p1_coverage.py`). For each extracted claim, resolve
   subject and object to graph nodes and require an edge between them.
3. Two D21 metrics: unsupported-claim rate and answer-preservation rate.

## The extractor works

Validated against the 15 replies already saved from the m11 run, by hand, before
any engine was involved. Two real bugs surfaced and were fixed:

- `"hydrogen is a bit outside what i know"` matched the `"is a"` surface and was
  reported as an `is_a` claim. **An abstention asserts nothing** — now excluded.
- Subject resolution returned auxiliaries (`"are"`, `"intrinsically"`) and clause
  residue (`"that it of"`). Now strips auxiliaries/adverbs and falls back to the
  grounded subject on residue.

After the fixes: 14 claims across 15 replies, **5 abstentions correctly yield
zero claims**, and the fabricated frames are extracted as written
(`(frost) --related_to--> (a wood)`).

## The support check was degenerate, then informative

First run: **unsupported_claim_rate = 1.0 (12/12)**. Every failure was
`"endpoint not in graph"` — including the *subject*, because
`_ground_query("how does the tongue detect taste")` returns the phrase
`"tongue detect taste"`, which is not a node. That number measured the lookup, not
the claims.

After an n-gram lookup fix: 12/12 subjects resolve, 11/12 objects resolve,
**4/12 supported (33%)**. But the resolved head was often wrong
(`"role kidney explained" → "role"`, `"gps determine location" → "determine"`), so
the "supported" verdicts were still not about the claim that was made.

## The actual finding — the subject parser is the blocker

`_ground_query` (`engine_generation.py:2029`) returns multi-word phrases for most
queries. Cross-tabulating subject resolvability against what arm C actually did
(saved m11 data, engine only for node lookup):

| | abstains | generates |
|---|---|---|
| subject resolves to a node | 2 | **2** |
| subject is an unrecognised phrase | **11** | **0** |

**Zero counterexamples.** Not one query with an unresolvable subject generated.

This explains every earlier result at once:

- **Arm C's apparent success (4/15 → 1/15 fabrication) is not evaluation.** On 11
  of 15 queries the subject never resolves, so no proposition can commit, so
  escalation fires. Escalation is declining because the *parser failed*, not
  because it judged the content unsupported.
- **The two queries that do generate with a resolvable subject — `frost` and
  `dew` — both fabricate.** `frost` produced "a wood", `dew` produced "a
  precipitation / a rainfall / an ice".
- So `_cpg_escalate` works only where the subject parser fails, and does nothing
  where it succeeds. That is the opposite of what a monitor should do.

## Consequence for D21

**P1 cannot be implemented yet.** An editor that checks claims against the graph
needs a subject to check *from*; if the subject is `"tongue detect taste"`, there
is no node to anchor the check and every claim fails for the wrong reason (as the
first run demonstrated). Building P1 on top of the current subject extraction
would produce a filter that abstains on 11/15 queries for parser reasons while
still letting `frost → a wood` through.

D21's decision (P1 is the brain-faithful mechanism) is unchanged. Its
precondition changed: **fix subject extraction first.**

## Next, in order

1. **Subject extraction.** `_ground_query` returns verb-bearing phrases
   (`"ocean waves form"`, `"bend sound waves"`, `"reflect infrared light"`). It
   needs to return the head concept (`ocean`, `sound waves`, `infrared light`).
   This is a prerequisite for CPG, for escalation, and for P1 — three mechanisms
   are currently gated on one parser.
2. Then re-run m11 (4 arms). The prediction: with resolvable subjects, escalation
   will fire *less* and P1 will have something to check against.
3. Then implement P1.

## Falsifier for the claim made here

If a corpus is found where the subject does **not** resolve yet the decoder
generates (i.e. a counterexample to the 11/11 in the table), then escalation is
doing something other than reacting to parser failure and this analysis is
incomplete.
