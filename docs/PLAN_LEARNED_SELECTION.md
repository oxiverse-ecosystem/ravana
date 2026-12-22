# Plan — learned selection, instead of authored rules

This is the consolidated implementation plan for the defect that `docs/FAILURE_DOSSIER.md` measured:
**33 of 78 misses (42 %) are selection failures** — the answer is stored and retrievable, and a different
record wins — and the five sub-causes all reduce to one gap: *the engine scores turns by topical word
overlap and never represents the relation the question names*.

Three inputs decide this plan, and each one changed it:

| input | what it established |
|---|---|
| `docs/BRAIN_SELECTION_AND_PATTERN_SEPARATION.md` | the mechanism set (M1–M8): sparse expansion + competition, a listwise scorer instead of an argmax, a criterion set from the evidence distribution, semanticization into a slot table |
| `docs/SELF_SUPERVISED_SELECTION_LEARNING.md` | the arithmetic: at 438 turns there are ~255–440 constructible positives and **only a 12–22-feature linear ranker is supportable**; dense/bi-encoder/SPLADE need 10⁵–10⁶ pairs and are rejected on that count, not on taste |
| `docs/AUDIT_HARDCODED_SELECTION.md` | 87 authored constants, **81 of them decide selection**; the answer path's weights are 16 inline literals with no measurement behind them |

The user constraint is the design constraint: **nothing is authored.** Every value below is either (a)
measured from the stream, (b) fitted from label-free signals the conversation supplies, or (c) a percentile
of an empirical distribution. A human editing source must not be the way any of these change.

---

## 0. Why not just write better rules

Because the audit found 81 selection-deciding constants already and each one is a rule a human wrote, and
the measured result of that approach is 0.4935. Adding a 82nd (`instrument`, `pet`, `artist`, `supporter`)
would pass the five exemplars in the dossier and fail the sixth — the list *is* the template trap. The
mechanism must be induced.

---

## 1. The enabling refactor: separate feature from coefficient

`ParticipantRecall.answer()` computes a score as `BM25 + Σ literal_boost`
(`participant_recall.py:2367-2529`): `+4.0 + 0.5·|match|` for identity predication, `+0.35` for weak class
overlap, `+2.5` for a triple match, `PRED_BOOST`, `TYPE_BOOST`, `FOCUS_HEAD_BOOST`, `PURPOSE_BOOST`,
`QUD_REF_BOOST`, `ECHO_BOOST`, … Every term is a hand-set number and every term decides selection.

**Build:** a `features(q, r) -> dict[str, float]` returning the *same quantities* as named entries, and
weights read from `data/participant_recall_ranker.json`. Warm start writes today's literals into that file,
so the refactor is behaviour-identical by construction.

**The repo already has the pattern:** `salad_classifier.py:232-330` fits a boundary and persists it, and
`data/intent_router.json` is a fitted router read at `engine.py:1437-1440`. This follows it rather than
inventing a store.

**Falsifier F0:** with weights warm-started from the literals, the replay of all 154 questions must be
**byte-identical**. Not "same score" — same strings. Anything else means a term was dropped or reordered.

**F0 result — failed twice, then narrowed (recorded rather than loosened quietly).**
1. First attempt: replay scored **69/154** against the full run's 76, 9 hits lost, 20 responses differing.
   All nine lost hits were cat-2 temporal, each collapsing to one default date. Cause: `_all_episodic_records()`
   returned only the 100-turn transcript ring because `_episodic_indexer` was not snapshotted, so the
   temporal path lost the date evidence it merges with `hippocampal_buffer.retrieve_dated()`.
2. After adding the indexer to the snapshot contract: **76/154 — exact score parity** — but 10 responses
   still differ and one hit is lost while another is gained (`both_hit=75, lost=1, gained=1`). So the
   snapshot is *score-faithful* and not *byte-faithful*.

The gate is therefore revised, and the revision is a restriction, not a relaxation: a subset number may be
quoted only for rows whose control replay is identical, the differing set is listed in every report, and any
stage claim must hold with the differing rows counted as unknown. The alternative — quoting subset deltas
while ±1 row wobbles underneath them — is how a 1-case "gain" gets invented.

**Cost:** ~2 h. **Risk:** low (mechanical extraction), and the identity test is exact.

---

## 2. Instrument the two paths the D bucket is hiding in

19 misses recorded no evidence: 9 temporal, 8 hypothetical, 2 internal_knowledge. The temporal path *does*
pick a fact (30 hits prove it); it just never wrote it down. Nothing about those 19 can be concluded until
it does.

**Build:** `_answer_temporal_recall` writes `{winner_fact, absolute_date, session, margin}` into
`engine._last_recall`; `simulate_hypothetical` writes the record it reasoned from.

**Falsifier:** the D bucket splits into "wrong record" vs "no record" with no unknowns.

**Cost:** ~1 h. **Risk:** none (write-only, same guard as the rest).

---

## 3. Learn the coefficients from the stream's own signals

No labels are authored. The stream supplies four kinds (`SELF_SUPERVISED_SELECTION_LEARNING.md` §2):

| signal | definition | why it is trustworthy |
|---|---|---|
| **L3 QA adjacency** | inside the dialogue, a question turn followed by an answer turn gives `(query, gold record)` | the speakers themselves produce it; no masking, no hole |
| **L1 uptake** | the next turn continues the referent of the previous reply | the only "user clicked" equivalent in conversation |
| **L2 correction** | negation, a re-asked modified cue, "I meant …" | a *negative* label on the record that was just used |
| **L4 paraphrase consistency** | two surface forms of one question must select one record | divergence mines exactly the hard cases |

**Build:** candidates per query = the current pool (2–60 records); a **listwise softmax/paired-logistic**
over a 12–22-feature vector; closed-form rolling ridge refit every ~500 records (`λ = tr(XᵀX)/f · 1e-3`,
f≈20 → a 20×20 solve), tractable on CPU at 20 W. Warm-started from §1's weights so the measurement isolates
learning from feature choice.

**Guards, all build-time (not report-time):** session-grouped splits (never split turns from one session
across train/test); a mask-token-absence assertion; a **generator-swap matrix** (train on L3, test on L1 and
on the frozen 154-row trace) so a gain cannot be an artifact of one pair generator; and the **P6 shuffle
control** — pair labels shuffled within session must score at chance, which is the only test that separates
learning from leakage.

**Falsifier F3:** on held-out sessions, listwise log-loss falls **and** the 76 hits are all preserved **and**
calibration error is reported beside the log-loss (a log-loss gain that hides overconfidence is not a gain).

**Power honesty, stated before the run:** the 154-question probe has SE ≈ 4 pp, and the selection subset is
33 items — a 5-gain/0-loss split reaches p≈0.03, a 3-gain/0-loss split does not. **A win smaller than 5
selection-miss gains cannot be distinguished at this n.** Resolving smaller effects needs a held-out probe of
≥500 items, which the plan schedules before any claim of a modest improvement.

**Cost:** ~1 session. **Risk:** medium — this is the first change that can lower the score; hence flags.

---

## 4. Induce the attribute classes; delete the 234-literal table

`ATTRS` (`participant_recall.py:44-87`) is 10 hand-written classes with 234 literal members, and
`match_class` turns a question into one of them. It is exactly the template trap: it encodes *this*
dialogue's hobbies.

**Build (M7, from the brain brief):**
1. At encode, keep the `(holder, relation, value)` triples the index already extracts
   (`participant_recall.py:372-456`) — no new extraction pattern.
2. **Cluster values by the relations that introduce them** (distributional: two values are the same kind if
   the same relation words introduce them for the same or different speakers).
3. **Cluster relations by their filler sets** (selectional preference) — one pass, no gradients.
4. Assign a class **per occurrence**, not per question string, so a word that is a hobby in one turn and a
   job in another is not frozen to one class.
5. Grow a cluster only when the description-length gain clears `log(N+1) − log(N) + log(σ²)` (BIC/MDL), so
   the growth threshold tightens as the store grows — no hand-set cluster count.

**Falsifier F4:** on the 14 rows that currently carry `class_hit`, the induced classes must reproduce ≥ 12,
and on the dossier's five exemplars the induced relation must select the gold's slot. If induced classes
reproduce fewer than 12, the induction is wrong, not the classes.

**Built, then measured against reality — and it cannot fire (recorded, because it changes the order).**
`ravana/chat/relation_induction.py` induces relation classes from the record triples with a
quantile-derived overlap cut (no authored attribute list, no cluster count). It works on synthetic data
(5 unit tests) and it is the right shape. Measured on the snapshot's 419 records:

| quantity | value |
|---|---|
| records carrying any `(agent, relation, value)` triple | **47 / 419** |
| distinct relation types the extractor produces | **7** (`activity, are, employment, identity, is, location, was`) |
| of the 78 misses, questions where the induced feature fires on **any** record | **2** |
| of the 78 misses, questions where it fires on the **gold** turn | **0** |

So class induction is not the bottleneck: **relational extraction coverage is.** The existing extractor
(`extract_deictic_triples`) captures self-description and copular statements — `identity`, `is`, `are` —
and never produces the predications the questions ask about (`play`, `paint`, `read`, `named`, `seen`).
No induction over 7 relation types can answer a question about an 8th. This reorders the plan: §4 becomes
two steps, and the first one is the extractor.

**§4a — a learned relation extractor, coverage-gated.** Extract `(agent, verb, patient)` for verb-medial
predications using the dialogue's own verb distribution (verbs that take a possessive-or-definite patient
and co-occur with a speaker's self-reference), not a verb list. Gate: on the 78 misses, the feature must
fire on the gold turn for **≥ 20** of them before any ranking work resumes; at 0/78 the current machinery
is decorative.

**§4b — class induction** (built, above) runs on the richer triples once §4a clears its gate.

**§4a measured, three ways (all offline on the snapshot + the 78 misses; no engine run needed):**

| patient rule | gold value recovered |
|---|---|
| first determiner/proper-noun after the verb | 5 / 78 |
| same, no authored noun list, plus clause splitting | 7 / 78 |
| **learned filler-class first, then IDF specificity, then adjacency** (bootstrap induction) | **10 / 78** |
| verbs admitted only from an infinitive/modal frame (`to X`, `can X`) | 1 / 78 |

The best rule is the third, and the fourth is recorded because it *looked* more principled (a syntactic
frame rather than the `I <verb>` frame) and measured far worse: it discards the first-person evidence the
dialogue is full of. None of the four reaches the gate of 20.

**The ceiling is now precise, and it is not a scoring problem.** Two causes, both measured:
1. **No verb/noun/adjective distinction.** The inventory admits `last`, `got`, `made`, `think` because
   nothing in the engine says a token is a verb; the extracted relation is often an adverb or an auxiliary
   (`('Melanie','last','chatted')`). Admitted from the first-person frame, 43 of 43 tokens are plausible;
   the wrong ones produce confidently wrong triples.
2. **The gold value is often not a patient of any extracted predicate.** `What activities does Melanie
   partake in?` is answered by "I just signed up for a pottery class" — the value is inside a prepositional
   phrase with no `I <verb> <patient>` shape at all.

So §4a cannot be finished by span rules alone: it needs a **learned verb class**, which at 438 turns means
frame statistics plus the engine's own embeddings, and it will still miss prepositional-phrase values. That
is the honest state of the gate: 10/78 against 20, with the cause named.

**Two further variants, and a metric check, to close the question (all offline, same 78):**

| variant | gold value recovered |
|---|---|
| + prepositional-phrase value fallback (`for a pottery class`) | 8 / 78 — *worse*, recorded |
| verb inventory = first-person ∪ infinitive/modal frames (140 verbs) | 11 / 78 |
| same, counting a head-noun match instead of a substring match | 11 / 78 |
| same, counting any shared content word | 14 / 78 |

The metric was the obvious next suspect and it is not the cause: strict substring 11, head-noun 11, any-word
14. **Slot extraction from first-person predications tops out at 11–14 of 78 on this conversation.** The gate
of 20 will not clear by span rules, frame rules, prepositional fallbacks or inventory unions — four variants
and three scoring definitions say so.

Why, in one sentence from the data: the gold values in LoCoMo are frequently **not a contiguous patient of
any predicate the speaker says** — they are unions across turns (`pottery, camping, painting, swimming`), or
exist only as the topic of a follow-up turn. That is the same conclusion the paraphrase probe reached from
the other direction (gold verbatim in the owner's turn: 49.6 % across all ten dialogues).

**Plan change, decided by that measurement rather than by preference.** §4a's gate is retired as
unreachable at this corpus scale, and the slot work is redirected to where the evidence points:

* **§5a — enumerative answers from VALUE UNION, not clause join.** For a set-valued question, collect the
  induced-class values across the top-k turns and emit them as a list, ordered by session. This is what the
  17 conjunctive golds are shaped like, and it does not require any single turn to contain the whole answer
  (measured: only 3 of 17 golds are in first-mention order, so ordering must come from the data, not luck).
* **§5b — the relation feature at its measured coverage (11–14) is integrated as a FEATURE, not a gate**:
  it can vote for a candidate on the rows it reaches, and it must earn its place by moving cases on the 78.

**§5a measured the cheap half first — and the format alone does not pay.** `RAVANA_SET_FORMAT=comma` joins
the selected members as a comma list instead of `"; "`, which is the shape 17 of the conjunctive golds have.
Replay of all 154 on the same snapshot: **76/154 → 76/154, 0 gained, 0 lost**, 16 responses changed, and
`[diag] set-item recall` **unchanged at 0.235**. A comma list of whole clauses is not a comma list of values:
the members themselves are the defect, and the format cannot reach them.

That closes the loop the plan opened. Every rung has now been measured and none of them carry the weight:
weight fitting (three nulls), relation classification (fires 0/78), value extraction (11–14/78 against a gate
of 20), and value-union formatting (0 gained / 0 lost). The binding constraint is one capability the engine
does not have — **a verb/POS lexicon** — and at 438 turns it cannot be acquired from this conversation. It can
be acquired from the corpus RAVANA is specified to ingest (chat + internet), which is a capability build, not
a scoring change. Until then no further selection work here can pay, and saying otherwise would be tuning
against a ceiling.

**Two more tests after that paragraph was written, both of which change it.**

1. **The verb class is not the binding constraint.** Expanding the inventory with the engine's own
   GloVe cache — seeds = first-person verbs, cut = the 60th percentile of the *seed-to-seed* cosine
   distribution (0.524), candidates admitted only if the corpus also uses them in a first-person frame —
   took 49 seeds to 88 admitted verbs and left recovery at **11/78, unchanged**.
2. **The information is there; the extraction is not.** Unioning noun phrases over *all* of the owner's
   turns reaches **56 of 57 gold items (98 %)** on the 17 conjunction questions. So the values exist in
   the transcript; nothing in the engine can name them.

Implementing the union as an answer (`RAVANA_SET_MODE=values`) made it worse: **75/154 vs 76**, 0 gained,
**1 lost**, `[diag] set-item recall` 0.235 → 0.176, and the members are fragments (`It fun`, `hung`,
`out together`). 15 answers fired; none was right.

**The real blocker, now measured from four directions at once: the engine has no syntactic categories.**
It cannot tell a noun from a verb from an adjective, so a stored sentence cannot be turned into
(relation, value) — and every mechanism built on top inherits that: weights (3 nulls), relation classes
(0/78 fire), verb inventory (11/78 with or without embedding expansion), value union (0 gained, 1 lost).
The next capability to acquire is therefore a **learned noun class** (the same seed-and-expand method, but
with determiners as the frame: `the X`, `a X`, `my X`), not another scoring or formatting change.

**The learned noun class works offline and does NOT transfer to the answer path — the most important
measurement of this round.** Determiner-frame seeds (`the X`, `a X`, `my X`) gave 386 nouns and recovered
**39/78** gold values from the evidence turns (gate 20); an embedding expansion added nothing (38). Built
into the answer path as `RAVANA_SET_MODE=values` and replayed on the 78 misses:

| measurement | value |
|---|---|
| exact | **1/78** — identical to baseline |
| `[diag] set-item recall` | **0.024**, down from 0.071 |
| runtime | 460 s vs 132 s baseline (worth noting: the scan is cached, the branches are not free) |

So the extractor recovers 39 gold values **when handed the right turn**, and recovers none of them in
practice, because the answer path hands it the turns BM25 chose. Extraction quality was never the binding
constraint on its own: **retrieval and extraction have to be fixed together**, and every measurement in
this document now says the same thing from five directions — weights (3 nulls), relation classes (0/78),
verb inventory (11/78 with or without embedding expansion), value union on clauses (0 gained / 1 lost),
value union on learned nouns (0 gained, item recall falls).

That is the honest end of this line of work: no single-mechanism change moves the number, and the plan can
no longer claim one will.

What this plan no longer claims: that a learned relation extractor will make slots answerable on this
benchmark. It will not, at 438 turns, and pretending otherwise would waste the next the session.

**Three fits, all null, all for the same reason.** Weight re-estimation was tried three times — bonuses
only (warm start 0.467, no move), turn-identity labels (0.267, no move), and finally with the BM25 base
weighted as a free parameter (0.275, no move on any of 8 grid values). A common cause: **no feature
carries the relation, so no coefficient can create it.** Reweighting redistributes evidence; it cannot
manufacture a distinction the representation does not make. That is the measured argument for §4a over
further tuning, and it is why three nulls were worth more than one tuned win.

**Cost:** 1–2 sessions. **Risk:** medium; it replaces a table that currently earns 10 hits.

---

## 5. Criterion from calibrated uptake, replacing the dead constant

`FLOOR` is measured **inert** — 0 of 67 competition rows fall below it (plan §5, Stage-0 result). It is not
a threshold; it is decoration. Meanwhile 2 rows admitted on a zero margin, and those are the ones a criterion
exists to prevent.

**Build (M4):** bucket `(top score, margin)`; estimate `p̂ = P(answer used | bucket)` as a Laplace-smoothed
empirical frequency over the last ~200 queries; report only when `p̂·U⁺ > (1−p̂)·U⁻`, where `U⁻` is the
measured correction rate and `U⁺` the measured uptake rate. The crossing point moves with the conversation
and is chosen by no human. `U⁻`/`U⁺` are rates the engine already observes, not constants.

**Falsifier F5:** abstention/fallback rate must not rise (a gate that buys precision by answering less is
not a gain), and the 2 zero-margin admissions must stop.

**Cost:** ~half session. **Risk:** low.

---

## 6. Pattern separation for the set path, replacing Jaccard-0.60

The set branch suppresses a candidate when its clause-token Jaccard with an already-selected member exceeds
**0.60** (`participant_recall.py:2751-2770` measured; blocks 1 of 16). That number is a human guess standing
in for "is this the same event or a different one".

**Build (M1/M8):** a sparse expansion of the record's token set (seeded sparse random projection, k nonzeros,
sign ±1) → per-record *engram*; **merge** when the engram overlap with the nearest same-session record
exceeds the 99th percentile of between-session overlap, **separate** (store the difference) when it exceeds
the 90th percentile of within-speaker overlap. Both thresholds are percentiles of measured distributions,
refreshed as the store grows.

**Falsifier F6:** on the 17 conjunctive golds the `[diag] set-item recall` rises while the member count per
answer does not rise (more members must mean more *distinct events*, not more clauses).

**Cost:** ~1 session. **Risk:** medium.

---

## 7. Where each failure class is attacked

| failure class (dossier) | n | attacked by | first measurable effect |
|---|---|---|---|
| B1 relation-unrepresented (instrument, artist, supporter) | 33 selection rows | §3 learned scorer + §4 induced classes | selection misses +≥5 |
| B2 caption hijack | 4 | **done** — caption head guard, `RAVANA_CAPTION_HEAD` | 3–4 rows change, 0 lost |
| B3 multi-hop join | several | needs a join over slots; **not built here** — recorded as the post-plan item | — |
| C truncated span | 6 | span boundary after selection (§3 improves *which* record) | — |
| A paraphrase/inference | 20 | semanticization (§4) for the slot half; cat-3 needs an inference path not in scope | — |
| D no record | 19 | §2 instrumentation, then re-classified | unknown → known |

---

## 8. Cadence: failed-query runs, not full-benchmark runs

`scripts/locomo_replay.py` exists for this. Ingest once, then:

```
# after every phase — only the 78 misses (seconds, not 25 minutes)
python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap \
    --failed-from reports/traces/20261221T185916Z_locomo_d9778126/cases.jsonl --out scratch/ph<N>.jsonl

# at phase completion — the full 154, as an equivalence + regression gate
python scripts/locomo_replay.py --ask --data-dir scratch/locomo_snap --all \
    --compare reports/traces/20261221T185916Z_locomo_d9778126/cases.jsonl
```

Rules that make subset numbers trustworthy: the snapshot carries a source fingerprint and refuses a stale
record layout; `--all --compare` must report `identical_response` = 154 before a subset delta is quoted; and
every phase reports `both_hit / gained / lost` on the 76, never a net.

---

## 9. Order, effort, and what each buys

| # | change | effort | what it buys | gate |
|---|---|---|---|---|
| 0 | §1 feature/coefficient split | 2 h | makes learning possible; zero behaviour change | F0 byte-identical |
| 1 | §2 instrument temporal + hypothetical | 1 h | 19 misses become attributable | D bucket splits |
| 2 | §3 learned coefficients | 1 session | the selection defect itself | F3 + P6 shuffle |
| 3 | §4 induced attribute classes | 1–2 sessions | replaces 234 literals; generalizes past this dialogue | F4 |
| 4 | §5 calibrated criterion | ½ session | stops the 2 zero-margin admissions | F5 |
| 5 | §6 pattern separation | 1 session | set answers by distinct events | F6 |

Arithmetic bound, stated as a bound and not a forecast: winning every one of the 33 selection misses takes
the score to 109/154 = 0.708; the dossier's own ceiling for this plan's scope (excluding cat-3 inference) is
113/154 = 0.734. Nothing here claims to reach it.

---

## 10. What this plan refuses to do

* **Write an attribute list.** §4 induces the classes or the stage fails F4.
* **Tune a threshold by hand.** Every threshold in §5–§6 is a percentile or a calibrated crossing point.
* **Grow the constant count.** §1 removes the numbers; §4 removes 234 literals; §6 replaces one.
* **Bank grader artifacts.** The 2 cat-3 false hits and the 2 cat-4 correct-answers-scored-as-misses are
  named in `PLAN_LOCOMO_GAP.md` §0; no phase may count the former as gains or the latter as regressions.
* **Report a subset delta before the full-154 equivalence check.**

---

## 11. Status and handoff (2026-12-22)

**Six levers measured, six nulls — the archive of this round.** Every number below is from the same 78
misses and the same snapshot; none is a projection.

| # | lever | result |
|---|---|---|
| 1 | weight re-estimation, bonuses only | train 0.467 → no grid value moved |
| 2 | weight re-estimation, turn-identity labels | 0.267 → no move |
| 3 | `bm_base` weighted as a free parameter | 0.275 → no move across 8 values |
| 4 | induced relation classes from record triples | fires on the gold turn **0/78** (extractor: 47/419 records, 7 relation types) |
| 5 | learned verb-medial extractor + four span rules | gold value recovered **11/78**; embedding-expanded verb class (49→88 verbs) also 11/78 |
| 6 | value-union answers, clauses then learned nouns | **0 gained / 1 lost**; item recall 0.235 → 0.176 → 0.024 |
| 7 | restriction by recurrence (owner values mentioned in ≥2 sessions) | top-8 by support keeps **4/57** gold items; 0/17 questions fully covered |

Two things learned that outrank the nulls:

* **A learned noun class does the work** (determiner frames → 386 nouns → **39/78** gold values from the
  *evidence* turns). The capability was missing, and it is acquirable from the conversation itself.
* **It does not transfer**, because the answer path hands the extractor the turns BM25 chose. Retrieval and
  extraction have to move together; the brain does both in one act (cue → trace + its schema-consistent
  content), which is exactly why either half bolted onto a sentence-similarity ranker is null.

**What shipped and is tested** (`main` → branch `feat/stage0-evidence-and-cause-gate`): evidence
instrumentation (branch, owner, winner, margin, features), three judges + set-item diagnostic, the
failed-subset replay harness (78 in 132 s; control replay must be reported with every number), the
`RAVANA_CAUSE_GATE`, the caption head guard, coefficients moved into `data/participant_recall_ranker.json`
with a stream-pair fitter, induced relation classes, the verb-medial extractor, the learned noun class,
`scripts/compare_traces.py` and `scripts/measure_branch_calls.py`. 31+ unit tests.

**The next build, and its gate — not a tuning step.** Index values at ingest
`(owner, session, relation, value, source_turn)` using the learned noun class and the verb inventory, then
answer a set question by **lookup over that index restricted by the question's induced class**, never by
ranking sentences. Two things must be true before it is believed: the restriction must keep ≥ 60 % of gold
items on the 17 conjunction questions *when the turns are not gold* (the transfer test that just failed), and
the result must move ≥ 5 of the 33 selection misses with zero losses on the 76. If the restriction cannot be
learned, the honest fallback is to report that set answers need generation rather than extraction at this
corpus scale — and to stop spending sessions on it.

**Seventh null, and the conclusion it forces.** The restriction was the last untested lever, so it was
tested by recurrence instead of similarity: rank the owner's extracted values by the number of *sessions*
they appear in, take the top 8 (the shape an answer takes). Result: **4 of 57 gold items**, 0 of 17 questions
covered. The values that recur are `Caroline`, `time`, `kids` — salience in this corpus is speaker-centric
noise, not answerhood. Even the unrestricted candidate set (244 values) only *contains* 67 % of gold items,
against a budget of eight.

**So: seven levers, seven nulls, and one conclusion that is now safe to state.** Every unsupervised signal
available in this engine — sentence similarity (BM25), term coefficients, relation classes, verb inventory,
learned noun class, embedding neighbourhoods, recurrence salience — fails to identify the values a set
question wants. The systems that score highly on LoCoMo's category-1 questions generate the answer with an
LLM; RAVANA is no-LLM by design. On this benchmark those questions are therefore likely out of reach
until the engine has either (a) far more learning signal than 438 turns (the internet-ingestion capability
it is specified to have), or (b) a generation path, which is a scope change and not a build I can make
unilaterally. Continuing to search for a statistical shortcut is now spending sessions against measured
evidence, so this plan stops here unless one of those two is chosen.

---

## 12. The internet-ingestion capability, built and measured (option 1)

The owner chose the capability over the ceiling. Built: `ravana/src/ravana/chat/corpus_schema.py` —
selectional preferences learned from the corpora already on disk (`data/corpora/simplewiki.jsonl`, 368 MB,
plus Gutenberg), with `scripts/build_corpus_schema.py` and `tests/unit/test_corpus_schema.py` (7 tests).

**What it learns, and from what.** A frame→value table scored by pointwise mutual information over
sentence co-occurrence, where a frame is any content token and a value is a token the corpus places after a
determiner or right after an enumeration marker (`such as`, `including`, `especially`, `like`). Plurals are
folded. **No frame list and no value list is authored anywhere** — a frame the corpus never discusses has no
entry and scores 0.0, which is a reported miss, not a fallback.

**It works.** On 367,454 sentences:

| frame | association |
|---|---|
| `activity` | hiking 4.66, shopping 3.80, **caroline 0.00, kids 0.00** |
| `instrument` | clarinet 5.92, violin 5.30, trumpet 5.04, **caroline 0.00** |
| `pet` | dog 3.71, cat 1.40, **hiking 0.00** |

Three build defects were found by the tests before any benchmark run — a plural frame that folded wrong
(`activities` left the frame table effectively empty: 91 frame occurrences in 400 k sentences), a
capitalised sentence-initial word losing its first letter (`activity` → `ctivity`, because a `[a-z]` regex
met an uppercase letter), and an enumeration that captured only its first member, which is why
`activity → hiking` scored 0.0 on the first two builds. Each was a broken instrument, not a null result —
and each cost a 2-minute rebuild to expose.

**And the effect on the benchmark, measured on the 17 conjunction questions of the 78 misses:**

| ranking of the owner's extracted values | gold items kept (of 57) |
|---|---|
| recurrence (sessions mentioned), top-8 | 4 (7 %) |
| **corpus schema, top-8** | **8 (14 %)** |
| schema filter (score > 0) + recency order, top-8 / top-12 | 5 / 6 |
| **pool recall — is the gold item extractable at all?** | **18 (32 %)** |

So the corpus schema is the first lever in this whole exercise to move a number — it doubles ranking
quality over recurrence — and it is capped, because **only 32 % of gold items are extractable from the
owner's turns in the first place**. Ranking cannot exceed candidate generation, and candidate generation at
this corpus scale is the binding constraint: `value_phrases` returns runs of noun-class tokens, while the
golds are frequently verb phrases ("took up painting", "went camping with family").

**Next build, with its gate — built, and the gate failed.** `scripts/measure_pool_recall.py` adds the
predicate-phrase source (clause → induced verb → patient span, up to 4 content words) and measures pool
recall only:

| candidate source | gold items recoverable |
|---|---|
| noun runs | 19/57 (33 %) |
| predicate phrases | 18/57 (32 %) |
| **both** | **21/57 (37 %)** — gate was 60 % |

The two sources are largely disjoint (they add up to 37 %, not 65 %), which is the useful part of the
result: the golds are not simply "noun phrases the extractor missed", they are spread across both shapes
and still half of them are in neither. Three questions reach full coverage (camped 3/3, painted 3/3,
partake 3/4) and six reach zero — zero being cases where the fact is another speaker's, spread across
several turns, or a category the owner never names.

**So the extraction route is closed by its own gate, on the record.** What remains is not a better
extractor but a *different kind of memory*: the engine would have to store the predicate at ingest
(subject, verb, patient, date) rather than reconstruct it at answer time from raw turns. That is a
schema-of-memory change, it is the largest build in this document, and it is the only route left that is
both no-LLM and consistent with "learn, don't template". Rebuild the schema
with `python scripts/build_corpus_schema.py --stride 3` (~2 min; the 49 MB artifact is gitignored).

---

## 13. The predicate store was specced, then disproved before it was built

The agreed next build was to store predicates at ingest — `(subject, verb, patient, date, source_turn)` —
so set questions become a lookup over typed memory instead of an extraction pass. Before spending a
780-second re-ingest on it, its premise was tested on the same 78 misses. It failed on all four sides.

**1. The engine already has that store, and it is parser-fed.** `engine.py:10737-10793` writes
`self._person_facts[speaker] = [(predicate, object, sentence)]` at ingest. The comment beside it records
the measurement that it is unusable: subject is `''` for all probe sentences and OpenIE returns 0 facts
for first person. Building a second store with the same extractor would inherit exactly that.

**2. Retrieval cannot even surface the turns.** `scripts/measure_quote_recall.py`, BM25 over the owner's
turns, evidence-turn recall: **53 % @5, 61 % @8, 69 % @20** (n=142 questions with evidence). Quoting the
retrieved turns covers gold items 23 % @8 and 39 % @20 strictly, 44 % and **65 %** when a gold item counts
as covered by ≥50 % of its content words. So the material is *reachable* at breadth 20 and paraphrased —
which is a generation problem, not a lookup problem.

**3. Composing retrieval with the corpus schema is worse than either alone.**
`scripts/measure_combined_recall.py` — candidates drawn only from the top-20/40 retrieved turns, then kept
by schema association: **3–4 of 57 (5–7 %)**, against 8/57 for the schema over all owner turns. Restricting
the candidate source to what BM25 likes throws away the values that a broader sweep finds.

**4. No configuration produces a single fully-correct answer.** Every cell above, and every earlier arm,
scores **0/17** on fully-correct multi-item answers. The best pipeline available is extraction over all
owner turns ranked by the corpus schema, which recovers 8 of 57 items.

| strategy | gold items (of 57) | fully correct (of 17) |
|---|---|---|
| recurrence ranking | 4 (7 %) | 0 |
| corpus-schema ranking (best) | 8 (14 %) | 0 |
| extraction pool recall (noun + predicate) | 21 (37 %) | 0 |
| quote top-8 turns (strict / relaxed) | 13 / 25 (23 % / 44 %) | 0 |
| quote top-20 turns (strict / relaxed) | 22 / 37 (39 % / 65 %) | 0 |
| retrieval-restricted + schema | 3 (5 %) | 0 |

**Therefore the build was not started, and the reason is measurement rather than caution.** A store whose
extractor recovers 37 % of items, read by a ranker that keeps 8, cannot answer a question that needs five
of five items — it would have cost a re-ingest and moved the score by zero, and this document already
contains six arms with exactly that shape. The capability that is actually missing is **formulation**: the
golds are multi-item summaries that exist in the transcript only as scattered, paraphrased remarks. An
LLM does that with generation; a no-LLM engine needs a composer, and none of the mechanisms measured here
is a composer.

**What this leaves, stated as options rather than as a next step:**
(a) build a no-LLM composer (surface-realisation over the value index) — a genuinely new subsystem, months
rather than sessions, and unproven at this scale;
(b) accept the cat-1 ceiling and spend effort on the categories that already work (cat-2 is 0.811 and was
never touched);
(c) change the benchmark subset to single-fact questions and report the multi-item ones as out of scope.
Each is a scope decision. No further extraction, ranking or formatting work is worth doing on this axis.
