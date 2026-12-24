# Plan: closing the measured LoCoMo gap

Status: **specification, ready to implement in stages.** Every number in §0–§3 is measured on this
repo by the instruments named beside it. §4–§6 are the build; §7 are the gates that decide whether
each stage survives; §8 is what was already tried and must not be re-tried.

Research inputs (all in this repo, written for this plan):
`docs/BRAIN_SET_RETRIEVAL.md` (enumeration, semanticization, termination),
`docs/BRAIN_RELATIONAL_INTEGRATION.md` (multi-hop join, schema integration),
`docs/BRAIN_SOURCE_AND_REASON.md` (source monitoring, why-questions),
`docs/BRAIN_ATTRIBUTE_BINDING.md` (role-filler binding, person as key),
`docs/GAP_PARTICIPANT_RECALL_MAP.md` (file:line map of the failing route),
`docs/PARTICIPANT_RECALL.md` §4d–4f and `docs/PLAN_TYPE_ACQUISITION.md` (the rejected arms).

---

## 0. The number, decomposed

Run of record: `reports/traces/20261221T094039Z_locomo_ba11ad6d`, LoCoMo dialogue 0, 438 turns /
19 sessions ingested in order, 154 graded questions, 1303.5 s total
(`…/ravana_bench_locomo_pass7/locomo_run.log`).

| quantity | value | source |
|---|---|---|
| exact-substring recall | **0.4935** (76/154) | `summary.json` |
| strict full-gold recall (no `;`-split alternatives) | 0.4805 (74/154) | `scratch/audit_judge.py` |
| cat-2 temporal | 30/37 = 0.811 | `summary.json` |
| cat-1 multi-hop | 8/32 = 0.250 | `summary.json` |
| cat-3 open-domain | 2/13, **honestly 0/13** (both hits are grader artifacts) | `scratch/audit_judge.py` |
| cat-4 single-hop | 34/70 = 0.486 | `summary.json` |
| artifacts of the lenient grader (harmless) | 2 cases, cat-3 only | derived above |
| misses whose reply is not traceable to any gold evidence turn | cat-1 **22/24**, cat-4 28/36 | `scratch/audit_locomo_fail.py` |
| buffer capacity in this run | `max_facts=50` for 438 turns | `hippocampal_buffer.py:79` |
| correct answers the lenient grader scores as **misses** | 2, cat-4 (`a rainbow sidewalk`; `She got hurt…` re-centred to `Melanie got hurt…`) | `normalized` judge, §6 |

The two judge-error rows are symmetrical: the `normalized` control judge gains exactly the 2 cat-4 rows
a correct answer lost and loses exactly the 2 cat-3 false hits, so **net 0**. 0.4935 is right by accident,
and any single-case delta below ±2 (1.3 %) sits inside grader noise.

**The decisive measurement, and the one this plan is organised around.** For each gradable question,
split the gold into items (LoCoMo separates multi-item golds with `,` and `;`) and ask whether every
item appears **verbatim** in the question's own participant's turns
(`scratch/build_target_table.py` → `scratch/locomo_conv0_targets.json`):

| category | n | hits now | every gold item verbatim in the owner's turns | of those, currently **missed** |
|---|---|---|---|---|
| 1 multi-hop | 32 | 8 | 21 | **14** |
| 2 temporal | 37 | 30 | 2 | 1 |
| 3 open-domain | 13 | 2 | 2 | 1 |
| 4 single-hop | 70 | 34 | 46 | **21** |
| 5 adversarial | 2 | 2 | 2 | 0 |
| **all** | **154** | **76** | **73** | **37** |

**37 of the 78 misses (47 %) need no paraphrase, no world knowledge and no inference: the answer
words are already in the participant's own turns.** Answering exactly those gives
**113/154 = 0.734**. That is the achievable ceiling of this plan's first three stages, and it is the
number to judge them against — not a projection, an arithmetic bound.

---

## 1. What actually fails (six classes, counted)

The 37 all-items-owned misses, read one by one (`scratch/locomo_conv0_targets.json`), fall into six
mechanism classes. Counts are of those 37; the class is the unit of work.

| # | class | n | example (question / gold / reply) |
|---|---|---|---|
| A | **set-valued question answered with one member** | 10 | “What activities does Melanie partake in?” / *pottery, camping, painting, swimming* / “they enjoy hiking…; camping trip last year…” |
| B | **right content, wrong surface** (pronoun→name substitution, article drop, hyphenation) — a *grader* loss, not a capability loss | 6 | “What did Caroline find in her neighborhood during her walk?” / *a rainbow sidewalk* / “Caroline came across this cool rainbow sidewalk” |
| C | **topically neighbouring turn selected** (same session, adjacent turn; or a different session sharing a content word) | 8 | “What is Caroline excited about in the adoption process?” / *creating a family for kids who need one* / reply about a talent show in session 15 |
| D | **reason question → uncertainty formula** | 2 | “Why are flowers important to Melanie?” / *they remind her to appreciate small moments* / “don't know why that happens to flowers — what i do know: Melanie is important.” |
| E | **image-caption surrogate emitted as a fact** | 3 | “What advice does Caroline give for getting started with adoption?” / *research, find an agency, gather documents* / “a sign with a picture of a guinea pig” |
| F | **role/causal join missing** (two turns must be linked) | 3 | “What happened to Melanie's son on their road trip?” / *he got into an accident* / “It's tough when those things happen, but it's great you apologized.” |
| G | **sense collapse inside a single turn** — the answer and the distractor share the turn, and the engine matched the question word against a different lemma | 1 | “What symbols are important to Caroline?” / *Rainbow flag, transgender symbol* / “The eagle symbolizes…” (`symbols` → `symbolizes`) |
| H | **polarity inverted across an adversative clause** — the right turn was retrieved and the negation lost | 1 | “What are some changes Caroline has faced during her transition journey?” / *losing unsupportive friends* / “Some close friends kept supporting Caroline” |

Classes G and H are **not retrieval failures** and no ranker fixes them; they need sense disambiguation at
matching time and a polarity slot on the record (`BRAIN_RELATIONAL_INTEGRATION.md` §6 lists both by
`dia_id`). Three of the 37 remain unclassified (`scratch/locomo_conv0_targets.json`).

Class B deserves emphasis because it misleads every earlier estimate: `ParticipantRecall` re-centres
first person to third person (`_recenter_first_person`, `participant_recall.py:745`), so gold `She got
hurt…` becomes `Melanie got hurt…` and the containment grader scores it a miss although the answer is
**correct**. Six of the 37 are this. Any plan that tunes the retriever against the current grader will
chase them and lose.

### 1.1 Feasibility measured: the extractor, not the rule, is the constraint

Before designing Stage 2 I ran the in-tree extractor over the 419 turns of dialogue 0
(`scratch/probe_slot_feasibility.py`, no engine, no store):

| quantity | value |
|---|---|
| sentences / extracted slots | 1,330 / **161** (0.12 per sentence) |
| relation mix | `is_a` 114, `has_property` 32, `located_in` 10, `causes` 5 |
| questions whose **every** gold item appears in an extracted slot value | **36/145** |
| the same, measured against the raw turns (no extraction) | **73/154** |

So reusing `ravana/web/openie.py` unchanged would carry **half** the reachable answers, and its object
chunks are run-on phrases rather than values (`is_a | carving out some melanie-time each day running
reading playi…`, `is_a | swamped kids work`). Two things follow, and both are now part of Stage 2:

* the extractor needs a **conversational verb lexicon + value atomization** (a comma/`and` list inside
  the predicate's argument becomes several slots; the value is the head noun phrase, not the clause);
* the acceptance target is arithmetic: **all-items-in-slots must reach ≥ 73/145**, the verbatim
  ceiling, before any set or join path is measured. Below that, the ranking rule is not the variable.

Nine of the 70 cat-4 questions name no participant at all (“What did the charity race raise awareness
for?”), so owner resolution is a separate sub-task: resolve from the turn that carries the candidate
value and confirm with `said_by`, not from the question string.

### 1.2 The buffer census: the "brain machinery" holds none of these facts

`scratch/probe_extraction_coverage.py` ingested all 438 turns through the harness's own
`make_engine` and then censused memory without asking a single question:

| quantity | value |
|---|---|
| facts retained after ingest | **50** (the `max_facts` cap, `hippocampal_buffer.py:79`) |
| predicate of those facts | `is about`, for every one |
| objects | truncated clauses (`it s awesome to have our own platform to be …`) |
| gold items present in a stored fact | **3/154** |

So the structured episodic store is not a substrate any slot work can read: it keeps the last 50
turns' commentary, in the shape “X is about &lt;clause&gt;”. The consequence for the plan is
architectural, not a tuning note: **Stage 2 builds slots in `participant_recall` from the raw turn at
ingest**, because that is where the text, the true speaker, the session number and the date are all
still present and unbounded.

It also corrects a natural guess about cat-2: the working front does **not** survive on the buffer.
`_answer_temporal_recall` merges `hippocampal_buffer.retrieve_dated()` with
`self._all_episodic_records()` (`engine_reasoning.py:1711-1730`), and the second store keeps every
turn. Its 30 hits are therefore evidence that an **unbounded, per-turn store with a date field works** —
which is exactly the shape Stage 2 extends with attribute and value fields.

---

## 2. Why one query class already works

cat-2 is 0.811 and every one of its 30 hits is a **value read off a typed field**:

```
"when did X …"  ->  retrieve_dated(subject)  ->  fact.absolute_date (a datetime)  ->  calendar arithmetic
                    engine_reasoning.py:1656 _answer_temporal_recall
```

That path never scores raw text. It reads `FactTriple.absolute_date`, which the `DateGrounder` wrote at
ingest by resolving the relative expression against `session_date` (`hippocampal_buffer.py:40-46`).
Every other front — cat-1 at 0.25, cat-4 at 0.49 — is `BM25` over **raw turn strings**
(`participant_recall.py:2264-2443`), i.e. lexical relevance, with twenty hand-tuned boosts
(`participant_recall.py:1536-1545`, `GAP_PARTICIPANT_RECALL_MAP.md` §2) deciding which single turn
wins.

**The gap is not retrieval quality. It is that exactly one query type has a typed field to read.**

Two consequences, both measured:

1. A route that must return one string cannot answer a set (class A). `answer()` returns a single
   clause — a type error before it is a tuning problem (`BRAIN_SET_RETRIEVAL.md` §1).
2. A lexical cue matches the *neighbouring* turn, because the neighbour shares the topic word
   (“running”, “adoption”, “pottery”) while the answer lives one turn away (class C, 8 cases).

### 2.1 A set path already exists, and it cannot work as built

`answer()` does have a set branch (`2655-2681`), and reading it changes Stage 2's price. It

- accumulates **clause texts**, not values (`_focus_clause(best)` then more clauses, joined `"; "`);
- caps at **3** members (`len(selected) >= 3` → break);
- admits a member only if its score is `>= max(FLOOR, 0.55 * best_s)`;
- suppresses a member whose clause-token Jaccard with a kept clause exceeds **0.60**.

So a set answer is produced only when several clauses score within 55 % of each other and their word
sets are 40 %+ dissimilar — a small, arbitrary window, and it explains the measured failure exactly:
10 cat-1 misses already emit the `"; "`-joined set shape with **wrong members**. The suppression is
structural (retrieval-induced forgetting in the Anderson/Bjork sense, `BRAIN_SET_RETRIEVAL.md` §6), not
a tuning bug.

The other half is a data structure: `entity_attrs` is `Dict[str, Dict[str, str]]` written with
`setdefault(spk, {})[k] = value` (`1632`) — **one value per (owner, attribute), overwrite semantics**.
A set is impossible in that container regardless of the query path.

One more plumbing fact for Stage 2: the engine already parses triples at `engine.py:10792-10793` and
they **never reach `add_turn`** (`GAP_PARTICIPANT_RECALL_MAP.md` §3.3), and the preceding question's
text is discarded at `1661` (only stems and a bool survive). Both are free inputs the slot builder
needs and currently cannot see.

### 2.2 The twenty constants are unmeasured

`GAP_PARTICIPANT_RECALL_MAP.md` §2 traces all ten named constants (`1536-1545`) and twenty inline
literals to their use sites: **no measurement in the repository justifies any of them**, no test
references any of them, and the document that claims they were “fitted by the ablation protocol”
(`RESEARCH_DISCOURSE_RECALL_20261220.md:193`) contains a list of pre-registered falsifiers, not results.
They are folk numbers. This is the reason Stage 1 replaces the accept rule with a margin test rather
than re-tuning a boost: tuning constants whose values were never measured is fitting noise.


---

## 3. What the brain does instead (the mechanisms being implemented, cited)

The plan implements four mechanisms, not four heuristics. Each has a measured failure it removes.

### 3.1 Source-constrained retrieval, not cue-driven search

Human recall is *front-end constrained* — search is restricted to a source/target set before any
candidate is evaluated — and *back-end filtered* for intrusions (Halamish, Goldsmith & Jacoby 2012,
*J Exp Psychol: LMC* 38:1–15). Controlled retrieval of this kind is a prefrontal operation on
memory, distinct from the cue-driven spread of activation (Badre & Wagner 2007, *Neuropsychologia*
45:2883–2901). **RAVANA constrains by speaker but not by attribute**: the candidate pool is “this
speaker's 219 turns” (`participant_recall.py:2130-2146`) and the criterion is lexical overlap.
→ Stage 1.

### 3.2 Semanticization: the enumerable unit is an attribute slot, not an episode

Repeated encounters with the same attribute transform episode-bound traces into a cortical, summary
representation that no longer needs the episode replayed (Frankland & Bontempi 2005, *Nat Rev
Neurosci* 6:119–130; Winocur & Moscovitch transformation account; Robin & Moscovitch 2017). Access to
it is *attribute-based*, through a convergence zone, not lexical (Patterson, Nestor & Rogers 2007,
*Nat Rev Neurosci* 8:976–987). A gist slot is enumerable; a verbatim turn is not (Reyna & Brainerd
1995, *Learning and Individual Differences* 7:161–186). **RAVANA has no slot store**: `entity_attrs`
exists (`participant_recall.py:1553`) and is filled by exactly one possessive-appositive regex
(`1606-1625`).
→ Stage 2.

### 3.3 Retrieval is a controlled loop with a stopping rule

A set answer needs the second decision the engine never makes: *am I done?* Monitoring supplies a
confidence signal and control decides report / withhold / **change grain** (Koriat & Goldsmith 1996,
*Psych Review* 103:490–517). Search terminates when the marginal yield of continuing falls
(Hills, Jones & Todd 2012, *Psych Review* 119:431–440, area-restricted search; Callaway, Griffiths,
Norman & Zhang 2023, *Psych Review*, doi:10.1037/rev0000441, optimal stopping in recall). “Return one
item” is not a stopping rule, it is the absence of one — which is why the failure is silent.
→ Stage 2 (`n_found, maybe_more` state), Stage 3 (join until required slots are filled).

### 3.4 Composition needs a join, and provenance on every link

Multi-episode questions are answered by flexible recombination in the hippocampus and by relational
integration in prefrontal cortex — a relation never experienced together is inferred from two
experienced ones (Zeithamova & Preston 2010, *J Neurosci* 30:14676–14684; Preston & Eichenbaum 2013,
*Curr Biol* 23:R764–R773), with integration demand rising with the number of relations held at once
(Waltz et al. 1999, *Psychol Sci* 10:119–125; Halford, Wilson & Phillips 1998). Schema-consistent
material integrates in one trial (Tse et al. 2007, *Science* 316:76–82; Kumaran, Hassabis &
McClelland 2016, *TiCS* 20:190–203) — and schema congruence is also a principal source of **false**
integration, so a schema may propose but never admit (Johnson, Hashtroudi & Lindsay 1993, *Psych
Bull* 114:3–23). This repo's standing rule follows: **a composed answer is emitted only when every
link is evidenced.** → Stage 3.

---

## 4. The missing data structures (stated as types)

Everything below is a data problem. The scoring rules already exist.

```
EventSlot      owner          : participant key (canonical name or alias)
               predicate      : lemma, from the clause's main verb
               attribute      : class id from the type lexicon, or UNTYPED
               value          : the filler span (never the whole clause)
               said_by        : speaker of the turn (source monitoring)
               about          : who the value is about (may differ from said_by)
               kind           : asserted | reported | opined | desired | hypothesized
               session, date  : from the ingest turn
               turn_id, span  : backpointer for evidence and for dedupe
               reason_for     : predicate/act this slot gives the reason for (why-clauses only)

SlotIndex      (owner, attribute)         -> ordered list[EventSlot]     # the enumerable unit
               (owner, predicate)         -> list[EventSlot]             # for joins
               value_norm                -> set[slot_id]                # dedupe key
```

The brain-side justification for each field is in `BRAIN_ATTRIBUTE_BINDING.md` §1–2 and
`BRAIN_SOURCE_AND_REASON.md` C1; the field list above is that brief's list, narrowed to what the
measured failures require.

**Why this is not the slot table that already failed (1/70).** That prototype (`scratch/eab_slots.py`,
`PLAN_TYPE_ACQUISITION.md` §1.2) required the *attribute class to match between question and value*
and had a 10-class hand-authored inventory with 47.3 % token coverage — so it abstained on almost
everything and lost to BM25 on what it kept. Two changes here: (a) the slot is written for **every**
clause with a verb (UNTYPED is a legal value), so retrieval never depends on typing to fire; (b) the
attribute class is used only to *rank and to group*, never as a hard admission filter — the hard-filter
arm measured 46/560 vs 72 fail-open and must not be repeated.

---

## 5. The build, in stages

Order is set by measured payoff, and each stage is independently shippable behind an env flag
(default OFF until its falsifier passes). All stages attach **below** the cat-2 temporal deferral at
`engine.py:10882-10885` and must leave the 30 temporal hits and the 76 current hits intact.

### Stage 0 — instrument first (no behaviour change)

The trace does not record the evidence turn, the resolved owner, or the branch that answered
(`GAP_PARTICIPANT_RECALL_MAP.md` §0), so no failure can be attributed and no fix can be proven to
fire. Before any behaviour change:

1. `scripts/eval_longmem.py`: populate `recall` in `trace.add_case` (`eval_longmem.py:195-200`) with
   `{evidence_turn_id, owner, branch, score_margin, slots_used}`; `_last_recall` already exists
   (`engine.py:10851-10894`) and is currently `null` in every row.
2. Add `--judge=strict|lenient|normalized` to the grader (`eval_longmem.py:74-90`).
   `normalized` substitutes third-person names for pronouns in the gold before comparison — a
   **control arm only**, reported beside the headline, never used to declare a capability gain.
3. `scripts/measure_branch_calls.py`: wrap each branch of `answer()` and count fires per probe set
   (the repo's rule: a gate that has never fired is indistinguishable from a correct one).

Exit: a run whose per-case rows name the evidence turn. Without it, later stages cannot be attributed.

**Result (built and run — trace `20261221T160615Z_locomo_304aa753`, gate OFF).** Score unchanged at
76/154 = 0.4935, 0 gained / 0 lost, every category identical; the OFF and ON arms of the *same* commit
differ on exactly the 3 rows the cause gate targets, so the instrumentation itself composes no answers.
What the new rows show, and what it changes about the stages below:

| branch | n | exact |
|---|---|---|
| `single_best` | 63 | 0.429 |
| `set_fusion` | 15 | 0.133 |
| `set_single` | 1 | 1.000 |
| `caption` | 11 | 0.455 |
| `hypothetical` | 10 | 0.200 |
| `polar` / `joint` / `title` | 3 / 1 / 1 | 1.000 |
| `scored` (non-set-valued) | 4 | 1.000 |
| temporal (strategy) | 39 | 0.769 |
| memory_recall / internal_knowledge (strategy) | 4 / 2 | 0.000 |

Two numbers that redirect Stages 1 and 2:

1. **The accept constant is inert, not mis-set.** `below_floor` fires **0 times in 154** — `FLOOR` never
   rejects a candidate; every routed question passes it. The margin distribution over the 67 scored rows
   is median **1.73**, p10 **0.315**, with **2 rows (3.0 %)** admitting on a zero/negative margin. So
   Stage 1 is not "re-tune the floor" (there is nothing to re-tune); it is "make the accept rule
   discriminating, and fix the 2 ties". A floor that never fires is also why the 20-constant folklore
   survived: one of them is provably dead and no test says so.
2. **The 3-member cap, not the similarity floor, is what truncates every set answer.** On the set path,
   `cap3` blocked further members in **15 of 16** set answers; `min_keep` blocked **1**. Raising or
   removing the cap is therefore the cheapest measurable step in Stage 2 — it needs no new extraction,
   and `set_fusion` (n=15, exact 0.133) is the branch with the most headroom.

A caveat recorded rather than smoothed over: against the *archived* trace (git `ba11ad6d`) the new OFF
arm differs on 4 rows, all in `_answer_temporal_recall` / definition composition, with 0 score delta.
Those 4 come from commit `c1219648` ("restore template budget and NLTK-free co-construction"), which
rewrites the temporal reply composition and is in HEAD but not in the archived run — not from this
instrumentation, which is why the OFF-vs-ON comparison above is the neutrality test that matters
(same commit, only the gated rows differ). The baseline for every later stage is the new OFF trace.

### Stage 1 — source-constrained candidate set (classes C, B)

`participant_recall.py` `answer()`, at the pool construction (`2130-2146`):

1. From the question, extract **(i)** the predicate forms — already computed as `pred_forms`
   (`2185-2187`) — and **(ii)** the focus head (`_focus_stem`, `2188-2200`, already computed).
2. Build the pool as: owner's non-ack, non-question records that contain **at least one predicate
   form**; if that set is empty, fall back to the current lexical pool (fail-open, one level).
3. Rank within the constrained pool by `2·pred_match + 2·focus_match + idf_coverage + recency_tiebreak`
   and require a **margin** between top-1 and top-2 (the accept-rule defect in
   `RESEARCH_HUMAN_GAP.md` row 8: today one shared stem admits a record).
4. Return the value span, not the whole clause — but only when the span is the head of the answer
   phrase; otherwise keep the clause (this is the `minimal-span` arm that measured 0.060 vs 0.134 and
   must stay a fallback, not the default).

Brain basis: source-constrained front end + intrusion filter (Halamish et al. 2012); margin-gated
accept (pattern completion is graded, not all-or-none — Rolls 2013).

Falsifier **F1**: if the constrained pool is empty on more than 15 % of the 78 misses (i.e. the
question's predicate never appears in the owner's turns), predicate-constraint is not the lever — record
the count and go to Stage 2 without tuning it.

### Stage 2 — EventSlot store at ingest + set-valued answers (classes A, B)

New module `ravana/src/ravana/chat/slot_memory.py` (no engine dependency, unit-testable):

1. `build_slots(turn, triples, caption, session, date)` called from `add_turn`
   (`participant_recall.py:1646-1659`, immediately after the record append) — the exact attach point
   is `GAP_PARTICIPANT_RECALL_MAP.md` §4.1.
   Extraction does **not** reuse `ravana/web/openie.py` unchanged (measured in §1.1: 0.12 slots per
   sentence, 36/145 reachable). It builds on its verb-lexicon/noun-chunk scaffold with three additions:
   a conversational verb expansion (`read, paint, run, adopt, pursue, camp, make, buy, play, attend,
   visit, raise, support, want, hope, decide, realize, take away`), **value atomization** (a list inside
   the argument — `pottery, camping and painting` — yields one slot per member), and a first-person
   binder (`I/my/me/we/our` in a turn by `Melanie` → owner `melanie`, value re-centred to third
   person). Acceptance target before any ranking work: all-items-in-slots ≥ 73/145.
2. Attribute class from the induced type lexicon (Stage 2b below); UNTYPED when no class clears θ.
3. `answer_set(owner, attribute)` → all distinct `value_norm` in the `(owner, attribute)` bucket,
   deduped by stemmed value, ordered by first occurrence; answer = comma-joined values, capped by the
   item count the question implies (`what …` → all; `which …` → all; a singular head → best one).
   **This replaces the existing set branch at `2655-2681` rather than adding one** (§2.1): remove the
   3-member cap, the `0.55 × best_s` admission floor and the Jaccard-0.60 suppression, and read values
   from the slot store instead of clause text. Keep the branch's position in `answer()` — it is already
   above the `FLOOR` return, which is exactly where it must be.
4. Termination/coverage state: return `(values, confidence, may_be_more)`; when fewer than the
   question's implied plurality is found, the reply must carry the grain (“she mentioned pottery and
   camping”; never “the activities are …” from one item).
5. Replace `entity_attrs` (`Dict[str, Dict[str, str]]`, overwrite at `1632`) with the slot store. The
   existing dict cannot hold a set at any query path; that is a container defect, not a scoring one.
6. Plumbing the builder needs and currently cannot see (`GAP_PARTICIPANT_RECALL_MAP.md` §3.3): the
   engine's own parser triples at `engine.py:10792-10793` (never passed to `add_turn`) and the preceding
   question's text (discarded at `1661`, only stems and a bool survive — which blocks any
   question-under-discussion slot).

**Stage 2b** — attribute typing is `PLAN_TYPE_ACQUISITION.md` steps A–C verbatim
(`type_lexicon.py`, `scripts/induce_types.py`, `scripts/measure_type_coverage.py`). Its own falsifiers
apply unchanged: if `gold-carries-type` does not exceed 80 % after EM over the local corpus, typing is
not the constraint and Stage 2 must ship with attribute = predicate lemma instead of class.

Brain basis: semanticized attribute slot as the enumerable unit; gist grain (Reyna & Brainerd 1995);
optional stopping / marginal yield (Hills et al. 2012; Callaway et al. 2023).

Falsifier **F2**: on the 10 class-A questions, the set answer must recover ≥ 6 (gold items present
verbatim, `locomo_conv0_targets.json`). If it recovers fewer, the extractor — not the set path — is the
binding constraint; go to Stage 2b and stop trying to tune the join.

### Stage 3 — multi-hop join with a provenance gate (class F, cat-1)

In `answer()`, above the same `FLOOR` gate: decompose a cat-1-shaped question into required
relations, e.g.

```
"What subject have X and Y both painted?"   -> rel(paint, X, ?), rel(paint, Y, ?)  -> intersect
"What did X research / take away / realize" -> rel(research|realize, X, ?)          -> best slot
"What does X think about Y's decision"      -> belief(X, about=Y)                    -> Stage 5
```

Join rule: every slot carries `turn_id` + `said_by`; the answer is emitted only when **every** link
resolves to a stored slot from a trusted turn. Otherwise return `None` so the existing uncertainty path
runs — never an empty template (`graph-assertion-gates` §, "an empty fallback template is worse than an
honest decline").

Brain basis: relational integration / flexible recombination (Zeithamova & Preston 2010;
Preston & Eichenbaum 2013); schema proposes, source admits (Johnson et al. 1993).

Falsifier **F3**: the join must lift cat-1 from 8/32 by ≥ 5 items **with zero regressions** on the 76
current hits (paired, McNemar), and the pre-registered acceptance in
`BRAIN_RELATIONAL_INTEGRATION.md` §7 together with it: **cat-1 ≥ 16/32**, `evidence_set_recall ≥ 0.9`
on union-shaped questions, and zero `complete=false` emissions. Those are two independent bars — a
cat-1 total can rise while the evidence-set recall stays at baseline, and that combination means the
gain came from extra single-turn lucky hits, not from the join. A join that fires but moves nothing is
evidence the information is absent from the slots — report the empty-join rate and stop.

### Stage 4 — reason slots and the why route (class D)

Two parts, both required:

1. **Encode:** a clause containing `because | since | so that | to <verb> | wanted to | decided to |
   hoped to` yields a slot with `reason_for = <the act in the same or preceding clause>` and
   `kind = asserted|desired`. This is the missing `reason` field in `FactTriple`
   (`hippocampal_buffer.py:27-70`); the event-frame object already exists at ingest.
2. **Route:** `why`-questions currently leave `participant_recall` at `engine.py:10888-10889`
   (`^will|^why` → `None`) and fall into `memory_recall`'s uncertainty formula. Add a `why` route
   **above** that line that (a) resolves the subject and the act, (b) returns the reason slot if one
   exists, (c) returns `None` when it does not — so the uncertainty path still runs. The formula
   “don't know why that happens to X” must never be reachable when a reason slot exists.

Brain basis: reason retrieval is goal reconstruction within the event model (Zwaan & Radvansky 1998,
*Psych Bull* 123:162–185; Zacks & Tversky 2001), and mental-state attribution recruits mPFC
(Amodio & Frith 2006, *Nat Rev Neurosci* 7:268–277). Confabulating a plausible cause when none was
encoded is the documented failure (Nisbett & Wilson 1977, *Psych Review* 84:231–259).

**Stage 4a — the one-bit gate that removes three wrong answers by deleting text.** Measured on the
source turns (`BRAIN_SOURCE_AND_REASON.md` §0): in 4 of the 5 why-failures the reason was **already
ingested**, three of them in the same turn as the act — so the immediate defect is that the answer
carries a `what i do know: X` clause (built at `engine.py:11359-11364`) attached to a subject the
question did not ask about. Require `cause_marker is not null` on the record that supplies the trailing
claim, and delete the clause when it is absent. No new extraction, and it is independently shippable.

**Built and measured (flag `RAVANA_CAUSE_GATE`, default OFF; traces `20261221T160615Z` OFF vs
`20261221T164210Z` ON, same commit).** Prediction written before the run: OFF must equal ON except on
the why-rows whose trailing claim carries no cause marker, with zero score movement. Result: **3 of 154
rows changed, all three why-rows, `cause_gate: {deleted: 3}`, 0 gained / 0 lost, all five categories
identical.** The three before/after pairs:

| question | before | after |
|---|---|---|
| Why did Caroline choose the adoption agency? | `don't know why that happens to caroline choose — what i do know: Caroline pass adoption agency interviews last friday.` | `don't know why that happens to caroline choose yet.` |
| Why are flowers important to Melanie? | `… — what i do know: Melanie is important.` | `don't know why that happens to flowers yet.` |
| Why did Melanie choose to use colors and patterns…? | `… — what i do know: Melanie is pottery creativity and skill.` | `don't know why that happens to melanie yet.` |

That is exactly the confabulation shape and nothing more — the stage buys **no score** on its own and
should not be credited with one; it removes three false claims while Stage 4 (reason slots) is what can
move the why subset toward F4. The hedges themselves still have two defects left on the record: "what
that happens to caroline choose" is a malformed lemma, and cat-1 phrases remain.

Falsifier **F4**: reason slots must exist for ≥ 60 % of the why-questions whose gold is a reason
clause, the emitted answer must not be the uncertainty formula on any of them, and the why subset must
move from **0/5 to ≥ 2/5** without moving any other category (pre-registered in
`BRAIN_SOURCE_AND_REASON.md` §D).

### Stage 5 — attribution: said_by / about / kind (classes C, D, E)

1. Populate `about` and `kind` at encode: `X thinks/says/feels that P` → `kind=opined`, `about=X`;
   bare `P` by speaker `X` → `kind=asserted`, `about=X`; `[image: …]` captions → `kind=observed`
   with `about=<turn's speaker>`, and **never** admissible as the answer to a question asking for a
   plan/action/advice (class E, 3 cases).
2. Belief questions (`what does X think about Y's …`) require `about=Y` **and** `said_by=X`; today the
   gate returns the other speaker's own turn (measured: “For Melanie, adoption is a way of giving
   back” for a question about *Caroline's* decision).
3. `caption` answer branch (`participant_recall.py:2652-2654`, 5 of the 44 hits) stays for
   vision-shaped questions and is closed for propositional ones.

Brain basis: source monitoring framework (Johnson, Hashtroudi & Lindsay 1993); schema congruence as a
false-attribution source (same); reality vs external-source monitoring (Mitchell & Johnson 2009).

### Stage 6 — capacity: consolidate, do not evict

`HippocampalConfig(max_facts=50)` (`hippocampal_buffer.py:79`) holds 50 facts for a 438-turn
conversation; `_trim_oldest` now evicts by information rather than age, but it still *deletes*.
CLS says the complement of a sparse episodic store is a cortical semantic one, and consolidation —
not retention — is what makes old material answerable (McClelland, McNaughton & O'Reilly 1995,
*Psych Rev* 102:419–457; Kumaran et al. 2016).

Change: on every eviction, **write the fact's slot to the persistent SlotIndex before deleting**. The
index lives beside the weights store (`weights/slot_index.json`, atomic write, manifest hash) rather
than in the buffer. Then `retrieve_dated` / `answer_set` read buffer ∪ index.

This stage is invisible on conv-0 (all 154 answers are needed at once, and the participant index keeps
every turn) but it is the precondition for the 10-dialogue set and for long-running chat, where early
sessions currently vanish. Measure it on the full set, not conv-0.

---

## 6. Measurement protocol

* **Instrument:** `scripts/eval_longmem.py --bench locomo --limit 1` (one dialogue, 154 questions,
  ~22 min measured). Every run prints `git_sha`, the dirty-tree flag, the data dir, and the flag set
  (`meta.json` already does most of this; add the dirty flag — the run of record was measured on
  `ba11ad6d` **plus** an uncommitted tree, so it has no reproducing SHA).
* **Judges:** report three numbers side by side — `strict` (full gold substring), `lenient` (current,
  `;`-split), `normalized` (pronoun-substituted gold, control). Only `strict` counts as capability.
* **Per-case deltas:** paired on case id; report `both_hit / both_miss / gained / lost` and McNemar
  exact p. A gain that is smaller than the noise floor of the lenient grader (2 cases) is not a gain.
* **No-regression gate:** the 76 hits of record must all still hit unless a change's falsifier says
  otherwise; any loss is reported individually with its evidence, not netted out.
* **Firing proof:** each new stage reports its call count on the probe set. Zero fires ⇒ wiring bug,
  not a null result.
* **Ceilings, pre-computed** (`scratch/locomo_conv0_targets.json`): 113/154 (0.734) if every
  all-items-owned question were answered; the paraphrase-needed remainder (cat-1 5, cat-4 24, cat-3 11)
  needs Stage 2b's type lexicon and, for cat-3, an inference path that this plan does not build.
* **Held-out discipline:** conv-0 is the development dialogue and will be over-fit by the end of
  Stage 2. Every stage after Stage 1 must also be scored on dialogues 1–2 (never inspected while
  developing), reported as an independent column.

### 6.1 The official judge is blind to set answers — measured, with the number

A LoCoMo set gold is a **conjunction** (`pottery, camping, painting, swimming`), but `_gold_alternatives`
(`eval_longmem.py:58-71`) splits only on `;` and `. `, never on commas. So the official exact judge can
score a set question **only** if the reply reproduces the whole comma string in the gold's order. Measured
on the 154 graded rows:

| quantity | value |
|---|---|
| rows whose gold is a ≥3-item conjunction | **17** |
| of those, currently scored | **0** |
| of those, gold order equals the order the items are first mentioned | **3** (5 are not chronological, 9 contain items not literally in the dialogue) |
| conjunctive golds among the 78 misses | **14** (cat-1 8, cat-4 5, cat-3 1) |
| official ceiling if every non-conjunctive miss were won | **0.909** (140/154) |
| cat-1 ceiling (24 non-conjunctive) | **24/32** |

Two consequences, both already applied:

1. The cat-1 bar `≥ 16/32` stands — 16 of the 24 cat-1 misses are not format-locked — but **8 cat-1
   misses cannot be won by any content improvement**, and a run that reports a cat-1 gain must show it
   came from the non-conjunctive subset.
2. Set work needs a metric that can see it: `gold_item_recall(gold, response)` (item coverage of a
   conjunctive gold) is recorded per case and printed as `[diag] set-item recall`, **never** as the
   benchmark number. Rewriting the official judge to accept item subsets would be grader-tuning and is
   rejected; the diagnostic exists to decide whether to keep building, not to declare a win.

### 6.2 First use of the diagnostic: the member-cap lift does not pay

`RAVANA_SET_CAP` default 3 → 8, one arm, same commit (trace `20261221T172701Z_locomo_0cb4e64c`):

* official: **76/154 → 76/154**, gained 0 / lost 0, every category identical;
* 11 rows changed, all set answers, each with 1–2 extra clauses appended;
* `[diag]` set-item recall on the 17 conjunctive golds: **0.235 → 0.284** (2 rows improve:
  `Where has Melanie camped?` 0.33 → 1.00, `What activities has Melanie done with her family?` 0.17 → 0.33);
* the added members are topically-adjacent clauses, not values (`"Summer Sounds"`, `They represent growth,
  beauty…`).

Verdict: the cap was the binding **blocker** but not the binding **constraint** — unblocking admits
candidates that BM25 ranks as topical, because BM25 scores word overlap, not attribute-value identity.
Default stays 3; the lift is re-measured after Stage 2's value-aware selection. This is the cleanest
evidence in the plan for why Stage 2 must be slots rather than a wider window.

### 6.3 Stage 1 is a null result — and it re-locates the failure

Paired arms on the same tree (`20261221T181946Z_locomo_c1957d3b` OFF vs `20261221T185916Z_locomo_d9778126`
ON, `RAVANA_OWNER_FILTER=1`): **76/154 → 76/154, 0 gained / 0 lost, 1 response changed, and
`owner_promoted` fires exactly 1 time in 154.**

So the source-constrained re-rank is *correct but redundant*: `answer()` already restricts the pool to the
owner's records plus other-speaker records that mention the owner (`participant_recall.py:2157-2164`), and
already boosts owner agreement. The intrusion failure the filter defends against barely occurs on this
benchmark. Hypothesis C ("the other speaker's turn wins") is therefore **rejected as the cause of the
neighbour-turn misses**, and the filter stays built-and-off as insurance rather than as a lever.

Classifying all 78 misses by whether the *retrieved* record even contains the gold (token recall of gold
in `recall.winner_text`, which Stage 0 now records):

| bucket | n | what it means |
|---|---|---|
| gold not in the winner at all (< 0.3 token overlap) | **32** | pure selection failure — the right turn was never chosen |
| ambiguous (0.3–0.6) | 8 | partially-relevant turn chosen |
| gold in the winner (≥ 0.6) | 6 | composition/surface failure — 2 of these are grader artifacts, 4 are genuinely partial replies |
| no winner recorded (deferral / floor / caption / temporal path) | 32 | 21 participant_recall, 9 temporal, 2 internal_knowledge |

**41 % of the misses (32/78) are plain selection failures by the owner's own record ranking**, which is
exactly what Stage 2's value-aware slots attack and what no source- or margin-rule reaches. The 6
composition rows are the smallest bucket, so "the engine composes badly" is *not* the main defect either —
it just produces the most visible wrong strings.

---

## 7. Order, effort, and what each stage buys

| stage | files | est. | target (conv-0, strict) | falsifier |
|---|---|---|---|---|
| 0 instrument | `eval_longmem.py`, `scripts/measure_branch_calls.py` | 1 session | no change; per-case attribution | — |
| 1 constrained candidates | `participant_recall.py` | 1–2 | +6–8 items (classes C, B) | F1 |
| 2 slots + set answers | `slot_memory.py`, `participant_recall.py` (reshape `2655-2681`), `engine.py` | 2 | +10–14 items (class A) | F2 |
| 2b type lexicon | `type_lexicon.py`, `scripts/induce_types.py` | 1–2 | unlocks the paraphrase remainder | plan F1–F4 |
| 3 multi-hop join | `slot_memory.py`, `participant_recall.py` | 2 | +5–8 items on cat-1 | F3 |
| 4 reason route | `slot_memory.py`, `engine.py` | 1 | class D; why subset 0/5 → ≥2/5; Stage 4a alone deletes 3 wrong clauses | F4 |
| 5 attribution | `participant_recall.py`, `engine.py` | 1 | class E 3 items, belief questions | — |
| 6 consolidation | `hippocampal_buffer.py`, `weights/` | 1–2 | full-set only | — |

Projection of Stages 1–5 together, stated as an arithmetic bound rather than a forecast:
**0.49 → 0.60–0.70 strict** (76 → 92–108 of 154), with cat-3 staying at 0 by construction. The bound
is 0.734; the gap between a bound and a delivery is what the falsifiers exist to measure.

---

## 8. Do not re-try (measured, with the number)

| mechanism | measurement | verdict |
|---|---|---|
| learned reranker over clauses | +15 items uncapped, **+1** at the 12-token cap; fitted `log_len` weight +1.85 | the gain was clause length, not ranking |
| slot table returning the value | 1/70 vs 6/70 on conv-0 | extraction/typing coverage, not the rule |
| hard type-admissibility filter | 46/560 vs 72/560 fail-open | types wrong on 43 % of golds |
| GloVe max-cosine / phrase centroid / PPMI+SVD / k-means type equality | 73/73/73/72 out of 74 — all flat vs BM25 | no type signal at this corpus size |
| minimal-span assembly | exact 0.060 vs 0.134 clause | a span rule is not a parser |
| set-valued fusion (as a re-rank of the same single winner) | flat | fusion without a slot store has nothing to fuse |
| reordering the dispatch chain | 30 returns above the decoder are legitimate routing; the cat-2 hook that jumped the queue cost 0.324 → 0.000 | insertion order is load-bearing |

---

## 9. References

Brain: Anderson, Bjork & Bjork 1994 *JEP:LMC* 20:1063–1087 · Badre & Wagner 2007
*Neuropsychologia* 45:2883–2901 · Callaway, Griffiths, Norman & Zhang 2023
*Psych Review* doi:10.1037/rev0000441 · Frankland & Bontempi 2005 *Nat Rev Neurosci* 6:119–130 ·
Halamish, Goldsmith & Jacoby 2012 *JEP:LMC* 38:1–15 · Halford, Wilson & Phillips 1998 *TRENDS Cogn
Sci* 2:358–372 · Hills, Jones & Todd 2012 *Psych Review* 119:431–440 · Johnson, Hashtroudi & Lindsay
1993 *Psych Bull* 114:3–23 · Koriat & Goldsmith 1996 *Psych Review* 103:490–517 · Kumaran, Hassabis &
McClelland 2016 *TiCS* 20:190–203 · McClelland, McNaughton & O'Reilly 1995 *Psych Rev* 102:419–457 ·
Nisbett & Wilson 1977 *Psych Review* 84:231–259 · Patterson, Nestor & Rogers 2007 *Nat Rev Neurosci*
8:976–987 · Preston & Eichenbaum 2013 *Curr Biol* 23:R764–R773 · Reyna & Brainerd 1995 *Learning and
Individual Differences* 7:161–186 · Rolls 2013 *Front Syst Neurosci* 7:74 · Tse et al. 2007 *Science*
316:76–82 · Waltz et al. 1999 *Psychol Sci* 10:119–125 · Zacks & Tversky 2001 · Zwaan & Radvansky
1998 *Psych Bull* 123:162–185 · Zeithamova & Preston 2010 *J Neurosci* 30:14676–14684 ·
Robin & Moscovitch 2017 *Curr Opin Behav Sci* 17:114–123.

Claims marked **UNVERIFIED** in the four briefs stay marked; they are not load-bearing for any stage
above. Benchmark figures, gaps and their sources: `docs/EXTERNAL_SOTA_2026.md`.
