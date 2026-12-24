# AUDIT — hardcoded selection in RAVANA's memory answer path

**Question this doc answers.** Which parts of the path that chooses what RAVANA says are decided by a
literal constant, a hand-written word list or a hand-tuned regex — and for each one, what is the
*learned* replacement and where would it attach? The user's constraint is absolute: the replacement
must be acquired from experience, not authored, "like a human brain". Everything below is therefore
graded on one test: **can the system change this value by itself, through experience?** If only a human
editing source can change it, it is a finding.

**Tree state (read this first).** Working tree, not a clean commit: `participant_recall.py` was being
edited while this audit ran (`git status`: `M ravana/src/ravana/chat/participant_recall.py`, an
uncommitted default-off caption-head guard added above line 869). Line numbers below were resolved
programmatically against the file as it stood at sha256 prefix `a7bc1069` (2966 lines),
`engine.py` `37913868` (19092), `engine_reasoning.py` `759e8f8e` (4057),
`core/hippocampal_buffer.py` `f0929dbc` (565) — every row also quotes the token it points at, so a
reader can re-locate it after the next edit. A line number here is an *anchor*, not a contract.

**Trace of record.** `reports/traces/20261221T185916Z_locomo_d9778126/cases.jsonl`, 154 rows,
76 `exact==1.0`. Its `recall` field is populated (branch, `best_s`, `runner_up_s`, `margin`,
`class_hit`, `n_pool`, `owner_promoted`, `winner_text`) — unlike the older
`20261221T094039Z` trace where `recall` is null on 150/154 rows. Every numeric claim about the 76 hits
below is computed from this file. The hit *set* is identical between the two traces (verified: same 76
`i` values, 0 gained, 0 lost), so the numbers are not an artifact of one run.

**Companion doc.** `docs/GAP_PARTICIPANT_RECALL_MAP.md` already maps the call graph and the failure
modes of `ParticipantRecall.answer()` and lists the constants with a "measurement?" column. It is not
duplicated here. This doc (a) re-verifies its numbers against the current file (its line numbers are
~45 lines stale after the uncommitted insert), (b) extends the inventory to the *routing* gates, the
temporal ranker and the hippocampal buffer, which that doc treats as out of scope, and (c) supplies
the part it explicitly omits — **the learned replacement and its attachment point for each
selection-deciding item**.

---

## 0. Method, and the one measurement that matters

Three instruments, in this order: **(a) read the code** — `answer()` (678 lines) and its scoring loop
in full, plus `_resolve_owner`, `match_class`, `BM25`, `promote_owner`, the four question-shape
detectors, `ATTRS` and the ten class constants, all 565 lines of `core/hippocampal_buffer.py`, and the
ranking block of `_answer_temporal_recall` (`engine_reasoning.py:1656-2062`); **(b) count the
literals** — 26 score-mutating statements in `answer()`, of which 16 are bare literals and 10 are class
constants; 17 `re.compile` plus 37 inline `re.search/match/finditer` in `participant_recall.py`;
`ATTRS` = 10 classes / 234 literals; 6 routing regexes in `_participant_recall_answer`; 4 promoted
intent routes in `data/intent_router.json`, of which exactly 1 is consulted; **(c) measure the trace**
— each routing gate's fire rate, the branch split of the 76 hits, and the winner/runner-up margin per
row.

`engine.py` (19092 lines) was **not** read linearly: only the recall route (`10851-10913`), the
dispatch block (`12295-12360`), the temporal pre-check (`12540-12630`), the memory-recall block
(`13475-13506`) and the router wiring (`380-405`, `1440`, `13515-13523`). `engine_memory.py`,
`response_gen.py` and `brain_regions.py` were not read: their rows contribute 0 of the 76 hits
(`memory_recall` 0/4, `internal_knowledge` 0/2), which is why they are out of scope — by measurement,
not assumption.

The finding that governs everything below: **the ranking competition is a sum of 26 hand-set terms and
no artifact in this repository measures any of them.** The only two selection constants with a
published measurement — the set-member cap and the owner re-rank — both measured **flat**: 76/154 ->
76/154, 0 gained, 0 lost (`docs/PLAN_LOCOMO_GAP.md` §6.2, §6.3). Two measurements out of 81
selection-deciding items, both null.

---

## 1. Inventory

`decides`: **S** = decides which text is returned; **F** = formatting only (shapes an already-chosen
span); **X** = closed-class/structural, legitimate to author. **87 rows: 81 S, 3 F, 3 X.**

| # | file:line | constant / pattern | value | decides | measurement justifying it |
|---|---|---|---|---|---|
| 1 | `participant_recall.py:44` | ATTRS: 10 classes, 234 string literals | S | no measurement found |
| 2 | `participant_recall.py:364` | first matching class in dict order wins | S | no measurement found |
| 3 | `participant_recall.py:1604` | 2.0 | S | measured: never binds (0 of 67 competition rows < 2.0, min 3.000); no test sets it |
| 4 | `participant_recall.py:1605` | 0.4 | S | no measurement found |
| 5 | `participant_recall.py:1606` | 2.5 | S | no measurement found (falsifier named, never run) |
| 6 | `participant_recall.py:1607` | 4.0 | S | no measurement found |
| 7 | `participant_recall.py:1608` | 4.0 | S | no measurement found |
| 8 | `participant_recall.py:1609` | 1.5 | S | no measurement found |
| 9 | `participant_recall.py:1610` | 0.5 | S | no measurement found |
| 10 | `participant_recall.py:1611` | 3.0 | S | no measurement found |
| 11 | `participant_recall.py:1612` | 0.7 | S | no measurement found |
| 12 | `participant_recall.py:1613` | 5.0 | S | no measurement found |
| 13 | `participant_recall.py:2367` | 0.45 x expanded-query BM25 | S | no measurement found |
| 14 | `participant_recall.py:2370` | 8.0 quoted-phrase binding | S | no measurement found |
| 15 | `participant_recall.py:2372` | 0.5 non-quoted penalty | S | no measurement found |
| 16 | `participant_recall.py:2374` | 5.0 habitual-adverb bonus | S | no measurement found |
| 17 | `participant_recall.py:2379` | 3.0 category membership | S | no measurement found |
| 18 | `participant_recall.py:2398` | 4.0 + 0.5*n self-attributed identity | S | no measurement found |
| 19 | `participant_recall.py:2406` | 0.35 class tie-breaker | S | only in-code note: +1.5 was "unmeasured" and regressed one case |
| 20 | `participant_recall.py:2410` | 2.5 situation triple match | S | no measurement found |
| 21 | `participant_recall.py:2445` | 0.5*min(n,5) | S | no measurement found; the cap of 5 also unmeasured |
| 22 | `participant_recall.py:2449` | 1.5 echo of a short question | S | no measurement found |
| 23 | `participant_recall.py:2458` | 4.0 QUD predicate reprise | S | no measurement found |
| 24 | `participant_recall.py:2467` | 0.55 x neighbour IDF mass | S | no measurement found |
| 25 | `participant_recall.py:2476` | 2.5 * pair-hits | S | no measurement found |
| 26 | `participant_recall.py:2494` | 0.35 * ctx-hits (anaphor) | S | no measurement found |
| 27 | `participant_recall.py:2496` | 0.7 / 0.25, capped at 4 hits | S | no measurement found |
| 28 | `participant_recall.py:2498` | 0.4 anaphor + direct | S | no measurement found |
| 29 | `participant_recall.py:2516` | 2.5 asked verb is clause head | S | no measurement found |
| 30 | `participant_recall.py:2529` | 0.25 wrong-speaker interrogative | S | no measurement found |
| 31 | `participant_recall.py:2236` | fail closed on < 2 query stems | S | no measurement found |
| 32 | `participant_recall.py:2550` | max(FLOOR, 4.0) when no owner | S | no measurement found |
| 33 | `participant_recall.py:2557` | 0.45*best_s bar for recency re-pick | S | no measurement found |
| 34 | `participant_recall.py:2784` | max(FLOOR, 0.55*best_s) member bar | S | no measurement found |
| 35 | `participant_recall.py:2790` | 3 (env RAVANA_SET_CAP) | S | measured: 3->8 = 76->76 exact; set-item recall 0.235->0.284 |
| 36 | `participant_recall.py:2796` | max(10, cap+2) member window | S | no measurement found |
| 37 | `participant_recall.py:2809` | Jaccard 0.60 dedupe | S | no measurement found |
| 38 | `participant_recall.py:2706` | 0.45 clause expansion | S | no measurement found |
| 39 | `participant_recall.py:2709` | 1.2 clause class bonus | S | no measurement found |
| 40 | `participant_recall.py:2711` | -4.0 ack clause | S | no measurement found |
| 41 | `participant_recall.py:1676` | 0.4 owner base score | S | no measurement found |
| 42 | `participant_recall.py:1679` | 3.0 - 0.25*(dist-1); 0.6 past 3 | S | no measurement found |
| 43 | `participant_recall.py:1681` | 2.5 sentence-initial mention | S | no measurement found |
| 44 | `participant_recall.py:1683` | +0.4 possessive mention | S | no measurement found |
| 45 | `participant_recall.py:340` | BM25 k1=1.4, b=0.6 | S | no measurement found |
| 46 | `participant_recall.py:1183` | 6 regexes; every `how` excluded | S | no measurement found; misses documented |
| 47 | `participant_recall.py:966` | WH-word -> answer-type map | S | no measurement found (gates TYPE_BOOST) |
| 48 | `participant_recall.py:1136` | 2 purpose regexes | S | no measurement found (gates PURPOSE_BOOST) |
| 49 | `participant_recall.py:1148` | for-Ving / to-V | S | no measurement found |
| 50 | `participant_recall.py:945` | 8 quantifier words | S | no measurement found |
| 51 | `participant_recall.py:948` | like/love/enjoy | S | no measurement found |
| 52 | `participant_recall.py:937` | 44 words | X | closed-class morphology, legitimate |
| 53 | `participant_recall.py:943` | 11 words | X | closed-class morphology, legitimate |
| 54 | `participant_recall.py:2333` | habitual adverb list | S | no measurement found (feeds the 5.0) |
| 55 | `participant_recall.py:2296` | pronoun list | S | no measurement found (gates ctx bridge) |
| 56 | `participant_recall.py:2189` | 5 exclusion markers | S | no measurement found |
| 57 | `participant_recall.py:2580` | 2.0 (env) | S | measured: 0 gained / 0 lost, fires 1/154 |
| 58 | `participant_recall.py:2578` | "0" (off) | S | measured: null result; stays off |
| 59 | `participant_recall.py:1170` | tau re-rank | S | covered by the OWNER_FILTER measurement |
| 60 | `participant_recall.py:2916` | 0.3 / 1.5 by pool size | S | no measurement found |
| 61 | `participant_recall.py:2950` | 0.5 / 2.0 by pool size | S | no measurement found |
| 62 | `participant_recall.py:1122` | quote strip / title+artist | F | formatting |
| 63 | `participant_recall.py:929` | lead-word list | F | formatting |
| 64 | `participant_recall.py:745` | person shift | F | formatting |
| 65 | `engine.py:10867` | Name:-prefixed turn -> None | S | measured: fires on 0/154 |
| 66 | `engine.py:10869` | <3 words -> None | S | measured: fires on 0/154 |
| 67 | `engine.py:10872` | question-shape regex | S | measured: fires on 0/154 |
| 68 | `engine.py:10882` | temporal defer regex | S | measured: 42/154 rows, 30 of the 76 hits |
| 69 | `engine.py:10886` | hypothetical route | S | measured: 10/154 rows, 2 hits |
| 70 | `engine.py:10897` | will|why -> None | S | measured: 3/154 rows, 0 hits |
| 71 | `engine.py:12314` | "1" (on) | S | env switch; no test toggles it |
| 72 | `engine.py:12592` | 3-alternative regex | S | measured: routes 39 rows, 30 of the 76 hits |
| 73 | `engine_reasoning.py:1691` | month -> number | X | closed class, legitimate |
| 74 | `engine_reasoning.py:1775` | cap semantic hits at 4 | S | no measurement found |
| 75 | `engine_reasoning.py:1779` | 10.0 per exact cue + 1.0 per semantic cue | S | no measurement found |
| 76 | `engine_reasoning.py:1907` | 3*overlap + min(sem,2) | S | no measurement found |
| 77 | `engine_reasoning.py:1996` | cue stop list | S | no measurement found |
| 78 | `engine_reasoning.py:2058` | explicitly grounded > GloVe | S | no measurement found |
| 79 | `engine_reasoning.py:1806` | month/year scope filter | S | no measurement found |
| 80 | `core/hippocampal_buffer.py:79` | 50 | S | no measurement found; docstring argues ORDER, not weights |
| 81 | `core/hippocampal_buffer.py:80` | 50 | S | no measurement found |
| 82 | `core/hippocampal_buffer.py:81` | 0.6 | S | no measurement found |
| 83 | `core/hippocampal_buffer.py:346` | top-5 cap | S | no measurement found (feeds temporal _extra) |
| 84 | `core/hippocampal_buffer.py:282` | +0.05 per retrieval | S | no measurement found |
| 85 | `core/hippocampal_buffer.py:402` | 0.7 and rehearsal >= 2 | S | no measurement found |
| 86 | `core/hippocampal_buffer.py:419` | x0.9, dropped below 0.2 | S | no measurement found |
| 87 | `core/hippocampal_buffer.py:471` | redundant at >= 2 shared words | S | no measurement found |
Two things to notice before reading further. **Density:** `answer()` adds a hand-set bonus or penalty on
26 separate statements (`participant_recall.py:2367-2529`), so one candidate's score is the sum of up to
a dozen independent hand weights. **Asymmetry:** exactly one of the 81 selection rows (the `+0.35` at
row 19) carries an in-code note that an earlier value was measured and regressed a case; every other
value is asserted, not fitted.

Rows 3-12 are the ten named class attributes (`participant_recall.py:1604-1613`); 13-30 the inline
literals in the same loop; 31-45 the accept/reject and set-fusion boundaries; 46-60 the question-shape
detectors and the owner resolver; 61-63 formatting; 64-71 the routing ladder in `engine.py`; 72-78 the
temporal ranker; 79-87 the hippocampal buffer.

---

## 2. Which of them decide SELECTION

Selection here is five decisions in series. Each layer sees only what the one above it let through, so a
hand-written constant at the top costs more than the same constant at the bottom.

**(a) Routing — does this question class reach a selector at all?** Rows 64-71: six `re.match` ladders
at `engine.py:10867-10898` plus the gate at `12592-12597`. Measured fire rates on the 154 rows: the
`Name:`-prefix, `<3 words` and `not ?-final` guards fire on **0 rows** (guards, not selectors);
`would/should/could` deflects 10 rows carrying 2 hits; `will|why` deflects 3 rows carrying 0 hits; and
the temporal shape gate deflects **42 rows carrying 30 of the 76 hits** (27% of the benchmark, 39% of
all hits). The second temporal gate at `12592` routes 39 rows, the same 30 hits. "Routing is just regex
plumbing" is contradicted by those 30 hits.

**(b) The queried participant.** `_resolve_owner` (`participant_recall.py:1640-1686`, row 42) decides
*whose turns are evidence*, via a hand-written distance table (base `0.4`; `3.0` just after the
auxiliary; `-0.25` per word of distance; `0.6` past three words; `2.5` sentence-initial; `+0.4` for a
possessive). It is not a tie-break: it selects the pool (`2224-2233`) and multiplies other-speaker
records by `HEARSAY_WEIGHT = 0.7`. A wrong owner cannot be recovered downstream.

**(c) The competition.** Rows 3-30: BM25 (row 45, `k1=1.4, b=0.6`) plus 26 hand-set terms — where the
27 `single_best` hits and their 36 misses are decided.

**(d) Re-orders and branch returns that outrank the competition.** `_recency_pick`, the present-tense
re-pick (`2550`), `promote_owner`, the caption surrogate, polar verification, set fusion,
`simulate_hypothetical`. These are selection in the strict sense — the emitted string is not
`scored[0]`'s text — and one row proves it: `i=120` is a hit whose recorded `margin` is **-2.003**,
i.e. it came from a record ranked *below* the top scorer until a re-order put it first.

**(e) Not selection.** Rows 61-63 change the surface of a span already chosen. Rows 52-54
(`_SINGULAR_S`, `_IRREG_PLURAL`, `_MN`) are correctly authored: a plural detector cannot be induced
from three sessions, and the brain does not learn month names per occurrence either. They are listed to
say explicitly that they are not the problem.

---

## 3. The learned replacement, and where it attaches

Seven groups, because the replacements differ in kind: a fitted model for the weights, an induced
category set for `ATTRS`, an already-fitted router for the ladder.

### 3.1 G1 — routing ladder (rows 64-71) -> the router RAVANA already fitted

**The learned component exists and is mostly unconsulted.** `IntentRouter`
(`intent_router.py:286-310`) is a prototype classifier with a per-route `promoted` allow-list,
persisted to `data/intent_router.json` (`:51`, `:527-556`). The artifact is present (28463 bytes) and
`promoted` is `["conditional", "factual_yesno", "self_directed", "self_disclosure"]`. Exactly **one**
of those four is consulted anywhere — `self_directed`, at `engine.py:13523` through `_router_says`
(`engine_web_search.py:1974-1981`). The recall routes are neither promoted nor consulted.

**Replacement.** Add `participant_recall` / `temporal_recall` / `hypothetical` as router routes, fit on
the calibration corpus `intent_router.py:29-31` describes, and have `engine.py:10882-10898` consult
`_router_says(route, q)` first with the regex as backstop for uncertain/None. That is the contract the
router already implements for promoted routes ("only promoted routes are ever returned",
`engine_web_search.py:1968-1972`), so it adds no new trust surface. **Learns from:** the centroid fit
plus the promotion gate (a route is promoted only when it beats its regex backstop on the regression
suite), not a hand-edited list.

**Trap (measured).** `engine.py:1440` sets `use_intent_router = True` while the comments at
`engine.py:398` and `13522` both say "OFF by default" — the flag and its own comments disagree.
Separately, `data/pos_model.json` is declared as a learned replacement (`engine.py:384-394`) and is
**absent from disk**. This repo has one learned component that exists and is unwired, and one that is
declared and never fit; a plan that says "the learned part is already there" must check which.

### 3.2 G2 — the 26-term boost stack (rows 3-30, 46, 57-60) -> a fitted linear scorer over the same features

The features are already computed and already named; only the coefficients are hand-chosen. Each
`s += <literal>` at `participant_recall.py:2367-2529` is a feature *plus* a coefficient — split them.

**Replacement pattern already in this repo.** `SaladClassifier` (`salad_classifier.py:232-270`) is a
logistic boundary over distributional features, fitted by `experiments/measure_salad_classifier.py`,
persisted to `data/salad_classifier.json` (`:53`), loaded via `load()` (`:242-252`) and **failing open**
when no fit exists (`:317-330`). A learned `answer()` ranker should have exactly that shape:
`data/participant_recall_ranker.json` with a `weights` dict keyed by the 16 feature names already in the
loop, a `bias`, and a fitted operating point.

**Attach points.** (i) `2367-2529` builds a feature dict `{"quote_bound":1.0, "habitual":1.0,
"pred":1.0, ...}` instead of adding boosts; (ii) the score becomes `w · f + bias`; (iii) weights load
in `ParticipantRecall.__init__` (`1615`); (iv) the fit lives in `experiments/` and writes `data/`.
`ParticipantRecall` has no `get_state`/`set_state` — the index is rebuilt per process — so the artifact,
not the engine pickle, is the right store.

**Learns from (this decides whether the change is real).** A learned weight needs a signal the reply
text does not contain. The engine already has two: `_handle_repair_turn` (`engine.py:6467`) and
`_detect_and_handle_correction` (`engine_persistence.py:605`). A repair/correction on the turn after a
recall answer is a true negative on the record that won; an acceptance is a weak positive. That is the
signed-prediction-error shape the repo's own design doc argues for
(`docs/BRAIN_USAGE_BASED_SELECTION.md`, "reinforce the winner, suppress the competitor", citing
Stefanowitsch & Gries 2003; Frank, Seeberger & O'Reilly 2004). A self-rating of the reply is not
acceptable — that is the same text being scored.

**Trap.** The fit must not see the trace's `exact` field. Fit on the engine's repair signal, then
*evaluate* on the trace; a scorer fitted on `gold` is an oracle, not a mechanism.

### 3.3 G3 — `ATTRS` / `match_class` (rows 1-2) -> induced classes from the index's own records

`ATTRS` is 10 hand-authored classes with 234 member strings (`:44-87`), and `match_class` (`:364-369`)
returns the first class whose cue set intersects the question — dict order *is* the priority, so "what
did X do" hits `activity` before `employment` only because `activity` is declared first. Membership
decides real behaviour: 14 of the 76 hits have `class_hit`, the class also strips cue words from the
query (`2197-2214`), can collapse the question to category-only (`2211-2214`), filters the pool
(`2363`), and pays `+3.0`/`+0.35`.

**Replacement.** Induce the class from the index itself: `extract_deictic_triples` (`:372-456`) already
stores `(agent, relation, value)` per turn, so a class is *what the owner's own turns co-occur with* —
a distributional category over the store, grown with it, assigned per occurrence rather than per word.
The repo's own guidance says a per-word static label is the wrong *data structure* for open-class words
(skill `ravana-debugging` §0a, `references/category-induction.md`), and `schema_induction.py` is where a
converged relation family would form. **Attach:** `match_class` is the single choke point — everything
downstream reads `klass`, `class_cues`, `class_members` through it. Replace its body, not its callers.

### 3.4 G4 — question-shape detectors (rows 50-53) -> keep the detector, learn its reliability

The detectors are syntactic and legitimately authored. The hardcode is that detecting a shape buys a
**fixed** bonus (`PURPOSE_BOOST = 5.0`) or a whole branch regardless of how often that cue has been
right. **Replacement:** learn the cue's *reliability* — cue validity is availability x reliability,
both adjusted by experience (MacWhinney, Bates & Kliegl 1984, as summarised in
`docs/BRAIN_USAGE_BASED_SELECTION.md`). `_question_asks_purpose` keeps returning a bool;
`PURPOSE_BOOST` becomes `w["purpose_q"]` fitted per profile, so a cue that keeps producing corrected
answers loses authority with no edit. **Attach:** the coefficient sites `2434`, `2427/2429`, `2790-2809`.

### 3.5 G5 — member count and redundancy (rows 34-38) -> learned set size, not a cap

The cleanest measured item in the file: `RAVANA_SET_CAP` 3 -> 8 gave 76/154 -> 76/154 with set-item
recall 0.235 -> 0.284 — the cap was a blocker, not the constraint (`PLAN_LOCOMO_GAP` §6.2). The Jaccard
`0.60` and the `0.55*best_s` member bar are the real gates on what counts as a second member, and
neither is measured. **Replacement:** derive the member count from the store — the number of distinct
`(owner, attribute)` values the index holds for the queried attribute is an observed quantity, and
redundancy is a fittable threshold (same artifact as G2, different coefficient). This is the move the
repo already makes for episode identity: an occurrence *set*, not a counter
(`hippocampal_buffer.py:109-126`).

### 3.6 G6 — temporal rank key (rows 73-78) -> the same linear scorer

`_text_cue_score` is `exact * 10.0 + sem` with `sem` capped at 4 (`engine_reasoning.py:1775-1779`); the
duration path is `3 * overlap + min(sem, 2)` (`:1907`); the tie-break is lexicographic (`:2058`). Right
features, asserted weights. **Attach:** `engine_reasoning.py:2028-2062`. Same artifact, same fail-open
loader. Ordered last-but-one because 30 of the 76 hits pass through it.

### 3.7 G7 — buffer retention and admission (rows 79-87) -> a fitted survival model over the same keys

`max_facts=50`, `decay_turns=50`, `confidence_threshold=0.6` (`:79-82`); admission on confidence with
`matched_facts[:5]` (`:346`); decay `*0.9` below `0.2` (`:419-421`); eviction lexicographic with a hard
`>= 2 shared words` redundancy test (`:471`). `_trim_oldest`'s docstring is honest about why — "the
literature gives an ORDER, not weights, so no invented coefficients" (`:441-447`) — which is the right
instinct and the wrong stopping point: an order the system cannot revise is still authored. The four
keys are already features; a fitted retention score over them is the learned version and grows with the
store. **Trap (measured):** this buffer feeds the temporal path's `retrieve_any` fallback
(`engine_reasoning.py:1673-1682`), so 30 hits depend on it indirectly.

---

## 4. Risk to the 76 current hits

From `cases.jsonl` of `20261221T185916Z`. Branch is the recorded `recall.branch`; `temporal_recall`
rows carry no `recall` object and are identified by `strategy`.

| producing path | hits | misses | what a change to it touches |
|---|---|---|---|
| `single_best` (the 26-term competition) | **27** | **36** | G2, G3, G4, G5 |
| `temporal_recall` | **30** | 9 | G6, G7, G1 |
| `caption` | 5 | 6 | caption branch (not in the table; default-off guard) |
| `scored` (top-1, no post-branch) | 4 | 0 | G2 |
| `polar` (Yes/No) | 3 | 0 | `_verify_polar` (not in the table) |
| `set_fusion` | 2 | 13 | G5 |
| `hypothetical` | 2 | 8 | `_min_opt` / `_min_yn` (rows 59-60) |
| `joint` / `title` / `set_single` | 1 each | 0 | single-purpose branches |
| `memory_recall` / `internal_knowledge` | 0 | 6 | nothing — out of blast radius |

**The number that decides sequencing.** For the 67 rows that came through the competition (`single_best`
63 + `scored` 4, all of which record `best_s`/`margin`):

| | hits (n=31) | misses (n=36) |
|---|---|---|
| median margin (top1 - top2) | **3.000** | 1.152 |
| margin < 0.5 | 6 | 9 |
| margin < 1.0 | **7** | **15** |
| margin < 2.0 | 10 | 24 |
| rows below `FLOOR` (2.0) | **0** | **0** |

1. **Re-weighting is near-symmetric between wins and losses.** 7 of 31 hits sit in the same < 1.0 band
   as 15 of 36 misses, so a coefficient change big enough to flip misses flips hits at a comparable
   rate. This is why the change must be *fitted* and evaluated offline on these rows before any live
   run, and why hand-tweaking a single weight is forbidden below.
2. **`FLOOR` is inert on this benchmark** (minimum `best_s` = 3.000 over the 67 competition rows,
   6.686 over `single_best` alone — no row is near 2.0). It is the one
   constant with a measured *zero* effect: replacing it is cheap and worthless, changing it is pure risk.
3. **`ATTRS` has no safety margin**: 10 of the 27 `single_best` hits have `class_hit`, and two of those
   (`i=4`, `i=66`) win by less than 0.51. A taxonomy replacement that does not reproduce those two
   decisions loses them.

Per group: **G1** puts 30 hits (plus 2 `hypothetical`) behind a gate that already caused a measured
`0.324 -> 0.000` regression; **G2** touches 31 hits, 7 within < 1.0 and one (`i=120`, margin -2.003)
that is a re-order win and dies if re-ordering stops; **G3** touches 10; **G5** touches 2 (`set_fusion`)
plus 1 (`set_single`); **G6** touches 30; **G7** touches those same 30 indirectly. Two groups are
protected by a measurement and should not be touched: `promote_owner`/`RAVANA_OWNER_FILTER` (0 gained /
0 lost, fires 1/154) and the set cap (76 -> 76). Both are already off or at default; leaving them
built-and-off is the honest move.

---

## 5. Ranked

1. **First — split feature from coefficient in `answer()` and fit the 16 weights offline.** It is the
   only change whose risk is measurable *before* it goes live: the 31 hits and 36 misses from the
   competition separate offline, and 7 hits sit in the band where coefficients matter. The attach point
   is fixed (`participant_recall.py:2367-2529` -> one `w · f`), the store is an artifact following the
   existing `SaladClassifier` shape, and the signal is the engine's own repair path. **Pre-registered
   falsifier:** the fitted scorer must keep all 7 thin-margin hits and gain at least one of the 15
   thin-margin misses on held-out rows, or the artifact is not shipped and the hand weights stay.
2. **Second — promote the recall routes into the router that already exists.** It converts the ladder
   from "a human wrote which word means which route" to "a fitted centroid decides, regex as backstop"
   — the property the user is asking for, obtained by *wiring* rather than modelling. Second, not first,
   because 30 hits sit behind that gate and the router must reproduce the regex on those 42 rows before
   promotion.
3. **Third — induce the attribute classes `match_class` reads from `ATTRS`.** Smallest blast radius
   (10 hits), largest authoring surface (234 literals) — the one where "induce instead of author" is
   least contestable. Grow it from the record triples the index already holds, per occurrence.
4. **Leave alone, with the reason recorded:** `FLOOR` and the unnamed `max(FLOOR, 4.0)` (measured zero
   effect); `promote_owner`/`RAVANA_OWNER_FILTER` and `RAVANA_SET_CAP` (both measured null); the
   hippocampal `[:5]`/decay/consolidation constants (no trace evidence; 30 hits flow through the
   buffer); the closed-class tables `_SINGULAR_S`, `_IRREG_PLURAL`, `_MN`, `STOP`; the three formatting
   helpers. Replacing any of these is activity without a measurement.

**What would make this audit wrong.** If the repair/correction signal fires too rarely to fit 16
coefficients, G2 reduces to an offline fit on one benchmark — a different and weaker claim. That count
has *not* been made. It is the first thing G2 should measure: instrument `_handle_repair_turn` and
`_detect_and_handle_correction` over the 154 rows and report the number of usable labels before
building anything. Until that number exists, G2 is a plan, not a result.

---

## 6. What was read, and what was not

- **Read in full:** `ParticipantRecall.answer()`, `_resolve_owner`, `match_class`, `BM25`,
  `promote_owner`, `_is_set_valued_question`, `_question_answer_type`, `_question_asks_purpose`,
  `_has_purpose_answer`, `ATTRS`, the ten class attributes; all of `core/hippocampal_buffer.py`; the
  ranking block of `_answer_temporal_recall` (`engine_reasoning.py:1656-2062`).
- **Read in regions:** `engine.py` (`10851-10913`, `12295-12360`, `12540-12630`, `13475-13506`,
  `380-405`, `1440`, `13515-13523`); `intent_router.py:286-310,472-556`;
  `salad_classifier.py:232-330`.
- **Grepped only:** `engine_memory.py`, `response_gen.py`, `calibration.py`, `relevance_store.py`,
  `synaptic_dynamics.py`.
- **A second, unused selection stack.** `RecallRanker` (`recall_ranker.py`) is instantiated only by
  `tests/test_mrs_capability.py`, and it carries its own hardcoded `_QUERY_TYPE_WEIGHTS` (`:60-67`)
  plus the repo's only "learned threshold" object, `RelevanceThreshold`
  (`relevance_store.py:122-140`). It is not on this path. Worth recording because two parallel rankers
  with different hand weights is exactly how a future session fixes the wrong one.
- **Not read at all:** `brain_regions.py`, `engine_generation.py`, the language/graph packages — 0 hits
  in this trace.
