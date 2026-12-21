# GAP MAP — why `ParticipantRecall.answer()` misses on the LoCoMo trace

Scope: mechanical mapping only (no implementation). Every claim carries `file:line`.

**Path note.** The brief gives `ravana/src/ravana/chat/...`; the package actually lives one level
deeper, at `ravana/ravana/src/ravana/chat/...` from the repo root. All paths below are repo-relative
and correct: `participant_recall.py`, `engine.py`, `engine_reasoning.py` = `ravana/src/ravana/chat/*`.

**Trace of record.** `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl`, 154 rows
(`summary.json`: `n=154, exact=0.4935, f1=0.331`). Strategy split (computed from `cases.jsonl`):
`participant_recall` 109, `temporal_recall` 39, `memory_recall` 4, `internal_knowledge` 2.
Hits (`exact==1.0`): 76 = **46 participant_recall + 30 temporal_recall**; `memory_recall` and
`internal_knowledge` contribute 0.

**What the trace does NOT contain:** the identity of the retrieved evidence turn, the resolved
`owner`, the winning record, or the caption. Fields are exactly
`i, case_id, category, question, gold, response, exact, f1, shape, strategy, latency_s, sessions,
turns_ingested, recall` (verified over all 154 rows); `recall` is `null` everywhere. Therefore
"retrieved a different non-gold turn" vs "retrieved nothing" vs "retrieved gold but paraphrased"
(the CONTEXT's 19/9/8 cat-4 split) **cannot be re-derived from this trace** — those numbers are
inputs to this document, not outputs of it. Everything below that is derived from the trace is
labelled *derived*; everything read from code is labelled with its line.

Also note: the `shape` classifier in the harness labels **all 46** participant_recall hits `OTHER`
(`summary.json` `shapes: {OTHER:150, ECHO_OF_USER_TURN:1, PARTIAL_GROUND:3}`), so the CONTEXT's
"19 of 76 hits are near-verbatim echoes" is *not* the `shape` field. My own measure on the 46 pr
hits: **39/46 responses contain the gold string contiguously** (gold ⊂ response), **11/46 are
contained in the gold** (response ⊂ gold). *derived*

---

## 1. Call graph of `ParticipantRecall.answer()` (`participant_recall.py:2073`)

Entry gates first (these run *before* any branch), then branches in execution order. "Uncond." =
returns without consulting anything below it; every uncond. return is a hook-blocker for later
stages (see §4).

### 1.0 Entry gates

| # | line | condition | on true |
|---|---|---|---|
| G0 | 2074 | `not self.records` | return `None` |
| G1 | 2077 | `owner = self._resolve_owner(low)` (`1557-1603`) | may be `""` |
| G2 | 2078 | `klass = match_class(question)` (`364-369`, taxonomy `44-87`) | first ATTRS key hit in dict order |
| G3 | 2082-2087 | `_names` = speakers + unique-prefixes | feeds `q` filtering |
| G4 | 2105-2106 | `q = stems(toks(question) - _names - excluded)` | exclusion regex `2100-2104` |
| G5 | 2108-2127 | class-cue removal; category-only collapse (`q=[]`) | |
| G6 | **2128-2129** | `not q and not klass` | return `None` |
| G7 | 2138-2155 | pool = own turns + other-speaker turns that mention owner (`2141-2144`); **unnamed fallback** needs `len(q)>=2` (`2149`) | `not pool` → `None` (2154) |
| G8 | 2160-2165 | `_query_date_constraints` (`229-266`) | filters pool **only** if an explicit month/year/day is in the question |
| G9 | 2481-2484 | `best_s < _floor` (`FLOOR`=2.0, or `max(FLOOR,4.0)` when no owner, 2482) | return `None` |

### 1.1 Branches, in execution order (all are unconditional returns unless noted)

| # | line | branch | fires when |
|---|---|---|---|
| B1 | 2088-2090 | **polar verification** `_verify_polar` (`1942-2071`) | question begins `did/does/do/is/are/was/were/has/have/had/can` (`_POLAR_AUX` 1894) and a single-loop search finds self-attribution → `"Yes"` (2054) / `"No"` (2052, 2067, 2070) |
| B2 | 2091-2093 | **recommended-title** `_recommended_title_answer` (`1897-1940`) | question has read/watch/try/listen/visit verb (`1911-1913`) **and** `X's suggestion|recommendation` or `suggested|recommended by X` (`1915-1918`) and the giver has a turn containing `recommend*|suggest*` **and** a quoted span (`1931-1936`) |
| B3 | 2094-2096 | **joint shared object** `_joint_shared_answer` (`1673-1729`) | `both|together` (`1681`) + ≥2 named speakers (`1683-1686`) + `both/together <paint|draw|make|create|take|photograph>` (`1687-1690`) + a shared caption subject (`1711-1718`) |
| B4 | 2447-2448 | **recency pick** `_recency_pick` (`1731-1789`) — reorders, does not return | `recently|lately|latest|newest|most recent` present (`1741-1743`) **and** no explicit month/year (`1744-1747`) |
| B5 | 2456-2477 | **present-tense self-description recency** — reorders | `_present_desc` (`2204-2206`: `how do/does ... describe/see/feel/think/...`) and no time anchor (`2456-2459`) |
| B6 | 2491-2519 | **joint self-description pair** | `_present_desc` **and** ≥2 named speakers **and** an adjacent turn by the other named speaker (`2501-2509`) → joined pair text (`2514-2519`) |
| B7 | 2520-2523 | **elaboration answer** `_elaboration_answer` (`1791-1836`) | owner set, `pred_forms` non-empty, and **a following turn** by the same speaker after a listener backchannel, containing an anaphor and the predicate (`1806-1834`) — *this returns a different record than `best`* |
| B8 | 2526-2529 | **possessive-appositive bridge** | `klass=="location"` or question starts `where`, **and** `best["text"]` matches `\bmy <key>\b` for a key harvested at ingest (`1625-1632`) → returns the appositive **value** |
| B9 | 2652-2654 | **caption surrogate** `_caption_answer` (`834-874`) | `best["caption"]` non-empty **and** (`says/reads/...` + `_CAPTION_QUOTE` → 851-855) **or** (`_VISUAL_DEICTIC` in `best["text"]` + question starts `what|which|who|how many|what kind` → 857-873, returns `cap` at 873) |
| B10 | 2655-2678 | **set-valued fusion** | `_is_set_valued_question` (`1115-1171`) **and** `len(scored)>1`; members must be `>= max(FLOOR, 0.55*best_s)` (2657), at most 3 (2661), clause-Jaccard ≤0.60 (2670); joins `"; "` (2676) |
| B11 | 2679-2682 | **default single clause** | always (fallthrough): `_focus_clause(best)` (`2540-2646`) then optional `_recenter_first_person` (`745-802`) when third-person (`2181-2183`) |

Nested inside B11, `_focus_clause` has its own 6 sub-branches: pronominal-object resolution
(2552-2555 → `_resolve_pronominal_object` 1838-1885), activity-script join (2558-2562), quoted-title
canonicalisation (2594-2599 → `_canonical_title_answer` 1077-1088), "no clause shares vocabulary"
whole-record dump (2602-2608), backward pronoun antecedent (2614-2620), wh-head + next-clause
elaboration (2629-2642).

### 1.2 Which branch produced each of the six measured failure modes

| mode | producing branch (file:line) | what decides it |
|---|---|---|
| **(1) one-off adjacent-turn pick** — a topically adjacent, non-gold turn wins | **B11 → `_focus_clause(best)` at 2679-2682**, with `best = scored[0]` at 2481 chosen by the scoring loop `2264-2443`. `_elaboration_answer` (B7, 2520-2523) also *deliberately* substitutes the next turn | The context bridge at `2390-2412` and `QUD_REPLY_BOOST` at `2412-2425` reward *any* declarative turn that follows a question and shares context stems; the only penalty for a wrong-speaker interrogative turn is `s *= 0.25` (2436-2442). Nothing subtracts for "this turn is a reaction, not an answer" — `ack_shaped` filtering happens only at pool construction (2139, 2142, 2151-2152) and is a *boolean* ack test (`214-221`), so a short non-ack reaction ("They're tough kids.") stays in the pool |
| **(2) wrong-session topical pick** | same branch (B11 / 2481) | Session is a *tiebreaker* only: `_query_date_constraints` (2160-2165) is `None` unless the question names a month/year/day (`229-266`), and `_recency_pick` (B4) fires only on `recently/lately/latest/newest` (1741-1743). `session` is stored (`1649`) and used **only** inside `_recency_pick` (1770-1774) and the `_present_desc` recency (2472-2474) — there is no "prefer the session nearest the ask" term anywhere in the 2264-2443 loop |
| **(3) single-item answer to a set-valued question** | **B11 (2679-2682)** when B10 does not fire; **B10 (2655-2678)** when it fires but with the wrong members | B10 needs `_is_set_valued_question` true — the detector (`1115-1171`) misses WH + plural head with a modifier beyond 2 words (regex `1136-1138`), and misses any `how` question by construction (`1130-1131`); and it needs `best_s >= FLOOR` to survive G9 (`2483`) *before* enumeration; and B9 (caption, 2652) returns **above** B10 and swallows set questions whose best record has a caption |
| **(4) reason/why fallthrough to the "don't know why" formula** | **NOT in `answer()`.** `engine.py:10888-10889` returns `None` for `^(will|why)` before the index is ever consulted; the reply is then built at `engine.py:11359-11364` (`_lead = "don't know why that happens to {s_obj}"`) and assembled at `engine.py:11403-11404` | A single `re.match` on the question's first token. Verified: the three `why` questions in the trace (`i=87,115,122`, all cat-4) have `strategy="memory_recall"` and responses beginning `"don't know why that happens to ..."` *derived* |
| **(5) partner-opinion replaced by the speaker's own frame** | **G1+G7**: `_resolve_owner` (`2077` → `1557-1603`) then pool construction `2138-2145`, plus `HEARSAY_WEIGHT` at `2289` | Owner is resolved grammatically, not semantically: after an auxiliary, a mention at distance 1 scores 3.0 while a possessive mention at distance ≥4 scores 1.0 (`1594-1600`). For "What does Melanie think about Caroline's decision to adopt?" that yields owner=`melanie`, so Caroline's turn about Melanie is admitted only through the `others` branch (`2141-2144`, requires owner in `tk`) and then multiplied by 0.7 (`2289`). The queried *holder of the opinion* is never distinguished from the queried *topic* |
| **(6) caption surrogate emitted as an answer** | **B9 (2652-2654)** → `_caption_answer` returns `cap` at `873` | `_VISUAL_DEICTIC` (`825-829`) matches the winner's *text* (e.g. "take a look"), and any `what/which/who/how many` question then receives the caption content itself. Nothing checks that the caption is an answer to the *question* — only the `_wh_det` guard at `863-871` (WH head must appear in `cap {text}`) |

*Derived counts from the trace* (response-shape classification, exact predicates given):

- mode 6 (caption text as answer): **11 rows**, 5 hits (`i=37,110,111,112,140`) and 6 misses
  (`i=43,48,51,52,99,134`). Caption *text* is identifiable in the response because it is a bare
  descriptive NP ("a painting of a sunset with a pink sky", "a sign with a picture of a guinea pig")
  or a lowercase quoted caption payload ("trans lives matter"). Note `i=48` is a **set-valued**
  question ("What types of pottery…", gold `bowls, cup`) answered by a caption — a direct instance
  of B9 pre-empting B10.
- mode 4: **3 rows**, 0 hits, all `strategy=memory_recall`.
- mode 3: **19 of the 21 cat-1 misses** are questions whose WH-NP is plural/set-valued. Of those 19,
  **10 emitted several members** (the `"; "` join of B10 fired — right shape, wrong members:
  `i=15,18,19,23,34,38,56,60,65,78`) and **9 emitted exactly one member**
  (`i=24,32,39,47,48,51,52,61,70`). The 2 remaining cat-1 misses are single-valued
  (`i=13` career path, `i=43` kind of art).
- modes 1 and 2: **not separable from this trace** (no evidence-turn field, §"What the trace does
  NOT contain"). The CONTEXT split (19/9/8 of 36 cat-4) stands as given. What the trace does show:
  36 cat-4 misses are single-clause record echoes (`derived`), i.e. they are not synthetic
  failures — they are *selection* failures inside the 2264-2443 loop, which is where both mode 1 and
  mode 2 live.
- mode 5: 2 rows visible in the trace (`i=69`, `i=89`), plus the 7 wrong-direction
  hypothetical rows (`i=14,22,30,46,59,77,81`) which are a different branch (B-`simulate`, see §5).

---

## 2. The hand-tuned constants — and whether any measurement justified them

### 2.1 The ten named class attributes (`1536-1545`)

| constant | value | line defined | used at | does what | measurement in repo justifying the value? |
|---|---|---|---|---|---|
| `FLOOR` | 2.0 | 1536 | 2482, 2657 | minimum BM25(+boosts) to answer at all; `max(FLOOR, 4.0)` when no owner named | **No.** Only env override `RAVANA_PARTICIPANT_RECALL_FLOOR` (1536). No test sets it (grep over `tests/` for `FLOOR`/`RAVANA_PARTICIPANT_RECALL`: 0 hits). No doc records a sweep |
| `CTX_IDF_W` | 0.4 | 1537 | 2405 | weight of IDF-summed context-bridge mass for an anaphoric reply under QUD | **No committed result.** `scratch/grid_ctx.py:16`, `scratch/grid_params.py:32` (sweeps 0.2/0.6/0.8), `scratch/grid_qud.py:45` set it — sweep harnesses that print to stdout; no JSON/log artifact, no doc table |
| `PRED_BOOST` | 2.5 | 1538 | 2334 | add to a record whose content words match the question's predicate forms | **No result.** Described `docs/RESEARCH_DISCOURSE_RECALL_20261220.md:127`; falsifier pre-registered at `:264-267` (never run — §3 of that doc is a list of falsifiers with no numbers); `scratch/abl.py:18` ablates it on 10 hand-picked indices with no saved output |
| `TYPE_BOOST` | 4.0 | 1539 | 2340, 2342 | answer-type congruence: proper name for `who`, quoted title for title-expecting `what` | **No result.** `docs/RESEARCH_DISCOURSE_RECALL_20261220.md:133-148`; falsifier `:268-270` unrun; `scratch/abl.py:18` |
| `FOCUS_HEAD_BOOST` | 4.0 | 1540 | 2345 | WH-determiner restrictor (`what **setback** did…`) present in the record | **No.** Not mentioned in any doc; no test; no sweep |
| `ECHO_BOOST` | 1.5 | 1541 | 2362 | reply to a ≤6-stem question that shares a stem | **No result.** Doc `:169-173`; falsifier `:274-277` unrun; `scratch/abl.py:18` |
| `QUD_REF_BOOST` | 0.5 | 1542 | 2358 | `0.5 * min(|q_ctx ∩ prev_tk|, 5)` | **No result.** Doc `:164-168`; falsifier `:274-277` unrun |
| `QUD_REPLY_BOOST` | 3.0 | 1543 | 2425 | any declarative turn right after a question that is topically linked | **No.** Not described in any doc; no test |
| `HEARSAY_WEIGHT` | 0.7 | 1544 | 2289 | multiply other-speaker turns (about the owner) | **No.** Mentioned only as a description at `docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md:207` |
| `PURPOSE_BOOST` | 5.0 | 1545 | 2347 | record with a purpose construction wins a purpose question | **No result.** Doc `:149-155`; falsifier `:268-273` unrun |

### 2.2 The ~20 inline literals (same competition, no name, no test)

| value | line | role |
|---|---|---|
| `0.45` | 2280 | weight of the expanded-query BM25 term (`q_exp`) |
| `8.0` / `0.5` | 2283 / 2285 | quoted-phrase binding bonus / penalty (**16× ratio, unexamined**) |
| `5.0` | 2287 | habitual-adverb bonus on a habitual question |
| `3.0`, `4.0 + 0.5·n` | 2292, 2311 | category-only class membership; self-attributed identity |
| `0.35` | 2319 | class membership as tie-breaker — the one literal with an in-code measurement note (2315-2318: *"unmeasured category membership (+1.5) let a generic clause beat a reply…"*) |
| `2.5` | 2323 | situation-model triple match |
| `4.0` | 2371 | QUD predicate reprise with a quoted title |
| `0.55`, `2.5` | 2380, 2389 | neighbour-context mass; joint adjacency-pair coverage |
| `0.35`, `0.7`, `0.25`, `0.4` | 2407, 2409, 2409, 2411 | context-bridge variants (anaphor / QUD / non-QUD / anaphor+direct) |
| `2.5` | 2429 | asked verb is the clause's head verb |
| `0.25` | 2442 | wrong-speaker interrogative-turn penalty |
| `0.45` | 2470 | "well above floor" gate for the `_present_desc` recency |
| `0.45`, `1.2`, `-4.0` | 2581, 2584, 2586 | clause focus: expansion weight, class-member bonus, ack penalty |
| `0.55`, `3`, `0.60` | 2657, 2661, 2670 | set path: member bar, member cap, dedupe Jaccard |
| `0.3`/`1.5`, `0.5`/`2.0` | 2766, 2800 | `_min_opt`, `_min_yn` in `simulate_hypothetical` |

### 2.3 Finding

**No measurement in this repository justifies any of the ten named values or any of the ~20 inline
literals.**

- The only document that claims otherwise is `docs/RESEARCH_DISCOURSE_RECALL_20261220.md:193`
  (*"All numeric weights are free parameters fitted only by the ablation protocol below"*). The
  "protocol below" (`:252-285`) is a list of **pre-registered falsifiers**; no arm, count, delta or
  CI is reported anywhere in the document. The claim is unsupported by its own §3.
- `docs/BRAIN_SET_RETRIEVAL.md:52-59` states the situation plainly and is itself the finding:
  *"a pile of constants, ten named plus ~20 inline literals … These are relative weights inside one
  competition; they cannot express 'there are four members of this set'."*
- `docs/PARTICIPANT_RECALL.md:214-247` reports *measured* structure ablations, but those vary
  **structure** (slot table, set fusion, semantic terms), not these weights; the only measured
  weight sweep in the repo is `:306-334`, for GloVe/PPMI semantic terms and type-equality — all flat.
- No test asserts a constant's value or an ablation equivalence: `tests/unit/test_participant_recall.py`,
  `test_discourse_recall_20261220.py`, `test_brain_memory_reasoning_2026.py`,
  `test_event_grounded_recall_20261220.py`, `test_aspect_and_surface_recall.py`,
  `test_co_construction_and_speaker_binding.py` reference `ParticipantRecall` behaviourally only
  (grep for the ten names in `tests/`: 0 hits).

Caveat for implementers reading the design docs: `docs/BRAIN_SET_RETRIEVAL.md` cites line numbers
that are ~2-28 lines stale relative to the current file (it puts the final return at `2707-2710`;
it is actually `2679-2682`; the triple match at `2321` is `2323`; class bonus/ack penalty at
`2581/2583` are `2584/2586`). Trust `participant_recall.py` itself.

---

## 3. Exactly what data exists at ingest time, and what is thrown away

### 3.1 The call

`engine.py:10815-10816`:

```
self._participant_recall_index().add_turn(spk, body, date=_ds, caption=_cap, session=_sess)
```

built in `_participant_add_turn` (`engine.py:10799-10816`):

| arg | source | form |
|---|---|---|
| `spk` | `engine.py:10827` `m.group(1).lower()` — from the `^([A-Z][a-z]{1,20}):` match at `10824` | **lowercased**; original casing lost |
| `body` | `engine.py:10833` `m.group(2).strip()` | verbatim *except* the `[image: …]` marker removed at `10951-10957`; transcript lines are exempt from the anaphora rewriter (`engine.py:10155-10156`), so no other mutation |
| `date` | `engine.py:10806-10812` `_current_session_date.strftime("%d %B, %Y")` (set at `12925`) | **string** (`"07 May 2023"`), not a date object |
| `session` | `engine.py:10814` `_current_session_num` (parsed at `12920`) | int, 0 if unset |
| `caption` | `engine.py:10813` `_pending_turn_caption` (set at `10955` from the `[image: …]` prefix) | raw alt text |

Caller: `_ingest_participant_turn` (`engine.py:10818-10840`) invoked from the `process_turn` wrapper
at `engine.py:10999`, i.e. before the ~66 early returns — but **inside** `if not _compound_sub:`
(`10963`), so compound sub-questions are never ingested (`10934-10940` documents why).

### 3.2 What the record stores — `participant_recall.py:1648-1659`

`owner, text, session, date, caption, cap_tk, nbr_tk, tk, ack, words, question, triples, ctx_tk,
ctx_qud, prev_question, prev_tk, ctx_texts`. Plus one write-ahead mutation: the *following* turn's
tokens are appended to the *previous* record's `nbr_tk` (`1646-1647`), so a record is still being
written after it is "complete".

Derived, not stored: `cap = _caption_content(caption)` strips only the `a photo of` frame
(`813-822`); `triples` come from `extract_deictic_triples` (`372-441` — five regex patterns:
possessive sub-entity, first-person copula→`identity`, `moved from`→`location`,
`looking into/researching`→`employment`, `love/like/enjoy`→`activity`, `camping at`→`location`);
`ctx_tk` is the previous **two** turns' stems (`1617`); `ctx_qud` is a bool (`1618`).

### 3.3 What is thrown away, per target structure

**(a) An `(owner, attribute, value)` slot table.**
The only attribute structure is `entity_attrs: Dict[str, Dict[str, str]]` (`1555`), populated by a
single possessive-appositive regex (`1625-1632`) and **overwriting on the second value**
(`1632`: `self.entity_attrs.setdefault(spk, {})[k] = …`). It sees only `my <NP>, <Proper>` strings.
Thrown away at ingest:

- `triples` are stored (`1655`) but are **not** a slot table: the relation is a *surface verb*
  (`"love"`, `"is"`) or one of 4 hand-assigned labels, and the value is never atomized on `and`
  (`394-395` yields `("melanie's kids", "love", "dinosaurs and nature")` — one string, two values).
- The engine **already computes** a `(pred, obj, sent)` triple per sentence with the real parser
  (`engine.py:10784-10793`, `self._person_facts[spk].append((pred, obj, sent))`) and never passes it
  to `add_turn`. This is the cheapest available slot source and it is discarded at the seam.
- `date` arrives as a formatted string (`10810`), so no temporal normalization of the value is possible.

**(b) Set-valued enumeration.**
Nothing at ingest records *multiplicity*: `words` is a flat token bag (`1652-1653`), `tk` a stem list
(`1651`), and there is no occurrence-set keyed by `(owner, attribute)`. A second `I've been swimming`
turn creates a second *record*, not a second *member*. The only merge mechanism is the query-time
`"; "` join of clause texts (`2675-2678`), which is created fresh on every query.

**(c) A reason/goal slot.**
No causal field exists. `_has_purpose_answer` (`1103-1112`) is a *query-time* pattern on the winning
record's text (`for <V-ing>`, `to <verb>`), so a reason exists only as substring form, never as a
link from an event to its motive. Nothing at ingest marks `because` / `so that` / `so I could` /
`to <verb>` as a reason clause with its trigger.

**(d) Provenance / source tagging.**
Stored: `owner` (lowercased string), `session` (int), `date` (string), `question` (bool,
`_is_pure_question` 325-336), `caption` (string), `ack` (bool, `214-221`). Not stored: any record id
→ a returned span cannot be traced back to a turn; `said_by` separate from `owner` (they are the
same field, so an other-speaker turn *about* the owner is indistinguishable from hearsay once
retrieved); an `absolute_date` object; whether the text came from speech vs caption vs an
interrogative turn beyond the `question` bool. Contrast the parallel store, which keeps all of it:
`engine.py:3716-3730` stores `session_date`, `absolute_date`, `said_by`, `engram_id`,
`event_frames`, `context_entity`.

**Also thrown away (and it blocks QUD-conditioned slots):** the preceding question's **text**. At
`1661` the rolling context stores `(cur_tk, "?" in text)` — stems plus a bool. `prev_question` is a
bool (`1619`, `1657`); `prev_tk` are stems (`1620`). So the `(question, reply)` pair that a
QUD-driven slot extractor would need cannot be reconstructed after the fact.

---

## 4. Insertion-point map

Six stages. For each: exact attach point, position relative to the existing dispatch, and every gate
that can stop it from ever running. "Above/below dispatch" means relative to
`engine.py:12272-12279` (the `_process_turn_impl` participant_recall block).

### 4.0 The gates every new stage inherits (read this first)

Any stage that lives inside `answer()` inherits **all** of these, in this order. A stage that
returns unconditionally above another stage is exactly the failure the repo has documented twice
(`engine.py:10874-10881` describes a hook that intercepted 35/37 temporal questions and cost cat-2
0.324 → 0.000; `engine.py:10858-10866` describes an answer hook that *deleted* ingest turns).

| gate | line | blocks |
|---|---|---|
| env `RAVANA_PARTICIPANT_RECALL != "1"` | `engine.py:12272` | everything, silently (default `"1"`, `12272`) |
| `Name:`-prefixed turn | `engine.py:10867-10868` | ingest turns (returns `None`) |
| `< 3` words | `engine.py:10869-10870` | short questions |
| not `?`-final and not a WH/aux start | `engine.py:10871-10873` | imperatives, fragments |
| temporal shape (`when/what date/which year/how many/how long/…`) | `engine.py:10882-10885` | **all cat-2** — by design; `temporal_recall` owns it |
| `would/should/could/is it likely` | `engine.py:10886-10887` | routes to `simulate_hypothetical`, never to `answer()` |
| `^will|^why` | `engine.py:10888-10889` | **all reason questions** (mode 4) |
| `not self.records` | `participant_recall.py:2074` | empty index |
| `not q and not klass` after class-cue removal | `participant_recall.py:2128-2129` | category-only questions that lost every term |
| unnamed participant + `len(q) < 2` | `participant_recall.py:2149` | unnamed questions |
| `best_s < FLOOR` (4.0 if unnamed) | `participant_recall.py:2482-2484` | **before** B9/B10/B11 |
| a `except Exception: pass` around the whole route | `engine.py:12278-12279` | any exception is silent, not logged |

Additional ingest-side gates that starve the index (all silent):

- speaker regex `^\s*([A-Z][a-z]{1,20}):\s+(.+)$` (`engine.py:10824`) — one capitalised word, ≤20
  chars, no apostrophe/digit; `Melanie's mom:` or `Dr. Smith:` never enter.
- blacklist `{user, assistant, system, context, question, options, note, session}` (`engine.py:10828-10832`).
- `_compound_sub` (`engine.py:10963`) — sub-questions of a compound query are not ingested.
- `_participant_turn_recorded` (`engine.py:10748-10753`, reset `10959`) — if a direct caller already
  added the turn, the wrapper's ingest is skipped.
- `if not spk or not text: return` (`participant_recall.py:1609-1610`).

### 4.1 Slot-table builder at ingest

**Attach:** inside `add_turn`, after the record append (`participant_recall.py:1659`) and before the
rolling-context updates (`1660-1667`), so `triples` and `cap` are already computed.
Feed it from two sources: the existing `triples` (`1655`) **and** the parser triples the engine
already holds (`engine.py:10792-10793`) — the latter requires passing them through
`_participant_add_turn` (`engine.py:10799-10816`) into `add_turn`'s signature (`1606-1607`), an
**API change**, not just an internal one.
**Position:** ingest side — above/below dispatch is irrelevant; what matters is that it runs *before*
`answer()`. It does, because ingest happens at `engine.py:10999`.
**Gates that can stop it:** the four ingest-side gates in §4.0 (regex `10824`, blacklist `10828`,
`_compound_sub` `10963`, dedupe flag `10748`), plus `1609-1610`.
**Blocker to design around:** `entity_attrs` is single-valued by type (`1555`, `1632`); a set-valued
slot table must *not* reuse that dict.

### 4.2 Attribute-typed query decomposition

**Attach:** inside `answer()`, after `klass` (`2078`) and `owner` (`2077`), **above** the scoring
loop — i.e. between `2137` and `2166`. It must also sit **above** `2128-2129`, or a question whose
content words were all class cues returns `None` before decomposition.
**Relative to existing dispatch:** this is *below* the engine dispatch (it is inside `answer()`), so
it never sees the questions blocked at `engine.py:10882-10889`.
**Gates:** G6 (`2128`), G7 (`2149`), G8 (`2160` — date filter may empty the pool), G9 (`2483` — a
typed query whose evidence scores below `FLOOR` never reaches its consumer).
**Must sit above (else dead):** B1 polar (`2088`) — otherwise a `Did X…` question is answered `Yes`
before decomposition; B2 title (`2091`); B3 joint (`2094`). Decide deliberately: if typed
decomposition is meant to subsume polar/title, it must be placed at `2087`, and the three existing
branches become fallbacks.

### 4.3 Set-enumeration path

**Attach:** replace the body of `2655-2678`; the detector `_is_set_valued_question` (`1115-1171`)
can be kept but must be extended (it rejects every `how` question at `1130-1131`, and its
WH+plural-head regex `1136-1138` allows at most 2 modifier words).
**Gates that will kill it silently, in order of danger:**

1. **G9 (`2483`)** — `return None` on `best_s < FLOOR` fires *before* enumeration. Any set question
   whose best member is weak never enumerates at all.
2. **B9 caption (`2652-2654`)** — returns *above* the set path. Demonstrated in the trace: `i=48`
   ("What types of pottery…") was answered with a caption NP instead of the two pottery values.
3. `len(scored) > 1` (`2656`) — a single-record pool cannot enumerate.
4. `_min_keep = max(FLOOR, 0.55*best_s)` (`2657`) and `len(selected) >= 3` (`2661`) — the member bar
   and the cap; `docs/BRAIN_SET_RETRIEVAL.md:52-59,297-303` calls the 0.55 bar "retrieval-induced
   forgetting by accident".
5. clause-Jaccard dedupe `> 0.60` (`2670`) — drops genuinely distinct members stated in one frame.
6. `"; "` join (`2676`) — one string, members not addressable by the caller.

**Position:** below dispatch; also **below** the floor check, which is the trap.

### 4.4 Reason-clause path

**Attach — two sites, and the first one is outside `answer()`:**
`engine.py:10888-10889`. As long as `^(will|why)` returns `None` there, no reason logic inside
`participant_recall.py` can ever run for a `why` question. Either narrow that regex to `^will` and let
`why` through, or add the reason path to the route that currently answers it (`engine.py:11359-11364`).
For non-`why` reason shapes ("What is X's reason for…", "What motivated X…", "What inspired X…") the
attach point is inside `answer()` at `2188` (next to `purpose_q`) plus a re-rank term in the
`2264-2443` loop and a composer at `2679`.
**Position:** the engine-side gate sits **above** dispatch (`_process_turn_impl` body, `10888`, vs the
dispatch block at `12272`) — it is the outermost gate of all six stages.
**Gates:** `engine.py:10888` (hard block), `engine.py:10882` (overlaps for `how long/how many`),
G9 (`2483`), and `_question_asks_purpose` (`1091-1100`) which is the only existing reason-adjacent
detector and is *not* consulted anywhere except the single boost at `2347`.
**Trace evidence:** `i=107` ("What is Melanie's reason for getting into running?") and `i=116`
("What inspired Caroline's painting…") did reach `answer()` and returned an unrelated span from
B11 — so a reason path placed at `2188` would have run for both.

### 4.5 Speaker / attribution filter

**Attach:** replace the pool construction at `2138-2145` (and the `HEARSAY_WEIGHT` multiply at
`2289`). Two sub-decisions must move: (i) `_resolve_owner` (`1557-1603`) currently decides the
question's *subject* — for opinion questions the subject of the verb is the **holder**, and the topic
NP is the **object**; there is no field distinguishing them. (ii) `others` admits a turn only if the
owner's name literally appears in `tk` (`2144`) — a pronominal "she" in another speaker's turn is
invisible, and the turn is then discounted to 0.7 (`2289`) regardless of whether it is the *only*
evidence.
**Position:** below dispatch.
**Gates:** G1 (`2077` — an empty owner silently switches the whole index to the unnamed fallback with
`FLOOR=4.0`, `2482`), G7 (`2149`), and B1 polar's second loop (`2057-2070`) which independently
scans other-speaker turns and returns `"No"` — a new filter that runs below B1 will not see those.

### 4.6 Composed-answer provenance gate

**Attach:** at the single tail return, `2679-2682`, and at the two synthetic return sites it must
also cover: `2675-2678` (set join) and `2652-2654` (caption). A gate that only guards `2682` leaves
the two synthetic answers unguarded by construction.
**What it needs that is not stored:** a record id on every returned span (§3.3(d)). Without it, the
gate can only check *shape* (does the answer text occur in some record?), not provenance.
**Position:** below dispatch, below the floor.
**Gates:** none of its own — but it sits *below* B1-B10, so it can only validate what they already
returned; three of them (`2088`, `2091`, `2094`) return text that is not from any record
(`"Yes"`, a de-quoted title, `"They both painted sunsets."`), so a provenance gate placed at `2682`
would never see them.

### 4.7 One-line summary of the ordering trap

Six unconditional returns sit above the stages proposed in §4.2-§4.6:
`2088` (polar), `2091` (title), `2094` (joint), `2483` (floor), `2652` (caption), and — outside the
file — `engine.py:10888` (`why`). Any new stage attached below these is dead for the question class
they capture, and the failure is silent because `engine.py:12278-12279` swallows exceptions and the
strategies are only reachable via `_last_strategy` (`engine.py:12276`).

---

## 5. Risk: which of the 76 hits depend on the current heuristics

### 5.1 Split of the 76 hits by producing path

| path | hits | in `answer()`? |
|---|---|---|
| `temporal_recall` (`engine_reasoning.py:1656` `_answer_temporal_recall`) | **30** | **No** — a different route entirely; unaffected by any change to `participant_recall.py` |
| `participant_recall` → `simulate_hypothetical` (`engine.py:10887` → `participant_recall.py:2684`) | **2** (`i=27,64`) | No — never enters `answer()` |
| `participant_recall` → `answer()` | **44** | Yes |

So replacing `answer()` end-to-end risks **44 of 76 = 58%** of all hits, and **44 of 46 = 96%** of the
participant_recall hits. The 30 temporal hits are insulated by `engine.py:10882-10885`.

### 5.2 The 44 `answer()` hits, by branch

*derived* — branch assignment read from the response shape and the branch predicates in §1.1; the
trace carries neither the branch nor the evidence turn, so a handful of assignments are inference and
are marked †.

| branch | lines | hits | i |
|---|---|---|---|
| B1 polar | 2088-2090 | **3** | 101, 152, 153 |
| B2 recommended title | 2091-2093 | **1** | 71 |
| B3 joint shared object | 2094-2096 | **1** | 55 |
| B6 present-desc pair | 2491-2519 | **1** | 142 |
| B7 elaboration (returns a *different* record) | 2520-2523 | **1** | 119 |
| B8 possessive appositive | 2526-2529 | **2** | 11, 92 |
| B9 caption | 2652-2654 | **5** | 37, 110, 111, 112, 140 |
| B10 set fusion | 2655-2678 | **2** | 85, 130 |
| B11 title canonicalisation inside `_focus_clause` | 2594-2599 | **3** | 103, 104, 129 |
| B11 pronominal object resolution | 2552-2555 | **1** | 127 |
| B11 with a ranking-only special boost (`PURPOSE_BOOST`, habitual, `TYPE_BOOST`, `_recency_pick`, `category_only`) | 2347 / 2287 / 2340 / 2447 / 2276-2313 | **7** | 82, 106, 66, 121, 97†, 4, 7 |
| B11 plain (BM25 top-1 + clause focus, no special rule) | 2264-2443 → 2679-2682 | **17** | 3, 91, 93, 94, 96, 98, 102, 109, 114, 117, 118, 120, 123, 125, 126, 131, 139 |

Sum 3+1+1+1+1+2+5+2+3+1+7+17 = **44** ✓

### 5.3 Which hits would survive a plain record retrieval

Two different questions, two different counts:

**(a) Answer text that exists in NO stored turn — lost outright if the branch is removed: 9 of the 44
that pass through `answer()` (20%), or 11 of the 46 participant_recall hits (24%) once the two
`simulate_hypothetical` hits are counted.** These are synthesized strings, so no amount of record
retrieval reproduces them:

- `"Yes"` / `"No"` — 3 (B1). A record retrieval can only return a span.
- `"Likely no — …"` / `"Yes — …"` — 2 (`i=27,64`). Synthesized by `simulate_hypothetical`
  (`2767-2770`, `2813-2815`); not in `answer()` at all.
- `"They both painted sunsets."` — 1 (B3). Template at `1729`.
- caption content — 5 (B9). The caption is stored (`1649`) but is *not* the spoken turn's text; a
  plain turn retrieval cannot emit it. (`i=140` "trans lives matter" is the `_CAPTION_QUOTE` payload,
  `851-855`.)

**(b) Answer text that DOES exist in a record, but the branch chose the record / reshaped the span —
survive only if plain retrieval happens to pick the same record: 11 of 44 (25%).**

- title canonicalisation — 4 (`71`, `103`, `104`, `129`): the record exists and contains the gold, but
  the rule strips the quotation marks (`1077-1088`) and, for `71`, searches the *giver's* turn rather
  than the reader's (`1926-1940`). A plain retrieval of the same record still matches gold.
- possessive appositive — 2 (`11`, `92`): `"Sweden"` is a *value* extracted at ingest (`1625-1632`)
  and returned by B8 (`2526-2529`); the containing turn also contains "Sweden", so a plain retrieval
  of that turn would still hit — but only if that turn is the winner, and B8 exists precisely because
  it was not.
- pronominal object — 1 (`127`): `"a stained glass window"` is synthesized with an article the turn
  does not use (`1882-1884`).
- elaboration — 1 (`119`): returns the *next* record (`1806-1834`), i.e. a different record than `best`.
- set fusion — 2 (`85`, `130`): the join is unnecessary for these two (gold is inside member 1), so
  they survive as single clauses.
- present-desc pair — 1 (`142`): two records concatenated (`2514-2519`); gold is in one.

Recency/reorder cases (`_recency_pick` 2447, `_present_desc` 2472) are counted in (c): they change
*which* record wins, not the answer form.

**(c) Selection-only cases — survive if ranking is preserved, lost if `answer()` is replaced by a
different ranker: 7 (ranking-only boosts) + 17 (plain) = 24 of 44 (55%).**
But note the plain 17 are not "heuristic-free": they are the output of the BM25 + context-bridge +
QUD + hearsay competition at `2264-2443`, whose constants §2 shows are unjustified. A replacement
ranker would lose an unknown subset of these 24 — the trace cannot tell us which, because it has no
evidence-turn field.

### 5.4 What this means for the decision

- **9 of the 44 `answer()` hits (20%) are pure special-case output** and would be lost by any "just
  retrieve the record" replacement. Three of those nine are `Yes`/`No` — trivially recoverable by
  keeping B1 as a post-filter over the new path.
- **35 of the 44 (80%) are record echoes**: the winning text is a stored clause and the current
  heuristics only decided *which* record (11 reshaped / 24 selection-only). Any replacement must
  therefore preserve selection quality on the
  clauses that already work, not just add new stages. `docs/PARTICIPANT_RECALL.md:249-297` is the
  measured warning here: a learned reranker's +15 items vanished under a length control
  (`:251-267`), and minimal-span assembly halved exact (`:269-281`).
- **The 30 temporal hits (39% of 76) are outside the blast radius** and must not be touched by a
  gate change: `engine.py:10882-10885` is what protects them, and `engine.py:10874-10881` records the
  measured cost of breaking it (cat-2 0.324 → 0.000).
- **The 19 set-valued misses (§1.2) are the largest recoverable block**, and 10 of them already emit
  the right *shape* (multi-member `"; "` string) with wrong members. That is a member-selection /
  member-generation problem, not a formatting problem — and `docs/PARTICIPANT_RECALL.md:224-228`
  measured `set-valued fusion` at 7/70 vs 6/70 shipped, i.e. +1 item, so a re-run of that mechanism
  alone should be expected to be flat.

---

## 6. Not determinable from source

- Which specific record each trace answer came from, and hence the per-row 19/9/8 cat-4 split and the
  "retrieved NO gold evidence turn" count for cat-1 (22/24). No turn/record id is in the trace.
- The resolved `owner` per row (no field). Mode-5 instances (`i=69`, `i=89`) are attributed by
  reading the response, not by reading the engine.
- Whether `_HAS_WN` is true in the trace run. It gates `_wordnet_is_title` (`997-1033`), which gates
  `title_q` (`2187`), which gates the title branch of `_focus_clause` (`2594`). If WordNet was
  unavailable and the `_fb()` fallback dict has no `_title` set (`1024-1033`), the three title hits
  (`103`, `104`, `129`) could not have come from that path. The trace does not record it.
- Whether the caption branch or the `_recency_pick` branch produced `i=37` (both are consistent with
  the response text).
- Whether the contrastive "X or Y" branch (`2718-2770`) or the trait-consistency branch (`2772-2815`)
  of `simulate_hypothetical` produced the two hypothetical hits — both prefixes exist
  (`"Likely no — "` at `2814`, `"Yes — "` at `2770` and `2815`).
