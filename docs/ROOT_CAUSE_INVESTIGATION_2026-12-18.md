# Root-cause investigation — 2026-12-18

Companion to [EXTERNAL_MODEL_COMPARISON.md](EXTERNAL_MODEL_COMPARISON.md). That document
says *how far* RAVANA is behind; this one records what was found by running the engine and
reading the code path, on the benchmarks where it is furthest behind.

Method: every probe ran in a fresh `RAVANA_DATA_DIR` (`tempfile.mkdtemp`), driven through
the real harness functions (`scripts/eval_longmem.py`, `scripts/evaluate_ravana.py`,
`scripts/measure_fronts.py`) rather than hand-rolled inputs. No production file was
edited, no gate/threshold/split was changed, and no pytest run shared the store. Probe
scripts and logs live in `scratch/` (gitignored).

Claims marked **[re-verified]** were independently checked against the source in the
final pass; the rest are quoted from the probe logs named beside them.

---

## 1. Where RAVANA is lowest, in priority order

| Rank | Benchmark / front | Score | Reference | Why this rank |
|---|---|---|---|---|
| 1 | **LoCoMo QA (ACL 2024)** | `0.123` (19/154) | gpt-4-turbo `0.516`, human `0.879` | Cat-1 `0/32`, Cat-3 `0/13`. The evidence never reaches the store that recall reads — a structural defect, not a tuning gap. |
| 2 | **LongMemEval (ICLR 2025)** | `0.220` (11/50) | GPT-4o long-context `0.606` | Same read-back defect; capacity is adequate here (19–68 turns/case). |
| 3 | **thinking / reasoning front** | `3.3%`–`5.0%` | no external counterpart | The causal-chain mechanism exists but is unreachable and pre-empted. |
| 4 | **LogiQA (IJCAI 2020)** | `0.123`–`0.185` | RoBERTa `0.353` (2020), GPT-4 `0.723` | The multiple-choice path is dead code; the score is grader artifacts. |
| 5 | **TimeDial** | `0.420` | T5 GEN-IN `0.748` | Partial-credit metric (1.0/0.7/0.0) — re-measure as accuracy before targeting. |

---

## 2. Memory — a split-brain, not a capacity wall

The pre-existing claim in `docs/BENCHMARKS.md` — "retrieval works, generation fails" — is
**refuted as stated**. Retrieval does not work: the fact is not in the store that recall
reads, and when it is forced there the retriever returns an unrelated episode.

### 2.1 Facts are written to a store the answer path never reads (highest impact) **[re-verified]**

Every speaker-prefixed turn hits the transcript fast path and returns before the episode
recorder runs:

```python
# engine.py:12174-12178
if (_tr_m and _tr_m.group(1).lower() not in _TR_MARKERS
        and not user_input.strip().endswith("?")):
    try:
        self._ingest_episodic(user_input)
        self.hippocampal_buffer.advance_turn()
    except Exception:
        pass
    self._last_strategy = "transcript_ingest"
    return "(noted)"          # <- 421 lines before _record_episode(user_input) at :12599
```

So the retrievable transcript (`_retrieve_episodic` reads `self._episodic_transcript`,
`engine_memory.py:1509`) never receives them. Measured over 37 ingested LoCoMo turns
(`scratch/rc_ingest.log:131`): **`episodic-transcript stored 9/37`**, and every one of the
9 is a greeting or a question — all fact-bearing turns are `transcript_ingest`, unrecorded.

The facts do land in `hippocampal_buffer`, but as `predicate="is_about"` with the whole
utterance as object (`engine.py:3368-3376`), and **nothing queries `is_about`**: the only
buffer read asks for `is_a` / `definition` (`brain_regions.py:757-758`) **[re-verified]**.
Dead store, by predicate mismatch.

### 2.2 Both surviving stores are small LRUs

* `HippocampalConfig(max_facts=50, decay_turns=50)` — `engine.py:1606` **[re-verified]**.
  Measured after 61 ingested turns: session-1 facts gone (`'support group': 0`,
  `'pottery': 0`, `'camping': 0`).
* `self._episodic_transcript` capped at 100 records — `engine_memory.py:666-667`
  **[re-verified]**. Synthetic proof: 120 disclosures → `transcript len: 100`,
  `first kept text: my cousin number21 restores antique clocks in pune`,
  `turn 1 retained: False`.

LoCoMo conversation 0 (the one `--limit 1` scores) is **419 turns / 19 sessions** and the
real run ingests 438 utterances, so only the final ~100 transcript records and ~50 buffer
facts survive to question time. LongMemEval is unaffected (19–68 turns, median 24) — which
is why the two benchmarks need different fixes and must not share one explanation.

### 2.3 Where a recall does fire, one shared token picks the sentence **[re-verified]**

```python
# engine_memory.py:3884
if _best_pf and _best_ov >= 1:
    return _best_pf            # the raw utterance, spoken as the answer
```

`_q_toks` (3869-3877) does not stoplist `has/have/had`, so "What career path **has**
Caroline decided to pursue?" matched on *has* and answered with
"The support group **has** made me feel accepted…". Gold evidence was in the store at the
same moment. Failed-reply taxonomy over 154 real harness replies
(`scratch/locomo1_armC_v4.json`):

| mode | n | share |
|---|---|---|
| unrelated fragment + realizer filler ("… curious about traits — what is it?") | 70 | 52% |
| verbatim echo of an ingested turn | 50 | 37% |
| honest uncertainty | 8 | 6% |
| relation-template miss | 4 | 3% |
| named-attribute miss | 3 | 2% |

### 2.4 No entity/attribute index for named participants

`_episodic_index` measured **0 keys** after ingestion: `_mine_episodic_facts`
(`engine_memory.py:683-760`) mines only first-person shapes (`my favorite X is Y`,
`my X's Y is Z`, `my X is Y`, `i love X`), and the speaker-prefixed path returns before
mining slots. Every LoCoMo Cat-1 question names a participant (32/32 name Caroline or
Melanie), so no `(melanie, books)` binding ever exists. This is also why the cue scan in
`_try_memory_query` finds nothing (`engine_memory.py:3480-3490`).

### 2.5 Query grounding turns questions into dictionary lookups

`_ground_query_impl` joins surviving content tokens into one subject
(`engine_generation.py:2429/2473/2489`, `clean_subj = " ".join(words[:3])`), producing
`melanie partake`, `years ago`. `consult_internal` then looks up a *definition* of that
string, which either misses or returns something absurd (`[consult_internal]
subject='years ago' → HIT definition "Ago or AGO may refer to."`). Attribute-shaped
questions are pre-empted even earlier by a static props index (`engine.py:11530-11561`),
which is where `i know the word 'relationship', but not caroline's relationship.` comes
from.

### 2.6 Store-partitioned denial, and a dead guard that raises

Reproduced by direct chat, on a fact the engine demonstrably held:

```
teach  my new car had a gps problem right after its first service
ask    did i say my car issue was the gps or the engine?
A      not that i recall — don't have that stored yet. what was it?     [structured_recall]
```

`_structured_recall` (top guard, `engine.py:11812-11826`) answers from the durable
user-fact store only and emits a denial instead of falling through to the episodic store
that holds the fact. Separately, `engine.py:5491` calls
`self._agent_self_stance_reply(...)`, **which does not exist** (only `_user_stance_reply`,
`engine.py:6673`) — any contrastive self-stance query raises and is swallowed at
`engine.py:11827`: `[structured_recall] guard failed: AttributeError(...)`. Observed live.

### 2.7 Realizer noise on every recall reply

`construction_store.py:64` — `Construction("cur_1", "ask_curiosity", ["curious about",
"$target", "— what is it?"])` — appends a nonsense tail to recall answers, filling
`$target` from the question's own head noun: `you mentioned: "…". curious about issue —
what is it?`. And when many rows share an entity head, the reply joins them all
(`engine.py:4091-4097`): asked one targeted question after 120 same-shaped disclosures, the
answer was 120 clauses, one per disclosure.

### 2.8 What does work (so the failure is attributable)

Episodic accumulation, cue-based retrieval, `USER` vs `SELF` source monitoring, correction
and retirement all fire. A two-event temporal ordering question answered correctly:
`which event did i attend first, X or Y` → `the 'data analysis using python' webinar came
first.` (`exact 1.0`, `f1 0.833`). Storing memories works; **reading them back as answers
does not exist** outside the four mined slots — which is exactly why Cat-4 (structured
slots) scores `5/70` while Cat-1 (`0/32`) and Cat-3 (`0/13`) score zero.

---

## 3. `thinking / reasoning` front — 3/60 = 5.0% (reproduced), causal chain unreachable

Reproduced exactly (3/60), one cold boot per arm, web path disabled as the harness does.
Judge reasons over n=60: `no_causal_marker` 56, `single_clause` 34, `thin_content` 1.
One of the 3 "passes" is a judge false positive (a definition containing "makes"), so
**real mechanistic passes are 2/60 = 3.3%**.

Where the turns ended: **17 answered by a stored definition** via
`_compete_epistemic_routes` → `_consult_internal_knowledge` *before* generation runs
(`prefrontal_workspace.py:1245` → `engine.py:12572`, definition offered `11476`, returned
`12573-12582`); 4 pre-generation uncertainty; 9 reached generation but the parsed predicate
has no graph node; 25 had a node with no assertable 2-hop chain; 5 had one (2 answered, 3
rejected at anchor/grade).

The chain builder (`response_gen.py:10097-10304`, `_why_how_causal_chain`) is seeded on the
predicate verb and returns `None` when the verb has no node — **[re-verified]**:

```python
# response_gen.py:10181-10184
if not _verb_ids:
    # The event is unknown here; do not silently answer about the subject instead.
    return None
...
# response_gen.py:10196-10207  <- subject seeding, UNREACHABLE
if not _verb_ids:
    for _n in (_ck.get(ctx.subject) or []):
```

The subject-seeding block can never execute. Graph state: 1,929 nodes / 28,569 edges /
1,413 causal, but only **97 provenance-trusted (6.9%)**; 37/60 probe subjects have no
causal in-edge, 20/60 no node at all, 21/60 parse a noun as the predicate.

Direct proof that the surface is not the problem: with an injected trusted chain
(`solar heating → pressure differences → wind`, adequacy 1.00) in the graph, the real
`_why_how_causal_chain` still returns `None` for "why does the wind blow", because `blow`
has no node.

Three candidate fixes were tried and **individually refuted**: `min_steps` 2→1 → 1/60
(junk chains); subject-anchor + revived dead branch → 1/60; +10 hand-injected trusted
chains → 1/60 (the definition still won the routing). So this front is **ordered wrong
first** (definition answers before the chain is consulted) and **seeded wrong second**
(verb-only seed, dead subject branch).

Falsifier for the ranked hypothesis: route why/how past the definition competitor and
revive the subject seed → expect 15–25%; **≤5% falsifies it** and leaves trusted causal
acquisition as the only lever.

---

## 4. LogiQA — the score is grader artifacts; the MCQ path is dead code

Measured on 60 real items: **0.123** (6×1.0 + 2×0.7) — and the same first-20 subset gives
0.235 vs the committed 0.185, so 0.185 is noise (95% CI at n=60: `[0.05, 0.21]`). This
slice's gold skew is D=27/B=15/A=9/C=9, i.e. "always D" scores 0.45 and "always A" 0.15.

**Zero replies select an option.** Taxonomy (n=60): deflect-back 13, prompt-echo hedge 19
("i know the word 'number', but not …"), content fragment 11, web fetch 8, code-learning
misroute 4, ack template 2, harm-gate refusal 1, letter-starting 1.

The credit audit matters more than the score: all 6 full credits are artifacts — 2 from
`r.startswith(expected_label)` and 4 from the gold option's *text* appearing inside a
prompt echo; both 0.7s come from a standalone `" a "` in prose
(`scripts/evaluate_ravana.py:258-271`, **[re-verified]**). Strict letter-only grading gives
0.000.

Mechanism: a 4-option path exists (`select_option` `engine.py:7994`, `plausibility_choice`
`engine.py:8066`, `fact_reasoning.py:190-220`) but is unreachable — `process_turn` reaches
it only through `_try_fact_reasoning`, gated by `_is_autobiographical_recall_query`
(`engine.py:12460-12466`, **[re-verified]**), which measured **False for 60/60** items
because it is a user-disclosure detector; and even open it returns None on an empty
hippocampal buffer (`engine.py:7968`), measured 0 facts for 60/60 (LogiQA cases carry no
primer).

Intervention (gate opened for `options:` input, nothing else changed, n=20): **0.285**, with
**8/20 replies emitting a verbatim option** vs **0/60** shipped
(`scratch/logiqa_intervention.jsonl`, reproduced in the final pass: mean 0.285). RAVANA
currently scores *below its own dead fallback* (plausibility_choice 0.250, longest-option
0.300 on the same 60 items).

---

## 5. Verification ledger

| Claim | How it was checked |
|---|---|
| transcript fast path returns before `_record_episode` | read `engine.py:12174-12178` and the `_record_episode` call sites (11917, 12599, 13097) |
| 9/37 turns stored, none fact-bearing | `scratch/rc_ingest.log:131-150` |
| buffer is 50 facts / 50 turns | `engine.py:1606` |
| buffer read asks only `is_a`/`definition` | `brain_regions.py:757-758` |
| one-token echo | `engine_memory.py:3869-3884` |
| transcript cap 100 | `engine_memory.py:666-667` + 120-turn synthetic probe |
| subject-seeding dead code | `response_gen.py:10181-10184` vs `10196-10207` |
| LogiQA MCQ gate | `engine.py:12460-12466` |
| grader leniency | `scripts/evaluate_ravana.py:258-271` |
| LogiQA n=60 mean 0.123 / intervention 0.285 | recomputed from `scratch/logiqa_probe_base.jsonl`, `scratch/logiqa_intervention.jsonl` |
| thinking front 3/60 | subagent reproduction against the real `THINKING`/`judge_thinking`; artifacts `scratch/why_front_*.jsonl` |

---

## 6. Fix queue (smallest falsifiable first, no gate changes)

1. **Record transcript turns.** Call `_record_episode` before the `return "(noted)"` at
   `engine.py:12178` (or union `is_about` facts into `_retrieve_episodic`). Test: LoCoMo
   conv 0 → assert session-1 evidence retrievable; `_retrieve_episodic` gold-bearing > 0.
   *Alone this will not move Cat-1 above 0* (measured 0/10 even with storage patched) —
   it is a prerequisite for (2).
2. **Entity/attribute binding for named participants** — mine `Name: <predicate> <object>`
   into `(entity, attribute, value)` on ingest. Prerequisite for Cat-1.
3. **Extractive answer step** — return the matched span for `who/when/where/what` instead
   of the raw sentence (`engine_memory.py:3884`, `:2604`), and stoplist `has/have/had` in
   `_q_toks`. Test: the §2.6 probes must answer with a phrase, not `you mentioned:`.
4. **Raise/replace the two LRUs** (50 buffer facts, 100 transcript records) with
   content-preserving eviction.
5. **Route why/how past the definition competitor and revive the subject seed**
   (`engine.py:12572`, `response_gen.py:10196`) — the thinking front's falsifier.
6. **Open the MCQ path for `options:` input** (`engine.py:12460`) and grade strictly
   (`evaluate_ravana.py:258`), so LogiQA measures option selection rather than luck.
7. **Fallback chain in `_structured_recall`** on its own miss; **filter
   `Construction("cur_1")`** out of recall replies; **define or delete
   `_agent_self_stance_reply`** — done: defined as a store-driven method
   (`engine.py`, commit `bbef651f`); the AttributeError no longer fires.
8. **Wrong-record selection is now the dominant Cat-1 defect** (measured from the
   first full LoCoMo trace, `reports/traces/20261218T104419Z_locomo_3e14cead`).
   With the correct evidence in the store and speaker matching enforced, the
   retriever still returns a *different* record:
   `What did Caroline research?` (gold "Adoption agencies") →
   `Caroline: totally agree mel.` This is a retrieval-ranking failure, not a
   storage failure — the fix belongs in the cue/scoring step, not the stores.
9. **Two rendering defects visible only in the trace**:
   - `Caroline embracs identity.` — the stored predicate is the **stem**
     `embrac`, so the agreement rule (`+s`) yields `embracs`. The morphology
     step must restore the base form (`-e`) before applying `-s`, or take the
     base from `_learned_lemmas` instead of trusting the surface stem.
   - A colon-form label still leaks from one path (`Caroline: totally agree
     mel.`) — `_third_person_clause` avoids it, so this reply comes from a
     call site that still composes `f"{spk}: {text}"`.
10. **Cat-2 grading is partially a grader artifact**, not a capability gap:
    `When did Melanie run a charity race?` answered `around 20 May 2023 — the
    weekend before 25 May 2023` against gold `The sunday before 25 May 2023`.
    The answer is semantically correct and scores 0 exact. Before tuning Cat-2
    further, decide whether to normalise relative date expressions in `grade()`.

Items 1–3 are the ones that would move LoCoMo/LongMemEval; 5 and 6 are separate fronts.
