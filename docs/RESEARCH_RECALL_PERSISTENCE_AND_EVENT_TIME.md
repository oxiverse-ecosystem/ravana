# Research: Persistent Episodic Availability, Retrieval Competition, and Event-Time Binding

Status: mechanism note for the clean-LoCoMo regression and LongMemEval row-39 investigation (2026-12-20).

## Problem observed

The clean-before benchmark traces left three failures that look like different bugs but share a memory architecture cause:

1. **LoCoMo i=36 ("When did Caroline join a mentorship program?")** answered `22 October 2023` in the clean trace, while the prior trace answered `15 July 2023 — the weekend before 17 July 2023`. The true statement (`Last weekend I joined a mentorship program...`, session dated 17 July 2023) was encoded into the episodic transcript, but `_answer_temporal_recall` ranked a competing `FactTriple` from the limited hippocampal buffer whose object shared fewer event cues. In addition, the episode record lost its event date because `_record_episode` read non-existent `GroundedDate.dt` / `.precision` fields, silently falling back to the session date.
2. **LoCoMo i=7 ("What is Caroline's relationship status?")** regressed because the participant snapshot was built *before* deictic reference resolution: two turns were re-read with the later `DialogueFocus` topic (`mentee` / `face`) and corrupted the participant record. The indexing order itself is wrong if the memory store is a snapshot of resolved discourse, not raw text.
3. **LongMemEval row 39 ("Who did I meet first, Mark and Sarah or Tom?")** remained on `sequence_recall`. Ordering is planned from event-time records, but this question names two alternatives as coordinated noun phrases; the ordering planner's entity extraction does not bind coordinated options to individual event records yet.

## Mechanism 1: Availability vs. accessibility — keep a long-term episodic substrate in addition to the working buffer

**Literature.** Tulving & Pearlstone (1966, *Journal of Verbal Learning and Verbal Behavior* 5, 381–391) separated **availability** (information is stored) from **accessibility** (it can be retrieved with the current cue). Bjork & Bjork's (1992) new theory of disuse similarly distinguishes storage strength from retrieval strength; a trace can remain stored while its retrieval strength is low or while a competitor dominates output. In the brain, the hippocampal indexing account (Teyler & DiScenna, 1986, *Behavioral Neuroscience* 100(2), 147–154) posits that the hippocampus binds distributed neocortical features into an index that can reactivate a whole episode from a partial cue; temporal-context models (Howard & Kahana, 2002, *Journal of Mathematical Psychology* 46, 269–299; Polyn, Norman & Kahana, 2009, *Psychological Review* 116(1), 129–156) formalize retrieval as cue-driven reactivation of context representations. Retrieval is competitive and cue-dependent: extra-list or competing cues can suppress a target trace (Anderson, Bjork & Bjork, 1994, *JEP: LMC* 20(5), 1063–1087; Wimber et al., 2015, *Nature Neuroscience* 18(8), 1168–1175), and the match between encoding and retrieval cues matters more than the sheer number of stored associates (Nairne, 2002, *Memory* 10(5–6), 389–395; Craik & Tulving, 1975, *JVLVB* 14, 268–294). Source monitoring requires that the *who* and *when* of a remembered proposition remain bound to the episode (Johnson, Hashtroudi & Lindsay, 1993, *Psychological Bulletin* 114(1), 3–28).

**Computation for RAVANA.**

- **Working buffer = accessibility-limited reactivation store.** `HippocampalBuffer` keeps capacity-limited `FactTriple`s for fast associative recall; eviction is normal and does not mean the event was not encoded.
- **Episodic index = long-term availability store.** Every declarative transcript/user utterance is recorded once per turn in the unbounded `EpisodicIndex` with:
  - `session_date` (datetime, parsed from session marker / `DateGrounder`),
  - `event_date` (datetime resolved from explicit or relative time in the utterance, anchored to `session_date`),
  - `event_precision` (day / week / month / year / part / season, from `GroundedDate.granularity`),
  - `said_by` and source marker.
- **Event-cue scoring (retrieval competition).** For a `when` query:
  1. Extract event cues as lemmas of content words using the existing deterministic `content_lemmas` (closed-class stopwords and pure time words removed); remove the queried person/speaker term because it is a *binding constraint*, not an event predicate.
  2. For each dated candidate in the hippocampal facts and in the episodic records (scoped by the query's date frame if any), compute `event_overlap = |query_event_lemmas ∩ candidate_event_lemmas|` using lemma identity.
  3. A long-term episode candidate competes with buffer facts by the same overlap; the higher overlap wins, ties favor the buffer fact (fast access) unless the episode has an explicit event date and the buffer fact does not, in which case the more specific temporal binding wins.
  4. Output date = resolved `event_date`; the relative anchor phrase (`weekend before ...`) is computed from `session_date` minus `event_date`.
- **Event-time binding.** `GroundedDate.date` and `GroundedDate.granularity` are the authoritative fields; `_record_episode` must read those exact attributes. A failed grounding leaves `event_date = session_date` and `event_precision = ""`. Relative expressions (`last weekend`, `two weeks ago`) bind to the session date via `DateGrounder`; this follows the event-time/situation-model distinction between utterance time and narrated event time (Friedman, 1993, *Psychological Bulletin* 113(1), 44–66; Zwaan & Radvansky, 1998, *Psychological Bulletin* 123(2), 162–185).

**Why this is not a token heuristic.** The mechanism is a dual-store availability/accessibility architecture with a competitive, lemma-based cue match against *whole episodic records* (pattern completion), not a phrase patch. It names the two stores, why the buffer alone fails after eviction, and why relative event time must be stored separately from session time.

**Falsifier.** Disable the episodic fallback: i=36 should revert to the competing October buffer fact; with fallback + corrected event-date binding it must return 15 July 2023 with the `weekend before 17 July` anchor. If enabling this changes any previously correct `when` answer in the same trace to a wrong date while not recovering i=36, the competition rule is falsified as specified. A unit test asserting `event_date != session_date` for `"Last weekend..."` in a 17 July session must also pass; if the grounder returns a date but `_record_episode` stores session date, the binding path is falsified.

## Mechanism 2: Encode memory snapshots after deictic resolution (source binding and order of operations)

**Literature.** Centering theory (Grosz, Joshi & Weinstein, 1995, *Computational Linguistics* 21(2), 203–225) and situation models (Zwaan & Radvansky, 1998) treat pronouns and ellipses as resolved against the current discourse center before the proposition is stored. Source monitoring (Johnson et al., 1993) requires keeping the speaker/owner bound to the proposition; if the same utterance is re-ingested under a different focus state, the resulting record can bind the wrong entity/owner.

**Computation.** A turn's episodic record and its participant-recall snapshot are written after `_resolve_references` has applied the dialogue focus for that turn. Raw transcript speaker lines are recorded once at the top of `process_turn`, using the same resolved text; later transcript fast-path must not re-record the same turn. The participant-recall index is updated once per resolved turn.

**Falsifier.** If a speaker line re-ingested through a stale focus path produces a record containing a later turn's topic (e.g. `face` from `mentee's face`), or if the participant index for i=7 ranks a mentee sentence above `"I'm ... a single parent"`, the order/source binding is falsified.

## Mechanism 3: Event-clause time grounding and option ordering (LongMemEval row 39)

**Literature.** Reichenbach (1947, *Elements of Symbolic Logic*, Macmillan) separates speech time, event time, and reference time; Friedman (1993) and Zwaan & Radvansky (1998) show that temporal order and situation models bind *narrated event time* to the event clause rather than to the whole utterance. A sentence can contain a future planning expression (`this weekend`, speech-relative) and a past event expression (`a few months ago, I ... met Tom`, event-relative); ordering alternatives requires the event time of the mentioned event. Approximate duration quantifiers (`a few`, `several`, `a couple of`) denote intervals (3/3/2 units midpoint estimate) that anchor event time to session time. Event frames/lexical semantics treat `Mark and Sarah` as one coordinated alternative and `Tom` as a separate alternative; the existing option-sequence reader already splits options at `or`, so the missing piece is correct per-option event times.

**Computation.**
- `DateGrounder.resolve_relative` recognizes approximate magnitude quantifiers (`few`→3, `several`→3, `couple of`→2) in the unit-ago frame, so `a few months ago` grounds to `session_date - 3 months` with month granularity.
- The weekend pattern only binds a past weekend when the weekend noun is the subject/object of a past predicate (`weekend was/got/went/did`) or has a past determiner (`last weekend`, `over the weekend`, `this past weekend`). A cross-clause `this weekend ... was thinking` no longer steals the anchor from the past event clause.
- For an ordering query (`Who did I meet first, A or B?`), `_answer_sequence_recall` binds each option to dated `FactTriple`s and compares their earliest grounded `absolute_date`s; the earlier alternative wins.

**Falsifier.** For row 39, the Tom fact must ground near three months before 2023-05-28 (≈2023-02-28) rather than to `this weekend` (2023-05-27), and `Mark and Sarah` near one month before (≈2023-04-28); if Tom's date is not earlier than Mark/Sarah's, or if adding qualitative quantifiers/weekend tightening changes any previously correct relative-date answer in the LongMemEval/LoCoMo traces, the binding rule is falsified.

## Operational constraints

- No new free-text templates or Q→A tables: answers are composed from stored dates and the existing temporal realizer.
- All benchmark runs use `RAVANA_OFFLINE=1`, `seed=42`, and a fresh temp `RAVANA_DATA_DIR`; no benchmark runs in parallel with pytest or other benchmarks.
- The clean-before trace must remain inspectable; after code changes, rerun LoCoMo conv-0 and LongMemEval n=50 serially and record both deltas in `README.md § Benchmarks & Evaluation` and `reports/`.
