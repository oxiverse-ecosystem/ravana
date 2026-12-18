# Implementation plan: the six memory barriers, from brain mechanism to code

Companion to `RESEARCH_HUMAN_GAP.md` (the barrier list), `RESEARCH_TEMPORAL_ORDER.md`
(ordering), `BENCHMARK_2026.md` (what to measure). This document is the **plan**: for each
barrier, the mechanism, the computation, the exact state to store, the wiring point that
already exists, the falsifier, and the trap that would turn the fix into hardcoding.

Governing rule (AGENTS.md § 1/§ 2): a constant that would need re-tuning per corpus is a
stipulated parameter pretending to be a mechanism. Legitimate literals are **closed-class
grammar, morphology, and calendar invariants** (7 days/week, month lengths, leap rules) —
public facts about the world, not answers.

---

## Barrier 1 — "it can only quote"

**Human mechanism.** Question → *typed goal* (Graesser & Franklin 1990; Levelt 1989
conceptualizer) → *preverbal message* with Jackendoff primitives (Thing, Event, Amount,
Place/Path) → lemma selection + grammatical encoding (Levelt 1989/1999; Bock & Levelt
1994). Exact cardinality comes from the **verbal/ordinal code**, not number sense
(Dehaene 1992; Gordon 2004 — speakers without numerals fail above ~3); durations from a
scalar timer (Gibbon 1977); interval *relations* from qualitative algebra (Allen 1983);
which set is quantified from generalized quantifiers (Barwise & Cooper 1981).

**What to build.**

```python
# ravana/chat/answer_plan.py  (new)
@dataclass(frozen=True)
class Interval:            # granularity is part of the value
    start: datetime; end: datetime | None
    granularity: str       # minute|hour|day|week|month|year
    label: str | None      # relations may be verbalised, never required
    approximate: bool = False

@dataclass(frozen=True)
class EventToken:
    engram_id: int; predicate: str; args: frozenset[str]
    interval: Interval | None; source_ref: str
    @property
    def id(self): return (self.engram_id, self.predicate, tuple(sorted(self.args)))

@dataclass(frozen=True)
class Cardinality:
    n: int; members: tuple[EventToken, ...]; accurate: bool
    def __post_init__(self):
        if self.n != len({m.id for m in self.members}):
            raise ValueError("cardinality must equal distinct member ids")

@dataclass
class AnswerPlan:
    target_type: str       # CARDINALITY|INTERVAL|ENTITY|SET|TRUTH
    restrictor: dict       # head lemma, scope interval, said_by
    value: object | None = None      # None == UNBOUND (never False)
    certainty: float = 0.0
    provenance: list[str] = field(default_factory=list)
```

One pure evaluator per target type (`enumerate → filter → dedupe → compute`); a `UNBOUND`
value is a first-class state distinct from `False`. Dispatch reads the **interrogative
lemma's feature bundle** from `functional_lexicon.json` plus the head noun's ontology
class — never a test on the question's wording.

**Wiring that exists.** `construction_store.Construction(act, parts, weight)` already
gives form–meaning pairs whose non-slot tokens are closed-class; `speech_plan` already
splits Plan→Moves; `generative_emitter` already fills slots. Missing: constructions
indexed by `(act, answer_type)`, number/ordinal lemmas, and replacing
`generative_emitter`'s `hash(query)` selection (a determinism hack) with feature-keyed
selection.

**Falsifier.** Paraphrase-injection: one event in three surface forms → count must not
change. Hold-out phrasings: answer-type accuracy must not collapse on unseen wording (a
wording-keyed dispatcher collapses; a feature-keyed one does not).

---

## Barrier 2 — "segments events, then throws them away"

**Human mechanism.** Boundary = prediction failure of a forward model (Zacks et al.
2007); situation models update on protagonist/time/goal change (Zwaan & Radvansky 1998);
boundaries are nested across timescales and trigger hippocampal encoding (Baldassano et
al. 2017); memory is segmented because encoding is (Ezzyat & Davachi 2011); temporal
binding weakens **across** a boundary (DuBrow & Davachi 2016). Identity is not a
similarity test at read time: it is the *outcome* of a completion-vs-separation
competition at write time (Yassa & Stark 2011 — DG separation, CA3 completion).

**Verified in our tree.** `SituationModel` already archives
`{frame_id, turns, centre, relations, entities, props}` and increments `_next_frame_id`.
**So the id exists and is unused.** The wiring is: `_record_episode` stamps
`sm.frame.frame_id`; `HippocampalBuffer.store` takes a **required** `engram_id` and
raises when it is `None`, so an unattributed record cannot silently exist.

**What to build.**
1. Stamp at write (`engine_memory._record_episode`, `hippocampal_buffer.store`).
2. Frame slots `{protagonist, time_index, goal}`; boundary fires on PE **or** a slot
   being *replaced* (slot fill remains a continuation — `Frame.absorbs` already encodes
   this for relations).
3. Fitted completion/separation thresholds instead of stipulated `THETA=2.0`: measure the
   bimodal within-event / between-event similarity distribution on the store and take
   the two crossing points; the ambiguous middle band writes `ambiguity=1` and
   **never increments a count**.
4. Engrams as a tree (`level`, `parent_engram_id`) because boundaries are level-relative;
   a question that names no level is answered at a declared default level.

**Known defect to fix on the way.** The resume path
(`situation_model.py:155-167`) restores an archived frame and pops it, **reusing its
`frame_id`** — that resurrects a closed episode and double-counts it. Resume must mint a
new id with `parent = resumed id`.

**Falsifier.** Paraphrase → 1 engram; injected discontinuity (different day) → 2.
A content-similarity criterion fails the second; a bare clock fails both.

---

## Barrier 3 — "counts possessions, not events"

**Human mechanism.** Numerosity by accumulator over *enumerated individuals* (Gallistel &
Gelman 1992; Meck & Church 1983); parallel individuation is exact only to ~3–4, beyond
which exact counting needs the verbal code (Feigenson, Dehaene & Spelke 2004); the
variability signature distinguishes accumulator from symbolic counting (Cordes et al.
2001); "that event again" is the *re-viewing of an existing object file*, not a new file
(Kahneman, Treisman & Gibbs 1992).

**What to build.**
- **One increment site**: the occurrence count is incremented inside the same function
  that mints the occurrence identity — they cannot diverge.
- `occurrence_key = (engram_id, resolved_time_index)` inside an open engram; otherwise
  `(predicate + sorted argument lemmas + resolved date)`. `count = |distinct keys|`.
- Two registers, never mixed: **exact** (set cardinality) and **approximate**
  (`QuantityMemory`, possessions). `QuantityMemory` stays a different type with no
  occurrence-count API — a possession has a count, an event has an occurrence set.

**Falsifier.** Event recurring 17 times → exactly 17, identical across shuffles and
across replays (zero variance; a growing coefficient of variation means an accumulator
answered). Same event twice inside one episode → 1. Identical wording, different resolved
date → 2.

---

## Barrier 4 — "temporal resolution is one-directional"

**Human mechanism.** Duration = scalar timing with multiplicative noise, hence hedged
verbal reports (Gibbon 1977; Gibbon, Church & Meck 1984) — and it covers seconds to
minutes, **not calendars**. Interval *relations* = Allen's 13 relations with granularity,
composed by constraint propagation. Remembered dates are reconstructed from anchors, not
read from timestamps (Friedman 1993). Calendar naming is ordinal-cycle arithmetic — a
domain invariant, legitimate to encode. The anchor of a relative phrase is fundamentally
an **event**, not a date (Nelson 1996; Nelson & Fivush 2004).

**What to build.** `Interval(start, end, granularity, label)` stored beside
`absolute_date`; an evaluator that (a) binds the anchor (event node preferred, date
secondary, chosen by discourse salience), (b) selects the Allen relation from the
question's relational predicate, (c) computes the date by calendar arithmetic, (d)
**prefers the relation expression over the bare date when one exists** (Gricean brevity),
(e) hedges only when the stored granularity is coarser than the query requires.
`temporal_context.py` already supplies ordering (`ChronoAxis`/`OrderJudge`); this adds
the *producing* direction it lacks.

**Falsifier.** Round-trip: ground "the Sunday before 25 May 2023" to a date, then
regenerate the phrase from (date, anchor) — it must reproduce the expression. If accuracy
on `<weekday> before <anchor>` improves only when the gold date is stored, the string
matcher is still doing the work.

---

## Barrier 5 — "50-fact LRU starves consolidation"

**Human mechanism**, ranked by the evidence: (1) **surprise** gates admission
(Greve et al. 2017; Lisman & Grace 2005 — hippocampal novelty → VTA dopamine gates
*entry*); (2) **arousal salience** multiplies the tag rather than forming a second store
(McGaugh 2000; Cahill & McGaugh 1998; Hu et al. 2007); (3) **use during consolidation**,
not raw use — synaptic tagging needs plasticity proteins in a window (Frey & Morris 1997;
testing effect, Roediger & Karpicke 2006); (4) **schema consistency** fast-tracks transfer
but transfers *gist*, not detail (Tse et al. 2007; Winocur & Moscovitch 2011);
(5) **distinctiveness** relative to current context (Hunt 2006; von Restorff 1933) —
recomputed at eviction, never frozen; (6) **recency**, which belongs in the *retrieval*
key, not the eviction key (CLS, McClelland et al. 1995).

**What to build.** Lexicographic eviction, not a weighted sum (the literature gives an
order, no weights):
`tag_strength > 0` → keep and replay first; else `schema_fit`, then `distinctiveness`;
redundancy-with-consolidated before age; age last. `tag = g(PE) * (1 + salience)` with
`PE` normalised against the buffer's **own** running quantile. Split
`rehearsal_count` into `retrievals_total` (access order) and `stabilisations` (retrievals
inside a replay window — only those affect survival). Replay ordered reverse-chronologically
within each class (Foster & Wilson 2006; Diba & Buzsáki 2007; Stickgold & Walker 2013).
**Consolidation may not delete what it summarizes**: gist carries source pointers; values
no other fact can reconstruct (names, numbers, dates) stay verbatim.

**Falsifier.** Already measurable: with `max_facts=50` on a 419-turn conversation the
surviving set must **not** be a pure suffix of the transcript. Secondary: if
`max_facts=500` changes no answer accuracy, capacity was never the constraint and the loss
is retrieval.

---

## Barrier 6 — "fact key has no speaker dimension"

**Human mechanism.** Source is *inferred from qualitative features of the trace*
(perceptual detail, spatial/temporal context, semantic detail, cognitive operations) —
which is why misattribution is normal (Johnson, Hashtroudi & Lindsay 1993; Mitchell &
Johnson 2009). Binding at encoding and monitoring at retrieval are separable processes;
recollection and familiarity are separable systems (Diana, Yeloninas & Ranganath 2007).

**What to build.** `said_by` becomes a **key component** at `HippocampalBuffer.store`
(required, like `engram_id`), distinct from the fact's referent `subject` — the code's own
comment already documents that distinction: *"Caroline loves painting" uttered by Melanie
is Melanie's turn carrying Caroline's fact*. `source_confidence` is an explicit function
of which provenance fields are present. Monitoring at read may only **reject** on fields
already in the key; it may never accept by scanning content.

**Then delete the heuristic.** `_attribution_mismatch` (`engine_memory.py`, the
`_dialogue_speakers` name-scan) exists only because the key lacks `said_by`. Once the key
carries it, keeping the scan "as a safety net" makes the test unfalsifiable. `test_runner`:
measure both call sites before and after removal; the wrong-speaker rate must stay 0.

**Falsifier.** Melanie-scoped query returning a Caroline turn must be 0. Converse: a
name-free record ("the support group meets Thursdays") stated by Melanie must still be
attributable — possible only if source lives on the record.

---

## Stage results (measured, 2026-12-18)

| Stage | Gate | Result |
|---|---|---|
| 0 — engram id + speaker + occurrence set | paraphrase→1 / discontinuity→2 / 17→17 / wrong-speaker 0 | **pass** (10 tests) |
| 1a — typed answers (count) | computed count, unbound when absent | **pass** on the probe (`3 times`; `None` for a thing never mentioned) |
| 1b — time answers | span/relation computed | **partial**: arithmetic + dispatch correct, but the engine path abstains whenever the anchor is not uniquely supported — anchor→**event** binding is missing (stage 1c) |
| 3 — eviction by information | Cat-1 off `0/32` | **FAIL / null**: LoCoMo cats 1/3/4 `exact 0.0087` — `cat-1 0/32, cat-3 0/13, cat-4 1/70`, **identical to the pre-change baseline** (`scratch/cat4_baseline_cd19ad10.json`). Capacity was not the binding constraint for Cat-1. |

**What the null result means.** Eviction is now correct (redundancy→salience→distinctiveness→recency) and the capacity overshoot bug is fixed, but Cat-1 did not move, so the loss is not "session 1 was deleted". The next hypothesis is **record selection**: `_retrieve_episodic` returns a record, and a wrong record cannot be answered correctly however good the store is. That is falsifiable with the recall evidence now written into every trace (`_last_recall`: path, cues, coverage, winner, runners-up) — a traced LoCoMo run is running to supply it.

Do not re-tune the eviction policy to chase Cat-1: the measurement says it is not the constraint.

## Staging (each stage is one commit with its own falsifier)

| Stage | Content | Files | Bar |
|---|---|---|---|
| **0. Wiring** | `engram_id` + `said_by` required in the store; occurrence counting with one increment site; resume-path id fix | `hippocampal_buffer.py`, `engine_memory.py`, `situation_model.py` | paraphrase→1 / discontinuity→2; 17 recurrences→17; wrong-speaker 0 |
| **1. Typed answers** | `answer_plan.py`, evaluators, `(act, answer_type)` construction index, number/ordinal lemmas | new `answer_plan.py`, `construction_store.py`, `generative_emitter.py` | answer-type accuracy holds on held-out phrasings; LoCoMo cat-2 moves |
| **2. Interval production** | `Interval` + Allen relations + calendar arithmetic + inverse mapping + event anchors | `temporal_context.py`, `engine_reasoning.py` | round-trip regenerates the grounded phrase |
| **3. Eviction/consolidation** | tag-based eviction, split counters, replay ordering, pointer-preserving summaries | `hippocampal_buffer.py`, `engine.py` (`_sleep_consolidate`) | surviving set ≠ transcript suffix; session-1 retrievable |
| **4. Counting** | event-set cardinality end to end, exact vs approximate registers | `answer_plan.py`, `engine.py` counting block | counting family correct on synthetic + LoCoMo |
| **5. De-heuristic** | remove `_attribution_mismatch` and any now-dead scan | `engine_memory.py` | same correctness with the heuristic gone |

Order rationale: 0 unblocks everything and is cheap; 1–2 attack the numerically largest
blocks (cat-2 = 37 items, the whole LongMemEval slice); 3 fixes the measured session-1
loss; 4 and 5 clean up. Every stage keeps `docs/RESEARCH_*.md` as its citation anchor and
must state which falsifier it passes.

---

## Hardcoding traps to refuse (from the research, verbatim in intent)

1. A regex/template bank mapping question phrasings to answer phrasings — the relation
   must come from a stored edge and be regenerated by inverse mapping.
2. A phrase→offset table for hedges keyed to question words instead of evidence
   granularity.
3. Any weight vector fitted on LoCoMo/LongMemEval gold answers (training on the test set);
   weights must be declared constants with provenance or self-calibrated online.
4. Special-casing one dataset's date format as the only accepted session-date form.
5. A fixed list of "important" subjects/predicates exempt from eviction.
6. Pre-computing a relative answer's absolute date at encode time — passes the benchmark
   and leaves the outbound direction unimplemented.
7. Tuning `max_facts` just above the longest conversation — removes the symptom, keeps the
   recency key.
8. Truncating output clauses to hide the 120-clause defect instead of adding set semantics.
9. Extending `QuantityMemory.VERB_KIND` into the event path — an event is an engram
   whatever its predicate; that table must not grow into a verb taxonomy for counting.
