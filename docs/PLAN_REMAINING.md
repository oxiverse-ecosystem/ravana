# Remaining work: roadmap (Phases 45-54+)

Status: **Phases 45-53 landed on this branch** (with measured results in
`docs/PHASE_PLAN_TRUE_RAVANA.md`).

| Phase | Faculty / Mechanism | Measured Result |
|---|---|---|
| 45 | Empathy channel (`UserState` + structural graded-state gate) | Distress -> empathic receipt 3/3; agent valence delta 0 |
| 46 | Multi-turn goals (`GoalStack`, Altmann & Trafton 2002) | Interrupt -> suspend -> resume within 6 turns; 0 open-request interrupts |
| 47 | 60-turn long-session validation (`scripts/chat_probe.py --turns 60`) | Thread continuity `0.967`, repeat `0.083`, `empty=0`, `leak=0` |
| 48 | Curiosity in the wild (`GapLedger` counters & `p_know` buckets) | `2/60` asks, 100% peaking in `mid` `p_know` (`0.25..0.75`) |
| 49 | Variety selector + emission enforcement (`SpeechLedger`) | `gravity` repeat sim `0.564 -> 0.236`; single-def keeps `"as before,"` |
| 50 | `PreverbalIntent` schema (Levelt Conceptualizer) | `response_gen.py` `slot_tpl` `25 -> 18` |
| 51 | Usage-based `ConstructionStore` (Goldberg CxG + Basal Ganglia) | 3 corrections demote & rotate construction; online `acquire()` |
| 52 | Formulator migration (`curiosity`, `realizer_lexicon`, `engine`) | Authored prose `636 -> 606` (1.1%); 60-turn templates `11/60 -> 1/60` |
| 53 | Distributional pre-predicate modifier induction (`InformationGapTracker`) | Unseen modifiers (`blorpy`, `pretty`) excluded automatically |

## Remaining Work (Phase 54+)

1. **Complete Formulator migration (remaining 606 authored literals):**
   Migrate the remaining `reply_prose` / `question_tpl` branches in
   `engine_self_query.py` (92), `engine.py` (76), `response_gen.py` (69), and
   `engine_reasoning.py` (41) onto `PreverbalIntent` -> `ConstructionStore`.
2. **Sense disambiguation & single-letter tokens:**
   Add domain/context disambiguation for polysemous technical terms (e.g.
   `"garbage collection"` in computing vs. waste management) and preserve
   single-letter technical symbols (`"big o notation"`).
3. **Self-model ontology & store cleanup:**
   Move remaining `self_ontology.py` frames into typed data tables and run the
   offline review pass on legacy store keys.

---

## Completed Phase Specs (45-49, reference)

## Phase 45 — Empathy: the user's state must reach the reply

**Defect (measured).** "i'm really low today, nothing is working" → *"Low sounds raw."*
A topic association on the word "low". The agent's own affect integrator is correct and
deliberately does not read user sentiment (the user's words must not set the agent's
mood), but **nothing consumes the user's expressed state at all**, so distress has no
route into response selection.

**Mechanism.** A separate channel, as the emotion review requires — not a modification of
appraisal:
1. **Detect** the user's state structurally, from evidence the parser already produces:
   first-person + affect predicate ("i'm X", "i feel X"), event + loss/negation
   ("lost/broke/died"), or explicit distress vocabulary triggered through the existing
   social-act classifier. Store as `UserState{valence, arousal, cause_slot, confidence}`,
   decaying like mood but *attributed to the user*, never merged into the agent's own.
2. **Select a move**, not a sentence: `acknowledge` (receipt), `validate` (name their
   word), `invite` (ask about the cause — only if a cause slot is open), `offer`
   (practical help — only if the turn is instrumental). Selection uses: user-state
   intensity, whether the cause is known, whether the agent can act, and the thread.
3. **Realise** through the existing `speech_plan` composer, which already has the
   closed-class markers. No new authored prose: if no licensed move applies, fall back to
   honest uncertainty.

**Falsifier.** Two-sided. (a) A distress turn must produce a receipt that either names the
user's own word or acknowledges the event, and must NOT contain a definition, a topical
association, or a world fact. (b) The same words with the agent's own mood already low
must produce the SAME receipt — empathy must not be a function of the agent's mood, or it
is projection. Positive control: "the weather changed suddenly" (no first-person affect,
no loss) must not be treated as distress.

**Target.** Distress → empathic receipt 3/3 phrasings; no topical-association answer; the
agent's own valence unchanged by the user's (measured delta 0 on the same turn).

---

## Phase 46 — Multi-turn goals: interrupt, then resume

**Defect.** The situation model archives episodes at boundaries but nothing consumes them,
so an interrupted request is simply lost. Measured in the baseline thread: a question
answered mid-thread is never returned to.

**Mechanism.** A goal stack with activation (Altmann & Trafton 2002) on top of the episode
archive:
* every parsed request opens a `Goal{kind, subject, created_turn, activation, status}`;
* activation decays per turn and is boosted when the goal's subject is mentioned again;
* an interruption suspends (does not delete) the goal;
* at the end of a turn, if the top-of-stack goal is suspended and its activation exceeds
  threshold and no new request is open, the agent may resume it — one line, marked as a
  resumption.

**Falsifier.** After a three-turn digression, an unprompted return to the suspended goal
must happen within 6 turns; and it must NOT happen while a new request is open (a
proactive resume that interrupts the user is worse than none). Ablating the activation
term must remove the ordering.

**Target.** Interrupt → resume in the probe; zero resumes while the user's request is open.

---

## Phase 47 — Long-session validation (the evidence gap)

**Defect.** Every measurement so far is a 6-20 turn probe. Nothing has been validated over
a session-length conversation, so drift, compounding repetition and creeping register
failures are unmeasured.

**Mechanism.** Extend `scripts/chat_probe.py` to a 60-turn scripted session mixing: fact
learning, corrections, thread maintenance, topic changes and returns, distress, curiosity
prompts, repeats, and idle chatter. Report per-turn: template hits, repetition rate,
thread continuity, ask rate, affect trajectory, and empty/echo/leak counts.

**Falsifier for the whole four-faculty block.** If any metric degrades monotonically with
session length, the mechanism is unstable rather than working — that is a failure, not a
tuning issue.

**Target.** Template hits ≤ 5/60 and non-increasing; repetition rate ≤ 0.2; thread
continuity ≥ 0.7; ask rate 2-6 per 60 turns.

---

## Phase 48 — Curiosity in the wild

**Defect.** The ledger works in a targeted probe, but the standard baseline creates no gap
(its term is resolvable), so the real ask-rate is unmeasured.

**Mechanism.** Measure first, tune second: instrument `GapLedger` counters over the Phase
47 session (gaps opened, asked, closed, dormant) and only then adjust `ASK_THRESHOLD` /
`BASE_DUE` from the observed distribution. No threshold changes without data — the project
rule.

**Falsifier.** Ask rate must peak for mid-knowledge gaps (the `p(1-p)` claim) in the real
session, not only in unit tests.

---

## Phase 49 — Variety's ceiling is content

**Defect.** With one stored realization per subject there is nothing legitimate to choose
between, so a repeat is marked "as before" (honest, but not variety).

**Mechanism.** No code: ingest more evidence per subject (the web-learning path already
exists), then re-measure repeat similarity. If similarity stays high with multiple stored
definitions present, the selector is at fault; if it falls, the ceiling was content.

**Falsifier.** Repeats for subjects with ≥2 stored definitions must drop below 0.6 while
repeats for single-definition subjects keep the marker.

---

## Order and dependencies

45 → 46 → 47 → 48 → 49. Empathy first because it is the most visible absence and needs
only the state machinery that already exists; 46 needs the situation model; 47 needs all
of them in place to be meaningful; 48 and 49 are measurements that consume 47.
