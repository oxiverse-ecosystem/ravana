# Four Faculties: brain mechanism, RAVANA gap, phase plan

Full literature reviews live in `docs/research/reports/` (discourse/situation models,
emotion dynamics, curiosity follow-through, response variety) — ~176 KB, each with
substrate, implementable rule and falsifier per mechanism. This file is the synthesis:
what the brain does, what RAVANA does now, the gap, the mechanism being implemented,
and the falsifier that would refute it.

Measured baselines are in `scratch/baseline_faculties.json` (script:
`scripts/baseline_faculties.py`). Every phase must move its own numbers.

---

## The shape of the gap

RAVANA is a **turn-local** system. Each turn is parsed, answered, and forgotten except
for durable facts. Human cognition is **episode-structured**: it maintains a current
situation model against which input is predicted, and the *surprise* at a mismatch is
what segments the stream into events, gates memory, and decides whether a turn
continues the thread or starts a new one.

That single missing structure — a forward-predicting model of what is happening — is
what four separate "missing features" are four symptoms of:

| faculty | RAVANA today | brain | root cause |
|---|---|---|---|
| thread | answers each turn, no forward model, no segmentation | event model + prediction error → boundary; situation model indexed on time/space/cause/goal/protagonist | no event model |
| affect | no state at all (`None`); "i'm low" → `"Low sounds raw."` | core affect (v×a) as leaky integrator driven by appraisal | no appraisal→affect writer, no integrator, no reader |
| curiosity | asks nothing; gap tracker exposed nothing; "what were you going to ask me?" → "hello. we were on quokka." | gap as a quantity, chased via learning progress, resumed after interruption | gap has no state that survives the turn |
| variety | same question twice → similarity **1.000** | conserve lexis, vary structure; two repetition budgets | one licensed realisation per proposition, no history |

Note the ordering constraint: affect needs a *situation* to be about; curiosity needs a
*thread* to persist in; variety needs a *given/new split* to know what may be repeated.
So the situation model is phase 1 and the other three consume it.

---

## Phase 41 — Situation model and event segmentation

**Brain.** Zwaan & Radvansky (1998) situation models indexed on five dimensions
(Zwaan, Langston & Graesser 1995); event segmentation by prediction error (Zacks,
Speer, Swallow, Braver & Reynolds 2007), with the computational model of Reynolds,
Zacks & Braver (2007) declaring a boundary when squared prediction error exceeds a
threshold; boundary-gated encoding (Swallow, Zacks & Abrams 2009); centering theory's
transition taxonomy continue/retain/shift (Grosz, Joshi & Weinstein 1995) with the
repeated-name penalty as evidence the taxonomy is real (Gordon, Grosz & Gilliom 1993).

**Mechanism (implement).** `SituationModel` per turn:
1. Build a proposition tuple from the parse.
2. `PE = 1 - T[relation][entity_class](observed)` where `T` is an online count-based
   transition table; `z = (PE - mean(E)) / sd(E)`; boundary if `z > θ` (~2.0) **and**
   slot substitution cannot absorb the proposition (the Reynolds condition).
3. On boundary: freeze the frame, append `(frame, turn_range, props)` to the episode
   archive, re-seed from this turn.
4. Classify the turn `continue` / `retain` / `shift`: `shift` requires all three of
   unresolved centre ∧ graph distance > d* ∧ goal not accepting.

**Falsifier.** Novelty/discontinuity dissociation: a topic-preserving but lexically
novel turn (A) must score *below* threshold, while a topic-changing but highly
predictable turn (B) crosses it. If A and B fire equally, the detector tracks lexical
novelty, not prediction error, and the mechanism is refuted.

**Target numbers.** Thread probe: turns 2–6 stay on thread with ≥4/5 substantive
(not "i don't have a clear read"); zero ungrammatical re-parses; episode boundaries
identified on the two genuine shifts in a 6-turn probe.

---

## Phase 42 — Affect dynamics

**Brain.** Core affect is a two-dimensional continuous state (Russell 1980, 2003);
emotion categories are constructed, not modular (Barrett 2017; Lindquist et al. 2012
meta-analysis finds no category-specific region). Appraisal decomposes into sequenced
checks (Scherer 2001, 2009) whose output is a vector; affect is an
Ornstein-Uhlenbeck process with set point, inertia and variability (Kuppens, Oravecz
& Tuerlinckx 2010). Mood-congruent retrieval is real but weak and mostly self-referent
(Matt, Vazquez & Campbell 1992) — a prior, not a filter.

**Mechanism (implement).**
```
appraisal = [novelty, relevance, conduciveness, urgency, control, norm]   # 6 checks
[v,a] += W @ appraisal                       # W signed from theory, fit online
mood.v = v* + λ(v - v*) + (1-λ)Δv,  λ≈0.85   # half-life ≈4.3 turns
emotion.v decays at λ≈0.35, reset when the cause closes
```
`setpoint v*` = very slow running mean (λ≈0.995). Everything affect touches must
*read* it: retrieval weight, response length, initiative. **A scalar no module reads
is deleted in the same commit that adds it** (this is the anti-pattern from the
emotion review, verbatim).

**Falsifier.** Two-part. (a) Ablate arousal: if no observable output changes, arousal
was never wired. (b) After one strongly negative appraisal, retrieval must stay
valence-biased for ~one half-life and then return; immediate recovery, or no recovery
in three half-lives, refutes the integrator.

**Target numbers.** Affect state must exist and move (today: `None`); after "i'm
really low", the next 2–3 answers must differ measurably from the same answers
without that turn; valence must decay toward set point.

---

## Phase 43 — Curiosity with follow-through

**Brain.** Curiosity is a gap measured against a reference point, non-monotonic in
knowledge (`p(1-p)`, Loewenstein 1994; Kang et al. 2009); it is a *state* that gates
encoding (Gruber, Gelman & Ranganath 2014), formalised as PACE (Gruber & Ranganath
2019). Learning progress, not novelty, sustains it (Oudeyer & Kaplan 2007). The
Zeigarnik *memory* advantage does not replicate, but the *resumption tendency* does
(Ghibellini & Meier 2025) — so implement gaps as action tendencies with a due time,
never as stronger traces. On a non-answer humans **repair, they do not repeat**
(Schegloff, Jefferson & Sacks 1977): narrow → offer a candidate → lower imposition →
defer → dormant, with a hard pursuit budget.

**Mechanism (implement).** `GapLedger` of `GapRecord{term, schema, p_know, salience,
attempts, lp_hat, due_at, status}`:
```
gap      = salience * p_know * (1-p_know) * sqrt(1+dependents)
priority = lp_hat * gap / (1+attempts) * 1/(1+0.6*exposures)
due      = last_touch + base * 2^k        # incubation before asking
```
Repair ladder on non-answer; `max_pursuits = 2` per gap per 20 turns; re-ask blocked
unless the surface form differs.

**Falsifier.** Ask-rate must peak at mid `p_know`; if it peaks at near-total unknowns
or near-knows, the inverted-U is refuted. And a gap with non-positive `lp_hat` asked at
the same rate as a progressing gap means learning progress does no work.

**Target numbers.** Today: asked 0 questions, 0 gaps tracked, "what were you going to
ask me?" → "hello. we were on quokka." Target: ≥1 tracked gap after an unknown term;
after a non-answer, the follow-up references *that* gap in different words; zero
verbatim re-asks.

---

## Phase 44 — Response variety

**Brain.** Humans **conserve lexis and vary structure** — the load-bearing fact.
Structural priming is robust (odds ratio 1.67 lexically independent; Mahowald et al.
2016), while an established term is sticky (conceptual pacts, Brennan & Clark 1996).
Repetition *helps* lexically (N400 reduction, Rugg 1990) and alignment is the dialogue
default (Pickering & Garrod 2004). Naive "penalise recent words" inverts the evidence
and produces the failure where one object is called three things in one conversation.

**Mechanism (implement).** Two budgets, never one:
- `TermPact`: established referent → fixed term, reuse weight 1.0, never penalised.
- `FrameLedger` / `MarkerLedger`: recency penalty `λ_f` over frames and discourse
  markers only, `S(frame) = log prior - λ_f * Σ exp(-(T-t)/τ)`, τ≈3.
Given material may appear only as anaphoric anchoring; each turn must add ≥1 new
proposition or explicitly mark the redundancy (Gricean quantity).

**Falsifier.** Exact-term reuse for established referents must stay near 1.0 *while*
frame reuse over new content falls below 0.7. If users rename RAVANA's terms back or
ask whether it is still about the same thing, the pact was violated and the penalty
was applied at the wrong level.

**Target numbers.** Repeated question similarity 1.000 → <0.75 with identical fact
content. Established-term reuse ≥0.9 across a 6-turn thread.

---

## Anti-patterns refused (from all four reviews)

- summarising the transcript (an LLM compression is not a situation model)
- keyword/tf-idf topic matching (tracks lexis, not the goal a segment serves; mislabels
  a *return* as a shift)
- cosine distance between consecutive turns as "prediction error" (that is novelty;
  it cannot produce the dissociation the falsifier tests)
- an unbounded nearest-neighbour vector memory (no capacity, no suppression)
- decay as the only forgetting operator
- emotion labels mapped to authored sentences; sentiment analysis presented as appraisal
- a fixed list of "curious" phrases; uniform random question selection
- verbatim re-asking after a non-answer
- random synonym substitution / template rotation / an LLM paraphraser
