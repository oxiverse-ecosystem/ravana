# Measurement hygiene: the probe's user store accumulates learning

Found 2026-12-08 while trying to fix subject extraction. This is a defect in **my
own measurements**, reported before it can contaminate more of them.

## The finding

Every probe in this investigation used `user_suffix="linggenprobe"`. That suffix
names a **persisted** store, and `scripts/measure_linggen_ce.py` ends with
`eng.save()`. So each run loaded the state the previous run wrote — including
concepts learned from the queries it processed.

Evidence, same seed, same binary, two suffixes:

```
linggenprobe      labels=325  keywords=304  frost=True   tongue=True   kidney=True
probe_fresh_xyz   labels=322  keywords=338  frost=False  tongue=False  kidney=False
```

A clean store has 322 labels and does **not** contain `frost`, `tongue` or
`kidney`. The `linggenprobe` store contains all three, because earlier probe runs
grounded those words and saved.

## What this invalidates

- **T1 and T2 were not independent.** T1 (10 queries) ran first and called
  `eng.save()`. T2 (120 queries) then loaded that state, learned from its own 120
  queries, and saved again. The two arms of the decoder comparison were measured
  on different graph states — by construction, since T2 was measured after T1 had
  already run.
- **m6b, m11, m17, m17c all ran on an accumulated store.** m17c's "subject
  resolves" column was measured against a graph that had learned `frost`,
  `tongue` and `kidney` from *those same probes*. On a clean graph those subjects
  do not resolve at all.

## What survives

Structural conclusions, which do not depend on the exact node count:

- `_ground_query` returns verb-bearing phrases (`ocean waves form`), and a phrase
  that is not a node cannot anchor a committed proposition.
- The head-noun fallback (`engine_generation.py:2245`) fires only on framing
  words, so it does not catch these.
- The POS lexicon cannot rescue it: `form`, `detect`, `determine`, `bend`,
  `split`, `carry` are all tagged **noun**.
- A longest-known-prefix scan is not a fix either: it moved 2/15 → 3/15.
- Therefore subject resolution is bounded by **graph coverage**, not parsing.
  With 322 labels, most query subjects are simply not concepts.

## What does not survive

Every absolute rate quoted from those runs — `unsupported_claim_rate 1.0`,
`4/12 supported`, `2/15 resolvable`, the 4-arm fabrication counts, and the
T1/T2 deltas — is measured against a store whose contents depend on run order.
The *directions* are informative. The *numbers* are not reproducible until
isolation is fixed.

## The fix

1. Unique `user_suffix` per measurement run (e.g. a timestamp), so no run inherits
   another's learning.
2. Or copy a frozen store into a temp dir per run and never call `save()`.
3. `measure_linggen_ce.py` should not `save()` at all — a measurement probe
   should leave no state behind.

## Consequence for the record

The T2 result (decoder worse on shared-reference CE and coherence, both intervals
excluding zero) should be **re-run with isolation** before it is quoted as final.
The finding may well survive — the gap was small and consistent — but it has not
earned "established" yet, and this is the same class of error as the invalid
self-scored metric: a number believed before the instrument was checked.

## Outcome: the isolated re-run changed one conclusion and shrank another

Isolation was implemented (`--tag` builds a unique `user_suffix` per run;
`eng.save()` removed) and T2 was re-run over the same 120 queries on a fresh store
(`linggenprobe_iso_t2_20261208`).

| signal | contaminated run | isolated run |
|---|---|---|
| shared-ref CE delta | +0.0435, CI **[0.0114, 0.0763]** *excludes zero* | +0.0266, CI **[-0.0066, 0.0616]** *straddles zero* |
| coherence delta | −0.0388, CI [−0.0631, −0.0171] | −0.0215, CI [−0.0405, −0.0048] |
| N scored | 101 | 91 |
| decision | `use_linggen = False` | `use_linggen = False` |

**The CE deficit does not survive isolation.** The interval straddles zero, so the
honest state is UNDETERMINED, not "decoder worse". The earlier exclusion-of-zero
was produced by the inherited learning.

**The coherence deficit survives**, but the effect is roughly halved (−0.0215 vs
−0.0388). Its interval still excludes zero.

The decision is unchanged — `use_linggen` stays False, because coherence still
fails and an undetermined CE cannot pass. But the *reason* is now narrower and
more defensible: the decoder's measurable handicap is **coherence**, and its
perplexity difference is not established at n=91.

## Lesson

Contamination inflated both effect sizes and manufactured one significant result.
The direction survived; the confidence did not. Any conclusion of the form "this
path is measurably worse on X" has to be re-established after an isolation fix,
not carried forward.

## Correction (2026-12-09): cold boots are NOT deterministic

The standing rule "the engine is deterministic; 800/800 rows identical on
re-run" holds only for a saved-state benchmark run. Measured on fresh
`CognitiveChatEngine(dim=64, seed=42, baby_mode=True)` instances: five boots
of the SAME arm produced two distinct replies for "what causes tornado" and
"what causes frost" (one stable query out of three).

Therefore:
- a single-turn-per-item off/on comparison partially measures boot noise;
- arm deltas must be aggregated over N boots with variance reported;
- any result whose CI spans zero under that protocol must be treated as
  unexplained rather than "small but real".

## Fix (2026-12-09): determinism restored — private surface RNG

**Diagnosis.** `engine.py` seeds the module-global `random` at init, but
background learning threads draw from the same stream (`web/learner.py:313`
retry jitter — **144 draws per turn**, measured by patching every RNG entry
point and recording call sites). The foreground's position in that stream is
therefore thread-timing dependent: 425 RNG draws per turn across ~13 call sites,
and identical boots occasionally diverge.

**Fix.** New `ravana/randomness.py` provides a private, seeded `surface_rng()`
(`reseed_surface(seed)` at engine init). All surface-generation choices in
`language/{verb_lexicon,surface_realizer,prefrontal_workspace,schemas}.py`
(21 call sites) now draw from it. The learner keeps the global stream for I/O
backoff, where it cannot affect output.

**Verified.** `scripts/probe_determinism.py`, 5 fresh boots × 5 queries,
`dim=64, seed=42`: **5/5 queries byte-identical (distinct=1)**. Grounding
battery on vs off: **0 regression diffs**. Suites: **26 passed**.

**Consequence for past numbers:** any earlier arm comparison built on a single
turn per item was contaminated by boot noise. Results whose CI excluded zero
with large margins (e.g. CE deltas ±0.03 on n≈100) survive; small deltas of the
+0.001 magnitude quoted for "CE parity" should be read as unresolved rather
than as a measured zero.
