# Research: how the brain judges the temporal order of remembered events

**Why this document exists.** AGENTS.md § 2 now makes research a hard gate: no code
lands that cannot point at a mechanism with citations, a computation, and a falsifier.
This is that document for the LongMemEval ordering failures (9 abstentions and 3
seed-definition hijacks out of 50, measured 2026-12-18) and for the LoCoMo Cat-2
date questions.

**What is being fixed.** `Which device did I get first, the Samsung Galaxy S22 or the
Dell XPS 13?` The store holds `samsung galaxy s22` dated 2023-02-20 from session 1; the
second session only says *"congratulations on your new laptop"*. `dell`/`xps` appear in
no fact. The current handler (`engine_reasoning._answer_sequence_recall`) requires a
literal match per option, returns `None`, and the turn ends in abstention or a seed
definition of "time".

---

## 1. Order is reconstructed, not read off a timestamp

Fortin, Agster & Eichenbaum (2002, *Nature Neuroscience* 5:458-462,
doi:10.1038/nn834) is the decisive dissociation. Rats with hippocampal lesions had
**intact** odour recognition — final block 89.6 ± 2.5 % vs 91.4 ± 3.0 % for controls,
no group difference, F(1,12) = 0.356, p = 0.561 — while their sequence judgements fell
to near chance, F(1,12) = 39.6, p < 0.0001, at **every** lag tested. Controls rose from
71.4 ± 1.6 % at lag 1 to 80.0 ± 4.9 % at lag 3 (their Table 1).

Two consequences for RAVANA:

1. A stored `absolute_date` is a convenience, not the mechanism. Ordering has to be
   recoverable from the *state* the episode left behind, because that is what still
   works when dates are coarse or absent (precisely where the handler returns `None`).
2. Accuracy should be **graded in separation** — closer pairs are harder. A judge whose
   accuracy is flat in lag is not a temporal judge.

## 2. Temporal context drift (TCM) — the recency/order substrate

Howard & Kahana (2002), restated as Eqs. 2-3 in Polyn, Norman & Kahana (2009,
*Psychological Review* 116:129-156): a context vector `c` drifts toward each new event
and is kept unit-norm.

```
c_IN_i  = normalize(Σ GloVe(w) for w in turn)          # input pattern
rho_i   = sqrt(1 + β²[(c_{i-1}·c_IN_i)² − 1]) − β(c_{i-1}·c_IN_i)
c_i     = rho_i · c_{i−1} + β · c_IN_i                 # ||c_i|| = 1
```

`β` is the drift rate: the fraction of context replaced per event; the effective
horizon is ~1/β events. The recency of a stored episode is `cos(c_now, c_encode)` — a
graded scalar, no thresholds, no table. Where it lives: entorhinal/perirhinal input
carrying the slowly changing state of the world, with CA3/CA1 as the conjunctive site
that binds context to item (Howard & Kahana 2002; Sederberg, Howard & Kahana 2008).

**No fitted value for β is asserted here.** Polyn et al. describe it only as "a scaling
parameter that determines how much new information is placed in context"; the value is
fitted per corpus. RAVANA adapts it online (see § 6).

## 3. Scale-invariant time — the mechanism that survives days

A pure drift context goes near-orthogonal at day scales, which is exactly where the
user's questions live. Howard, Shankar, Aue & Criss (2015, *Psychological Review*
122:24-53, doi:10.1037/a0037840) and Shankar & Howard (2012, *Neural Computation*
24:134-193) supply the fix: a bank of leaky integrators with **geometrically spaced**
time constants (τ_k = τ₀·r^k; the paper's schematic uses 1, 2, 4), activation
`a_k(A) = exp(−A/τ_k)` for age A, so the profile's spread grows linearly in A and its
peak falls as A⁻¹. Comparison is a distance between profiles:

```
d(a,b) = Σ_k w_k |a_k(A_a) − a_k(A_b)|
```

Because the code is logarithmic in time, equal *ratios* are equally discriminable:
"2 days vs 6 days" should be about as easy as "2 hours vs 6 hours". That is the
property that makes multi-day ordering tractable, and it is a falsifier: if accuracy
tracks the absolute gap rather than the ratio, the linear-age model wins and this
mechanism is wrong for the corpus.

## 4. Chronotopic map — one signed scalar instead of many weak similarities

Deuker, Bellmund, Navarro Schröder & Doeller (2016, *eLife* 5:e16534) show hippocampal
similarity tracking remembered proximity in **both** space and time, and Bellmund,
Gärdenfors, Moser & Doeller (2018, *Science* 362:eaat6766) generalise the claim that
spatial codes serve non-spatial cognition. Read-out: project episode codes onto the
leading direction of change `u` (streaming PCA / Oja), giving ordinal coordinate
`s_i = u·(x_i − mean)`. Two-alternative "which first" is then `sign(s_a − s_b)`, and
the projection distance is a usable confidence. Falsifier: if `u` is uncorrelated with
true order on held-out sessions, the codes are organised by topic, not time.

## 5. Pattern completion — and the honest limit on bridge-the-gap cues

CA3 as an autoassociation network (Rolls 2013, *Frontiers in Systems Neuroscience* 7:74,
doi:10.3389/fnsys.2013.00074): `x(t+1) = threshold(W·x(t))` from a partial cue converges
to the stored pattern; CA3-specific NMDAR deletion impairs recall from an **incomplete**
cue while leaving encoding intact (Nakazawa et al. 2002, *Science* 297:211-218).

The load-bearing requirement, stated in the source material and repeated here because it
is what forbids a heuristic: **completion works only when the cue overlaps the stored
pattern in the space the pattern lives in.** A cue that shares nothing retrieves nothing.
So the literature does **not** support "a brand name never heard can be linked to the
episode"; what it supports is that overlap must exist, and that where it does the
retrieval is graded rather than all-or-none.

## 6. How the brain handles `"the Dell XPS 13"` when only `"my new laptop"` was said

This is the part where the honest answer is *it can't, and it doesn't pretend to*.

- Semantic knowledge is a distributed hub-and-spoke representation (Patterson, Nestor &
  Rogers 2007, *Nature Reviews Neuroscience* 8:976-987; Lambon Ralph, Jefferies,
  Patterson & Rogers 2017, *Nature Reviews Neuroscience* 18:42-55). Degraded retrieval
  returns the **superordinate** before the specific item: "it was a laptop" is a normal
  output of a degraded similarity match, not an error and not a lesser knowing.
- Binding an arbitrary label to an event is hippocampal indexing (Teyler & DiScenna
  1986, *Behavioral Neuroscience* 100:147-154; Konkel & Cohen 2009, *Frontiers in
  Neuroscience* 3:166-174) — and binding requires **co-occurrence in the trace**. A name
  never heard has nothing to bind.
- Episodic traces transform with time: detail lost, gist retained (Winocur & Moscovitch
  2011, *JINS* 17:766-780; Robin & Moscovitch 2017, *Current Opinion in Behavioral
  Sciences* 17:114-123). What a person produces is the gist plus an explicit gap: *"we
  got the Samsung first; I know we bought a laptop too but not which one."*

So the correct behaviour for this question is **not** to name the Dell. It is to assert
the only episode-bound option, and state the gap for the other.

### Why the two channels must stay separate

Recollection (item-context binding, hippocampus + posterior parahippocampal) and
familiarity (item strength, perirhinal) are dissociable — Diana, Yonelinas & Ranganath
2007 (*Trends in Cognitive Sciences* 11:379-386); Yonelinas 2002 (*JML* 46:441-517).
Collapsing them into one cosine is what produces the exact hazard here: category-level
similarity makes category lures feel recognised (Koutstaal & Schacter 1997, *JML*
37:555-583; Brainerd & Reyna 2002). In this question both options are devices, so the
familiarity channel will light up for "the Dell" merely because a laptop exists.

Rule taken from that: **only the recollection channel may assert an option.** Familiarity
may raise salience or trigger the partial answer, never a label.

### Confidence, not a constant

Source monitoring is a separate evaluative process from retrieval (Johnson, Hashtroudi &
Lindsay 1993, *Psychological Bulletin* 114:3-28; Mitchell & Johnson 2009), and
confabulation tracks a failed early monitor plus indiscriminate confidence (Gilboa et al.
2006, *Brain* 129:1399-1414; Schnider 2003, *Nature Reviews Neuroscience* 4:662-671).
Confidence is constructed from the products of retrieval (Koriat 1993, *Psychological
Review* 100:609-639), so RAVANA derives it from: source pointer present, recollection
channel dominant, and the top-1 minus top-2 **margin** relative to candidate spread —
calibrated against the engine's own store (type-2 signal detection; Maniscalco & Lau
2012, *Consciousness and Cognition* 21:422-430), never a hand-set cosine cutoff.

## 7. What gets implemented (mapping to module state)

New module `ravana/src/ravana/chat/temporal_context.py`:

| Mechanism | State | Computation at query | Falsifier (as a test) |
|---|---|---|---|
| Drift context (§2) | `c_encode` (64-d, unit) + turn index per fact | `cos(c_now, c_encode)` | order accuracy flat in separation |
| Log-time bank (§3) | `t_event` only; K activations computed on demand | `d(a,b)=Σw_k·|a_k−b_k|` | accuracy tracks gap, not ratio |
| Chronotopic axis (§4) | one 64-d vector `u` (Oja) | `s_i = u·(x_i−mean)` | `u` uncorrelated with true order |
| Completion (§5) | reuse the engine's associative weights | iterate `threshold(W·x)` | no better than lexical overlap |
| Two-channel (§6) | provenance pointer + residual features | `s_recollect` vs `s_familiar` | asserting on familiarity-only |
| Partial register (§6) | gist + named gap | — | answer-rate scored without correctness |

**Order of authority at query time:** `absolute_date` when present (ground truth) →
log-time profile (§3) → drift similarity (§2)/chronotopic coordinate (§4) → abstain.
The replay through these is what makes the same code work for LoCoMo's relative dates
and LongMemEval's multi-day gaps.

## 8. Stated gaps (do not let these be mistaken for findings)

1. No cited study measures this exact brand-comparison task. The resolution by
   recollection-vs-familiarity plus gist is an inference from the cited work.
2. TCM/CMR were fitted to word lists (seconds); Howard et al.'s scale invariance is
   argued to a few thousand seconds. Extending the same construction to multi-day chat
   intervals is an **architectural hypothesis** — the main empirical risk here, and the
   reason §3 carries a falsifier.
3. The drift equation is quoted from Polyn et al.'s restatement (the Howard & Kahana
   2002 PDF was unreachable); the attribution to Howard & Kahana is theirs.
4. Mapping LSA-style distributional vectors onto a neural claim is an engineering
   analogy, not a neural result.
