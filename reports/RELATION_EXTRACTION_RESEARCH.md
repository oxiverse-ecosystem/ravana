# Relation extraction for RAVANA: a mechanism map with evidence grades

Question: RAVANA learns facts from chat and web text. It composes answers well
(recitation 0.20) and repairs code (14/16), but everything it extracts from free text
carries precision 0.67-0.71 — below the 0.80 bar. Six ranking strategies failed. This
report explains **why**, from the literature, and what the brain does instead.

Grades: **[S]** strong, **[M]** moderate, **[W]** weak. Evidence type is stated per
finding, and modelling-only claims are marked as such — they are not claims about brains.

---

## 1. The three findings that reframe the problem

### 1.1 My null result was already published — and it is the expected outcome [S]
Mintz, Bills, Snow & Jurafsky 2009 (ACL), per-relation P@100 feature ablation on
TACRED-scale data: `/film/director/film` syntactic 0.49, lexical 0.43, **both 0.44**.
`/people/person/nationality` 0.61 / 0.70 / 0.72. Average P@N 0.676.
*Evidence: held-out KB evaluation + manual sampling.*

**Implication:** adding feature families to a per-mention classifier moves precision by
a few points. RAVANA's relation-keyed and corpus-feature LR landing at 0.65-0.71 against
a 0.67 base rate is not an implementation defect — it is the hypothesis class working as
documented. Stop adding features.

### 1.2 Dependency-path features buy recall, not precision [S]
Culotta & Sorensen 2004: dependency-tree kernel 91.8 P / 37.5 R vs bag-of-words
92.7 P / 10.6 R — **precision unchanged, recall 3.5x**. Bunescu & Mooney 2005:
shortest-path kernel 65.5 P / 43.8 R vs full tree 67.1 P / 35.0 R. Fader et al. 2011
state that path features "significantly increase processing time" and cost precision on
web text.

**Implication:** RAVANA's own trajectory — coverage 60% → 93% with precision flat — is
the textbook signature of this feature family. Richer paths are the wrong axis for
precision.

### 1.3 Every large precision jump came from constraining candidate FORM [S]
- **ReVerb coherence gate** (Fader et al. 2011): relation must be a contiguous,
  verb-initial span matching `V(W*P)?`. Incoherent extractions were 13% of TextRunner,
  15% of WOE-pos, 30% of WOE-parse output. ReVerb reached >30% of extractions at
  P ≥ 0.80 vs "virtually none" for the baselines; frequency-1 precision 0.75 vs 0.34.
- **Snowball per-pattern precision** (Agichtein & Gravano 2000):
  `Conf(P) = pos/(pos+neg)` against an explicit negative pool, thresholded at 0.8 →
  **52% → 93%**. This is the biggest single jump in the bootstrapping literature.
- **DIPRE** (Brin 1998): require a pattern be supported by ≥2 independent seeds and
  namespace patterns by source domain → 19/20 = 95%.

**Implication:** gating and pattern-level precision beat classifier features. Both are
label-free-ish and cheap.

### 1.4 The redundancy prior must be sample-size aware [S]
Downey, Etzioni & Soreland 2005 (URNS): P(correct) = 93.0% at k=3 sightings when
n=10,000 draws, but **19.6% when n=20,000**. A fixed "seen it 3 times" rule silently
decays as the corpus grows — and an always-on web learner's n only grows.

**Implication:** store `(k, n)` per tuple and score with the urn likelihood ratio, not a
raw count.

### 1.5 Why the classifier cannot be fixed at 240 labels [S]
- Learning curves are steeply logarithmic: BERT_EM on TACRED — 1% (681 ex) 32.8 F1,
  10% 59.6, 100% 70.1 (Baldini Soares et al. 2019). Gu et al. 2023: 100 ex 22.5,
  500 ex 44.8, 1,000 ex 56.6 on a 13-class task.
- GCN/C-GCN beat a linear model by only +4.6 F1 **at 68k labels** (Zhang et al. 2018).
- FewRel 2.0 (Gao et al. 2019): relation-disjoint/domain-shift drops BERT-PAIR from
  88.3 → 56.3. Random splits inflate by up to 32 points.
- TACRED label noise 23.9% (Stoica et al. 2021); fixing labels moved models +14 F1.

**Implication:** at a few hundred labels, precision ≥0.80 is only reachable if the
relation set is small, the domain narrow, and the system is allowed to abstain. That is
exactly the design brief.

### 1.6 My instrument was too weak to support my own conclusion [S]
Precision is a binomial proportion: at n=100, p=0.65 → 95% CI **[0.557, 0.743]** — the
"0.55-0.75 spread" I reported as system behaviour was one number seen through a small
sample. Detecting 0.67 → 0.72 at 80% power needs ~1,330 items per arm; 0.67 → 0.80
needs ~180; a paired design on shared items detects a 10-point gain at n≈500.

**Correction to the record:** the statement "the filters fail to beat the base rate" was
under-powered. What is actually established is that none of them beat it *by a margin
this instrument could see*.

---

## 2. The brain: how a statement becomes durable semantic memory

This is the part that changes the architecture rather than the readiness of one gate.

### 2.1 Two tiers, two learning rates [S, computational model]
McClelland, McNaughton & O'Reilly 1995: hippocampus writes each episode once with sparse
pattern-separated codes; neocortex integrates slowly over interleaved examples, because
fast cortical learning of arbitrary pairs produces catastrophic interference.
*Evidence: connectionist simulation of interference + neurobiological motivation.*

**Implication:** an extracted triple must never write directly into long-term semantic
memory in the pass that parsed it. First appearance creates a **non-authoritative
episodic record**; promotion requires replay.

### 2.2 Schema congruency gates fast consolidation [M, neurobiological]
Tse et al. 2007 (Science): with an existing schema, a new consistent pair is learned in
one trial and becomes hippocampus-independent within ~48 h; without a schema the same
single exposure does not persist. van Kesteren et al. 2012 (TiCS): schema-congruent
information routes through mPFC, incongruent through MTL — congruency and novelty are
**dissociable** signals.

**Implication:** two orthogonal scalars per candidate, not one confidence number —
schema fit `f` and novelty/prediction error `n`. High f + high n is the only fast-track
case; high f + low n is redundant and should be dropped (Rescorla-Wagner blocking).

### 2.3 Gist vs verbatim [S, human behavioural] — the gate that matters most
Brainerd & Reyna 1990; Reyna & Brainerd 1995: comprehension yields two independent
traces — a verbatim trace (surface form, decays fast) and a gist trace (relational
meaning, durable). Gist is *extracted*, not derived from verbatim recall.

**Implication:** try to reduce `(s, p, o)` to `(CLASS(s), p, CLASS(o))`. If the object
cannot be grounded to any known class — `moon is_a mi`, `cisco is_a Inc.` — **there is no
gist to store**. It is a parse failure, not a fact. This converts garbage into a repair
queue entry rather than a low-confidence belief.

### 2.4 Replay, and reverse replay for credit assignment [S, neurobiological]
Wilson & McNaughton 1994: hippocampal ensembles replay in compressed time during
slow-wave sleep. Foster & Wilson 2006: awake replay runs **backwards** from a rewarded
goal, supporting backward credit assignment.

**Implication:** consolidation is a scheduled batch job over the episodic queue with
interleaving against random existing facts; and when a conclusion is later verified,
propagate bounded credit back to the premises that produced it.

### 2.5 Confidence is an attribution, not a tag [M, human behavioural]
Johnson, Hashtroudi & Lindsay 1993: source is not stored; it is inferred at retrieval
from qualitative features (detail, context, plausibility, cognitive operations).

**Implication:** store the **feature vector** (parse completeness, slot well-formedness,
grounding, coherence, provenance reliability, independent-source count) and derive
confidence from it, so every admission decision is auditable and re-derivable.

### 2.6 Sleep does not just stabilise — it reorganises [M, review]
Diekelmann & Born 2010: slow oscillations group spindles and ripples; memories are
preferentially stabilised **and qualitatively reorganised** (gist-ified) offline.

**Implication:** `conf(t) = conf_0 + (1 - conf_0)(1 - exp(-t/tau))`, tau ≈ 2-3 cycles,
with a mandatory one-cycle dwell before any semantic write.

---

## 3. What was built and measured

`ravana/src/ravana/language/candidate_gates.py` — the two label-free gates:
`gist_gate` (head names a class; head is grounded; span complete and bounded) and
`coherence_gate` (relation is a productive frame). Instrument:
`scripts/probe_gates_paired.py` (paired, McNemar) and `scripts/sweep_gate_support.py`.

Measured on **408 hand-labelled pairs** (two annotation rounds, 24 relations):

| operating point | precision | 95% CI | recall |
|---|---|---|---|
| no gates (baseline) | 0.674 | [0.627, 0.718] | 1.00 |
| gates, support ≥3 | 0.715 | [0.664, 0.762] | 0.84 |
| gates, support ≥10 | 0.741 | [0.680, 0.794] | 0.60 |
| gates, support ≥20 | 0.752 | [0.678, 0.813] | 0.42 |
| gates, support ≥80 | 0.846 | [0.703, 0.928] | **0.12** |

McNemar on kept vs dropped: **p < 0.001** — the gates demonstrably separate true from
false candidates. But **no operating point reaches precision ≥0.80 at recall ≥0.30**.

**Honest verdict:** the gates are real and significant, and they are not sufficient. At
support ≥20 the system is at 0.75 ± 0.07; at support ≥80 it is 0.85 but keeps an eighth
of the data. The remaining errors are **argument-boundary errors**, which matches
ReVerb's own error decomposition: 65% of its incorrect extractions had the right
relation phrase and the wrong argument span.

---

## 4. What the evidence does NOT support

- **"A better classifier will fix precision."** Refuted by Mintz et al.'s ablation and by
  three independent systems' recall-for-precision trades.
- **"Dependency-path features improve precision."** They improved recall 3.5x with
  precision flat; Fader et al. measured a precision *cost* on web text.
- **"Corroboration across sources fixes it."** Measured here: 0 exact-string agreements,
  and 2/7 typed agreements correct — corroboration amplifies the extractor's error model.
- **"One-trial learning is safe."** CLS theory says the opposite: fast arbitrary
  cortical writes cause interference, which is why the brain routes them through a
  replay buffer first.
- **"More labels will make GCN/PCNN work."** They need 10^4-10^5 examples; at 240 the
  linear baseline wins.

## 5. Next slice (not started)

The gates are the right *admission policy*; the remaining error is *candidate
generation*. The literature's structural fix is one proposition per clause with maximal
complete NPs (ClausIE; Del Corro & Gemulla 2013) — it removes "sq mi"/"Inc." by
construction rather than by threshold, at a cost of roughly 2-4 F1 on top of a gated base
(OLLIE's measured gain). That, plus the two-tier episodic/semantic store from §2.1, is
the next coherent slice. Per-relation precision (Snowball `pos/(pos+neg)`) is the cheap
addition once clause-level candidates exist.
