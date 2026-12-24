# Learning the retrieval SELECTION function from the conversation stream, without hand labels

**Date:** 2026-12-22
**Repo state read:** `C:/Users/Likhith/Documents/projects/ravana` (read-only; no code changed in this task).
**Question this doc answers:** can RAVANA generate its own (question, answer, distractor) triples from the
ingested dialogue, learn the retrieval scorer and the accept criterion from those triples with a cheap
ranking loss, and end up selecting the *right stored turn* more often than the hand-tuned BM25+boosts
scorer does — offline, CPU-only, no LLM, no hand-written templates?

**Provenance.** Empirical claims carry an inline author–year citation and a numbered `[n]` that resolves in
the Sources block. Items marked `[unverified]` are from model knowledge and were not re-fetched this
session. Numbers about RAVANA itself are measured from the committed trace (path in §1), not estimated.
Engineering choices are labelled **CHOICE**; they have no citation because they are ours.

---

## 0. Executive summary

1. **The proposal is mechanically sound but mis-scoped.** Self-generated pairs can learn a *reranker over
   interpretable features* at this corpus size; they cannot learn an embedding model. The gap is roughly
   two orders of magnitude in pairs (§3.4). The defensible version of the proposal is the small one.
2. **The brain's replay is not a label generator.** Hippocampal replay re-expresses sequences that were
   actually experienced [1][2], and its selection is biased by recency, reward change and schema
   consistency [8][9][10] — it *prioritises* stored episodes, it does not invent the answer to a question
   the animal never faced. The machine analogue that does invent supervision is hindsight relabelling [14]
   and contrastive self-supervision [15][16][17]; both work because the invented label is *derivable from
   the data by construction*, not because the model judged itself.
3. **BM25 is the correct baseline to beat and it is genuinely hard to beat at this scale.** In-domain
   gains do not transfer; across 18 zero-shot datasets BM25 remains a robust baseline and dense/sparse
   learned retrievers often fall below it, especially under domain shift [20]. There is also a capacity
   argument for *why*: a fixed-dimensional encoding needs dimensionality growing with document length to
   preserve what a sparse lexical score preserves exactly [21].
4. **What supervised retrieval actually consumed:** DPR's dual encoder was trained on ~500k question–
   passage pairs over a Wikipedia index [18]; MS MARCO passage ranking supplies 8.8M passages and 532,761
   training query–passage pairs, and ANCE mines 200 hard negatives per query, refreshing the ANN index
   every 10k steps [19][20]. Those are the numbers a "learn the retriever" plan has to be compared against.
5. **At 1e3–1e5 tokens the only model classes with a chance are:** PPMI+SVD vectors [23][24], a frozen
   pretrained embedding plus a linear probe [25][26], BM25 + a learned reranker, and a pairwise linear
   ranker over features the engine already computes. Learned sparse (SPLADE-style) [22] is out of reach at
   this size and should be rejected explicitly rather than attempted and abandoned.
6. **The measurement is the weak link, not the learning.** The frozen 154-item trace has a standard error
   of 4.0 pp (±7.9 pp at 95%). Of its 78 misses only 33 are pure selection failures; a McNemar test on 33
   discordant items needs a 25-vs-8 split to reach p<0.05 (§7.9, computed). A bare "76→84" on that trace
   would prove nothing. The recipe therefore adds a pre-registered, higher-power probe and a
   generator-swap control that distinguishes *learning to select* from *learning the pairs*.

---

## 1. The measured failure, restated precisely

Trace of record: `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl`, 154 rows, 438 turns
ingested across 19 sessions, `summary.json` reports `exact=0.4935`, `f1=0.331`. Recomputed here from the
rows:

| category | n | exact | rate |
|---|---|---|---|
| 1 (multi-hop / inference) | 32 | 8 | 0.250 |
| 2 (temporal) | 37 | 30 | 0.811 |
| 3 (open-domain / world knowledge) | 13 | 2 | 0.154 |
| 4 (single-hop factual) | 70 | 34 | 0.486 |
| 5 (adversarial / unanswerable) | 2 | 2 | 1.000 |
| **total** | **154** | **76** | **0.4935** |

Strategy attribution of the 78 misses: `participant_recall` 63 (80.8%), `temporal_recall` 9,
`memory_recall` 4, `internal_knowledge` 2. So the selection competition that matters is the one inside
`ParticipantRecall` — the loop at `ravana/src/ravana/chat/participant_recall.py` (~2264–2446) that adds
`FLOOR`, `PRED_BOOST`, `TYPE_BOOST`, `FOCUS_HEAD_BOOST`, `ECHO_BOOST`, `QUD_REF_BOOST`,
`QUD_REPLY_BOOST`, `HEARSAY_WEIGHT`, `PURPOSE_BOOST` (defined at `:1604–1613`) and ~20 inline literals on
top of `_bm25_rank`. `docs/GAP_PARTICIPANT_RECALL_MAP.md` §2.3 records that **no measurement in the
repository justifies any of those values**. That is the opening this proposal exploits: the features are
already there, the weights are not learned, and the accept threshold `FLOOR = 2.0` is a constant.

This matters for the proposal's framing. The claim under test is **not** "can we learn retrieval from
scratch" (we cannot, at this size) but "**can we replace ~30 hand-set scalars in a fixed feature
competition with weights estimated from the stream**". That is a much smaller, testable claim, and it is
the one the numbers can actually support.

---

## 2. Part 1 — replay and self-generated training signal

### 2.1 What hippocampal replay is

Place-cell ensembles that fired together during a spatial run fire together again in subsequent slow-wave
sleep, and the effect declines across the sleep session [1]. During awake rest the same sequences reappear
compressed, and they can run **in reverse**, starting at the reward location and ending at the start of the
trajectory [2]. Reverse replay is not an artefact of the sleep state: it occurs in the awake animal,
time-locked to sharp-wave ripples [5]. The compressed sequence can run forward or backward within the
same ripple [3][4], and can depict a path to a goal the animal has not yet reached [6][7]. Replay is therefore (a) *re-expression*, (b) *compressed in time*,
(c) *directionally structured and not a literal playback* — some sequences are shortcuts the animal never
ran [10].

### 2.2 What replay selects, and why that is the part to copy

Replay is not a uniform random sample of experience. It is prioritised:

- **Recency / trajectory-end.** Reverse replay initiates at the goal and runs backwards over the most
  recent path [2].
- **Reward change, not reward level.** Reverse replay rate rises when reward increases and falls when it
  decreases, while forward replay is unchanged — i.e. the prioritisation signal is a *prediction error*
  about value, not the value itself [9].
- **Schema consistency.** Newly learned goal locations are stabilised and preferentially reactivated, and
  reactivation of goal-related assemblies predicts later memory performance [8]; congruent new material is
  consolidated far faster when it fits an existing schema [11] `[unverified]`.
- **Behavioural relevance over raw exposure.** The amount of experience does not determine what is
  replayed; the animal's engagement with it does [10].

**Transferable principle:** the training signal is *stored experience replayed under a priority function*.
The priority function is the thing to design. It is not "generate new examples"; it is "choose which of
the examples you already have to rehearse, weighted by error and by how much they resemble what you will
be tested on".

**Principle that does not transfer:** the brain replays an episode *with its outcome attached*. The
reinforcement or the goal location is part of the replayed content. A self-constructed question has no
outcome until a construct defines one. This is precisely why the next subsection matters.

### 2.3 Machine-learning analogues, and which one this proposal is

| mechanism | what supervision it manufactures | cost / condition | citation |
|---|---|---|---|
| Dyna (planning with a learned model) | extra updates on simulated experience | needs a model; sample-efficiency gain | Sutton 1990/1991 [12] |
| Experience replay | re-uses stored transitions | needs a reward signal from the environment | Lin 1992 [13] |
| **Hindsight Experience Replay** | *relabels* a failed trajectory with the goal it actually achieved | label is derived by construction from the stored trajectory; no human input | [14] |
| Contrastive / InfoNCE | positive by construction (two views of one item) | needs many items per batch; collapse risk without noise | [15][16] |
| SimCSE (unsupervised) | the sentence itself as positive, dropout as the only augmentation | requires a pretrained encoder; removing dropout collapses the space | [17] |
| Hard-negative mining (ANCE) | negatives from the model's own current ranking | instabilities; needs a warm-up from BM25 negatives | [19] |
| Pseudo-relevance feedback | query expansion from top-ranked documents | classic, cheap, and *can* drift | Rocchio 1971 [27] |

The RAVANA proposal is **HER-shaped, not self-training-shaped**, and it should be described that way. The
masked attribute is the achieved goal: the stored turn contains `v`, so a query built from that turn's
context *provably* has `v`'s turn as its answer. The label is not the model's opinion about its own output
(the self-training loop that degrades [29][31]); it is a fact implied by the ingest stream. That single
distinction is what keeps §6.1's failure mode at arm's length.

### 2.4 Where the analogy breaks, stated plainly

A brain replaying a trajectory rehearses a *memory*, and the memory is the target of the retrieval system —
there is no separate query. RAVANA must manufacture the query too, and a manufactured query is not
distributed like a user's question: it is a *transcript* with a hole in it, adjacent to the answer turn.
Any scorer trained only on such queries will learn "find the turn adjacent to a turn that talks about this"
— a shortcut that is available at pair-construction time and unavailable at test time. This is the
central pitfall (§6.4) and the reason the recipe keeps a generator whose queries are *real questions* (§7.1,
G2).

---

## 3. Part 2 — how much text before a learned retriever beats BM25

### 3.1 BM25 is not a straw man

BM25 is a specific, decades-old scoring function with three constants, not a placeholder [33]. Across BEIR's 18 zero-shot datasets, BM25 is reported as a robust baseline, dense and sparse learned
retrievers "often underperform" it, and the failures concentrate under domain shift (BioASQ) and task shift
(Touché-2020); DPR generalised worst of the dense family [20]. Entity-centric questions are a documented
weak spot for dense retrievers against lexical matching [32] `[unverified]` — which is the shape of most
RAVANA questions ("when did Caroline go to the support group").

There is also a *capacity* reason, not just an empirical one. A dual encoder with encoding dimension below
the vocabulary size cannot in general preserve the distinctions a sparse bag-of-words score makes, and the
dimension needed grows with document length and with the required margin between the gold document and
lower-ranked ones; empirically BM25 outperforms a BERT dual encoder particularly on longer documents and on
tasks needing precise word-overlap detection [21]. RAVANA's task is *precise word overlap over short turns*
— the regime where the sparse score is strongest and the dense score has least room.

### 3.2 What the published systems actually spent

| system | supervision used | scale |
|---|---|---|
| DPR [18] | question–passage pairs from QA datasets | "a small number of questions and passages" by their standards: ~500k pairs `[unverified]` (abstract does not give the count; the 500k figure is the commonly reported training-set size) |
| MS MARCO passage (as used by BEIR/ANCE) [19][20] | human relevance labels | 8.8M passages, 532,761 training query–passage pairs |
| ANCE [19] | BM25 warm-up, then 200 self-mined hard negatives per query, ANN refresh every 10k steps | same 8.8M-passage corpus |
| SimCSE supervised [17] | NLI entailment/contradiction pairs | ~275k pairs `[unverified]` |
| SimCSE unsupervised [17] | none (dropout views) | still requires a pretrained BERT encoder |

The honest reading: **every published result where a learned retriever beats BM25 either pretrained on
billions of tokens or trained on ≥10^5 labelled pairs.** There is no published demonstration of a
from-scratch learned retriever beating BM25 on a 10^4-token corpus, and this document will not pretend one
exists. Sciavolino et al. [32] and the BEIR analysis [20] are the closest thing to a negative result:
the learned model loses exactly when the corpus is small, specialised, and lexically matched.

### 3.3 The regime where learned scoring *does* win at small scale

The wins at 10^3–10^4 examples are not in representation learning; they are in **combining several weak
signals whose relative weights were previously guessed**. Three literatures support this:

- **Linear models over engineered features.** Learning-to-rank over a handful of features was solved at
  this data scale long before neural IR: RankNet's pairwise logistic loss [28] `[unverified]` and the
  perceptron ranking algorithms of the early 2000s were designed for hundreds-to-thousands of judged pairs.
- **Distributional vectors from tiny counts.** PPMI with truncated SVD recovers word2vec-quality
  similarities at small corpus sizes, and the SVD-of-PPMI formulation is explicitly the low-rank
  factorisation that word2vec implicitly performs [23]; careful SVD/PPMI settings are competitive with
  word2vec/GloVe on similarity benchmarks [24]. This is the *only* embedding route that does not require
  pretraining.
- **Frozen pretrained embeddings + a linear probe.** Word2vec [25] and GloVe [26] vectors are already in
  the engine (the semantic tier); a probe over them costs a few thousand parameters and can be fitted on
  ~10^3 pairs.

### 3.4 The arithmetic for RAVANA's corpus (computed, not estimated)

438 turns at 25–45 tokens/turn is **1.1×10^4 – 2.0×10^4 tokens**. Taking the conservative 28-token estimate:
12,264 tokens. Attribute-bearing turns at a plausible 40% → 175 turns; at 5 rows per turn (1 positive +
4 negatives) that is **875 pair-rows**, at 10 rows **1,750**.

Sample-complexity rule of thumb for a linear scorer on standardised features: 30–100 examples per free
parameter. With `d = 22` features that is **660–2,200 pairs**; with `d = 12`, **360–1,200**.

So the corpus sits at roughly **1× the bottom of the band for a 22-feature linear model, and comfortably
inside it for a 12-feature model.** A bi-encoder, a SPLADE-style expansion model, or anything with ≥10^5
parameters is **two orders of magnitude short** of the 10^5–10^6 pairs those methods need. That is the
data-starvation disclosure this proposal must carry, and it is not a soft caveat: it determines the model
class.

---

## 4. Part 3 — concrete recipes at 1e3–1e5 tokens

Each row states what it costs and what it buys. Verdicts are **CHOICE**, justified by §3.

| recipe | params | pairs needed | verdict for RAVANA |
|---|---|---|---|
| **R1 PPMI + truncated SVD** [23][24] | d×V (d≈50–150) | none for fitting; pairs only for the probe | **Adopt as a feature**, not as the scorer. At 1.2×10^4 tokens the co-occurrence matrix is ~1.5k×1.5k and sparse; SVD-100 is seconds on CPU. Vectors will be noisy but usable for *within-dialogue* similarity (the closed vocabulary is what saves it). |
| **R2 word2vec on the corpus** [25] | d×V | ≥10^6 tokens for stable vectors | **Reject.** At 1.2×10^4 tokens, embeddings are dominated by singleton contexts. GloVe/word2vec *pretrained* vectors are already loaded; use those (R3). |
| **R3 Frozen pretrained vectors + linear probe** [26] | ~d | 10^3 pairs | **Adopt** for the semantic tier only: a 2–4 feature probe (max-cosine, coverage, alignment) feeding the same ranker. Do not let it dominate; §3.1 says lexical is stronger here. |
| **R4 SPLADE-style learned sparse** [22] | ≥10^5 | ≥10^5 pairs | **Reject explicitly.** Documented as rejected so it is not re-attempted. The cheap surrogate is BM25 with *learned per-component weights* — which is R5. |
| **R5 BM25 + learned reranker on constructed pairs** | 12–30 | 10^3 pairs | **Adopt as the primary path.** Identical feature set to the hand-tuned scorer, weights estimated by pairwise loss, warm-started from the hand values. |
| **R6 Pairwise linear / perceptron ranker** [28] | 12–30 | 10^3 pairs | **Adopt.** R5 and R6 are the same object; R6 names the loss family. Prefer pairwise logistic (convex, calibrated margins) over the perceptron (no margin, order-dependent). |
| **R7 Small MLP (1 hidden layer, 32 units)** | ~10^3 | 10^4 pairs | **Reject** at 875–1,750 rows: it will fit the generator's shortcuts (§6.4) before the task. |

**One sentence:** the recommendation is R5/R6 — a **pairwise linear ranker over the 22 features the engine
already computes**, warm-started from the hand-set constants, trained on machine-constructed pairs, with the
accept threshold learned in a second, 4-feature model.

---

## 5. Part 4 — the pitfalls, each with its mechanism and its guard

### 5.1 Confirmation bias and self-training degradation
Naive pseudo-labelling overfits to its own incorrect labels; the demonstrated fixes are noise injection,
mixup, and a minimum number of samples per batch [29]. At the extreme, training on recursively generated
data causes *model collapse* — tails of the distribution disappear first, then variance collapses toward a
degenerate distribution [31]. The noisy-student result is the counterexample that shows the condition:
self-training helps when the teacher is un-noised and the student *is* noised [30] `[unverified]`.
**Guard:** RAVANA's labels are constructed, not predicted (§2.3), so the confirmation loop is broken at the
source; additionally the ranker is fitted once per ingest batch, never iterated on its own outputs, and the
student-side noise is provided by holding out generators (§7.8) rather than by re-labelling.

### 5.2 Leakage from construction
Three distinct leaks, all real:
1. **Mask leakage** — the masked value `v` (or its stem, or a synonym from the same turn) survives in the
   cue, usually via the neighbouring turn. Then the pair is solvable by string match and the learned weight
   on `bm25` is inflated.
2. **Adjacency leakage** — the cue's neighbouring turns are literally adjacent to the positive in the index,
   and a `recency`/`position` feature then encodes the answer.
3. **Speaker/persona leakage** — G1 built from `"I adopted Biscuit in 2019"` leaves `Biscuit` and the first
   person in the cue, so `same-speaker` features become answers.
**Guard:** assert `v ∉ cue` at build time (count violations, fail the build above 0); require the positive
to be ≥2 turns from every cue-bearing turn for the adjacency-leak audit; forbid any feature that reads
index position relative to the cue (§7.3 list is closed and reviewed).

### 5.3 Evaluation contamination
If pairs are constructed from the same turns the frozen 154-item trace later asks about, the trace stops
being held out: the ranker has seen the gold turn *as a positive for a very similar cue*. **Guard:** split
by session, not by pair; evaluate the frozen trace once; and additionally report the trace score restricted
to questions whose gold turn lies in a session that contributed no training pairs (§7.8 L1/L5).

### 5.4 Distribution mismatch (the biggest one)
Constructed queries are transcripts-with-holes; real queries are wh-questions with presuppositions. A model
trained on the former can win the pair test and lose the trace. **Guard:** one generator (G2) uses *real
questions verbatim*, is never used for training when the target is real-question performance, and is scored
as a separate held-out set; the generator-swap matrix (§7.9 M3) makes the mismatch visible instead of
silent.

### 5.5 Ambiguous positives
A masked value can occur in several turns ("2019" appears in three). A single-positive pair then trains the
model to *reject a correct answer*. **Guard:** allow multi-positive groups; use a soft max over positives
in the loss (§7.4), and dedupe by value-string per session.

### 5.6 Threshold drift
Learning weights changes the score distribution, so a fixed `FLOOR = 2.0` becomes meaningless; optimising
the threshold on constructed pairs can buy precision by answering less, which the exact-substring metric
will happily reward. **Guard:** learn the accept criterion on a 4-feature model, then validate the *answer
rate* against the frozen trace's answer rate; a variant that improves accuracy while dropping answer rate
below the baseline's is reported as a separate line, not as a win.

---

## 6. Recipe for RAVANA

Everything below is **CHOICE** unless cited. File plan is in §8.

### 6.1 Pairs to construct — five generators, exact rules

Let a *turn* be `(session_id, turn_id, speaker, text, date)`. A *value* is a span matching one of: date,
place, proper-noun object, activity/verb-phrase head, quantity, quoted title, or person role.

| id | source turns | cue construction | positive | expected count |
|---|---|---|---|---|
| **G1 attribute** | any turn containing a value `v` for subject `s` | take the turn, delete `v`, keep the rest **verbatim** (no template, no paraphrase); append the previous turn's content words and the next turn's first clause as a context line | the turn itself | 130–220 over 438 turns |
| **G2 real question** | a turn ending in `?` or opening with a wh-word, followed by a reply | the question **verbatim** | the reply turn | 45–70 (10–15% of turns are questions) |
| **G3 first-person** | turn by speaker `s` containing `my/I` + a value | replace the pronoun with `s`'s name — a deterministic lexical substitution, no new words | the turn | 50–100 |
| **G4 temporal order** | two turns in the same session both carrying dates | `"what did <s> do before <date_a>"`, using the actual date token from the stream | the turn dated `date_a` | 30–50 |
| **G5 negative-only** | n/a | no positives; supplies random cross-session distractors | — | — |

Total positives **≈ 255–440**; at 3 negatives per positive, **1,020–1,760 pair-rows**. This lands inside the
`d=22` band of §3.4 only at its lower edge, which is why §6.3 caps `d` at 12–22 and why §6.7 has a
shrink path.

Do **not** build G1 by rewriting the turn into a question. That is a hand-written template in disguise, it
is the single largest source of distribution mismatch, and the ~420–440-turn corpus does not have enough
template diversity to average the artefact out.

### 6.2 Negative sampling — four tiers, fixed ratio

| tier | sampled from | why | share |
|---|---|---|---|
| N1 same speaker, different session-or-far turn | index filtered by speaker | forces the model not to answer "any turn by this person" | 1 |
| N2 same subject, different attribute | turns containing `s` but not `v` | the classic near-miss for "what/when did X do" | 1 |
| N3 scorer hard negative | top-5 by the *current* `w` on the cue, excluding positives | ANCE's insight, at toy scale: negatives from the model's own ranking are the ones that teach the margin [19] | 1 |
| N4 random different-session turn | uniform over other sessions | easy negative, keeps the bias term sane | 1 |

Rules: exactly 3 negatives per positive; refresh N3 every epoch (cost: 438×~350 dot products per epoch —
microseconds); **never** sample a negative that contains `v` in any surface form for a G1 row; dedupe by
`(cue_hash, positive_id, negative_id)`.

### 6.3 Model class and feature list (closed, reviewed)

`score(q, t) = w · f(q, t)`, `d = 22`, all features already computed in the `ParticipantRecall` loop:

`bm25_raw`, `bm25_expanded`, `idf_sum_overlap`, `predicate_match`, `focus_head_match`, `type_congruence`,
`purpose_match`, `qud_ref_overlap`, `qud_reply_adjacency`, `echo_stem`, `hearsay_x_speaker`,
`triple_match`, `adjacency_pair_coverage`, `neighbour_context_mass`, `recency_rank`, `same_session`,
`turn_len_norm`, `quote_binder`, `name_overlap`, `max_idf_distinctiveness`, `negation_mismatch`,
`mask_token_absent` (diagnostic only, must be 1 on every training row — see §5.2).

Each is standardised (z-score) with statistics frozen at fit time and persisted. `w` is `float64`. No
interaction terms at `d=22`; if CV says the model is underfitting, add at most 4 explicit products
(`predicate × type`, `bm25 × same_speaker`, …), never a hidden layer.

### 6.4 Loss

Multi-positive softmax over the candidate group (ListNet/InfoNCE form), which handles §5.5's multiple
correct answers:

```
L(w) = - Σ_g log( exp(s(q_g, t+_g)/τ) / Σ_{t ∈ P_g} exp(s(q_g, t)/τ) ) + λ ||w - w0||²
```

with `τ = 1`, `P_g` = the positive set plus its 3 negatives, `λ = 0.01`, and `w0` the current hand
constants (see §6.5). The pairwise-logistic (RankNet [28]) form is the acceptable fallback if `|P_g|` is
ever 1. Both are convex in `w`; a single fit has a unique optimum, so runs are byte-reproducible.

### 6.5 Update rule — and the warm start that makes the comparison honest

- Initialise `w0 = (FLOOR-scaled hand constants)`, i.e. `PRED_BOOST=2.5, TYPE_BOOST=4.0,
  FOCUS_HEAD_BOOST=4.0, ECHO_BOOST=1.5, QUD_REF_BOOST=0.5, QUD_REPLY_BOOST=3.0, HEARSAY_WEIGHT=0.7,
  PURPOSE_BOOST=5.0`, `bm25_raw = 1.0`, others 0. Dividing by the max gives a unit-scale start.
- Optimiser: full-batch L-BFGS (deterministic) or AdaGrad with `lr = 0.1`; 30 epochs max; no shuffling
  (deterministic index order), no dropout, no random init.
- **The warm start is load-bearing.** Both arms then start at the same place and the comparison measures
  *learning*, not *a different feature set*. A cold start (all zeros) is run as a secondary arm and
  reported separately, because a cold-start win could just mean "the hand weights were badly scaled".

### 6.6 Accept criterion, learned separately

Replace `FLOOR = 2.0` with a 4-feature logistic gate on `[top1 − top2 margin, top1 raw score, pool size,
question type]`, fitted on the same constructed pairs with the label "top1 is a constructed positive".
Threshold chosen on held-out folds to maximise `precision − 0.5·(1 − answer_rate)`. Then §5.6's check: the
answer rate on the frozen trace must be within ±5 pp of baseline, else the gate is refit with an
answer-rate constraint. Report both `exact` and `answer_rate`.

### 6.7 Stopping signal

Group 5-fold CV by **session**. Stop when the mean held-out NDCG@1 over 5 folds has not improved by
>0.005 for 5 consecutive epochs, or at 30 epochs. Additional hard stops (any one triggers a rollback):
a fold's held-out NDCG@1 < 0.5; any `|w_i| > 3 × |w0_i|` (single-feature dominance); a train–validation gap
> 0.15 (the §5.2/§5.4 leaks manifest here first). Persist the CV curve, all weights, and the feature
standardisation stats with the checkpoint — an unreadable weight vector is not a result.

### 6.8 Leakage guards, implemented as assertions

| id | guard | enforcement |
|---|---|---|
| L1 | session-grouped split; no session in both train and test | assert on fold construction |
| L2 | masked value and its stem absent from cue | assert at pair-build, count = 0 |
| L3 | feature provenance: no feature may read pair identity, index position relative to the cue, or the label | closed feature list + code review |
| L4 | G2 (real questions) excluded from training when the target is real-question performance | materialised as a separate split file |
| L5 | frozen 154-trace run once, at the end, reported with CI, never used for tuning | pre-registration file `pre_registered/` |
| L6 | duplicate-pair dedupe; multi-positive groups allowed | build-time |
| L7 | cross-session contamination report: trace score restricted to questions whose gold session saw no training pairs | report line |

### 6.9 The measurement that proves the scorer improved — not the pairs

Five tests, in order of what they establish:

**M1 — the frozen trace, both arms, paired.** Same 154 items, same pools, weights only difference.
Report `exact` (76/154 = 0.4935 baseline), MRR of the gold turn in the emitted pool, and the selection-only
subset (the 33 pure selection failures). Paired bootstrap, 10k resamples, 95% CI on the delta; McNemar on
discordant items.

**M2 — pre-registered power.** Computed here: SE of a 154-item binary metric at p≈0.49 is 0.040, so the
±95% CI is ±7.9 pp. On 33 discordant items, McNemar needs a **25-vs-8** split to reach p=0.005; 21-vs-12
gives p=0.16; 60 discordant items at a 65/35 split gives p=0.027. **Therefore M1 alone cannot establish a
modest win.** Pre-register a second, higher-power probe: 500 items = all G2 real questions in held-out
sessions + 300 G1 masked-attribute items from held-out sessions, scored by NDCG@1 (continuous, far more
powerful per item than a binary exact match). Report both, labelled "constructed" and "real".

**M3 — generator-swap matrix (this is the test that isolates learning from pairs).** Train on each of
{G1, G3, G4} × test on each of {G1, G2, G3, G4} plus the frozen trace. If the G1-trained scorer does not
transfer to G2 and to the trace, the gain came from the generator's shortcuts and the proposal has failed —
regardless of the G1-internal number. A diagonal-only result is the signature of learning the pairs.

**M4 — feature-set ablation.** Four cells: hand-`w`/features-22 (baseline), learned-`w`/features-22 (the
claim), learned-`w`/features-BM25-only (isolates "learning"), hand-`w`/features-12 (isolates "features").
The claim requires cell 2 > cell 1 *and* cell 2 > cell 3.

**M5 — shuffle-pair control.** Same pairs, positives permuted within session. A model trained this way must
not beat BM25; if it does, a leak in §5.2 is still open and every other number is void.

### 6.10 What would falsify the whole proposal

- G1-internal NDCG@1 rises but M3 off-diagonal stays flat → the scorer learned the generator.
- Learned weights beat baseline on the trace but the improvement concentrates in sessions that contributed
  training pairs (L7 report) → memorisation, not selection.
- The learned accept gate improves `exact` only by lowering answer rate → §5.6 failure; not a win.
- Learned `w` diverges to |w| > 3× hand values on one feature (e.g. `bm25_raw`) → the model has become a
  BM25 clone with extra steps; report as "no improvement over the hand baseline, at extra cost".

---

## 7. Implementation plan, cost, and the data-starvation bottom line

**Files (CHOICE):** `ravana/src/ravana/chat/self_pairs.py` (generators G1–G5, leakage asserts),
`ravana/src/ravana/chat/rank_learn.py` (feature extraction, loss, CV, persistence),
`ravana/src/ravana/chat/accept_gate.py`, `tools/learn_selection.py` (CLI: build → fit → CV → evaluate),
`tests/unit/test_self_pairs_leakage.py` (asserts L2/L6/L7 on synthetic streams),
`pre_registered/selection_learning_v1.md` (frozen metric, splits, stopping rule, M1–M5 before any fit).

**Cost.** Pair build: one pass over 438 turns, <1 s in pure Python. Feature extraction for ~1,750 rows × 22
features reusing existing helpers: dominated by the existing BM25 index, seconds. Fit: `d=22`, full-batch
L-BFGS, milliseconds. 5-fold CV × 3 generators × 4 test sets: still under a minute. **No GPU, no network,
no new dependency, no LLM.** Persisted artefact: 22 floats + 22 standardisation stats + 4 gate floats — a
few hundred bytes, loadable at cold boot without touching the ~200 s boot path.

**Minimum corpus, stated plainly.** A 22-feature linear scorer needs 660–2,200 pairs; this corpus yields
~1,020–1,760. That is *at or just below* the low end — sufficient to estimate 12 features well, 22 features
with wide CIs, and nothing larger. If 5-fold CV pairwise accuracy has a CI overlapping 0.5, the prescribed
response is to shrink `d` to 8–12 by dropping correlated features (§6.3), not to add data that does not
exist. Any plan that requires a bi-encoder, SPLADE, or a pretrained retriever is **two orders of magnitude**
short of the ~10^5 pairs those methods need [18][19][20][22], and should be rejected on that arithmetic
rather than attempted.

**What this doc does not claim.** It does not claim the constructed pairs are distributionally like user
questions (§5.4), that a learned linear scorer will beat BM25 on category 1 or 3 questions (both are
reasoning/knowledge failures, not selection), or that a win at this scale generalises to a corpus 100×
larger. It claims a small, falsifiable improvement in *selection within the `ParticipantRecall`
competition*, measured with a pre-registered protocol, and it names the test that would show the
improvement came from the pairs instead.

---

## Sources

◦ = bibliographic record not re-fetched this session (author/year/journal only; no page-level claim rests on it).

[1] Wilson, M. A. & McNaughton, B. L. (1994). Reactivation of hippocampal ensemble memories during sleep. *Science* 265(5172), 676–679. https://pubmed.ncbi.nlm.nih.gov/8036517/
[2] Foster, D. J. & Wilson, M. A. (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature* 440, 680–683. https://www.nature.com/articles/nature04587
[3] Nádasdy, Z., Hirase, H., Czurkó, A., Csicsvari, J. & Buzsáki, G. (1999). Replay and time compression of recurring spike sequences in the hippocampus. *Journal of Neuroscience* 19(21), 9497–9507. ◦
[4] Diba, K. & Buzsáki, G. (2007). Forward and reverse hippocampal place-cell sequences during ripples. *Nature Neuroscience* 10, 1241–1242. ◦
[5] Davidson, T. J., Kloosterman, F. & Wilson, M. A. (2009). Hippocampal replay of extended experience. *Neuron* 63(4), 497–507. ◦
[6] Pfeiffer, B. E. & Foster, D. J. (2013). Hippocampal place-cell sequences depict future paths to remembered goals. *Nature* 497, 74–79. ◦
[7] Ólafsdóttir, H. F., Barry, C., Saleem, A. B., Hassabis, D. & Spiers, H. J. (2015). Hippocampal place cells construct rewarding trajectories that rely on a cognitive map. *Current Biology* 25(11), 1469–1476. ◦
[8] Dupret, D., O'Neill, J., Pleydell-Bouverie, B. & Csicsvari, J. (2010). The reorganization and reactivation of hippocampal maps predict spatial memory performance. *Nature Neuroscience* 13, 995–1002. https://www.bndu.ox.ac.uk/sites/default/files/pdfs/dupret2010natneurosci.pdf
[9] Ambrose, R. E., Pfeiffer, B. E. & Foster, D. J. (2016). Reverse replay of hippocampal place cells is uniquely modulated by changing reward. *Neuron* 91(5), 1124–1136. https://doi.org/10.1016/j.neuron.2016.07.047
[10] Gupta, A. S., van der Meer, M. A. A., Touretzky, D. S. & Redish, A. D. (2010). Hippocampal replay is not a simple function of experience. *Neuron* 65(5), 695–705. https://pmc.ncbi.nlm.nih.gov/articles/PMC4460981/
[11] Tse, D. et al. (2007). Schemas and memory consolidation. *Science* 316(5821), 76–82. ◦
[12] Sutton, R. S. (1991). Dyna, an integrated architecture for learning, planning, and reacting. *SIGART Bulletin* 2(4), 160–163. ◦
[13] Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning* 8, 293–321. ◦
[14] Andrychowicz, M. et al. (2017). Hindsight Experience Replay. *NeurIPS 2017*. https://arxiv.org/abs/1707.01495
[15] van den Oord, A., Li, Y. & Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748. ◦
[16] Chen, T., Kornblith, S., Norouzi, M. & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML 2020*. ◦
[17] Gao, T., Yao, X. & Chen, D. (2021). SimCSE: Simple contrastive learning of sentence embeddings. *EMNLP 2021*. https://arxiv.org/abs/2104.08821
[18] Karpukhin, V. et al. (2020). Dense Passage Retrieval for open-domain question answering. *EMNLP 2020*. https://arxiv.org/abs/2004.04906
[19] Xiong, L. et al. (2021). Approximate nearest neighbor negative contrastive learning for dense text retrieval. *ICLR 2021*. https://arxiv.org/abs/2007.00808
[20] Thakur, N., Reimers, N., Rücklé, A., Srivastava, A. & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. *NeurIPS 2021 Datasets & Benchmarks*. https://arxiv.org/abs/2104.08663
[21] Luan, Y., Eisenstein, J., Toutanova, K. & Collins, M. (2021). Sparse, dense, and attentional representations for text retrieval. *TACL* 9, 329–345. https://aclanthology.org/2021.tacl-1.20/
[22] Formal, T., Piwowarski, B. & Clinchant, S. (2021). SPLADE: Sparse lexical and expansion model for first stage ranking. *SIGIR 2021*. https://arxiv.org/abs/2107.05720
[23] Levy, O. & Goldberg, Y. (2014). Neural word embedding as implicit matrix factorization. *NeurIPS 2014*. ◦
[24] Levy, O., Goldberg, Y. & Dagan, I. (2015). Improving distributional similarity with lessons learned from word embeddings. *TACL* 3, 211–225. ◦
[25] Mikolov, T., Sutskever, I., Chen, K., Corrado, G. & Dean, J. (2013). Distributed representations of words and phrases and their compositionality. *NeurIPS 2013*. https://arxiv.org/abs/1310.4546
[26] Pennington, J., Socher, R. & Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP 2014*. ◦
[27] Rocchio, J. J. (1971). Relevance feedback in information retrieval. In *The SMART Retrieval System*, Prentice-Hall. ◦
[28] Burges, C., Shaked, T., Renshaw, E., Lazier, A., Deeds, M., Hamilton, N. & Hullender, G. (2005). Learning to rank using gradient descent (RankNet). *ICML 2005*. ◦
[29] Arazo, E., Ortego, D., Albert, P., O'Connor, N. E. & McGuinness, K. (2020). Pseudo-labeling and confirmation bias in deep semi-supervised learning. *IJCNN 2020*. https://arxiv.org/abs/1908.02983
[30] Xie, Q., Luong, M.-T., Hovy, E. & Le, Q. V. (2020). Self-training with noisy student improves ImageNet classification. *CVPR 2020*. ◦
[31] Shumailov, I., Shumaylov, Z., Zhao, Y., Gal, Y., Papernot, N. & Anderson, R. (2024). AI models collapse when trained on recursively generated data. *Nature* 631, 755–759. https://www.nature.com/articles/s41586-024-07566-y
[32] Sciavolino, C., Zhong, Z., Lee, J. & Chen, D. (2021). Simple entity-centric questions challenge dense retrievers. *EMNLP 2021*. ◦
[33] Robertson, S. & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval* 3(4), 333–389. ◦

**Internal records cited:** `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl` (+ `summary.json`); `docs/GAP_PARTICIPANT_RECALL_MAP.md` §2.1–2.3 (the ten named constants and the ~20 inline literals, and the finding that none is measurement-justified); `ravana/src/ravana/chat/participant_recall.py` `:1604–1613` (constants), `:2280–2446` (the competition loop, feature sites).
