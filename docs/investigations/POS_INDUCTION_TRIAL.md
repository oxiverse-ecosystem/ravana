# POS induction trial — the representation is wrong, not just the labels

Trial of D22 step 2 (replace the hand POS lexicon with an inducer).
Probe: `scripts/probe_pos_induction.py`. Corpus: `docs/**/*.md` +
`ravana/src/**/*.py` (555,253 tokens, 20,455 distinct words).

## What was tested

Two signals from local context frequency:

- **verb evidence** — word follows `to` or a modal (`will/can/could/should/...`)
- **noun evidence** — word follows a determiner (`the/a/an/this/...`)

A per-word label is assigned by whichever evidence is larger.

## Result 1 — the per-word classifier is not good enough

| | count |
|---|---|
| fixes a wrong hand label | 2 (`detect`, `carry`) |
| agrees with a correct hand label | 3 |
| induced **wrong** | **5** (`form`, `split`, `run`, `change`, `heat`) |

So a simple per-word distributional classifier does not beat the hand lexicon on
this corpus. Taken alone that would argue *for* keeping the handwritten labels.

## Result 2 — but the labels were never the problem: the representation is

| word | n | verbFrac | nounFrac | verdict |
|---|---|---|---|---|
| form | 306 | 0.30 | 0.70 | **AMBIGUOUS** |
| run | 1344 | 0.17 | 0.83 | mostly noun |
| change | 596 | 0.24 | 0.76 | mostly noun |
| split | 191 | 0.23 | 0.77 | mostly noun |
| build | 193 | 0.86 | 0.14 | mostly verb |
| learn | 853 | 0.98 | 0.02 | mostly verb |
| detect | 76 | 0.95 | 0.05 | mostly verb |
| carry | 122 | 0.85 | 0.15 | mostly verb |
| ocean | 126 | 0.10 | 0.90 | mostly noun |
| heat | 34 | 1.00 | 0.00 | mostly verb |

`form` occurs 30% in verb frames and 70% in noun frames. **No single label is
correct for it**, and the same is true of `run`, `change` and `split` in this
corpus. A static word→POS dictionary is therefore the wrong data structure: it
must be wrong for every ambiguous word, no matter how carefully it is authored.

That is a stronger conclusion than "the labels are wrong". It means replacing the
hand labels with better hand labels would also fail.

## Result 3 — the corpus decides, so induction must run on the corpus in use

`run`, `change` and `split` come out *mostly noun* here because this corpus is
code documentation ("a run of the script", "the change is", "a split"). In
child-directed speech they would be mostly verbs.

Consequences:

1. POS induction is only meaningful relative to the text the system actually
   reads. Inducing on one corpus and applying to another reproduces the original
   error in a new form.
2. Any fixed lexicon — hand-made or induced-once — drifts from the corpus. The
   induction has to be **online**, over the input stream, not a build step.

## What to build instead

Assign the category **per occurrence**, from the frame it appears in, not per
word:

- `to form` → verb; `the form` → noun; both correct, same word.
- This is Mintz's frequent-frame evidence (2003, *Cognition* 90:91) used the way
  it was intended: as a contextual cue, not a clustering key.

The hand lexicon's real defect is that it answers "what is this word?" when the
system needs "what is this word doing *here*?"

## Honest limits

- The two-evidence discriminator cannot separate adjective/adverb at all.
- `heat` at verbFrac 1.00 in this corpus is corpus-specific ("heat" as verb in
  physics prose); it says nothing about English.
- No gold-standard per-occurrence annotation was used, so accuracy of a
  per-occurrence classifier is **unmeasured** — only the ambiguity structure and
  the per-word failure are measured here.

## Falsifier

If a per-occurrence frame classifier, evaluated on hand-checked occurrences, does
not beat the static lexicon on ambiguous words (`form`, `run`, `change`, `split`),
then context does not carry enough signal here and D22 step 2 needs a different
mechanism (e.g. an induced category inventory with soft membership rather than a
hard per-token label).

## Attempt to size the damage — and why the number is rejected

I tried to scale the finding from 6 words to the whole lexicon
(`scripts/probe_pos_lexicon_harm.py`): for every `_concept_pos` entry, compare the
stored label against frame evidence in a 555K-token corpus.

Reported output: 98 entries checked, 9 contradicted (9%), occurrence-weighted
mislabel rate 9.1% of 27,864 occurrences.

**That figure is an artefact of the instrument and is not a finding.** The
offenders show why:

| word | stored | verbFrac | why the test is wrong |
|---|---|---|---|
| `learning` | verb | 0.05 | a verb appears as "is learning"; the test only sees `to X` / `will X` |
| `used` | verb | 0.00 | passive "is used" — invisible to the test |
| `different` | noun | 1.00 | an adjective; "different to" is not a verb frame |
| `now` | noun | 0.60 | an adverb |
| `rather` | noun | 0.60 | a discourse connective |

So the 9.1% mixes genuine errors (`land`, `include`, `changes`) with heuristic
failures on passives, gerunds, adjectives and adverbs. **No quantified harm rate
is established.** The only thing measured here with confidence is the *ambiguity*
structure in the previous section, which does not depend on this heuristic
(`form` shows both verb and noun frames regardless of what the test misses).

## What this implies for the fix

A two-signal heuristic is not a POS tagger. Distinguishing `is used` (verb,
passive) from `the used car` (adjective) requires auxiliary/participle context, and
distinguishing `is learning` from `machine learning` requires the copula. The real
method is the one the literature uses — full distributional clustering over local
context (Redington, Chater & Finch 1998) or frequent-frame clustering
(Mintz 2003) — producing a category inventory, not a hand-written discriminator.

That is a bigger piece of work than replacing a dictionary, and it should be sized
as such rather than started as a two-line heuristic.

## The proper method works — frequent frames, no annotation

`scripts/probe_frequent_frames.py` implements Mintz's frame clustering directly:
take the ordered context pair around a slot, collect the words that fill it. No
labels, no discriminator, no threshold on parts of speech.

Top frames on the same 556K-token corpus:

```
the _ is    (n=1677, 540 members)  decoder, gate, fix, mechanism, capability,
                                   gap, failure, change, chain, subject     [nouns]
the _ of    (n=690,  287 members)  number, feeling, source, role, psychology,
                                   unit, opposite, absence, shape            [nouns]
not _ the   (n=665,  312 members)  in, just, change, make, by, from, contain,
                                   move, to                                  [verbs/function]
line _ class(n=877,  277 members)  agent, agentstate, metacognition,
                                   beliefconfig, conflictsignal              [code classes]
```

The categories are coherent by inspection, and they were not authored. This is the
result that matters: **the two-signal heuristic failed where frame clustering
succeeds**, because the frame carries the whole local context rather than two
hand-picked neighbours.

## What this settles about step 2 of the D22 migration

- The static lexicon is the wrong representation (ambiguity, measured).
- A hand-written discriminator does not fix it (measured, with the reason).
- Frame clustering produces coherent categories without annotation (measured).
- Therefore the replacement is **frame clustering over the input stream**, giving
  a category inventory plus per-occurrence assignment — not a better dictionary.

Remaining work before it can replace `_concept_pos`: cluster membership needs to
be attached per occurrence at inference time, and the engine has to consume the
induced inventory instead of the hand table. Both are package changes and need
sign-off; nothing here touched the package.

## Task 4a preregistration — frequent-frame inducer falsifier (2026-12-08)

Written before the falsifier measurement was run, and before the hand-checked
set was labelled. This fixes the protocol; results are appended below, not
edited into this section.

### What 4a lands (and does not)

- `ravana/src/ravana/language/frequent_frames.py`: Mintz (2003) frequent-frame
  clustering promoted from `scripts/probe_frequent_frames.py` into a package
  module. It consumes a token stream **online** (counts accumulate per observed
  sequence), and assigns a category **per occurrence** from the frame
  `(left, right)` the word occurs in. A category is a frequent frame. There is
  no word→POS output of any kind.
- Home is `language/`, not `learn/`: the consumers of `_concept_pos`
  (`syntactic_cell_assembly`, `cerebellar_ngram`, `surface_realizer`,
  `prefrontal_workspace`) all live in `language/`; this supplies the same
  kind of representation they consume. `learn/` holds learning mechanisms
  (intake, plasticity), not linguistic representations.
- Defaults carry over from the probe: `min_frame_count=15` (the probe's MIN
  on this corpus), `min_frame_members=2` (a category needs at least two
  distinct fillers; a single-member frame is a collocation — the probe's own
  skip rule for display).
- One disclosed deviation from the probe tokenizer: the module tokenizes with
  `[a-z]+(?:['-][a-z]+)*`, which keeps one-letter words. The probe regex
  required ≥2 letters, so `a`/`i` could never appear in a frame — frames like
  `to _ a` were unrepresentable. Sequences are also bounded (a frame is never
  taken across a sequence boundary), where the probe ran over one flat stream.
- `_concept_pos` and every consumer are **untouched** in 4a. Swapping the
  consumer is 4b, behind a flag, only after this falsifier passes.

### Falsifier protocol (fixed before running)

Question (from "Falsifier" above): on hand-checked occurrences, does the
per-occurrence frame classifier beat the static lexicon on the ambiguous
words `form`, `run`, `change`, `split`?

- **Induction corpus:** `docs/**/*.md` + `ravana/src/**/*.py` (the corpus
  stated at the top of this doc), tokenized and sequenced by the module
  itself. The inducer observes every sequence, unlabeled, with module
  defaults. Gold labels are never visible to the inducer. (Batch-after-stream,
  as in Mintz-style clustering; a strictly prequential protocol is a 4b
  question.)
- **Hand-checked set:** occurrences of the exact tokens `form`, `run`,
  `change`, `split` in `docs/**/*.md` sentences, taken by deterministic
  stride sampling (up to 48 per word), each labelled `noun` / `verb` /
  `other` by reading its sentence. Single annotator (this session, reading
  each context); the inducer's output was not consulted while labelling.
  `other` (adjective/gerund/unclear) occurrences are excluded from the
  primary metric and counted in the report.
- **Split:** within each word × gold-class cell, occurrences alternate
  calibration / eval in corpus order (even → calibration, odd → eval).
- **Category→gold mapping:** majority gold label of a category in the
  calibration half. Ties and categories unseen in calibration are
  *unassigned*. The mapping is an evaluation translation fitted on
  calibration data only; the inducer itself uses no labels.
- **Baseline:** the static lexicon exactly as seeded — `classify_word_pos`
  in `ravana/chat/constants.py`, which is the logic `_build_concept_pos`
  implements (`form`/`run`/`split` → noun, `change` → verb). The engine is
  not booted for this measurement (single-engine rule); the baseline is the
  seed function, stated here so the comparison is attributable.
- **Primary metric:** accuracy pooled over the four words on the eval half.
  Unassigned inducer predictions count as **incorrect** (conservative).
  **Pass iff inducer accuracy > static accuracy.**
- **Also reported:** per-word accuracies, coverage (fraction assigned),
  accuracy on assigned occurrences only, per-class counts, exclusions.
- **No tuning after the fact:** thresholds and protocol above are fixed. If
  it fails, 4a stops here — no consumer swap (4b), and D22 step 2 needs soft
  cluster membership instead of a hard per-token label (per the falsifier
  above). A genuine implementation bug (contradicted by the module's fixture
  tests) may be fixed and the measurement re-run, with the fix disclosed.

### Result — FAIL (2026-12-08)

Run once, exactly as preregistered (`scripts/measure_frequent_frame_falsifier.py`,
gold in `scripts/frequent_frame_handchecked.json`: 182 occurrences, 160
noun/verb + 22 other excluded; 82 calibration / 78 eval).

| word | n (eval) | induced | static | coverage | assigned-acc |
|---|---|---|---|---|---|
| form | 22 | 0.0000 | 0.9545 | 0.0000 | — |
| run | 20 | 0.0000 | 0.4500 | 0.0000 | — |
| change | 20 | 0.0500 | 0.2000 | 0.0500 | 1.0000 (n=1) |
| split | 16 | 0.0000 | 0.6875 | 0.0000 | — |
| **pooled** | **78** | **0.0128** | **0.5769** | **0.0128** | 1.0000 (n=1) |

**Verdict: FAIL.** Induced 0.0128 vs static 0.5769. The per-occurrence
exact-frame classifier does not beat the static lexicon on the ambiguous
words. By the preregistered rule: **4b does not proceed** — no consumer
swap. `_concept_pos` is untouched and remains the production path.

#### Diagnosis (why, and why it is not a bug)

- Corpus: 590 tracked files, 1,241,700 tokens, 249,205 sequences; 4,407
  frequent frames at defaults. The counter is correct — `(the, is)` totals
  2,374 with 654 members, consistent with the probe's flat-stream count.
- The failure is category repeatability. For hand-checked occurrences the
  median frame total is **1**; 135/160 sit in frames occurring <15 times,
  43 in frames occurring exactly once. Example: `to form syntactic
  categories` — frame `(to, syntactic)` totals 7, below threshold.
- Only 21/160 labelled occurrences fall in a frequent frame at all
  (frame-assigned coverage 19.3% before mapping). Calibration exposed just
  6 mapped categories; eval's frequent-frame occurrences span 15 distinct
  categories, each seen once — the calibration mapping covered exactly 1
  of 78 eval occurrences. Exact `(left, right)` pairs attached to content
  words essentially never repeat in prose, so a category inventory of
  exact frames does not transfer from calibration to eval.
  The "assigned accuracy 1.0000" is n=1 and means nothing.

#### Retraction

The section above, "The proper method works — frequent frames, no
annotation", concluded that frame clustering succeeds where the
two-signal heuristic failed, on the evidence that frequent frames' member
lists look coherent (`the _ is` → nouns). **That conclusion, read as
"frequent frames are a working per-occurrence replacement for the static
lexicon", is retracted.** Member-list coherence by eye is real (the probe
still reproduces it), but coherent member lists do not make a usable
per-occurrence classifier: at exact-frame granularity the categories do
not repeat enough in prose to assign occurrences. What survives is only
the weaker claim: frequent frames exist and their fillers are coherent
categories.

#### Consequence for D22 step 2

Per the falsifier stated at the top of this doc: context at exact-frame
granularity does not carry enough usable signal here, so step 2 needs a
different mechanism — most plausibly Mintz's category formation proper
(frames clustered by shared fillers, giving soft/coarser membership, e.g.
`(the,is)`/`(the,of)`/`(a,of)` as one noun-ish category), preregistered
as a new experiment before any consumer work. Thresholds were not tuned
and the protocol was not re-run with looser settings; there is no second
attempt hidden in this result.

The module lands as a tested counting instrument (9 unit tests) with no
consumer. That is deliberate: the frame-counting substrate is what a
soft-membership redesign would build on, and the falsifier artifacts
(hand-checked set + measurement script) are the honest record of why the
hard-label version was stopped.

## Task 4a-v2 preregistration — clustered soft frames (2026-12-08)

Written before the v2 probe was built or run. Development may use the
calibration half and unlabeled corpus statistics only; the eval half is
computed **once**, after a committed amendment recording the final spec.

### Why v2 is a different mechanism, not a retune

v1 failed on category repeatability: exact `(left, right)` pairs attached
to content words occur once or twice in prose. v2 attacks exactly that:
neighbours are generalized, and frequent frames are **clustered by shared
fillers** (Mintz's category formation), with soft fallback assignment for
occurrences whose exact generalized frame is infrequent. No v1 threshold
is loosened; the pass bar below is stricter than v1's.

### Fixed structure

1. **Corpus/sequencing:** identical to the v1 falsifier (tracked
   `docs/**/*.md` + `ravana/src/**/*.py` via `git ls-files`, module
   tokenizer and sentence sequencing), so induction is comparable.
2. **Generalized frames:** `gen(w) = w` if `w` is among the W most frequent
   stream words, else `<other>`; `gf = (gen(left), gen(right))`.
   W is fixed at **300** here, a priori (frequency rank only — no hand
   list; the top of any corpus's frequency list is overwhelmingly
   closed-class). An amendment before the eval run may change W only on
   calibration/unlabeled evidence, with the reason recorded.
3. **Frequent generalized frames:** total ≥ 15, distinct fillers ≥ 2
   (carried from v1/probe).
4. **Clustering:** deterministic leader clustering over frequent
   generalized frames in `(-total, frame)` order. Frame vector = filler
   counts (square-root scaled, L2-normalized); a frame joins the first
   cluster whose centroid cosine ≥ T, else starts a new cluster.
   T is selected on the calibration half from the grid
   {0.1, 0.2, 0.3, 0.4, 0.5} (recorded in the amendment; eval untouched
   during selection).
5. **Soft assignment:** an occurrence's generalized frame, if frequent,
   weights its cluster 1.0. Otherwise, frequent generalized frames
   sharing its gen-left or gen-right neighbour vote for their clusters
   with weight `sqrt(frame_total)`; weights normalize over clusters.
   No candidate frames → unassigned.
6. **Mapping:** cluster → majority gold on calibration occurrences
   (soft weights accumulate votes); tied clusters unmapped. Predicted
   gold = argmax over golds of summed weights of clusters mapped to
   them; zero mapped weight → unassigned → incorrect.

### Evaluation (same hand-checked set, same split as v1)

- Identical alternating calibration/eval split per word × gold cell
  (`scripts/frequent_frame_handchecked.json`, frozen).
- **Primary:** balanced accuracy (mean of noun-recall and verb-recall,
  pooled over the four words). **Pass iff induced balanced accuracy >
  static balanced accuracy AND induced pooled accuracy > static pooled
  accuracy.** (v1 static: pooled 0.5769, balanced ≈0.455 — pooled alone
  flatters a noun-biased baseline on noun-heavy gold.)
- Also reported: per-word accuracies, coverage (mapped fraction),
  cluster count/sizes, T selected and its calibration numbers.
- **Stop rule:** if v2 fails, per-occurrence POS from local context at
  this corpus scale is closed — no v3, no threshold shopping. Effort
  moves to Task 5 (learned concepts). If v2 passes, the probe is
  promoted to the package module in a separate, tested step (probe
  before package); 4b consumer swap remains a further flagged step.

### Spec amendment (pre-eval, 2026-12-08)

Calibration-half results (mapping fitted on calibration, so these are
in-sample and optimistic; eval half not computed yet). Corpus: 591 tracked
files, 1,243,871 tokens; 3,624 frequent generalized frames at W=300.
Static on calibration: pooled 0.5732, balanced 0.4492 (n=82).

| T | clusters | calib balanced | calib pooled | coverage |
|---|---|---|---|---|
| 0.1 | 160 | 0.4038 | 0.5488 | 0.7195 |
| 0.2 | 447 | 0.4038 | 0.5488 | 0.7195 |
| 0.3 | 965 | 0.4492 | 0.5732 | 0.7195 |
| 0.4 | 1530 | 0.4492 | 0.5732 | 0.7195 |
| 0.5 | 2094 | **0.4720** | **0.5854** | 0.7195 |

- **Selected T = 0.5** by the preregistered rule (max calibration balanced
  accuracy, tie → larger T). W stays 300; no other parameter changed.
- Recorded caveats, before eval: T=0.5 is the grid edge (finer clustering
  trended better on calibration, but the grid was fixed in the
  preregistration and is not extended after seeing calibration results);
  the calibration margin over static is small (+0.023 balanced) and
  in-sample, so an eval regression is entirely possible. Coverage 0.7195
  at all T (vs v1's mapped 1.3% on eval) shows the soft fallback assigns;
  assignment quality is what eval will judge.
- Implementation tie-handling, as built: gold-weight ties predict
  unassigned (incorrect); cluster gold-vote ties leave the cluster
  unmapped.

### Result — FAIL (2026-12-08)

Single eval run at T=0.5 (`probe_frequent_frame_clusters.py --eval 0.5`),
after the amendment commit above. Eval n=78.

| word | n | pooled | balanced | coverage |
|---|---|---|---|---|
| form | 22 | 0.4545 | 0.2381 | 0.5000 |
| run | 20 | 0.3000 | 0.3232 | 0.4500 |
| change | 20 | 0.4000 | 0.2500 | 0.5000 |
| split | 16 | 0.4375 | 0.3182 | 0.5000 |
| **induced pooled** | **78** | **0.3974** | **0.2870** | 0.4872 |
| static (same eval) | 78 | 0.5769 | 0.4549 | — |

**Verdict: FAIL on both criteria** (balanced 0.2870 vs 0.4549; pooled
0.3974 vs 0.5769), and not close. Calibration's in-sample 0.4720 balanced
(vs static's 0.4492 on the same half) did not transfer: out-of-sample the
cluster→gold mapping collapses (2,092 clusters, 82 calibration occurrences
— most clusters carry zero or one calibration vote, mapped coverage falls
0.72 → 0.49, and mapped assignments are wrong more often than the static
lexicon). Even at coarse T (160 clusters) calibration never beat static
out-of-sample-style margins; there was no T in the grid with real signal.

**Stop rule executed.** Per-occurrence POS induction from local context,
at this corpus scale, is closed: v1 exact frames failed on repeatability,
v2 generalized+clustered frames fail on assignment quality. No v3, no
threshold shopping, no package promotion (the v2 code stays a `scripts/`
probe — probe-before-package means a failed probe does not become a
module). `_concept_pos` remains the production path; the v1 counting
module remains as an instrument only. D22's remaining step-2 content
(learned categories) now lives or dies with Task 5's concept learning,
where category structure is a by-product of concept formation rather
than a per-token tagging problem.

## Task 5 scoping measurement (2026-12-08)

`scripts/measure_concept_cooccurrence_scoping.py` — measurement only, no
learner built. Same tracked corpus (591 files, 1,243,871 tokens);
test = every 10th sequence; window ±5; plain PMI top-10 associates;
training fractions are prefixes of the train pool.

| fraction | train tokens | types | token coverage | pair coverage | PMI recall@10 |
|---|---|---|---|---|---|
| 0.01 | 8,353 | 1,669 | 0.6436 | 0.6567 | 0.0204 |
| 0.05 | 56,177 | 6,592 | 0.8696 | 0.8783 | 0.0186 |
| 0.20 | 257,986 | 13,876 | 0.9520 | 0.9558 | 0.0188 |
| 0.50 | 631,796 | 21,024 | 0.9812 | 0.9827 | 0.0205 |
| 1.00 | 1,119,150 | 26,963 | 0.9909 | 0.9910 | 0.0220 |

Reference: clean-store seed inventory = 322 labels
(`MEASUREMENT_HYGIENE_LEARNING_STATE.md`). The seed set itself is built
inside engine seeding paths, not a pure data list, so it is a size
reference only here (extracting it without booting the engine was not
attempted).

Findings, stated with their limits:

- **Coverage is not the bottleneck at this scale.** Token coverage reaches
  0.87 by 56K tokens and 0.99 at full stream; even 1% of the stream
  (8.4K tokens) already exposes 1,669 types — 5× the 322-label seed.
  Whatever limits concept learning here, it is not raw token volume for
  *this* closed technical vocabulary (1.24M tokens is at the low end of
  the human 10⁶–10⁷ range, but this corpus is narrow-domain prose+code,
  not open child-directed speech — do not generalize the saturation).
- **Plain PMI association quality is.** Recall@10 is flat (~0.02) across a
  100× volume increase. Volume does not rescue a weak association measure:
  PMI's rare-context bias (top associates dominated by infrequent words)
  is a known failure mode, and window pairs here include fragmented code
  sequences. This scoping used plain PMI deliberately as the naive
  baseline; **Task 5's preregistered falsifier must specify a better
  association measure** (e.g. PPMI/NPMI with a minimum count, possibly
  restricted to prose content words) and beat both this curve and the
  seed baseline on held-out pairs. A flat-0.02 predictor beating nothing
  is the bar to clear, stated before building anything.
