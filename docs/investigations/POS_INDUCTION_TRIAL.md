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

### Result

Appended after the run, in the next subsection.
