# Plan: acquiring an attribute-type inventory (RAVANA, no LLM)

Status: **specification, ready to implement.** Everything in §1 is measured on this
repo; §2–§4 are the build; §5 are the gates that decide whether each stage survives.

---

## 1. What is measured (the justification, not the motivation)

### 1.1 The retrieval ceiling

Held-out dialogues (LoCoMo 5–9, cats 1+4, n=560), every arm capped at 12 tokens so no
length effect can leak in — the cap exists because a learned reranker's apparent +15
items turned out to be exactly that (docs/PARTICIPANT_RECALL.md §4d).

| fact | value |
|---|---|
| questions with ANY clause containing the gold verbatim (12-token cap) | 143/560 (26%) |
| same, uncapped | 175/560 (31%) |
| current top-1 selection (BM25 over the participant's clauses) | 72–74/560 (13%) |
| gold answer present in the reply, benchmark slice (conv-0) | exact 0.130 |

So a perfect selector over retrieved clauses caps at **26%**; we convert ~51% of that.
Composition from multiple clauses is the only route past 26%.

### 1.2 Every typing mechanism tried, and what it scored

All at 12-token cap, held out, weight-swept against the identical BM25 arm:

| mechanism | top-1 (baseline 72–74) |
|---|---|
| GloVe max word-pair cosine | flat, lost 1 cat-1 item |
| GloVe phrase centroid | 73 / 73 / 73 / 72 |
| induced PPMI+SVD vectors (per dialogue) | 73 / 73 / 73 / 72 |
| discrete type equality, k-means k=60 / k=200 | 72 / best 74 |
| definitional bridge over `data/definitions.jsonl` | 72 → 54 (degrades) |
| question frame → expected answer frame | 73 (no change) |
| **seeded prototype typing, margin + abstention** (the algorithm the literature recommends at this scale) | 74 / 73 / 73 / 70 |
| same, as a **hard admissibility filter** | **46** (much worse) |
| slot table `(owner, attribute, value)`, answer = value | 1/70 on conv-0 vs 6/70 |

### 1.3 Why typing has no leverage *yet* — the two numbers that matter

* Typed-token coverage: **47.3%** of clause tokens receive a type; 52.7% abstain.
* Of 229 questions whose attribute *did* type, the gold clause carries that type in
  **131 (57.2%)**.

A constraint that is wrong 43% of the time on the gold cannot filter: the hard-filter
arm dropped to 46/560 because it removes golds at nearly the same rate as distractors.
**The binding constraint is type COVERAGE, not the scoring rule.** That is what the
build below changes.

### 1.4 Corpus size: what is available vs what the methods need

| source in repo | tokens |
|---|---|
| `data/definitions.jsonl` (595,937 records, dedup → 2,576 concepts) | ~2.75M |
| `data/corpora/teen_seeds.txt` + gutenberg + shakespeare + wikipedia_descriptions | ~1.5M |
| **total local** | **~4.2M** |

Required, with sources (docs/TYPE_INDUCTION_ALGORITHMS.md):

| method | minimum corpus |
|---|---|
| seeded prototype typing (GloVe) | ~6k (works today) |
| selectional preference / frame mining + EM filler classes (Resnik 1996; Mintz 2003) | **~1e6** (11/16 argument pairs on 1M Brown corpus) |
| PPMI + truncated SVD (Levy & Goldberg 2014) | 1e7 at/below chance; 1e8 credible |
| Brown clustering | 1e7 usable, 4e7 for cited quality |

**Consequence: frame mining is the only induction method that our corpus can support,
and it is also the one that produces exactly what is missing — filler classes per
(predicate, role).** Defer PPMI/SVD and Brown until ≥1e7 tokens exist.

---

## 2. The mechanism to build

Brain constraint (docs/BRAIN_TYPE_ACQUISITION.md): types are acquired slowly from many
exposures, held as graded membership with abstention, consolidated separately from the
episodic record, and promoted only after k independent consistent observations.

### 2.1 Structures (all persistable, no model)

```
TypeLexicon            word -> list[(class_id, weight)]          # graded, not argmax
SlotInventory          (predicate, role) -> {count, classes}     # learned observation table
EventRecord            episode_id, owner, predicate, role_fillers, value_span, session,
                       date, source(speaker|reported), span      # append-only
ClassPromotion         class_id, members, support, first_seen, promoted_at
```

### 2.2 Update rules

1. **Encode (per clause, existing participant index):** store an `EventRecord` with
   the predicate lemma and the filler spans. Never mutate; corrections chain.
2. **Count (per observation):** `SlotInventory[(pred, role)].count += 1` and record the
   filler's current class vector. One exposure per occurrence (episodic analogue:
   exemplars are kept verbatim, never averaged).
3. **Promote (consolidation pass, off the answer path):** when a filler class has
   `support >= k` independent observations in a slot, copy it into `TypeLexicon` with
   `weight = support / (support + 5)` (graded). k=10 for recognition, k=30 for
   distribution (brain brief).
4. **Read (query time):** type the question's attribute by the same lexicon; obtain a
   list of candidate classes with weights. A clause is *admissible* if any of its
   fillers matches a candidate class with `weight >= θ`, **or** if no class clears θ
   for the question (fail-open, so an ambiguous question is not filtered).
5. **Never argmax:** ambiguous words contribute a distribution; below θ the word is
   UNTYPED and contributes nothing.

### 2.3 The induction pass that makes coverage climb (Phase 2)

Frame mining over the local corpus (Mintz 2003 + EM filler classes, Resnik association
in place of WordNet — the brief's recommendation at 1e6 tokens):

* extract frequent `(predicate-frame, filler-slot)` templates from the corpus;
* initialise filler classes from the seeded prototypes (§1.2, already implemented);
* EM: assign fillers to classes by frame distribution, re-estimate class centroids,
  repeat until assignment stability;
* emit `TypeLexicon[word] = [(class, weight)]` with a margin test; unnamed clusters get
  `unnamed_<id>` rather than a fabricated label.

Deliverable: measured typed-token coverage and **gold-carries-type rate** on the
held-out half, not a score. Those two numbers decide whether any retrieval change is
worth running.

---

## 3. Order of work (each step has an artifact)

| step | deliverable | est. |
|---|---|---|
| A | `ravana/chat/type_lexicon.py` — lexicon + slot inventory + promotion, unit-tested, no engine deps | 1 session |
| B | `scripts/induce_types.py` — frame mining + EM over `data/definitions.jsonl` + corpora; writes `weights/type_lexicon.json` with a manifest hash | 1–2 sessions |
| C | coverage harness `scripts/measure_type_coverage.py` — reports typed-token rate and gold-carries-type rate on a held-out split | 1 session |
| D | wire lexicon into `participant_recall` behind `RAVANA_TYPE_FILTER=1` (fail-open), rerun LoCoMo-154 | 1 session |
| E | only if D moves the number: extend to multi-hop occurrence sets | — |

## 4. Pre-registered falsifiers (write these down before starting)

* **F1 — is typing the constraint?** If step C raises gold-carries-type from 57% to
  >80% and step D does **not** move top-1 by more than +5/560, typing is not the
  constraint: stop, and go to composition. Do not tune weights.
* **F2 — is a hard filter ever right?** The hard-filter arm already measured 46/560 vs
  72. Any future filter must beat the *fail-open* arm, not merely be principled.
* **F3 — is the corpus enough?** If EM cluster quality (BCubed F / NMI vs the seeded
  classes) does not beat the all-one-cluster baseline at 4.2M tokens, the corpus is the
  limit; the next move is more ingested text, not more algorithm.
* **F4 — no metric gaming.** Every arm is reported at the fixed 12-token cap with
  exact and F1 side by side; a gain that exists only uncapped is a length artifact and
  was already caught once.

## 5. What this plan does and does not claim

It claims: the typing layer is implementable, measurable, and its failure mode is
pre-registered rather than discovered after the fact. It does **not** claim that typing
alone reaches the 26% ceiling — composition from multiple clauses is needed for that,
and cat-3 (open-domain, zero verbatim golds) is out of reach of any retrieval change.
