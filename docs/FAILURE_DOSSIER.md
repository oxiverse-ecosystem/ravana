# Failure dossier — LoCoMo conv-0, run `20261221T185916Z_locomo_d9778126`

Nothing here is a projection: every row is a graded question from the trace, and every "why" is checked
against the gold evidence turn named by the benchmark (`gold_evidence`, e.g. `D5:4` = session 5, turn 4)
and against the record the engine actually used (`recall.winner_text`).

Score of record: **76/154 = 0.4935** lenient exact (0.4805 strict; grader error bars ±2, see
`PLAN_LOCOMO_GAP.md` §0/§6.1).

## 0. The 78 misses, classified by where the information was

Three sets are compared per question: the gold, the benchmark's own evidence turn(s), and the record the
engine used.

| class | n | definition | branch where it happened |
|---|---|---|---|
| **B — selection** | **33** | the answer *is* in the gold evidence turn, but a different record won | single_best 21, set_fusion 5, caption 4, memory_recall 3 |
| **A — not in evidence** | 20 | the gold is not verbatim in its own evidence turn (paraphrase/inference needed) | single_best 9, set_fusion 8, caption 2, memory_recall 1 |
| **D — no record used** | 19 | nothing was recorded for the answer path | temporal_recall 9, hypothetical 8, internal_knowledge 2 |
| **C — truncated** | 6 | the right record won, the reply cut the answer short | single_best 6 |

**The single largest defect is selection: 33/78 = 42 %.** Storage is not the problem (Stage-0 census:
the participant index holds every turn; the hippocampal buffer holds 50 facts and is not used by these
answers). Composition is not the main problem either (6 cases). So any work that improves *extraction* or
*phrasing* first is aimed at the smaller buckets.

## 1. The selection failures are five distinct mistakes, not one

Each exemplar below is verbatim from the trace. `D#:#` is the benchmark's own evidence turn.

### B1. The question's relation is unrepresented, so a topical competitor wins

> **Q** What instruments does Melanie play? · **gold** `clarinet and violin` · branch `set_fusion`
> **D15:26 (Melanie)** "Yeah, I play clarinet! Started when I was young…" · **D2:5 (Melanie)** "…running,
> reading, or playing my violin…"
> **winner** "I play clarinet! They had fun exploring and playing. We played games, ate good food, and just
> hung out together."
> **reply** "Melanie plays clarinet!; They had fun exploring and playing.; they played games, ate good food…"

The winner contains half the gold, and two irrelevant clauses outranked the violin turn because *play*
matches *played games*. Nothing in the system distinguishes **the value of a `plays` slot** (clarinet,
violin) from **a phrase that merely contains the verb**. The half-right first clause then *suppresses* the
correct second clause: the two set members are the junk clauses, not violin.

### B2. A caption hijacks a question that is not about an image

> **Q** What are Melanie's pets' names? · **gold** `Oliver, Luna, Bailey` · branch `caption`
> **D13:4 (Melanie)** "…we got another cat named Bailey too. Here's…" (this turn *is* the winner)
> **reply** "a black dog laying in the grass with a frisbee"

The correct record won and then the **caption branch answered instead of the text**. The same shape
appears in `What has Melanie painted?` (gold `Horse, sunset, sunrise` → reply `a painting of a sunflower on
a canvas`, which is not even one of the three) and `What did Melanie see at the concert?`. A branch that
exists to describe images fires on questions whose answer is a *name* or a *list* inside the same turn.

### B3. Multi-hop questions are answered from one hop

> **Q** Who supports Caroline when she has a negative experience? · **gold** `Her mentors, family, and friends`
> **D3:11 (Caroline)** "My friends, family and mentors are my rocks – they motivate me and give me the strength…"
> **D12:1 (Caroline)** "…I had a not-so-great experience on a hike. I ran into a group of religious conservatives…"
> **winner** "Wow, Mel, glad you had a blast at the concert. A lot's happened since we talked…" · **reply** "A lot's happened since they talked."

The question names *two* things — the support relation and the negative experience — and the answer lives
in the turn that names the support, while the winner matches only the "negative experience" phrasing. The
system has no join: it re-ranks single turns, so a question whose words are split across turns cannot be
answered at all. The reply ("A lot's happened since they talked.") is the truncation of the wrong turn.

### B4. Enumeration collapses onto the most recent mention

> **Q** What LGBTQ+ events has Caroline participated in? · **gold** `Pride parade, school speech, support group`
> **D5:1 (Caroline)** "Last week I went to an LGBTQ+ pride parade…" · **D8:17 (Caroline)** "…this pride parade I went to a few weeks ago…"
> **winner** "…Our group, 'Connected LGBTQ Activists', is made of…" · **reply** "they have regular meetings, plan events and campaigns…"

An event question is answered with the *most recent* turn that shares its words, not with the set of
events. Recency is doing the work that a slot inventory should do.

### B5. A preference turn beats an event turn for the same topic

> **Q** What musical artists/bands has Melanie seen? · **gold** `Summer Sounds, Matt Patterson`
> **D15:16** "'Summer Sounds'- …an awesome pop song…" · **D11:3** "It was Matt Patterson, he is so talented!"
> **winner** "I'm a fan of both classical like Bach and Mozart, as well as modern music like Ed Sheeran's 'Perfect'."

`musical`/`music` appears in the preference turn; `seen` appears in neither. The engine matches the topic
noun and never the relation, so it returns what she *likes* when asked what she *saw*.

## 2. What the five have in common

Every one is the same missing abstraction:

> The system scores **turns by topical word overlap**. None of these questions can be answered by topical
> overlap, because the answer is the **value of a relation** the question names — instrument, pet name,
> event attended, artist seen, supporter — and the relation is *not a word in the turn*. It is the reason
> that `verb` is used.

That is why the failures cluster in cat-1 (multi-hop/enumerative) and why 20 further misses need
paraphrase: in both groups the answer is not a string to be matched but a slot to be filled.

## 3. The smaller buckets, stated so they are not confused with the big one

* **A (20)** — the gold is not verbatim in its evidence turn: `counseling certification` when the turn says
  "looking into counseling and mental health as a career"; cat-3 "likely" questions requiring world
  knowledge. These need **semanticization** (a value paired with the kind of thing it is) and, for cat-3,
  an inference path this plan does not build.
* **C (6)** — retrieved the right turn and cut it:
  `counseling or mental health for Transgender people` → reply stopped at "as a career" because the second
  sentence carries the qualifier. This is a **span-boundary** defect, cheap to fix and worth doing after
  selection, not before.
* **D (19)** — 9 temporal (which *do* have a winning fact; the temporal path is not yet instrumented, so
  this bucket is partly an instrument gap), 8 hypothetical ("Would Caroline…" → `simulate_hypothetical`,
  no record recorded), 2 internal_knowledge (a WordNet fallback answered "no definition for birthday yet").
  Fix the instrumentation before concluding anything about these.

## 4. What this dossier changes about the plan

1. **Selection first.** 33/78 misses, and 5 sub-causes that all reduce to "no relation representation".
   The plan's Stage 2 (an attribute-slot store) is aimed correctly; Stage 1's source rule and the
   member-cap lift were both measured null *because they do not touch the relation*.
2. **Fix two branch defects that cost nothing to see**: caption answers must require an image question
   (B2, 4 cases), and the temporal/hypothetical paths must record evidence so the D bucket stops being
   guesswork.
3. **Extraction must be learned, not enumerated.** A hand-written list of attributes (`instrument`, `pet`,
   `artist`) would pass these five exemplars and fail the sixth: the list is the template trap. The
   relation must be *induced* from the stream — which values fill the same position for the same speaker —
   and matched to the question by similarity in the engine's existing embedding space.
