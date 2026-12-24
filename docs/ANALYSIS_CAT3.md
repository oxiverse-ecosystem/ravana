# cat-3 analysis: hypothetical inference questions

Status 2026-12-22. Source: `scratch/f0_replay2.jsonl` (the 76/154 baseline), `scratch/cat3_final.jsonl`
(this build), `data/benchmarks/locomo/locomo10.json`.

## What cat-3 actually asks

cat-3 is 13 questions, **2 correct** (exact 0.154), token F1 0.0696. The 11 misses carry F1 0.0417. Every
question is a hypothetical or an inference about a person:

| case | question | gold |
|---|---|---|
| q3 | What fields would Caroline be likely to pursue in her education? | `Psychology, counseling certification` |
| q15 | Would Caroline still want to pursue counseling if she hadn't received support growing up? | `Likely no` |
| q23 | Would Caroline likely have Dr. Seuss books on her bookshelf? | `Yes, since she collects classic children's books` |
| q31 | Would Melanie be considered a member of the LGBTQ community? | `Likely no, she does not refer to herself as part of it` |
| q43 | Would Melanie be more interested in a national park or a theme park? | `National park; she likes the outdoors` |
| q47 | Would Melanie be considered an ally to the transgender community? | `Yes, she is supportive` |
| q51 | What would Caroline's political leaning likely be? | `Liberal` |
| q60 | Would Caroline be considered religious? | `Somewhat, but not extremely religious` |
| q70 | What personality traits might Melanie say Caroline has? | `Thoughtful, authentic, driven` |
| q78 | Would Melanie go on another roadtrip soon? | `Likely no; since this one went badly` |
| q82 | Would Caroline want to move back to her home country soon? | `No; she's in the process of adopting children.` |

**The gold shape is polarity + warrant**: a verdict ("Yes", "Likely no", "Somewhat") followed by the
evidence that licenses it. The engine already produces the polarity prefix and a turn citation
(`Likely no — <turn>`), so the failure is not retrieval of the topic — it is (a) which verdict the
evidence licenses, and (b) returning a whole greeting-heavy turn where the gold states a warrant.

## The warrant is in memory

For each miss, the gold's reason clause was checked against the full transcript, word by word:

| case | reason | words present |
|---|---|---|
| q23 | `since she collects classic children's books` | 4/5 |
| q31 | `she does not refer to herself as part of it` | 3/4 |
| q78 | `since this one went badly` | 3/4 |
| q82 | `she's in the process of adopting children` | 2/3 |
| q47 | `she is supportive` | 1/1 |
| q3 | `counseling certification` | 1/2 |
| q43 | `she likes the outdoors` | 1/2 |
| q60 | `but not extremely religious` | 1/2 |

So the information is encoded and the failure is in **formulation and stance**, not coverage — the same
conclusion as cat-1 and cat-2, from a different mechanism.

## Two errors, measured in opposite directions

* **q23** answered `Likely no` over evidence that supports Yes: the turn says *"I've got lots of kids'
  books - classics, stories from different cultures"*. The old rule asked whether the question's words
  (`dr`, `seuss`, `bookshelf`) appear in that turn. They do not — and that is the *point* of an inference
  question: the property is expressed differently.
* **q31** answered `Yes` on a turn where the owner was praising someone else: *"Can't wait to see your
  show - the LGBTQ community needs more platforms like this!"* Melanie mentioning the community is not
  Melanie being in it.

The old polarity rule was `klass and hits <= 1 and len(specific) >= 2 -> "Likely no"`, i.e. a *lexical
containment* test standing in for a *stance* test. It produces both errors above and has no way to fix
either without more containment heuristics.

## The fix: stance from source monitoring, warrant from clause selection

`stance_from_evidence(text, owner)` returns the verdict the clause licenses:

* owner is the clause's subject (or first person) and no second person → `Yes`
* second person and not the owner → `Likely no`
* otherwise → `None`, and the caller keeps the old containment rule as fallback

Third-person recency matters: stored turns are frequently recentred (`"Caroline has got lots of kids'
books"`), so the owner appearing as subject counts as self-attribution — it is the recentred form of the
same statement. Without that clause the rule misses exactly the case it was built for (measured: the first
attempt changed nothing on q23).

`_best_clause(text, q_words)` returns the sentence carrying the warrant instead of the whole turn, and
stance is judged on that clause — the whole turn routinely contains a second-person greeting
("great to see you") that has nothing to do with the claim. Judging stance on the full turn also changed
nothing (second attempt), which is what forced this ordering.

## Measured

Replayed on the 78 misses (the guard):

| | exact (lenient) | exact (strict) | token F1 | cat-3 miss F1 |
|---|---|---|---|---|
| baseline | 1/78 | 1/78 | 0.1183 | 0.0417 |
| after cat-2 work | 4/78 | 4/78 | 0.1397 | 0.0417 |
| **after cat-3 stance + warrant** | **5/78** | **4/78** | **0.1470** | **0.0944** |

Cat-3's miss F1 more than doubles (0.0417 → 0.0944); overall F1 +0.007 over the cat-2 build. Two cases
regressed slightly on F1 (q47 −0.111, q82 −0.051) because the clause chosen carries the property but not
the phrasing the gold used.

**Honest reading of the exact count.** The headline judge is *lenient* (`grade(..., mode="lenient")`): it
splits the gold on `;` / `. ` and accepts any alternative as a substring, a rule documented in
`docs/PLAN_LOCOMO_GAP.md` §6 as able to score a wrong-content reply when an alternative is as short as
"Yes". q78's gain is exactly that — `Likely no — Talk to you soon!` is accepted because the gold's first
alternative is `Likely no`. **Strict exact therefore moves 4/78 → 4/78 on this change**, and only the
cat-2 work added strict hits. The real cat-3 gain is F1 (warrant quality) and the corrected polarity, not
a new strict hit.

## What would actually be needed for strict hits here

A strict hit needs the warrant verbatim, and the golds paraphrase (`"she likes the outdoors"` against a
turn that says *"hiking in the mountains and exploring forests"*). That is the generation problem again, at
the same wall as cat-1's 33 % non-verbatim golds. Not attempted; recorded so the next session starts from
the number rather than the intuition.

---

## Full-benchmark verification (154 questions, the number to quote)

Everything above was measured on the 78 misses per the time rule. Once several mechanisms had touched
shared paths, the full run was owed — and it is cheap (259 s):

| | baseline | now |
|---|---|---|
| exact (lenient) | 76/154 = 0.4935 | **79/154 = 0.5130** |
| exact (strict) | 74/154 = 0.4805 | **77/154 = 0.5000** |
| token F1 | 0.3362 | **0.3491** |

Per category: cat-1 0.281/0.2363 (unchanged) · **cat-2 0.784 → 0.865, F1 0.5209 → 0.5658** ·
**cat-3 0.154, F1 0.0696 → 0.0953** · cat-4 0.486/0.3147 (unchanged) · cat-5 1.000/1.000.

Paired, case by case: **strict gained 3, strict lost 0** (`conv0_q13`, `conv0_q54`, `conv0_q75`), 7 cases
improved on F1 and 4 worsened (all cat-3, worst −0.211).

**One lenient-only hit was lost**: `conv0_q28` ("Would Caroline pursue writing as a career?") went from a
lenient match to no match because its polarity flipped to `Yes` on a clause about *career options* that
never mentions writing — attribution was satisfied, relevance was not. Strict was never satisfied on this
case, and the gold's first `;`-alternative (`LIkely no`) is what the lenient rule had matched. A guard
requiring the property term in the clause was tried and changed nothing on the full set, so it was
reverted rather than shipped as dead code.

Net on the headline metric: **+3 lenient, +3 strict, −1 lenient-only**, F1 +0.0129 absolute.
