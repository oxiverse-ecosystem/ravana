# One mechanism or two? Learning language and learning code

**Question (user):** can RAVANA learn code the same way it learns language, in one
implementation?

**Answer:** yes at the level of **learning**, no at the level of **what the
knowledge is**. My earlier claim — "code is grounded in execution, language in
reference, therefore different channels" — was too strong. The evidence supports a
narrower split: **one acquisition mechanism, two representational targets with
different verification criteria.**

This is a revision of `PROGRAMMING_LEARNING_RESEARCH.md` §0, written after a
second research pass that specifically hunted for evidence *against* my position.

---

## 1. Where the unification claim is supported [S]

| finding | mechanism | citation | evidence | grade |
|---|---|---|---|---|
| Language aptitude predicts learning **Python and Java**, with unique variance after controlling fluid intelligence | a shared form→meaning mapping capacity is recruited by both | Mottarella, Mortimore & Prat 2024, *CogSci* 46 — MLAT IV vs learning rate r=.40 (Py), .50 (Java); n=95/49 | human behavioural | **[M]** |
| Language aptitude explains unique variance in Python learning | 17% unique (vs 34% fluid reasoning + WM; 2% numeracy) | Prat, Madhyastha, Mottarella & Kuo 2020, *Sci Rep* 10:3817, n=36 | human behavioural + EEG | **[M]** |
| Syntax **and semantics** transfer across programming languages within a learner | shared competence with surface instantiation — the L1→L2 shape | Mottarella et al. 2024 (n=16 cross-language) | human behavioural | **[M]**, small n |
| Code shows the **same form/meaning ERP partition** as sentences: P600 to form violations, N400 to semantic ones; form-sensitivity grows with expertise | online code comprehension uses prediction-error / compositional-integration machinery | Kuo & Prat 2024, *Sci Rep* 14:5404, n=62 | neuro (EEG) | **[M]** |
| Statistical learning runs on **syllables and tones alike** | the mechanism is not language-specific | Saffran, Johnson, Aslin & Newport 1999, *Cognition* 70:27–52 | human behavioural | **[S]** |
| Code is **more predictable than English** at token level; trivial n-grams beat IDE completion | code is modelable with the same statistics | Hindle et al. 2012, ICSE; Hellendoorn & Devanbu 2017 ESEC/FSE | corpus + systems | **[S]** |
| One declarative store + one procedural store + a **compiler between them** served both parsing and task skill | the architecture is domain-general | ACT* / GRAPES (Anderson, Farrell & Sauers 1984, *Cognitive Science* 8:87–129); Soar (Laird, Newell & Rosenbloom 1987, *AI* 33:1–64); NL-Soar | protocol modelling | **[S]** architecture |

**The mechanism, stated precisely (from the research):** *prediction-driven chunk
consolidation* — maintain conditional statistics over a sequence of units,
compress spans whose continuation is reliably predicted into single units, and
re-weight by prediction error against whatever target the task supplies. It is
domain-general and it is the same operator in both domains.

---

## 2. Where it breaks [S]

| finding | citation | grade |
|---|---|---|
| Code comprehension drives the **multiple-demand / fronto-parietal** network, not the language network — for Python *and* ScratchJr | Ivanova et al. 2020 *eLife* 9:e58906 (n=24/21) | **[S]** |
| Code shares cortex with **formal logical inference**, not grammar | Liu, Kim, Wilson & Bedny 2020 *eLife* 9:e59340 | **[M]** |
| At n=282 in SEM, the **language factor does not survive** against an algorithmic factor; only logical reasoning predicts course performance | Graafsma et al. 2023, *J. Cognitive Psychology* 35:364–381 | **[M]** — the strongest counterweight to the aptitude studies |
| Transfer is **conceptually gated**: nothing syntactic carried over automatically; learners transferred only what they judged similar, and failed on novel constructs | Tshukudu & Cutts 2020, ITiCSE (n=5) | **[W]** |
| **No** controlled evidence of a bilingual advantage in programming; the one instructional test is null | Soosai Raj et al. 2018, SIGCSE | **[W]** |
| **No** aphasia-and-programming study exists at all | — | gap, not a finding |
| Transition statistics **cannot identify** a grammar from positive data; form-only training has no signal for meaning | Gold 1967; Hahn 2020 TACL; Bender & Koller 2020 | **[S]** theorem, **[W]** position |

**Also honest:** every positive result above is about *learning* or *comprehending*
given code. **None of it tests production from a spec.** RAVANA's 0/4 is a
generation-and-verification failure, and the unification literature is silent on
it — that silence is a hole in the user's claim as much as in mine.

---

## 3. Why code can be learned *deeper* than language by the same mechanism

The asymmetry is not the learning algorithm; it is the **oracle**.

- In language the error target is the next token, and the next token is a poor
  proxy for meaning (a symbol cannot be grounded in other symbols — Harnad 1990).
- In code the error target can be the **execution outcome**, which is exact,
  automatic and free.

So the same prediction-error machinery reaches only *form* in language and can
reach *semantics* in code. That is the strongest form of the unification claim,
and it is testable in RAVANA: prediction-error over tokens should plateau at
naturalness; prediction-error over traces should keep improving.

---

## 4. What representation to extend to (the actionable part)

No published representation is simultaneously a construction inventory and an
executable program representation. Constructions (Goldberg 1995) and programming
plans (Soloway & Ehrlich 1984) are structurally the same object — learned,
declarative, slot-bearing, composable form↔function pairs — but their meaning
poles differ: semantic/pragmatic vs change-of-program-state. No paper argues the
identity; the unification is our hypothesis, not prior art.

Smallest extension to RAVANA's proposition graph, each item justified by a cited
formalism, not by taste:

1. **Reify state; give every proposition a state argument** — `Holds(rel(s,o), s_k)`
   instead of `rel(s,o)`. Situation calculus (McCarthy & Hayes 1969). This is the
   only move that lets one store say *when* a fact holds without a second store.
2. **One new node type: `transition(pre_state, action, post_state)`** carrying
   precondition / add / delete sets, persistence default for anything not deleted.
   A Hoare triple (Hoare 1969) in STRIPS clothing (Fikes & Nilsson 1971); it is a
   triple plus one slot, not a new formalism.
3. **Typed slot variables + substitution on plan nodes**, so a learned plan is a
   schema rather than one instance (Romero 1999's plans-as-frames; Soloway &
   Ehrlich's "generic fragments").
4. **`embeds`/`sequences` relation + a goal node**, so a spec *is* a target state
   and a program is a path — formalising Soloway & Ehrlich's "rules of
   programming discourse" rather than adding a theory.

**What this still cannot do** (from the same report, not softened): loops and
recursion needing a fixpoint argument; aliasing, pointers, mutable heap;
arithmetic and invariants (no numeric domain); concurrency/interleaving;
**abstraction invention** — going from two learned plans to a new shared schema
needs anti-unification, which is a learning operator, not a data structure.

---

## 5. Consequences for RAVANA, stated as falsifiable claims

| claim | test | what would refute it | result |
|---|---|---|---|
| The same ingest machinery should handle both domains | feed the same `extract_sentence` path a code-documentation corpus and a prose corpus; proposition yield and later composition should be comparable | code text yields no propositions, or composes worse than prose at equal volume | **ran it**: 7 propositions from 10 docstring sentences vs 10 from 10 prose sentences (ratio 0.70, bar ≥0.50); 0 bad subjects; 4 relation types incl. causes/has_part/used_for. `scripts/probe_ingest_parity.py`. **Weak support only** — 10+10 hand-written sentences, no composition test, and the docstrings were chosen to be frame-friendly |
| Trace-grounded propositions should beat text-grounded ones for code behaviour | compose answers to "what does this do" from traces vs from docstrings; traces should name the final state | docstrings match or beat traces | not run |
| Learning transfers across notations if the state model is shared | teach a plan in Python, ask about the same plan in pseudocode | transfer fails entirely | not run |
| Token-level prediction saturates where trace-level prediction does not | CE vs execution accuracy as learning proceeds | both saturate together | not run |

None of these had been run when the table was written. One now has, and it is
reported above with its weakness rather than as a confirmation. The remaining
three are the work order.
