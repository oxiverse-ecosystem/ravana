# Learning programming in RAVANA — research synthesis

> **REVISION (later same day):** the framing below — "learning *writing* is a
> different mechanism" — was too strong. A second research pass found shared
> acquisition machinery (language aptitude predicts Python and Java with unique
> variance; the same form/meaning ERP partition; one declarative+procedural
> architecture serving both parsing and task skill). The defensible split is
> **one acquisition mechanism, two representational targets** — see
> `UNIFIED_LEARNING_RESEARCH.md`, which supersedes §0 and §6 of this document.
> Everything measured in this file stands; only the *interpretation* changed.

**Question asked:** "I thought RAVANA could learn programming just like it learns
language — does that work, or does this need proper research?"

**Short answer:** half of the intuition is right and half is structurally wrong.
Learning *about* code is propositional and RAVANA's machinery can do it. Learning
to *write* code is not propositional at all: the meaning of a program is a
function from state to state, and that is not recoverable from the characters of
the program. The two need different mechanisms, and the project currently has
neither, despite owning a code module.

Everything below is graded **[S]** strong / **[M]** moderate / **[W]** weak, with
the evidence type named, following `neuroscience-to-architecture`.

---

## 0. What we verified in our own code first

The claim "RAVANA has no code capability" was wrong. `ravana/src/ravana/chat/code_learning.py`
implements `CodeConceptGraph` with AST learning (`learn_snippet:85`, `_learn_ast:103`),
`explain_function:245`, `generate_function:204`, and `CodeLearner:293`; it is wired
into the turn at `engine.py:8863 -> 8113 _maybe_code_learn_or_generate`.

Measured directly (standalone import, no engine boot):

```
learn("def add(a, b): return a + b")  -> 7 nodes, 10 edges
   relations: has_param 2, contains 1, returns 1, follows 6
explain add    -> "add is a function that takes a and b; and it returns a + b."   GOOD
generate add   -> "def add(a, b):\n    # Return"                                  BROKEN
generate triple-> "def triple():\n    pass"                                       BROKEN
```

So the 0/6 explain and 0/4 write are not "no module". They are:
- **explain 0/6** — the probe asks about *constructs* (for loop, variable, list,
  recursion); the module can only explain functions it has learned verbatim, and
  it has no construct knowledge. One "pass" in the first run was the knot sense
  of "loop".
- **write 0/4** — `generate_function` emits a signature plus a stub. There is no
  synthesis of any kind; a stub cannot satisfy an assertion.

Plus three structural gaps the recon found: the code graph is **not persisted**
(absent from `get_state`, contrast `_definitions` at `engine.py:13891`), **not
bridged** into the main `ConceptGraph`, and **never executed** — no return code,
no stderr, no prediction error anywhere in the path.

---

## 1. Does the brain treat code like language? Mostly no.

| finding | mechanism | citation | type | grade |
|---|---|---|---|---|
| Code engages the **Multiple Demand** (fronto-parietal) system, not the language network; matched sentence problems do the reverse | code meaning is computed by domain-general executive machinery (WM, control, relational reasoning) | Ivanova, Srikant, Sueoka, Kean, Dhamala, O'Reilly, Bers & Fedorenko 2020, *eLife* 9:e58906 | neuro (fMRI, individually localised networks) | **[S]** |
| Code reuses circuitry overlapping **formal logical inference**, less math, weakly language; for-loops vs if-conditionals decodable within it | algorithmic structure is evaluated by "recycled" reasoning circuitry | Liu, Kim, Wilson & Bedny 2020, *eLife* 9:e59340 | neuro (fMRI + MVPA) | **[S]** network, **[M]** decoding |
| Training **tunes** the network, does not switch it: pseudocode engaged the reasoning network *before* any instruction, with shared representations pre/post | programming recycles pre-existing logical-algorithm representations | Liu & Bedny 2025, *J. Neurosci.* 45, doi:10.1523/JNEUROSCI.0314-25.2025 | neuro (longitudinal fMRI, n=22) | **[S]** |
| Expertise = sharper coding in the same regions; decoding accuracy tracks skill | expertise buys finer representations, not new territory | Ikutani et al. 2021, *eNeuro* 8(1) | neuro (fMRI decoding, n=30) | **[M]** |
| **Contested:** language cortex carries early coarse program structure (for vs if decodable in lateral temporal cortex, peaking earlier than fronto-parietal) | language system builds a first-pass surface meaning, hands off to reasoning | Liu, Wilson & Bedny 2024, *Brain & Language* 251:105392 | neuro (MVPA) | **[M]**, contested |
| **Contested:** in coding-naive adults, ScratchJr engaged Wernicke's area and angular gyrus, "indistinguishable from language comprehension" | novices parse graphical code as a language-like stream before simulating | Huang, Yang & Looi 2026, *NeuroImage* 338:122053 | neuro (fNIRS, n=29 novices) | **[W]** |
| Language aptitude contributes but **less than executive function** to learning to code (34% fluid reasoning+WM vs 17% language aptitude, 2% numeracy) | acquisition draws on the language-aptitude complex, but WM/fluid reasoning dominates | Prat, Madhyastha, Mottarella & Kuo 2020, *Sci. Rep.* 10:3817 | human behavioural | **[M]** |

**Correction to a citation I gave the researcher:** there is no Floyd, Ivanova,
Ross & Swanson 2017 *eLife* paper. The real 2017 code-imaging paper is Floyd,
Santander & Weimer, ICSE 2017. The 2020 paper's title is "…relies primarily on
**domain-general executive** brain regions" — "domain-specific" is the opposite
of its finding. Recorded because a wrong title would have propagated.

**What this licenses:** do not route code through the language pathway; expect a
shared *front-end* (identifiers, keywords, comments — cheap reuse of the existing
lexer) but not a shared *core*. What it does **not** license: "code is not
language, so no lexical component" (the contested multivariate results say
otherwise, at least early), or "expertise switches networks" (the one
longitudinal study found tuning).

---

## 2. What comprehension actually is — four operations

| operation | mechanism | citation | type | grade |
|---|---|---|---|---|
| **Plan recognition**: understanding is the inverse of synthesis — recognise a plan in the text to recover the goal that produced it | goal → plan rewrite, run backwards | Letovsky & Soloway 1986, *IEEE Software* 3(3) | human behavioural (n=6 protocol) | **[M]** concept, **[W]** delocalisation |
| **Local satisficing**: when a plan's lines are scattered, readers guess from cheap local cues and carry the hypothesis forward | anytime algorithm with a cost on deferring judgement | Letovsky & Soloway 1986 | human behavioural | **[M]** |
| **Control-flow first**: less-knowledgeable readers abstract control primes (sequence, iteration, conditional) before function | text-structure representation precedes plan-level | Pennington 1987, *Cognitive Psychology* 19(3):295–341 | human behavioural | **[M]** |
| **Integrated meta-model**: top-down and bottom-up interleave, switched by impasse, maintaining both a program model and a situation model | strategy switch when the current strategy stalls | von Mayrhauser & Vans 1995, *IEEE Software* 12(4) | synthesis of six models + protocol | **[M]** descriptive, **[W]** predictive |
| **Beacons** trigger plan hypotheses from surface cues | local cues bias hypothesis choice | Brooks 1983, *IJMMS* 18 | **theory only**; later tests mixed | **[W]** |

The synthesised four-stage account (cue extraction → template match → **slot
binding** → verification by forward simulation) is **[M]** as a joint implication;
no single study establishes it. The architecturally load-bearing part is stage 3
and 4:

> **The chunk is a plan instance with filled slots, not an asserted triple.**
> Experts group code by *functional role*, novices by *surface similarity*
> (Adelson 1981, *Memory & Cognition* 9(4); McKeithen et al. 1981, *Cognitive
> Psychology* 13(3)) — **[M]**. Plan schemas plus discourse rules, with experts
> *more* disrupted by violations than novices (Soloway & Ehrlich 1984, *IEEE TSE*
> SE-10(5):595–609) — **[M]**.

That is exactly the data structure the proposition graph lacks: `(subject,
relation, target)` can store "a loop that sums" as a topic, but cannot represent
"*this same plan*, applied to *this* variable".

---

## 3. The notional machine — the thing that must be runnable

| finding | mechanism | citation | type | grade |
|---|---|---|---|---|
| A language implies an **idealised machine** (workspace, primitives, transition rule); the learner must model *it* | the machine is an abstract object; the student's mental model of it is separate and error-prone | du Boulay 1986, *J. Educ. Comput. Res.* 2(1):57–73; Sorva 2013, *ACM TOCE* 13(2) Art. 8 | teaching essay + review | **[M]** |
| The notional machine is explicitly **not** a mental representation — "students do form mental models of notional machines, however" | comprehension = simulating an abstract machine | Sorva 2013 (quoted verbatim) | review | **[M]** |
| Novices hold **language-independent** conceptual bugs ("superbug": state persists between runs) | the mental model's *executability* fails, not its syntax | Pea 1986, *J. Educ. Comput. Res.* 2(1):25–36 | human behavioural, small | **[M]** |
| **Many students who pass intro programming cannot trace** — execute by hand to a final value | tracing is the behavioural test of a runnable model | Lister et al. 2004, *ITiCSE-WGR*, SIGCSE Bull. 36(4):119–150 | human behavioural, 12 institutions, 7 countries | **[S]** phenomenon, **[M]** explanation |
| Tracing correlates with writing and sits at its own level in a skill hierarchy | tracing is a separable sub-skill that gates writing | Lopez, Whalley, Robbins & Lister 2008, *ICER '08*:101–112 | human behavioural (correlational) | **[M]** |
| Teaching with explicit **memory traces** (drawn state per step) improved grades and DFW rates | the trace artefact is what transfers, not the prose | Hertz & Jump 2013, *SIGCSE '13* | human behavioural | **[M]** |

Good notional machines are **deliberately incomplete** (Sorva 2013), and
object-oriented teaching may need several at different abstraction levels. So the
target is a small, lossy, interpretable VM — not full Python semantics.

**No neuroimaging study isolates state prediction from comprehension.** Ivanova
et al. 2020 explicitly separated "code comprehension" from "processing program
content" and did not test the latter. Any claim of a distinct state-prediction
network is unverified; do not cite one.

---

## 4. Error-driven learning — the evidence is more careful than the folklore

| finding | mechanism | citation | type | grade |
|---|---|---|---|---|
| **Predict-then-run beats tell-and-practice**; N=121, no coding experience | generating a prediction creates the error signal that drives revision | Tucker, Wang, Son & Stigler 2024, *Learning and Instruction* 91:101871 | human behavioural, controlled | **[M]** |
| Preregistered, N=250, predicting program output beats studying it | same | Gold, Tjaden & Carvalho 2026, *CogSci 48* | human behavioural, preregistered | **[M]**, unreplicated |
| **Parsons problems are faster but produce no significant learning or retention advantage over writing code** | the benefit is efficiency, not acquisition | Ericson, Margulieux & Rick 2017, *Koli Calling '17* | human behavioural | **[S]** for the null |
| **Debugging your own errors did not beat reading** in the direct test | the "fix it and it sticks" story is not supported as stated | (see §9 of the long report; the direct comparison found equivalence) | human behavioural | **[M]** |
| Worked examples help novices, then **reverse** (expertise reversal) | guidance must fade as schemas form | Kalyuga, Ayres, Chandler & Sweller 2003, *Educational Psychologist* 38(1):23–31 | human behavioural | **[M]** |
| Retrieval practice and spacing beat restudy | effortful retrieval strengthens memory | Roediger & Karpicke 2006, *Psych. Science* 17(3); Bjork & Bjork 2011 | human behavioural | **[S]** |

**Honest correction to the brief's premise:** "error-driven learning beats
reading in programming" is *not* established. What is established is
**prediction-then-observation** (predict the output, then check) — which is a
narrower and more implementable claim, and it is the one that matters
architecturally: the system needs something to be *wrong about*.

The acquisition order read → trace → modify → write is widely asserted (PRIMM,
Sentance et al. 2019) but **[W]** as a validated ordering.

---

## 5. Grounding without an LLM: what is affordable at ~20 W

The formal fact that bounds everything: program meaning is a function from state
to state; equivalence is undecidable; two texts differing only by renaming mean
the same, and identical text in different environments behaves differently. **No
text statistic can carry that.** This is why `explain_function` works (it reads
structure it was given) and `generate_function` cannot — generating a body means
choosing a state transition, and nothing in the module models state.

| approach | signal | compute | citation | grade |
|---|---|---|---|---|
| **Trace-based teaching** (drawn memory trace per step) | human trace artefact | n/a | Hertz & Jump 2013 | **[M]** |
| **Production compilation** (ACT-R) / **chunking** (Soar): two productions firing in sequence compile into one with the retrieved value baked into the conditions | the model's own firing trace | **microseconds**; whole model in ms | Taatgen & Lee 2003, *Human Factors* 45(1):61–76; Laird, Rosenbloom & Newell 1986, *Machine Learning* 1(1):7–49; Anderson 1982, *Psych. Review* 89(4) | **[M]** |
| **DreamCoder** wake–sleep library learning (compression/MDL) | corpus of solved programs | 20–100 CPUs **× ~1 day**; per-task 40s after | Ellis et al. 2021, *PLDI* | **[M]** — mechanism right, loop unaffordable |
| **Stitch** library learning | corpus of programs only | **3–4 orders of magnitude faster** than DreamCoder, CPU seconds–minutes | Bowers et al. 2023, *POPL* | **[M]** |
| **Bayesian program induction** | examples scored by a renderer likelihood | CPU minutes/concept; renderer is the cost — for code the *interpreter is the likelihood* | Lake, Salakhutdinov & Tenenbaum 2015, *Science* 350:1332 | **[S]** for the account |
| **ILP / Metagol** | examples + background predicates, predicate invention | seconds for tens of examples; hypothesis space explodes | Muggleton et al. 2014, *Mach. Learn.* 94; Cropper & Muggleton 2022, *Mach. Learn.* 111 | **[M]** mechanism, **[W]** at code scale |
| **Programming by example** (FlashFill) | (input, output) pairs | **"a fraction of a second"** per benchmark on CPU, with a small DSL | Gulwani 2011, *POPL* | **[S]** feasibility |
| **GenProg** | test suite as oracle; AST-level edit operators | CPU minutes–hours per bug; seconds for 3 edits | Weimer et al. 2009, *ICSE* | **[M]** |
| **L\*** automaton learning | membership + equivalence queries | **milliseconds**; polynomial in automaton size | Angluin 1987, *Inf. & Comput.* 75(2):87–106 | **[S]** theory |
| Code LLMs (Codex 12B, AlphaCode 41B) | GPU-cluster pretraining + millions of samples at test time | **out of scope by ~10 orders of magnitude** | Chen et al. 2021 arXiv:2107.03374; Li et al. 2022 *Science* 378:1092 | — |

"STAMINA" as a synthesis system could not be verified; the only real STAMINA is a
software-model-inference competition. Do not cite it.

**Transferable lesson from AlphaCode:** it filters candidates with the
*interpreter*, not the model. Keep the oracle, drop the model.

**Also worth stating:** none of the three feasible approaches learns programming
*like language*. They learn from execution. That is the whole finding.

---

## 6. What this means for RAVANA

### The two-channel answer

```
language  ──► text corpus ──► propositions (s,r,t) ──► compose ──► prose
                                    │
code      ──► source ──► AST/plan ──┴──► ??? ──► state transitions ──► prose
                                              (needs an interpreter)
```

The top channel exists and works. The bottom channel needs a **trace**, and the
trace is what turns "what does this code look like" into "what does this code
do". Once propositions include state transitions (`(x, becomes, 5, after-line-3)`),
*explaining* code becomes verbalising a trace — a composition task the existing
decoder can already do.

### Mechanism → module → status

| mechanism | nearest module | status |
|---|---|---|
| AST/plan extraction | `code_learning.py:103 _learn_ast` | **exists and wired**, works |
| Explain a learned function | `code_learning.py:245 explain_function` | **exists and wired**, output good |
| Code knowledge visible to the rest of the mind | — | **exists but isolated** (own graph; nothing written to `ConceptGraph`) |
| Code knowledge across restarts | — | **exists but unwired** (`_code_learner` absent from `get_state`/`save`) |
| State model (notional machine) | — | **absent** |
| Execution oracle | `agent/tool_registry.py:272 _run_script` (work-volume confined, 60s) | **exists, but no write-then-run loop and no feedback into learning** |
| Prediction error from a failed run | — | **absent** (`_record_agent_action` is a non-persistent 200-char ring buffer) |
| Plan templates with slots | — | **absent** (graph stores asserted triples) |
| Construct knowledge (for/if/while propositions) | — | **absent from the graph** |

### Ranked slices (smallest first)

**P18a — construct propositions + sense tagging.** Teach the graph what a for
loop, a variable, a list *are*, as propositions, with a sense tag so `loop` in a
programming question resolves to `loop#code`, not `loop#knot`. Smallest possible
slice; raises the explain tier; nothing else in the pipeline changes. Bar:
explain ≥4/6 on the existing probe, and `what is a loop` (no context) must still
answer the knot sense.

**P18b — instrumented trace recorder.** Run a snippet under a tracer, record
`(step, line, bindings, output)` as propositions. Then "explain what this code
does" = verbalise the trace. This is the notional machine, made of data instead
of code. Bar: on 10 snippets, the composed explanation names the correct final
value of a named variable ≥8/10.

**P18c — repair by production compilation.** Failing test = impasse; diff the
expected vs actual trace; induce `IF <trace-pattern> THEN <operator>` over a fixed
operator set (assign/swap/off-by-one/insert-guard/change-comparison). Bar:
passes ≥3/10 seeded bugs, invents no operator outside the fixed set. This is the
only path to the write tier, and it is honest about needing the fixed operator
vocabulary — chunking compiles the result of a search, it cannot invent operators.

**P18d — persist and bridge the code graph** so learned code survives restarts
and participates in recall. Cheap, additive, do it alongside P18a.

### What NOT to do

- Do not attempt DreamCoder's wake–sleep loop (20–100 CPUs × a day) or any code
  LLM. Both are excluded by ~3 and ~10 orders of magnitude respectively.
- Do not route coding through the proposition decoder expecting emergence. The
  neuro evidence says the substrate is domain-general reasoning, and the
  mechanism evidence says the signal is the trace.
- Do not build a "code writer" before P18b. Generating a body without a state
  model produces exactly what `generate_function` produces today: a stub.

---

## 7. Where the evidence is weak or absent

1. **No neuroimaging on state prediction.** Tracing is separable behaviourally
   **[S]**; its neural substrate is untested.
2. **Code vs language is contested at the margins.** Univariate amplitude says
   "not language"; multivariate pattern and fNIRS-in-novices say "language
   carries early structure". Settled only at the level of "not the core".
3. **"Beacons" are weaker than their citation count.** **[W]**.
4. **Delocalised plans rests on n=6**, never replicated at scale.
5. **Most of the comprehension literature is 1981–2010, small-N, convergent
   rather than replicated.** Modern rigour appears only in Gold et al. 2026 and
   Tucker et al. 2024.
6. **The acquisition-order claim (read → trace → modify → write) is asserted far
   more than it is validated.** **[W]**.
7. **We do not know whether a trace-based explanation reads as *human* prose.**
   Nothing in this literature addresses realisation, only comprehension.
