# Brain Selection and Pattern Separation: why one scorer cannot pick the right episode, and what to build instead

**Status:** design brief, decision-ready. **Scope:** this file only. No engine code changes.
**Target:** LoCoMo dialogue 0 — 419 turns, 19 sessions, 2 speakers, 154 questions.

**Evidence base (measured, quoted from the harness, not hypothetical):**

| Quantity | Measured | Source |
|---|---|---|
| Exact-substring accuracy | 0.4935 (76/154) | `reports/traces/20261221T094039Z_locomo_ba11ad6d/cases.jsonl` |
| Wrong answers | 78 | same |
| **Wrong because a different turn won a ranking the gold turn was in** | **33 (42%)** | same |
| Wrong because the paraphrase/inference was not made | 20 | same |
| Wrong because the reply truncated a correctly retrieved turn | 6 | same |
| Wrong with no evidence emitted at all | 19 | same |
| Cat-1 multi-hop / cat-2 temporal / cat-3 open / cat-4 single-hop | 8/32, 30/37, 2/13, 34/70 | same |
| Hand-tuned ranker constants | ~20 (`k1=1.4`, `b=0.6`, `CTX_IDF_W=0.4`, `ECHO_BOOST=1.5`, `QUD_REF_BOOST=0.5`, `HEARSAY_WEIGHT=0.7`, plus bare literals `0.45, 0.55, 0.35, 0.4, 0.25, 0.6, 1.2, 1.5, 0.3, 2.0`) | `ravana/src/ravana/chat/participant_recall.py:340,1560-1567,2322-2905` |

**Thesis.** The 33 selection failures are not a tuning problem and cannot be fixed by adding a 21st constant. They are an *architecture* problem: the engine computes a score for each candidate *independently* and takes the maximum. That operation has three structural defects, and the hippocampus has three corresponding mechanisms that a 20-watt, gradient-free system can afford: **(a) expansion recoding into a sparse code before comparison, (b) competition among candidates rather than independent scoring, (c) a criterion on a calibrated confidence rather than a fixed cut on an unnormalised score.** Each of the three can be implemented as a data structure plus an update rule whose parameters are estimated from the conversation stream itself.

---

## 0. The arithmetic of the failure

### 0.1 What the current ranker actually computes

BM25 plus a sum of additive bonuses. Formally, for candidate record $r$ and query $q$:

$$s(r) = \sum_{t \in q} \mathrm{idf}(t)\cdot\frac{tf(t,r)(k_1+1)}{tf(t,r) + k_1(1-b+b\,|r|/\overline{|r|})} \;+\; \sum_j w_j \cdot \mathbb{1}[\text{condition}_j(r)]$$

Three properties follow from that form, and all three are wrong for the task.

### 0.2 Defect 1 — evidence *for the query* is not evidence *for the discrimination*

BM25 measures how well $r$ matches $q$. The question being asked is different: *given that both $r$ and $r'$ match $q$, which one does the conversational record support?*

This is why the measured failure profile looks the way it does. All 154 questions were written by someone who had read the transcript, so the gold turn almost always contains the query's content words — it is **retrievable** (which is exactly why 33 of 78 failures are selection failures, not storage failures). What it does not contain is anything that *distinguishes it from the distractor*. Consider `what did Caroline research` — the gold clause `Researching adoption agencies` and the distractor `Totally agree, mel.` differ not in whether they contain `research` (both may) but in whether they contain an **agent-bound predication**. BM25 cannot see that difference, because the difference lives in the *contrast between candidates*, and a per-candidate score has no representation of a contrast.

The formal statement: a scoring function of the form $s(r \mid q)$ is a **point estimate**. Selection needs a **posterior over the candidate set**, $\Pr(r \mid q, \mathcal{C})$. These coincide only when the candidates are conditionally independent and the prior is flat — never true for two speakers in one long conversation, where every turn shares the same speakers, the same topics, the same register, and often the same words.

### 0.3 Defect 2 — independent scoring cannot express "the others were plausible"

The measured consequence in RAVANA is a *near-miss* pattern: the winner out-scores the gold turn by a small margin on a shared cue, and the reply is fluent but answers a neighbouring question. A per-candidate score has no term for "this candidate and the winner are indistinguishable", so there is nothing to trigger a second look. The engine takes `argmax` and commits.

Note also what the additive bonuses do: `ECHO_BOOST=1.5` and `QUD_REF_BOOST=0.5` are *hand-set magnitudes of evidence*. A bonus of 1.5 asserts that echoing the interlocutor's word is worth 1.5 units of idf-weighted term frequency. That is not a fact about this conversation; it is a guess that happened to grade well on one dialogue. It will not transfer, and it is not measurable.

### 0.4 Defect 3 — there is no criterion, only a maximum

`argmax` always returns something. The 19 "no evidence" failures and some fraction of the 33 are attempts to paper over this with thresholds (`_min_opt = 0.3 if len(own) < 5 else 1.5`, `_min_yn = 0.5 if len(own) < 5 else 2.0` — line 2871, 2905). Two hand-set thresholds, differing by a factor of five, chosen by hand from the shortest possible feature.

A criterion is not a constant. In signal-detection terms it is $\beta = \Pr(\text{distractor})/\Pr(\text{target}) \times \text{utility ratio}$, and *both* terms are properties of the task and the payoff — quantities a 419-turn stream contains, and that a human currently supplies by guessing.

---

## 1. How the hippocampus selects among similar episodes from the same person

### 1.1 The problem, stated as the brain states it

Two episodes with the same person, the same topic, and overlapping nouns must be stored as *distinct*. The hippocampal formation solves this by splitting the job across two circuits with opposite computational properties: the dentate gyrus **separates** similar inputs into dissimilar codes, and CA3 **completes** a partial cue back to the full stored pattern. The division is old and well-evidenced.

- Marr (1971, *Phil. Trans. R. Soc. B* 262:23–81) first proposed the archicortex as a sparse, decorrelating store.
- Treves & Rolls (1994, *Hippocampus* 4(3):374–391) gave the quantitative account: expansion from entorhinal cortex (~200k cells per side in rat) into DG (~1M) plus sparse connectivity yields codes with very low overlap for modestly different inputs.
- Rolls & Kesner (2006, *Progress in Neurobiology* 79(1):1–48) and Rolls (2013, *Frontiers in Systems Neuroscience* 7:74) restate the whole architecture as a theory with the separation/completion division at its centre.

### 1.2 Expansion recoding: the mechanism that makes similar things different

The operation is specific and cheap, which is why it matters here.

1. **Expand.** Project the input pattern onto a much larger population. In the hippocampus this is entorhinal → DG, a fan-out of roughly one to five.
2. **Decorate.** The projection is not a pure copy; it is a random-ish, high-dimensional remixing. Because the effective dimension is much larger than the input's, the *angular* separation between two patterns grows even though the input overlap is unchanged.
3. **Sparsify.** Apply a competitive, winner-take-all-like threshold so only a small fraction of the expanded units fire.

The three steps together are an **expansion recoding**, and the separation gain comes from the *combination* of expansion and sparsity, not from either alone. Babadi & Sompolinsky (2014, *Neuron* 83(5):1213–1226) analysed the trade-off explicitly: expansion improves separation up to a point, after which the benefit saturates and noise dominates — i.e. the expansion ratio is an *estimable* quantity with an optimum, not a free parameter to be picked by taste.

### 1.3 Sparse coding: why low firing fraction buys separation and energy at once

- Olshausen & Field (1996, *Nature* 381(6583):607–609) showed that a sparse code over natural images recovers edge-like receptive fields — sparsity is a *generative* principle, not a trick.
- Attwell & Laughlin (2001, *J. Cereb. Blood Flow Metab.* 21(10):1133–1145) established the metabolic budget: action potentials dominate grey-matter energy, so a code that fires few units is the affordable code. This is the reason a 20 W budget is not a compromise — it is the regime the brain actually runs in.
- Barlow (1972, *Perception* 1(4):371–394) framed the goal as minimum-entropy coding: reduce redundancy so that each active unit carries information.
- Cayco-Gajic, Clopath & Silver (2017, *Nature Communications* 8:1116) showed that *sparse connectivity* between the expanded and the read-out layer is what produces decorrelation — the separation is a property of the wiring statistics, not only of the firing fraction.

For a text engine, the practical consequence is sharper than it first appears: **the discriminating features are not the query's words.** In the LoCoMo failures, the informative features are things like *agent-bound predication present*, *turn opens on an acknowledgement token*, *clause length*, *whether the referent is introduced here or anaphorically*. These are rare in the corpus (high idf, low firing), weakly correlated with each other, and mostly absent from a BM25 query. An expansion recoding over such features produces near-orthogonal codes for two turns that share a topic; a sparse lexical vector does not.

### 1.4 The separation evidence is behavioural, not only anatomical

This matters because it licenses the *design claim* rather than a metaphor.

- Leutgeb, Leutgeb, Moser & Moser (2007, *Science* 315(5814):961–966): CA3 place representations change gradually with small environment changes (pattern completion), DG representations change abruptly (separation). Same animals, same task, opposite profile.
- McHugh et al. (2007, *Science* 317(5834):94–99): deleting NMDA receptors in DG granule cells *selectively* impairs the ability to discriminate two similar contexts while leaving a single familiar context intact. This is the double dissociation a design claim needs: separation is a separable function, not a side effect of storage.
- Bakker, Kirwan, Miller & Stark (2008, *Science* 319(5870):1640–1642): high-resolution fMRI in humans shows a DG/CA3 gradient in the BOLD response consistent with separation, with the CA1 response consistent with completion.
- Neunuebel & Knierim (2014, *Neuron* 81(2):416–427): direct electrophysiological evidence in freely moving rats for CA3 completion from degraded input *and* DG separation, in the same recording session.
- Clelland et al. (2009, *Science* 325(5937):210–213) and Sahay et al. (2011, *Nature* 472(7344):466–470): adult-born granule cells are required for, and sufficient to improve, spatial pattern separation. Aimone, Deng & Gage (2011, *Neuron* 70(4):589–596) review the caveats honestly — the effect is real but the mechanism is contested.
- Yassa & Stark (2011, *Trends in Neurosciences* 34(10):515–525) is the review that reconciles the human and rodent literatures; cite it as the entry point rather than re-deriving it.

### 1.5 Indexed retrieval: the trace is addressed, not searched

- Teyler & DiScenna (1986, *Behavioral Neuroscience* 100(2):147–154) proposed the hippocampal memory index: the hippocampus stores a *pointer* to the neocortical ensemble active at encoding, so a partial cue can reactivate the whole.
- Nadel & Moscovitch (1997, *Current Opinion in Neurobiology* 7(2):217–227) developed the multiple-trace version: the index is per-episode, and retrieval is cue-driven reactivation of one index, not a scan over a corpus.
- Hopfield (1982, *PNAS* 79(8):2554–2558) supplies the dynamics: an autoassociative network settles into the stored pattern nearest the cue.
- Nakazawa et al. (2002, *Science* 297(5579):211–218): CA3 NMDA-receptor knockout abolishes associative recall from partial cues while sparing new encoding — completion is a separable function with its own substrate.
- Brun et al. (2002, *Science* 296(5576):2243–2246): place fields persist after the trisynaptic path is cut, showing the index can be driven by the direct temporoammonic path — i.e. **two addressing routes exist and they are not redundant**.

That last point is the one to steal. The brain addresses a memory by at least two routes (the sparse separated code through DG→CA3, and the direct cortical route), and uses the first when the second is ambiguous. RAVANA has exactly one route and no arbitration between routes.

### 1.6 The architecture, in one sentence each

| Stage | Operation | Failure it prevents |
|---|---|---|
| Entorhinal → DG expansion | remix input into a larger, decorrelated space | two similar episodes sharing a code |
| DG sparse threshold | keep top-$k$ units only | graded similarity leaking into retrieval |
| DG → CA3 | sparse input drives an attractor | a partial cue failing to reach the trace |
| CA3 competition | lateral inhibition / normalisation | several traces co-active, no winner |
| CA1 comparator | compare recall against the actual cue | confidently recalling the *wrong* episode |

The CA1 comparator is the stage RAVANA has no analogue of at all, and it is the one that produces the 19 no-evidence failures: a system with no comparator either always asserts or always hedges, because it has no quantity representing "the recall does not match the cue".

---

## 2. Retrieval mode and criterion setting

### 2.1 Retrieval mode is a brain state, not a query

- Tulving (1983, *Elements of Episodic Memory*, Oxford: Clarendon Press) introduced **retrieval mode**: a tonically maintained cognitive state that must be entered before a cue can be treated as a retrieval cue at all.
- Lepage, Ghaffar, Nyberg & Tulving (2000, *PNAS* 97(1):506–511) found a common prefrontal (and posterior midline) network active for *all* successful episodic retrievals regardless of cue type or content — direct evidence for a mode that is content-independent.
- Wheeler, Stuss & Tulving (1997, *Psychological Bulletin* 121(3):331–354) tied the mode to frontal-lobe function and autonoetic awareness.

Design implication: the *decision to retrieve* is separate from the retrieval itself, and it is set before the cue is evaluated. An engine that runs the same scorer on every turn has no mode — it cannot be in a "this is a question about the record" state versus a "this is new content to encode" state, and it pays full retrieval cost on every turn. On a 20 W budget that is the difference between feasible and not.

### 2.2 Control: the prefrontal cortex sets the cue and the target specification

- Badre & Wagner (2007, *Neuropsychologia* 45(13):2883–2901) is the review to cite: left ventrolateral PFC implements *controlled* retrieval — selecting a cue, specifying the target format, and post-retrieval selection among competing alternatives.
- Wagner, Maril, Bjork & Schacter (2001, *NeuroImage* 14(6):1337–1347) separated cue specification from post-retrieval selection within lateral PFC.
- Dobbins, Foley, Schacter & Wagner (2002, *Neuron* 35(5):989–996) showed multiple distinct prefrontal processes subserve source memory — "which episode" is answered by a different operation than "what was said".
- Fletcher & Henson (2001, *Brain* 124(5):849–881) reviews the frontal contributions to encoding vs retrieval.

The operative idea for the algorithm: **the query is transformed into a target specification before scoring.** `what did Caroline research` becomes a specification *{holder: Caroline, slot: activity/investigation, required: agent-bound predication}*. That transform is what makes the contrast in §0.2 visible: the specification says which feature must be present, so a candidate lacking it is excluded regardless of lexical overlap. The engine currently has a fragment of this (category-noun stripping, speaker binding) implemented as regexes and constants; §4 makes it a *learned* slot model.

### 2.3 Monitoring and the accumulator: how the brain represents "how good is this recall"

- Henson, Shallice & Dolan (1999, *Brain* 122(7):1367–1381): right dorsolateral PFC responds to the *amount of retrieval monitoring required*, independent of success — evidence that monitoring effort is a represented quantity.
- Wagner, Shannon, Kahn & Buckner (2005, *Trends in Cognitive Sciences* 9(9):445–453) and Cabeza, Ciaramelli, Olson & Moscovitch (2008, *Nature Reviews Neuroscience* 9(8):613–625) give the parietal account: the lateral parietal cortex accumulates retrieval evidence and feeds an attention-based signal to the decision.
- Kiani & Shadlen (2009, *Science* 324(5928):759–764): parietal neurons encode a *decision confidence* that is a monotone function of the accumulated evidence, and it predicts the animal's own choices on a later, harder trial.
- Kepecs, Uchida, Zariwala & Mainen (2008, *Nature* 455(7210):227–231): orbitofrontal neurons carry decision confidence in a way that generalises across tasks.
- Insabato, Pannunzi, Rolls & Deco (2010, *Journal of Neuroscience* 30(42):14220–14228) model the ventromedial contribution to confidence as an attractor read-out.

Two design consequences. First, **confidence is a first-class signal computed alongside the answer**, not a by-product of the score. Second, **confidence is calibrated**: Kiani & Shadlen's monkeys' confidence predicts their own accuracy, which is the property RAVANA lacks — the 19 no-evidence answers are a calibration failure as much as a content failure.

### 2.4 How a criterion gets *set* rather than chosen

This is the crux of the user's constraint ("no hand-tuned constants"). The psychophysics literature is unambiguous that criteria are not fixed points but quantities that shift with measurable task statistics.

- Green & Swets (1966, *Signal Detection Theory and Psychophysics*, Wiley) is the origin; Macmillan & Creelman (2005, *Detection Theory: A User's Guide*, 2nd ed., Erlbaum) is the implementable reference.
- Hirshman (1995, *JEP: Learning, Memory, and Cognition* 21(2):302–313): the recognition criterion shifts when the *strength* distribution shifts, not only when base rates shift — a criterion tracks the evidence distribution itself.
- Stretch & Wixted (1998, *JEP:LMC* 24(6):1379–1396): strength-based and frequency-based mirror effects dissociate, so the criterion is not a single scalar driven by one statistic.
- Benjamin & Bawa (2004, *Journal of Memory and Language* 51(2):159–172): criterion placement is driven by *distractor plausibility* — the observer places the criterion to keep the false-alarm rate near a target, which is exactly the "how plausible were the alternatives" quantity a set-level scorer produces.
- Wixted (2007, *Psychological Review* 114(1):152–176) reconciles the dual-process and SDT accounts and is the honest citation for the claim that a single strength axis plus a criterion is sufficient for recognition — the claim this design rests on.
- Ratcliff & Murdock (1976, *Psychological Review* 83(3):190–214) is the item-recognition model whose key insight is that the *distribution* of the score across items, not the score of one item, is what the decision uses.

Synthesis: **criterion = f(evidence distribution, base rate, payoff ratio)**, estimated from the stream. All three inputs are observable in a conversation (§5).

### 2.5 Stopping: retrieval is a controlled loop with an exit

- Ratcliff (1978, *Psychological Review* 85(2):59–108): the diffusion model — evidence accumulates to a boundary; response time and accuracy both follow from the boundary distance.
- Kiani & Shadlen (2009) as above: the boundary is read out as confidence.
- Koriat (1993, *Psychological Review* 100(4):609–639): the **accessibility model** of feeling-of-knowing — the FOK is computed from the *accessibility of partial information* during the retrieval attempt, not from the stored trace's strength. This is the single most useful citation in this section for RAVANA: it says a system can estimate whether it is about to succeed from *how much structure the failed attempt produced*, which is directly computable (how many candidates carried the required slot; how much of the target specification was satisfied).
- Koriat (2000, *Consciousness and Cognition* 9(2):149–171) extends it to the control of search itself.
- Nelson & Narens (1990, in *Psychology of Learning and Motivation* 26:125–173) gives the monitoring-and-control loop shape: monitor → set criterion → control search → monitor again.

The implementable form: retrieval is a loop with **rounds**, each round widening the cue, and an exit when the calibrated confidence crosses a *computed* boundary or when the marginal expected value of another round goes negative. That is the stopping rule §4.5 specifies.

### 2.6 Retrieval effort is a signal, not a cost

- Craik & Lockhart (1972, *Journal of Verbal Learning and Verbal Behavior* 11(6):671–684) established depth of processing.
- Roediger & Karpicke (2006, *Psychological Science* 17(3):249–255): retrieval practice improves later retention more than restudy.
- Kornell, Bjork & Garcia (2011, *Journal of Memory and Language* 64(2):109–122): *more effortful* retrieval, even when it fails, produces more learning than easy retrieval. They separate the retrieval-attempt strength account from the study-phase-retrieval account.
- Bjork & Bjork (2011, in *Psychology and the Real World*, Worth) frame it as desirable difficulty.

For an online-learning engine this is not decoration: **a retrieval that required several rounds and a widened cue is a high-information event about the record's addressing**, and should update the index more strongly than a first-round hit. The engine currently learns nothing from its misses.

---

## 3. Semanticization: repeated similar episodes become an attribute-like trace

The 20 paraphrase/inference failures and the cat-1 multi-hop failures (8/32) are not selection failures — no single turn contains the answer. They need a trace that has *already* abstracted across episodes. That is what the second memory system does.

### 3.1 Complementary learning systems: why there must be two stores

- McClelland, McNaughton & O'Reilly (1995, *Psychological Review* 102(3):419–457) is the canonical statement. Fast hippocampal learning of specific episodes is *interference-prone* if used as the substrate for generalisation; slow interleaved neocortical learning extracts structure but cannot bind a single episode. The two systems are complementary because each does what the other cannot.
- O'Reilly & McClelland (1994, *Hippocampus* 4(6):661–682) supplies the mechanism on the encoding side: conjunctive encoding in the hippocampus avoids the trade-off between separability and generalisation that a single network cannot escape.
- Kumaran, Hassabis & McClelland (2016, *Trends in Cognitive Sciences* 20(7):512–534) is the updated statement and the one to cite for a modern design: replay is not a single process, and the system needs *both* episodic reinstatement and statistical abstraction, with a controller deciding which.

**The design claim follows directly:** RAVANA has the fast store (episodic records) and no slow store (abstracted slot values). A single store forced to serve both roles is exactly the trade-off O'Reilly & McClelland showed is not avoidable within one network — which is why adding a 21st constant to the fast store's scorer cannot produce an abstraction.

### 3.2 Schema and the single-trial route into the slow store

- Bartlett (1932, *Remembering*, Cambridge University Press) is the origin of the schema idea, and is worth citing precisely because it is a *reconstructive* claim: recall is shaped by an existing organised structure.
- Tse et al. (2007, *Science* 316(5821):76–82): once a schema exists, a new consistent fact is encoded into cortex in **one trial** — the slow system's slowness is conditional on the absence of structure.
- Tse et al. (2011, *Science* 333(6044):891–895): the single-trial consolidation is accompanied by schema-dependent gene activation in cortex, and requires the hippocampus at encoding.
- van Kesteren, Ruiter, Fernandez & Henson (2012, *Trends in Neurosciences* 35(4):211–219): the mnemonic congruence/incongruence account — schema-consistent material is assimilated quickly, schema-inconsistent material must be accommodated slowly.

This is the licensing citation for a **schema-consistency gate on ingest** rather than a fixed corroboration count: a value that fills a slot the system already has is learned once; a value that contradicts the slot must be interleaved and slow. RAVANA's current `k`-distinct-source admission rule is the crude proxy for this and the brief should say so (§7).

### 3.3 The abstraction is literally extracted from overlap across episodes

- Richards et al. (2014, *Nature Neuroscience* 17(7):981–986) is the key result: mice trained on **multiple** similar fear-conditioning episodes develop a *generalised* memory that is independent of the hippocampus and is expressed in cortex, while a single episode stays hippocampal. The title says it: *patterns across multiple memories are identified over time.* This is the mechanism behind "repeated similar episodes become an attribute-like trace" and it should be the headline citation for §3.
- Winocur & Moscovitch (2011, *Journal of the International Neuropsychological Society* 17(5):766–780) and Winocur, Moscovitch & Bontempi (2010, *Neuropsychologia* 48(8):2339–2356) give the **transformation** account: remote memories are not the same trace with a lower hippocampus weight, they are *schematised* — detail lost, gist preserved. Cite these rather than the standard consolidation account when the point is that the trace changes *form*.
- Moscovitch, Cabeza, Winocur & Nadel (2016, *Annual Review of Psychology* 67:105–134) and Robin & Moscovitch (2017, *Current Opinion in Behavioral Sciences* 17:114–123) are the modern reviews; Robin & Moscovitch specifically separates detail, gist and schema.
- Frankland & Bontempi (2005, *Nature Reviews Neuroscience* 6(2):119–130) and Squire & Alvarez (1995, *Current Opinion in Neurobiology* 5(2):169–177) are the standard-consolidation counterpoint; citing both is honest about the live disagreement.

### 3.4 Structure is learned from sequence, not from labels

- Schapiro, Rogers, Cordova, Turk-Browne & Botvinick (2013, *Nature Neuroscience* 16(4):486–492): hippocampal representations come to reflect **temporal community structure** — items that occupy the same position in a transition graph become similar. Unsupervised, from sequence alone.
- Schapiro, Turk-Browne, Norman & Botvinick (2016, *Hippocampus* 26(1):3–8) extends it to statistical learning of that structure.
- Howard & Kahana (2002, *Journal of Mathematical Psychology* 46(3):269–299): the temporal context model — each item is stored with a context vector that drifts, so recency and contiguity fall out of the representation rather than being added as terms.
- Polyn, Norman & Kahana (2009, *Psychological Review* 116(1):129–156): the context-maintenance-and-retrieval model, which is the implementable version and the direct source for a *learned* temporal term.
- Kahana (1996, *Memory & Cognition* 24(1):103–109): the lag conditional response probability — the empirical curve of "given I just recalled item at position $i$, what lag do I recall next". This is a **measurable distribution** in any stream, and it is the right way to get a temporal prior without hand-setting one.

Consequence: the temporal term in the scorer should be a kernel estimated from the stream's own lag statistics, not a constant. RAVANA has no temporal term at all in the BM25 path, which is a plausible partial explanation for cat-2 sitting at 30/37 while cat-1 sits at 8/32 — and a testable one (§6).

### 3.5 Why the semantic trace is not a lookup table

- Knowlton & Squire (1993, *Science* 262(5140):1747–1749): amnesic patients learn a category structure while denying memory of the exemplars — abstraction is a separate system, and it survives hippocampal damage.
- Ashby & Maddox (2005, *Annual Review of Psychology* 56:149–178) and Seger & Miller (2010, *Annual Review of Neuroscience* 33:203–219) survey the multiple category-learning systems; the relevant distinction is explicit rule-based versus procedural/gradual.
- Love, Medin & Gureckis (2004, *Psychological Review* 111(2):309–332): **SUSTAIN** is the model to implement. It grows clusters when a new item is sufficiently surprising, learns per-dimension attention weights, and its growth criterion is a likelihood comparison rather than a threshold. That is exactly the "learned rather than hand-set" property the brief requires, and it is a few dozen lines of Python.

---

## 4. Algorithm spec

Everything below is offline, pure Python/NumPy, no gradients over a network, no LLM. Parameters are estimated from the stream; where a threshold appears it is derived from a statistic, and the derivation is stated.

### 4.0 The substrate

A **record** $r_i$ is one clause (not one turn — clause windowing is already justified in `references/memory-mechanism-design.md`):

```
r = {id, speaker, session, turn_idx, clause_idx, tokens[], stem[],
     slot_values[(holder, slot, value)],
     features: float[d],      # d ~ 12, see 4.1
     engram: int[k],          # sparse code, k ~ 8-16, see 4.1
     n_retrieved, n_uptaken, n_corrected}
```

Two counters do the learning: `n_uptaken` (this record was used in a reply the interlocutor accepted) and `n_corrected` (a reply built on it was corrected). §5 defines how those are detected.

### 4.1 M1 — Sparse expansion recoding (DG)

**Data structure.** A fixed, seeded sparse random projection $W \in \mathbb{R}^{k \times d}$ with exactly $s=3$ nonzeros per row, each $\pm 1$ (Achlioptas-style). For each record, compute

$$h = \mathrm{ReLU}(W \cdot z(r)) \quad\text{then}\quad \mathrm{engram}(r) = \mathrm{topK}(h, k)$$

**Why this and not a hashed bag of words.** Dasgupta, Stevens & Navlakha (2017, *Science* 358(6364):793–796) showed the *Drosophila* olfactory circuit implements exactly this operation — a sparse random expansion followed by winner-take-all — and that it performs as locality-sensitive hashing with better separation than the standard LSH families. It is the cheapest known algorithm for turning a similarity-preserving code into a separation-preserving one, and it needs no training at all: only a seed.

**Parameters and how they are estimated.**

| Parameter | Statistic | Window | Rule |
|---|---|---|---|
| $d$ (input dim) | count of feature families with non-zero variance in the first 50 records | first 50 records | drop constant features; re-check every 200 records |
| expansion ratio $m/d$ | — | — | set from the *measured* separation curve, see below |
| $k$ (active units) | — | rolling 500 records | choose $k$ = smallest value where measured **collision rate** $\Pr[\lVert \mathrm{engram}(r_i) \cap \mathrm{engram}(r_j)\rVert / k > \tau]$ between records with *different* `n_uptaken` histories falls below the between-same-record rate by a factor of 3 |
| $\tau$ | — | same | 0.5, and it is a *reporting* threshold on a measured curve, not a decision threshold |

**The separation curve is the estimator.** For expansion ratios {4, 8, 16, 32}, compute the mean Jaccard overlap of engrams for (a) pairs of records that both received uptake for the same query, (b) pairs that received uptake for different queries. The ratio (b)/(a) is the separation gain. Babadi & Sompolinsky (2014) predict it rises then flattens; pick the smallest ratio that is within 10% of the observed maximum. **No human picks the number; the curve does.**

**Cost.** $d \approx 12$, $m = 128$, $k=12$: about 1,500 multiply-adds per record at encode time, once. Negligible.

### 4.2 M2 — Set-competition scoring (CA3 attractor / lateral inhibition)

This is the fix for all three defects in §0 and it is the highest-value change in the document.

**Data structure.** Replace per-candidate scoring with a **listwise** model. Given query features $q \in \mathbb{R}^f$ and candidate feature matrix $X \in \mathbb{R}^{n \times f}$:

$$u_i = \theta^\top \big(q \odot x_i\big) + \phi^\top \psi(q, x_i) + \gamma^\top g_i$$
$$\Pr(r_i \mid q, \mathcal{C}) = \mathrm{softmax}(u / T)$$

where $\psi$ holds the **interaction** terms that a per-candidate score cannot express: shared-with-query-token count minus the same count for the best competitor, whether this candidate uniquely carries the target slot, whether it is the only candidate with agent-bound predication. $g_i$ holds the count features (`n_uptaken`, `n_corrected`, recency rank).

Three properties fall out, each matching a mechanism:

- **Competition.** The softmax normalises *across* candidates — the CA3 lateral-inhibition/divisive-normalisation analogue (Rolls 2007; Norman, Newman & Perotte 2005, *Neural Networks* 18(9):1212–1228, on oscillating inhibition as the interference-reduction mechanism). A candidate's probability now depends on how plausible the others are, which is Defect 2 solved by construction.
- **Discrimination, not match.** $\psi$ is a contrast term, so a feature that all candidates share contributes zero. This is Defect 1 solved: the scorer is rewarded for *distinguishing*, not for *matching*.
- **Margin.** $u_{(1)} - u_{(2)}$ is available for free and is the quantity §2.4 says the criterion needs.

**How $\theta, \phi, \gamma, T$ are learned without gradients-heavy training.** A rolling **ridge regression on the listwise log-odds**, refit every $N=500$ records by closed form:

$$\hat w = (X^\top X + \lambda I)^{-1} X^\top y, \qquad \lambda = \mathrm{tr}(X^\top X)/f \cdot 10^{-3}$$

With $f \approx 20$ this is a 20×20 solve — microseconds. $y_i$ is the observed choice: 1 for the record that received uptake for that query, 0 otherwise (soft targets from `n_uptaken / (n_uptaken + n_corrected + 1)` where available). Robbins & Monro (1951, *Annals of Mathematical Statistics* 22(3):400–407) gives the online alternative if a rolling window is undesirable; Rescorla & Wagner (1972, in *Classical Conditioning II*, Appleton-Century-Crofts) gives the delta-rule form, which is the biologically-named version of the same update.

$T$ is fit, not set: after $\hat w$ is stable, $T$ = the value minimising the negative log-likelihood of the same held-out records. One scalar, one-dimensional search, closed form not required.

**Why ridge and not a network.** $f \approx 20$, $n \le 50$ candidates, and the labels are noisy (§5). A linear listwise model with 20 parameters on thousands of stream-derived pairs is in the regime where the bias-variance trade-off favours the linear model — and the repo's own history (§`references/diagnosing-learned-components.md` §11) records a fitted logistic collapsing to a constant when fed uninformative features, which is the failure mode to guard against. The guard is in §6: the model must show a spread on real vectors, not a constant.

### 4.3 M3 — Distinctiveness as an explicit term

Rather than a bonus for echoing the interlocutor (`ECHO_BOOST=1.5`), compute the property structurally:

$$\mathrm{dist}_i = 1 - \frac{\lVert \mathrm{engram}(r_i) \cap \bigcup_{j \ne i} \mathrm{engram}(r_j) \rVert}{k}$$

A record whose sparse code is largely shared with the rest of the candidate set is not evidence about *which* — it is evidence about *what*. This is the DG principle applied at decision time rather than at encode time, and it is the term that replaces all of the hand-set additive bonuses. Its weight is a component of $\gamma$ in 4.2 and is learned there.

### 4.4 M4 — A criterion estimated from calibrated uptake

**The statistic.** Define, for a query with top score $u_{(1)}$ and margin $\Delta = u_{(1)} - u_{(2)}$:

$$\hat p = \Pr[\text{answer used} \mid \Delta \text{ bucket}, u_{(1)} \text{ bucket}]$$

estimated as a **binned empirical frequency over the stream's own history**, with Laplace smoothing, refreshed every 200 queries. This is the reliability/calibration curve, and it is the object Fleming & Lau (2014, *Frontiers in Human Neuroscience* 8:443) prescribe for measuring metacognition: compare stated confidence against observed accuracy, per bin, and report the calibration, not the mean confidence.

**The criterion.** Report iff

$$\hat p \cdot U_{+} > (1-\hat p)\cdot U_{-}$$

with the utilities estimated, not assigned:

- $U_{-}$ (cost of a wrong answer) $\propto$ the measured **correction rate** — the fraction of replies after which the next speaker's turn contains a correction marker (*no*, *not what I*, *I meant*, a re-asked question with a changed cue). Counted over the stream.
- $U_{+}$ (value of a right answer) $\propto$ the measured **uptake rate** — the fraction of replies after which the next turn continues the same referent rather than switching topic.

Both are observable, both are counted, and neither is a constant. The crossing point $\hat p^* = U_{-}/(U_{+}+U_{-})$ moves automatically when the conversation's correction rate moves, which is precisely the property of a criterion (Hirshman 1995; Benjamin & Bawa 2004).

**Why this is not "a human setting a threshold."** There is a threshold, but no human chooses its value: its value is the crossing point of two rates measured from the same stream the system is answering in. That is a *fitting* operation, and it is falsifiable (§6, P3).

### 4.5 M5 — Stopping rule

Retrieval runs in at most $R=3$ rounds; round $r$ widens the cue by relaxing one requirement of the target specification, cheapest first.

Continue iff $\hat p_r < \hat p^*$ **and** $\mathbb{E}[\Delta \hat p \mid \text{round } r{+}1] > \hat p^* - \hat p_r$.

The expectation is estimated from the stream: the mean calibration gain observed historically when a round-$r$ failure was followed by a round-$(r{+}1)$ success — one counter per round. If no such gain has ever been observed, the loop exits after round 1, which is correct behaviour rather than a tuned constant (Ratcliff 1978's boundary; Koriat 1993's accessibility signal as the drift-rate proxy).

This also supplies the **comparator** function RAVANA lacks: $\hat p$ is the quantity that distinguishes "recalled confidently" from "recalled the nearest thing", and it is what makes an honest abstention possible without a hedge template.

### 4.6 M6 — Temporal context kernel from stream lags

Build the empirical lag distribution: for every query in the stream, the signed distance (in clauses) between the query's position and the position of the record that received uptake. Smooth with a 3-point kernel. This yields $\kappa(\ell)$, the answer-lag prior.

Contiguity is then a *feature*, not a bonus: $\kappa(\ell_i)$ enters $x_i$ in 4.2, and its weight is learned with the rest. Kahana (1996) and Polyn et al. (2009) are the source for the shape; the point is that the shape is measured here rather than imported.

### 4.7 M7 — Semanticization: clustering with an MDL growth rule

**Data structure.** A slot table `(holder, slot) -> [ (value, support, first_seen, last_seen) ]` plus a per-cluster prototype vector over the same feature space.

**Update rule (SUSTAIN-shaped).** For a new `(holder, slot, value)` triple:

1. Compute membership $m_c$ = cosine to each cluster prototype.
2. Reassign the new item to $\arg\max_c m_c$.
3. **Grow a new cluster iff** the description-length gain exceeds the cost:

$$\log \Pr(x \mid \text{existing clusters}) - \log \Pr(x \mid \text{new cluster}) < \log(N+1) - \log N + \log \sigma^2$$

That is the BIC/MDL growth criterion (Rissanen 1978, *Automatica* 14(5):465–471; Love et al. 2004). **The growth threshold is a function of $N$, so it tightens as the store grows and no human sets it.** Early on the system over-splits; as evidence accrues it merges. That is the schema-formation curve, and §6 measures whether it appears.

4. **Merge when a cluster's members share a value under a stricter normalization**: if the same value appears $\ge 3$ times with $\ge 2$ distinct surface forms, promote it to a *canonical* value and store the variants, not the strings. This is the semanticization step: the trace becomes attribute-like, and a question phrased in a new surface form can address it.

**Retrieval interaction.** A query with a resolved `(holder, slot)` reads the slot table directly — one lookup, no ranking. That is Koriat's accessibility signal repurposed: the presence of a filled slot with $\ge 3$ support is itself evidence, and it converts a competition among episodes into a readout of an abstracted trace. This is the mechanism the 20 paraphrase failures need.

### 4.8 M8 — Separate-or-merge at encode

When a new record arrives, compute $\mathrm{engram}$ overlap with the nearest stored record $r^*$ in the same session.

- If overlap $>$ $\theta_{\text{merge}}(N)$ → the new record is a restatement: increment $r^*$'s support, do not create a new record. (Redundancy is the cheapest thing to drop — `references/memory-mechanism-design.md`.)
- Else if overlap $>$ $\theta_{\text{sep}}$ → **create the record but store the *difference* engram**: $\mathrm{engram}(r) \setminus \mathrm{engram}(r^*)$. This is the separation step at encode time: the code that gets stored for a near-duplicate is the code for what makes it different.
- Else → create normally.

Both thresholds come from the measured distribution: $\theta_{\text{sep}}$ = the 90th percentile of the within-speaker pairwise overlap distribution; $\theta_{\text{merge}}$ = the 99th percentile of the *between-session* overlap distribution. Percentiles of measured distributions, refreshed monthly — not magic numbers.

### 4.9 Summary table

| Mechanism | Brain analogue | Data structure | Learned parameters | Estimator | Window |
|---|---|---|---|---|---|
| M1 expansion | DG expansion recoding | sparse random projection + topK | $k$, ratio | separation curve (Babadi & Sompolinsky 2014 shape) | first 500 records |
| M2 competition | CA3 attractor + inhibition | listwise softmax | $\theta,\phi,\gamma,T$ | closed-form ridge on uptake labels | rolling 500 |
| M3 distinctiveness | DG sparsity at readout | set-overlap term | weight in $\gamma$ | same ridge | rolling 500 |
| M4 criterion | SDT criterion / confidence readout | calibration table | $\hat p^*$ | correction vs uptake rates | rolling 200 queries |
| M5 stopping | diffusion boundary / FOK accessibility | round loop | per-round gain | historical round-$r$ success gain | all history |
| M6 temporal | temporal context model | lag kernel $\kappa(\ell)$ | shape + weight | empirical answer-lag histogram | all history |
| M7 semanticization | schema / SLI / cortical abstraction | slot table + prototypes | cluster growth, merge | MDL/BIC on $N$ | streaming |
| M8 separation at encode | DG sparse thresholding | difference engram | $\theta_{\text{sep}},\theta_{\text{merge}}$ | 90th/99th percentile of measured overlap | rolling 1000 |

---

## 5. How the system knows it improved, without a human setting a threshold

Four label-free signals, all properties of the conversation itself.

**L1 — Uptake.** After a reply, the interlocutor's next turn either continues the reply's referent or switches. Continuation (a pronoun whose antecedent is only in the retrieved record, a repetition of a content word from it, an "and also", an elaboration) is a positive label for that record. **This is the primary training signal for M2** and it needs no annotation.

**L2 — Correction.** The next turn contains a negation, a re-asked question with a modified cue, or an explicit *I meant*. This is a negative label, and its *rate* is $U_{-}$ for M4.

**L3 — Question–answer adjacency.** The stream contains genuine questions followed by the other speaker's answer. Each such pair is a `(query, gold record)` training instance. A 419-turn dialogue yields on the order of 10² such pairs; a real deployment yields orders of magnitude more. **This is the source of the answer-lag distribution (M6) and part of M2's supervision.**

**L4 — Paraphrase consistency.** The same question re-asked with different surface form should select the same record. Divergence between two paraphrases is an *unlabelled hard case*: it identifies exactly the pairs where the sparse code is not separating, which is where M1's $k$ should be tightened. This is the stream's own error-mining loop.

**The improvement test is therefore internal and falsifiable:** hold out 15% of the L1/L3 pairs by *session* (never by turn — the sessions are the natural blocks and turn-level splits leak temporal context). Refit on the rest. The system has improved iff held-out log-loss on the listwise choice decreased. Report the per-bin calibration error (§4.4) alongside, because a model can improve log-loss while becoming overconfident — the standard failure.

**What "no human threshold" means concretely:** the only numbers a person could still be tempted to set are $f$ (feature count), $k$ (sparsity), $R$ (rounds), and $T$. Each is either derived from a measured curve (M1: separation curve, M2: likelihood fit) or bounded by cost (M5: rounds until expected gain is negative). None is a magnitude of evidence. The distinction matters: `ECHO_BOOST=1.5` asserts *how much* a fact is worth; `k` asserts *how many units fire*, which the separation curve then corrects.

---

## 6. Falsifiable predictions

Each is stated as: what moves, on which subset, and what refutes it. Run each behind a default-off flag, in the engine-free prototype first (`scratch/<mech>.py`, per `references/memory-mechanism-design.md`), then A/B in the engine.

**P1 — M1 (expansion) is a separation mechanism, not a general booster.**
*Prediction:* accuracy on the **high-cue-overlap subset** (questions where the gold and at least one distractor share $\ge 2$ content stems — the subset containing most of the 33 selection failures) rises by $\ge 8$ points absolute; accuracy on the low-overlap subset is unchanged within $\pm 2$.
*Refutation:* a gain that is uniform across subsets would mean the mechanism is acting as a second lexical match, not as separation. **A uniform gain refutes the design claim** even if the headline number improves.
*Secondary check:* the measured separation curve must show the rise-then-plateau shape Babadi & Sompolinsky predict. A monotone curve at every ratio means the features, not the expansion, are doing the work.

**P2 — M2 (competition) changes *which* record wins, not just the score.**
*Prediction:* the argmax of M2 disagrees with the BM25 argmax on $\ge 25\%$ of questions, and among the disagreements the M2 winner is the gold turn at a rate significantly above chance (binomial test, $\alpha=0.05$). Selection failures drop from 33 to $\le 20$ ($\ge 40\%$ relative reduction).
*Refutation:* if M2's argmax agrees with BM25 on $>95\%$ of questions, the listwise terms are carrying no signal — the model has collapsed, which is the exact failure recorded in the repo's own notes (a fitted gate reading 0.501 for every input). Check the fitted $\hat w$ for a near-constant prediction *before* reading the accuracy as a result. Also refuted if the disagreements are at chance: then $\psi$ is fitting noise, which usually means the labels in §5 are mis-attributed.

**P3 — M4 (criterion) is calibrated.**
*Prediction:* the reliability curve is monotone and the Brier score beats the constant-base-rate predictor by $\ge 20\%$ relative. Abstention rate on genuinely unanswerable queries (a held-out set of questions about absent entities) rises above 80% *without* raising the abstention rate on answerable ones above 15%.
*Refutation:* a flat reliability curve (all buckets $\hat p \approx$ base rate) means the margin $\Delta$ does not carry confidence information — M2 has produced a score, not a posterior. Also refuted if abstention rises uniformly: that is a constant threshold in disguise, and the whole point was that $\hat p^*$ should move with the correction rate.

**P4 — M7 (semanticization) is what the multi-hop and paraphrase failures need.**
*Prediction:* cat-1 (8/32) and the 20 paraphrase failures improve; cat-4 (34/70, mostly single-turn lexical) does not. The **mechanism-specific** measure is the countable one: the fraction of cat-1 answers traceable to $\ge 2$ distinct evidence turns (6-gram match) rises from its current value, while the fraction traceable to exactly one stays flat.
*Refutation:* cat-1 improving while the multi-turn traceability fraction does not means the gain came from retrieval luck, not from the slot table. Also refuted if the slot table's cluster count grows without bound — that means the MDL growth rule is never satisfied, i.e. the features do not form clusters and the abstraction premise is wrong for this corpus. Report the cluster count as a first-class number, not a diagnostic.

**P5 — M6 (temporal kernel) is specific to temporal questions.**
*Prediction:* cat-2 (30/37) moves up and cat-3 (2/13) does not. The measured $\kappa(\ell)$ must be peaked at a non-zero lag — a monotone recency curve would mean the term is just a recency bonus and the TCM framing is decoration.
*Refutation:* improvement on cat-2 with a monotone $\kappa$ refutes the mechanism and licenses replacing M6 with a plain recency feature, which is cheaper. Say so rather than keeping the more elaborate model.

**P6 — The whole thing, as a negative control.**
*Prediction:* a **shuffled-label** arm (same features, same pipeline, §5 labels randomly permuted within session) must score at chance. If it does not, the pipeline is leaking — most likely through `n_uptaken` being read at a point that already saw the outcome, or through the held-out split being by turn rather than by session.
*This is the prediction that matters most*, because P2–P5 are all "did it go up" and only P6 can tell an improvement from a leak.

---

## 7. What this does NOT fix

Stated plainly, because a brief that claims everything is a brief nobody can check.

- **The 6 truncation failures.** M2 returns a *record*, and the reply truncated a correct record's answer. That is answer composition, not selection: the retrieved span was right and the generator cut it. Not addressed here. Belongs to `BRAIN_ANSWER_COMPOSITION.md`.
- **Some of the 19 no-evidence failures, and all of the ones caused by the generator.** M4 gives the system a calibrated confidence and therefore a principled abstention; it does not make the reply *cite* what it used. Evidence emission is a rendering contract. M4 will make the abstentions honest, not the assertions attributed.
- **Paraphrase failures that need world knowledge rather than record knowledge.** M7 abstracts over what was *said*. If the gold answer requires an inference the conversation never licensed (cat-3 is 2/13 for this reason, and it is mostly a knowledge-coverage problem, not a memory problem), no selection mechanism reaches it.
- **Speaker attribution errors.** S6-type failures (the queried holder's opinion answered from the other speaker's turn) are an *encoding* binding problem. M2 can only compete among records that were bound correctly. If the fact miner stored Caroline's question as Melanie's assertion (`references/memory-mechanism-design.md`, "Mine assertions, not questions"), the correct record does not exist, and a better ranker ranks garbage better.
- **Cross-session identity.** Two speakers in 19 sessions: if the same person is encoded as two holders, the slot table fragments and M7's support counts never reach the merge threshold. That is entity resolution, not selection.
- **The `k`-distinct-source admission rule.** §3.2 says schema-consistency, not a corroboration count, is the brain's criterion. Replacing RAVANA's counter with a consistency scorer is a separate change with its own measurement; this document identifies it and does not do it.
- **Whether any of this transfers beyond LoCoMo dialogue 0.** Every estimator here is fit *per stream*, which is the design's strength (no hand-tuning) and its weakness (nothing is guaranteed to transfer). The honest claim is that the *mechanisms* transfer and the *parameters* are refit. That claim is only testable on a second corpus, and this document cannot make it.

---

## 8. Citations

Page numbers given where I am confident; where I am not, the journal and year are given without them and the omission is deliberate rather than an oversight.

**Separation, sparsity, expansion**
- Marr, D. (1971). Simple memory: a theory for archicortex. *Phil. Trans. R. Soc. B* 262(841):23–81.
- Treves, A. & Rolls, E. T. (1994). Computational analysis of the role of the hippocampus in memory. *Hippocampus* 4(3):374–391.
- Rolls, E. T. & Kesner, R. P. (2006). A computational theory of hippocampal function, and empirical tests of the theory. *Progress in Neurobiology* 79(1):1–48.
- Rolls, E. T. (2013). The mechanisms for pattern completion and pattern separation in the hippocampus. *Frontiers in Systems Neuroscience* 7:74.
- Olshausen, B. A. & Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. *Nature* 381(6583):607–609.
- Barlow, H. B. (1972). Single units and sensation: a neuron doctrine for perceptual psychology? *Perception* 1(4):371–394.
- Attwell, D. & Laughlin, S. B. (2001). An energy budget for signaling in the grey matter of the brain. *J. Cereb. Blood Flow Metab.* 21(10):1133–1145.
- Babadi, B. & Sompolinsky, H. (2014). Sparseness and expansion in sensory representations. *Neuron* 83(5):1213–1226.
- Cayco-Gajic, N. A., Clopath, C. & Silver, R. A. (2017). Sparse synaptic connectivity is required for decorrelation and pattern separation in feedforward networks. *Nature Communications* 8:1116.
- Dasgupta, S., Stevens, C. F. & Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science* 358(6364):793–796.

**Separation evidence**
- Leutgeb, J. K., Leutgeb, S., Moser, M.-B. & Moser, E. I. (2007). Pattern separation in the dentate gyrus and CA3 of the hippocampus. *Science* 315(5814):961–966.
- McHugh, T. J. et al. (2007). Dentate gyrus NMDA receptors mediate rapid pattern separation in the hippocampal network. *Science* 317(5834):94–99.
- Bakker, A., Kirwan, C. B., Miller, M. & Stark, C. E. L. (2008). Pattern separation in the human hippocampal CA3 and dentate gyrus. *Science* 319(5870):1640–1642.
- Neunuebel, J. P. & Knierim, J. J. (2014). CA3 retrieves coherent representations from degraded input. *Neuron* 81(2):416–427.
- Clelland, C. D. et al. (2009). A functional role for adult hippocampal neurogenesis in spatial pattern separation. *Science* 325(5937):210–213.
- Sahay, A. et al. (2011). Increasing adult hippocampal neurogenesis is sufficient to improve pattern separation. *Nature* 472(7344):466–470.
- Aimone, J. B., Deng, W. & Gage, F. H. (2011). Resolving new memories: a critical look at the dentate gyrus, adult neurogenesis, and pattern separation. *Neuron* 70(4):589–596.
- Yassa, M. A. & Stark, C. E. L. (2011). Pattern separation in the hippocampus. *Trends in Neurosciences* 34(10):515–525.

**Indexing and completion**
- Teyler, T. J. & DiScenna, P. (1986). The hippocampal memory indexing theory. *Behavioral Neuroscience* 100(2):147–154.
- Nadel, L. & Moscovitch, M. (1997). Memory consolidation, retrograde amnesia and the hippocampal complex. *Current Opinion in Neurobiology* 7(2):217–227.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS* 79(8):2554–2558.
- Nakazawa, K. et al. (2002). Requirement for hippocampal CA3 NMDA receptors in associative memory recall. *Science* 297(5579):211–218.
- Brun, V. H. et al. (2002). Place cells and place recognition maintained by direct entorhinal-hippocampal circuitry. *Science* 296(5576):2243–2246.
- Norman, K. A., Newman, E. L. & Perotte, A. J. (2005). Methods for reducing interference in the complementary learning systems model. *Neural Networks* 18(9):1212–1228.

**Retrieval mode, control, monitoring, confidence**
- Tulving, E. (1983). *Elements of Episodic Memory*. Oxford: Clarendon Press.
- Lepage, M., Ghaffar, O., Nyberg, L. & Tulving, E. (2000). Prefrontal cortex and episodic memory retrieval mode. *PNAS* 97(1):506–511.
- Wheeler, M. A., Stuss, D. T. & Tulving, E. (1997). Toward a theory of episodic memory: the frontal lobes and autonoetic consciousness. *Psychological Bulletin* 121(3):331–354.
- Badre, D. & Wagner, A. D. (2007). Left ventrolateral prefrontal cortex and the cognitive control of memory. *Neuropsychologia* 45(13):2883–2901.
- Wagner, A. D., Maril, A., Bjork, R. A. & Schacter, D. L. (2001). Prefrontal contributions to executive control. *NeuroImage* 14(6):1337–1347.
- Dobbins, I. G., Foley, H., Schacter, D. L. & Wagner, A. D. (2002). Executive control during episodic retrieval. *Neuron* 35(5):989–996.
- Fletcher, P. C. & Henson, R. N. A. (2001). Frontal lobes and human memory. *Brain* 124(5):849–881.
- Henson, R. N. A., Shallice, T. & Dolan, R. J. (1999). Right prefrontal cortex and episodic memory retrieval. *Brain* 122(7):1367–1381.
- Wagner, A. D., Shannon, B. J., Kahn, I. & Buckner, R. L. (2005). Parietal lobe contributions to episodic memory retrieval. *Trends in Cognitive Sciences* 9(9):445–453.
- Cabeza, R., Ciaramelli, E., Olson, I. R. & Moscovitch, M. (2008). The parietal cortex and episodic memory: an attentional account. *Nature Reviews Neuroscience* 9(8):613–625.
- Kiani, R. & Shadlen, M. N. (2009). Representation of confidence associated with a decision by neurons in the parietal cortex. *Science* 324(5928):759–764.
- Kepecs, A., Uchida, N., Zariwala, H. A. & Mainen, Z. F. (2008). Neural correlates, computation and behavioural impact of decision confidence. *Nature* 455(7210):227–231.
- Insabato, A., Pannunzi, M., Rolls, E. T. & Deco, G. (2010). Confidence-related activity in ventromedial prefrontal cortex. *Journal of Neuroscience* 30(42):14220–14228.
- Fleming, S. M. & Lau, H. C. (2014). How to measure metacognition. *Frontiers in Human Neuroscience* 8:443.
- Ratcliff, R. (1978). A theory of memory retrieval. *Psychological Review* 85(2):59–108.

**Criterion setting and stopping**
- Green, D. M. & Swets, J. A. (1966). *Signal Detection Theory and Psychophysics*. Wiley.
- Macmillan, N. A. & Creelman, C. D. (2005). *Detection Theory: A User's Guide*, 2nd ed. Erlbaum.
- Hirshman, E. (1995). Decision processes in recognition memory. *JEP: Learning, Memory, and Cognition* 21(2):302–313.
- Stretch, V. & Wixted, J. T. (1998). On the difference between strength-based and frequency-based mirror effects. *JEP:LMC* 24(6):1379–1396.
- Benjamin, A. S. & Bawa, S. (2004). Distractor plausibility and criterion placement in recognition. *Journal of Memory and Language* 51(2):159–172.
- Wixted, J. T. (2007). Dual-process theory and signal-detection theory of recognition memory. *Psychological Review* 114(1):152–176.
- Ratcliff, R. & Murdock, B. B. (1976). Retrieval processes in recognition memory. *Psychological Review* 83(3):190–214.
- Koriat, A. (1993). How do we know that we know? The accessibility model of the feeling of knowing. *Psychological Review* 100(4):609–639.
- Koriat, A. (2000). The feeling of knowing: some metatheoretical implications for consciousness and control. *Consciousness and Cognition* 9(2):149–171.
- Nelson, T. O. & Narens, L. (1990). Metamemory: a theoretical framework and new findings. *Psychology of Learning and Motivation* 26:125–173.

**Retrieval effort**
- Craik, F. I. M. & Lockhart, R. S. (1972). Levels of processing. *Journal of Verbal Learning and Verbal Behavior* 11(6):671–684.
- Roediger, H. L. & Karpicke, J. D. (2006). Test-enhanced learning. *Psychological Science* 17(3):249–255.
- Kornell, N., Bjork, R. A. & Garcia, M. A. (2011). Why tests appear to prevent forgetting. *Journal of Memory and Language* 64(2):109–122.
- Bjork, E. L. & Bjork, R. A. (2011). Making things hard on yourself, but in a good way. In *Psychology and the Real World*. Worth.

**Consolidation, schema, semanticization**
- McClelland, J. L., McNaughton, B. L. & O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review* 102(3):419–457.
- O'Reilly, R. C. & McClelland, J. L. (1994). Hippocampal conjunctive encoding, storage, and recall: avoiding a trade-off. *Hippocampus* 4(6):661–682.
- Kumaran, D., Hassabis, D. & McClelland, J. L. (2016). What learning systems do intelligent agents need? Complementary learning systems theory updated. *Trends in Cognitive Sciences* 20(7):512–534.
- Bartlett, F. C. (1932). *Remembering: A Study in Experimental and Social Psychology*. Cambridge University Press.
- Tse, D. et al. (2007). Schemas and memory consolidation. *Science* 316(5821):76–82.
- Tse, D. et al. (2011). Schema-dependent gene activation and memory encoding in neocortex. *Science* 333(6044):891–895.
- van Kesteren, M. T. R., Ruiter, D. J., Fernandez, G. & Henson, R. N. (2012). How schema and novelty augment memory formation. *Trends in Neurosciences* 35(4):211–219.
- Richards, B. A. et al. (2014). Patterns across multiple memories are identified over time. *Nature Neuroscience* 17(7):981–986.
- Winocur, G. & Moscovitch, M. (2011). Memory transformation and systems consolidation. *Journal of the International Neuropsychological Society* 17(5):766–780.
- Winocur, G., Moscovitch, M. & Bontempi, B. (2010). Memory formation and long-term retention: convergence towards a transformation account. *Neuropsychologia* 48(8):2339–2356.
- Moscovitch, M., Cabeza, R., Winocur, G. & Nadel, L. (2016). Episodic memory and beyond: the hippocampus and neocortex in transformation. *Annual Review of Psychology* 67:105–134.
- Robin, J. & Moscovitch, M. (2017). Details, gist and schema. *Current Opinion in Behavioral Sciences* 17:114–123.
- Frankland, P. W. & Bontempi, B. (2005). The organization of recent and remote memories. *Nature Reviews Neuroscience* 6(2):119–130.
- Squire, L. R. & Alvarez, P. (1995). Retrograde amnesia and memory consolidation. *Current Opinion in Neurobiology* 5(2):169–177.

**Structure learning, temporal context, categorisation**
- Schapiro, A. C., Rogers, T. T., Cordova, N. I., Turk-Browne, N. B. & Botvinick, M. M. (2013). Neural representations of events arise from temporal community structure. *Nature Neuroscience* 16(4):486–492.
- Schapiro, A. C., Turk-Browne, N. B., Norman, K. A. & Botvinick, M. M. (2016). Statistical learning of temporal community structure in the hippocampus. *Hippocampus* 26(1):3–8.
- Howard, M. W. & Kahana, M. J. (2002). A distributed representation of temporal context. *Journal of Mathematical Psychology* 46(3):269–299.
- Polyn, S. M., Norman, K. A. & Kahana, M. J. (2009). A context maintenance and retrieval model of organizational processes in free recall. *Psychological Review* 116(1):129–156.
- Kahana, M. J. (1996). Associative retrieval processes in free recall. *Memory & Cognition* 24(1):103–109.
- Knowlton, B. J. & Squire, L. R. (1993). The learning of categories: parallel brain systems for item memory and category knowledge. *Science* 262(5140):1747–1749.
- Ashby, F. G. & Maddox, W. T. (2005). Human category learning. *Annual Review of Psychology* 56:149–178.
- Seger, C. A. & Miller, E. K. (2010). Category learning in the brain. *Annual Review of Neuroscience* 33:203–219.
- Love, B. C., Medin, D. L. & Gureckis, T. M. (2004). SUSTAIN: a network model of category learning. *Psychological Review* 111(2):309–332.

**Estimation**
- Robbins, H. & Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics* 22(3):400–407.
- Rescorla, R. A. & Wagner, A. R. (1972). A theory of Pavlovian conditioning. In *Classical Conditioning II*. Appleton-Century-Crofts.
- Rissanen, J. (1978). Modeling by shortest data description. *Automatica* 14(5):465–471.

---

**Line of attack, one sentence.** Replace score-then-argmax with separate-then-compete: a sparse expansion code for the record set (M1/M3), a listwise learned scorer with contrast features (M2), and a criterion on the calibration of that scorer's margin, with every magnitude fitted from the stream's own uptake and correction rates (M4/M5), plus a slot table that grows under an MDL rule so repeated episodes become one addressable value (M7).
