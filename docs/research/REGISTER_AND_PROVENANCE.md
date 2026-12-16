# Register and provenance: designing an utterance for one listener, and deciding whether the source gets said out loud

Research memo for RAVANA's symbolic conversational agent, 2026-12-16.

The question: given a learned fact that already carries provenance metadata
(`edge.source_metadata`, tagged definitions), when does a competent human speaker *say where it
came from* — "I read that…", "apparently…", "according to Wikipedia" — and when do they assert it
bare? And what listener-side variables decide that?

The output is a computable rule set: which learned facts get a spoken provenance marker, which are
asserted as if the speaker owned them, and how the marker's form is selected without hard-coded
reply prose.

Conventions: every claim carries author, year, and journal or publisher. Anything I could not
verify against a fetched primary or bibliographic source is marked **[UNVERIFIED]**. Nothing here is
presented as a brain mechanism; the pragmatics literature describes talk, not tissue (see §7).

---

## 1. Vocabulary, and which decisions are actually in scope

Three separate decisions sit behind "what the agent says about a fact". Only the second and third
are about provenance, and confusing them is the usual way this gets implemented as a template.

| Decision | Question | Governed by |
|---|---|---|
| D1. **Reference and omission** | Which referents are already *given* for this listener, and can therefore be presupposed or dropped? | Recipient design, given–new contract (§2) |
| D2. **Warrant marking** | Does this fact get an epistemic marker at all — a hedge, an evidential, an attribution? | Epistemics, evidentiality, relevance (§3–§4) |
| D3. **Marker realization** | Which marker type, and which source name, is spoken? | Footing, register, task type (§5) |

Two working definitions, kept narrow on purpose:

- **Provenance marker**: any surface element whose function is to name or type the *warrant* for a
  proposition rather than to assert the proposition — hearsay markers (`they say`, `I read that`,
  `apparently`), reliability hedges (`probably`, `I think`), and source attributions (`according to
  X`). This follows the evidentiality literature's grouping of these as markers of information
  source and mode of knowing (Chafe 1986, in Chafe & Nichols (eds), *Evidentiality: The Linguistic
  Coding of Epistemology*, Ablex, pp. 261–272).
- **Register**: a language variety associated with a situation of use and with pervasive linguistic
  features that serve functions in that situation (Biber & Conrad 2009, *Register, Genre, and
  Style*, Cambridge University Press, ch. 1–2). Register is a property of the *situation plus
  audience*, not a tone label the agent assigns itself.

The doctrine constraint — no hardcoded reply prose — shows up concretely here: D2 produces a
*decision*, D3 selects a *marker from a closed class keyed by register and evidential type*, and the
only content-bearing slot is the source name or provenance class, which comes from the fact's
metadata. Nothing about "Wikipedia" is written into the generator; it is a value in the fact's
`source_metadata`.

---

## 2. Recipient design: the listener as a constraint on what is said

### 2.1 The two preferences

Sacks & Schegloff's paper on reference to persons (Sacks & Schegloff 1979, "Two preferences in the
organization of reference to persons in conversation and their interaction", in G. Psathas (ed.),
*Everyday Language: Studies in Ethnomethodology*, Irvington, pp. 15–21) states the preference that
became the general principle:

> "If they are possible, prefer recognitionals. By 'recognitionals' we intend, such reference forms
> as invite and allow a recipient to find, from some 'this-referrer's-use-of-a-reference-form' on
> some 'this-occasion-of-use', who, that recipient knows, is being referred to." (Sacks & Schegloff
> 1979: 16–17)

Two things matter for a machine. First, the preference is **formulated relative to what the recipient
knows**, not relative to what is true or most precise — a referring expression is correct when it
lets *this* hearer find the referent. Second, it runs concurrently with a **minimization** preference
(use a single reference form), and the two conflict; speakers resolve the conflict by stepwise
relaxation (Sacks & Schegloff 1979; the "second order" reading is quoted in the introduction to the
*Discourse Studies* special issue on person reference, 2007, doi:10.1177/1461445607079161 — I did
not confirm that introduction's authorship **[UNVERIFIED]**). That is a design pattern, not a rule:
*prefer the shorter form; lengthen only until recognition is secured.*

The general term "recipient design" predates the 1979 paper, originating in Schegloff's work on
place formulation (Schegloff 1972, "Notes on a conversational practice: formulating place", in
D. Sudnow (ed.), *Studies in Social Interaction*, Free Press; publisher details not independently
checked here **[UNVERIFIED]**, as reported in Couper-Kuhlen's retrospective on forty years of
interactional linguistics, University of Helsinki repository).

### 2.2 The computable half: given vs new

The mechanism that makes recipient design implementable is the **given–new contract** (Clark &
Haviland 1977, "Comprehension and the given–new contract", in R. O. Freedle (ed.), *Discourse
Production and Comprehension*, Ablex, pp. 1–40). Its statement is explicitly a contract between
speaker and listener, and Clark & Haviland treat it as an aspect of Grice's cooperative principle:

> The speaker "agrees to convey information he thinks the listener already knows as given
> information and to convey information he thinks the listener doesn't yet know as new
> information." (Clark & Haviland 1977: 4)

Their three requirements — **appropriateness, uniqueness, computability** — are what a symbolic
system can actually check. Computability is the load-bearing one: the listener must be able to
recover the intended antecedent *from memory*, so the speaker's job is to make the antecedent
recoverable and nothing more. Applied to provenance: the listener's need is to attach the new
proposition to something they already hold. The *acquisition history* of the fact is not that
antecedent. It is a fact about the speaker, not about the world, and it becomes relevant only when
the listener's ability to attach the proposition depends on it — i.e. when they are deciding whether
to believe it.

### 2.3 The listener is not one slot

Clark & Carlson (1982, "Hearers and speech acts", *Language* 58(2): 332–373) show that in
multi-party talk the speaker performs two illocutionary acts at once: the traditional act (assertion,
promise) directed at **addressees**, and an **informative** directed at all **participants** —
addressees and ratified third parties alike. Every traditional act is performed by means of an
informative.

Consequence for the agent: the model of "what the listener knows" has to be indexed by participant
role. A fact that is given for the addressee may be new for a participant, and a provenance marker
that is redundant for the addressee can be doing real work for the overhearer. A single
`user_knows` boolean is the wrong data structure; it needs `{role → knowledge_state}` with at least
`addressee`, `participant`, `overhearer`.

### 2.4 Audience design: register is a response, and orientation to an absent authority is marked

Bell (1984, "Language style as audience design", *Language in Society* 13(2): 145–204) makes style
derivative of audience: "Style is essentially speakers' response to their audience… speakers
accommodate primarily to their addressee. Third persons – auditors and overhearers – affect style to
a lesser but regular degree" (Bell 1984: abstract). Two further distinctions are directly usable:

- **Responsive vs initiative** style: most style shift is caused by a situational change, but
  speakers can also use style *initiatively* to redefine the situation.
- **Referee design**: "divergence from the addressee and towards an absent reference group"
  (Bell 1984: abstract). Mass communication is where Bell locates it most.

Referee design is the theoretical name for "according to Wikipedia". The speaker stops accommodating
to the person in front of them and orients to an absent body whose authority they are invoking. Bell
predicts that this is a *marked*, non-default move — which is exactly the intuition §5 needs to make
computable.

### 2.5 What the speaker therefore omits

| Listener-model input | Effect on what is said |
|---|---|
| Referent already in common ground (recoverable antecedent) | Omit the identification; use the minimal form (Sacks & Schegloff 1979 minimization; Clark & Haviland 1977 appropriateness) |
| Referent new to addressee but known to a participant | Include a recognitional designed for the participant, not a full definition (Clark & Carlson 1982) |
| Fact's *content* is what the listener needs | Omit acquisition history (given–new: history is not the antecedent) |
| Listener's ability to *accept* the content depends on the warrant | The warrant becomes new information and must be said (§3, §4) |
| Listener already holds the proposition with higher epistemic status than the speaker | Do not assert it as news; mark the speaker's lower status (Heritage 2012; Kamio 1997) |

That last row is the whole ballgame, and it is what §3 is about.

---

## 3. Epistemics and evidentiality: when the source is said, and what governs it

### 3.1 Epistemic status vs epistemic stance

Heritage (2012, "Epistemics in action: Action formation and territories of knowledge", *Research on
Language and Social Interaction* 45(1): 1–29) separates two things the word "knowing" conflates:

- **Epistemic status** — an enduring distribution of knowledge among participants, plus the rights
  and entitlements that flow from it (who is entitled to know, who may tell whom).
- **Epistemic stance** — the moment-by-moment expression of that relationship through turn design.

His central empirical claim: "the epistemic status of a speaker consistently takes precedence over a
turn's morphosyntactically displayed epistemic stance in the constitution of the action a turn is
implementing" (Heritage 2012: abstract). A turn's grammar can claim knowledge; the participants
read the *status* first. He also formulates a principle of **epistemic congruency**: the stance
encoded in a turn normally converges with the speaker's status relative to topic and recipient
(Heritage 2012, §on epistemic stance).

**Authorship check.** This article is by John Heritage (UCLA), *RLSI* 45(1): 1–29, doi
10.1080/08351813.2012.646684 — confirmed against the Taylor & Francis record, the APA PsycNet
record, and the *International Encyclopedia of Language and Social Interaction* entry on epistemics
(Wiley) that cites it as Heritage 2012a. Any note attributing "Epistemics in action" to **Risjord**
is a misattribution. I did not consult Risjord's own work and make no claim about it
**[UNVERIFIED]**; the corrective here is only that this citation belongs to Heritage.

The design consequence is sharp and easy to get wrong: an agent that always hedges ("I think…") is
encoding a *stance* that contradicts its *status*. If the fact came from a verified retrieval, its
status is high and a hedge is a lie about status. If the fact is a low-confidence co-occurrence
edge, its status is low and a bare assertion is the lie. **The marker must be a function of
provenance class, not of a global politeness setting.**

### 3.2 Territory: whose information is it

Kamio (1997, *Territory of Information*, John Benjamins, Pragmatics & Beyond New Series 48)
formalises the speaker's and hearer's "territories" of information and shows that closeness of a
proposition to the speaker's territory licenses direct assertion, while distance forces marking; the
same content is grammatical in one territory and marked in the other. He argues the concept also
underlies evidentiality and politeness phenomena across English, Japanese and Chinese.

Okamoto & Kikkawa (2014, "Verbal expressions of risk communication: A case study after the 3.11
crisis", *Journal of Disaster Research* 9(sp): 644 ff.) apply this to a case that maps directly onto
a machine's problem — a speaker with a *weaker right of involvement* than the recipient. Their
worked example is a patient addressing a doctor:

> "I read somewhere that it seems like measles are going around these days."

They gloss it as: "If senders have a weaker right of involvement than do receivers regarding a
certain topic, they may add a preface indicating that their information is uncertain or insert an
auxiliary verb indicating the use of hearsay or conjecture. This implies that they are not
guaranteeing the veracity of the information." And, crucially for §5: "If, instead, they cite
newspapers, they should clearly state their source and use a form of expression that does not imply
they resorted to hearsay" (Okamoto & Kikkawa 2014).

So the rule is not "hedge when unsure". It is: **mark the source when the speaker's epistemic
territory over the proposition is weaker than the recipient's, or weaker than the proposition's
stakes require** — and when the source is a citable particular, name it rather than gesturing at
hearsay.

### 3.3 Chafe's decomposition: source, mode, reliability, verbal resources

Chafe (1986, "Evidentiality in English conversation and academic writing", in Chafe & Nichols (eds),
*Evidentiality*, Ablex, pp. 261–272) gives the schema that a symbolic system can implement almost
verbatim. Knowledge is qualified along four dimensions:

| Dimension | Values in Chafe's schema |
|---|---|
| Source of knowledge | problematic (belief) / evidence / language / hypothesis |
| Mode of knowing | BELIEF / INDUCTION / HEARSAY / DEDUCTION |
| Reliability | a continuum, marked by items like *maybe, probably, certainly, might, may, possibly, undoubtedly, surely* |
| Matched against | verbal resources (*sort of, kind of*) and expectations |

with English markers distributed across the modes: *I think, I guess, I suppose* (belief);
*must, seem* (induction); *people say, they say, I've been told, Sarah told me* (hearsay);
*should, can, could, would* (deduction) (Chafe 1986: 263–272; the category-to-marker table is
reproduced in Okamoto & Kikkawa's and others' summaries).

Two warnings Chafe states explicitly, both of which matter for how the agent guards against
miscalibration: the placement of the four modes "does not imply that belief is more reliable, or
deduction less reliable than the others. Each mode of knowing can move up and down the scale of
reliability" — and "mode of knowing implies something about reliability, but not vice versa"
(Chafe 1986: 263, 266). Translation: **provenance class and reliability are two axes, not one
ordinal.** A `verified_web` edge with a mangled retrieval is not automatically more trustworthy than
a `curated` definition without a URL; the design in §6 keeps them separate.

Chafe & Nichols' volume as a whole establishes the comparative frame: some languages grammaticalise
information source obligatorily, others leave it to lexicon and inference. That is the fact that
makes the choice *available* to be computed.

### 3.4 English has no obligatory evidentiality, so the choice is pragmatic

Aikhenvald (2004, *Evidentiality*, Oxford University Press) confirms the typological point and its
consequence: "Every language has some way of referring to the source of information, but not every
language has grammatical evidentiality. In English expressions such as *I guess, they say, I hear
that, the alleged* are not obligatory and do not constitute a grammatical system" (Aikhenvald 2004:
abstract). She also insists evidentiality is "a category in its own right, and not a subcategory of
epistemic or some other modality" — i.e. *source* and *certainty* must not be collapsed into a
single "confidence" scalar.

Mélac (2023, "The pragmatic differences between grammatical and lexical evidentiality: A
corpus-based study of Tibetan and English", *Journal of Pragmatics*, doi
10.1016/j.pragma.2023.03.017) quantifies the asymmetry: Tibetan evidentials are on average **6.7×
more frequent** than English ones, and English evidentials "usually contain more semantic features",
which "compels English speakers to be more specific when referring to their information sources";
because Tibetan markers are frequent, schematic and obligatory, they are **backgrounded**, while the
English lexical marker is comparatively foregrounded and informative (Mélac 2023: abstract).

This is the single most useful fact in the memo for a machine. In English, saying where you got
something is **not a neutral annotation**. It carries semantic content (how you got it, from what
kind of source), it is optional, and because it is optional its presence is itself informative.
That is why an always-on provenance marker reads as a defect rather than as diligence.

### 3.5 Reported speech and footing: attribution is an accountability move

Holt (1996, "Reporting on talk: The use of direct reported speech in conversation", *Research on
Language and Social Interaction* 29(3): 219–245) shows that quoting another's words is used to
perform interactional work — including lending "an air of objectivity" to an account (Holt 1996:
236). In the same tradition, quoting is described as a non-grammaticalised evidential that indexes
the quoter's epistemic authority as a reliable source (Clift 2006, "Indexing stance: Reported speech
as an evidential marker in American English conversation", *Journal of Pragmatics* 38, as
summarised in Clift & Holt (eds) 2007, *Reporting Talk: Reported Speech in Interaction*, Cambridge
University Press, ch. 4).

Note the direction: quotation does not lower the speaker's accountability, it *relocates* it. The
hearer is invited to check the quoted party. That relocation is only useful if the quoted party is
checkable — which is the test §5 applies to "according to Wikipedia".

### 3.6 Reliability is evaluated by the hearer, so the speaker's marker is a bid about vigilance

Sperber, Clément, Heintz, Mascaro, Mercier, Origgi & Wilson (2010, "Epistemic vigilance", *Mind &
Language* 25(4): 359–393) argue that because communication exposes hearers to accidental or
intentional misinformation, humans run a suite of mechanisms for evaluating both the *content* and
the *source* of what they are told.

For the speaker this creates a cost/benefit: supplying source information lowers the hearer's
vigilance cost. That is worth doing when vigilance would otherwise be high — contested claims, high
stakes, an unfamiliar source — and it is wasted when the hearer was not going to be vigilant at all.
It also has a darker reading the design must respect: a marker can be *read as* an attempt to manage
the hearer's vigilance rather than to inform it, which is why gratuitous attribution is not merely
redundant but slightly suspect (§5).

### 3.7 What actually governs the choice

Pulling §3.1–§3.6 together, four variables, and only four, do the work:

1. **Novelty to the listener** — is the *warrant* new information for this addressee, or is the
   proposition itself the only new thing? (Clark & Haviland 1977)
2. **Reliability** — Chafe's continuum, separable from source type (Chafe 1986: 263–266).
3. **Accountability** — does the speaker want to be the principal of this claim, or only its
   animator? (Goffman 1981, §5)
4. **Territory** — is the speaker's right to assert this weaker than the recipient's? (Kamio 1997;
   Heritage 2012; Okamoto & Kikkawa 2014)

Variables 1 and 4 explain omission; 2 and 3 explain marking. Any implementation that keys only on
"confidence" is using half the model.

---

## 4. Grice and relevance: why ordinary answers omit provenance

### 4.1 The maxims, and what over-informativeness implicates

Grice (1975, "Logic and conversation", in P. Cole & J. L. Morgan (eds), *Syntax and Semantics, Vol.
3: Speech Acts*, Academic Press, pp. 41–58) gives, under Quantity:

> "1. Make your contribution as informative as is required (for the current purposes of the
> exchange). 2. Do not make your contribution more informative than is required." (Grice 1975: 45–47)

and under Relation a single maxim, "Be relevant" (Grice 1975: 45–47). Crucially, Grice's interest is in
what *flouting* produces: an utterance that is more informative than required is not noise, it is
evidence that the speaker meant something by it. His own illustration of Quantity-1 infringement is
a speaker who gives a less informative answer than the hearer needs and thereby implicates that he
does not know more (the "somewhere in the South of France" case, Grice 1975).

The mirror image is the one that governs provenance: **a speaker who volunteers more than was
required implicates that the extra material matters.** Appending "according to Wikipedia" to an
uncontested, unrequested fact therefore does not read as neutrality. It implicates either that the
speaker is not entitled to assert the fact on their own authority, or that the hearer is expected to
doubt it. Both are wrong readings when neither is true.

### 4.2 Relevance theory: the marker must earn its processing cost

Sperber & Wilson (1986, *Relevance: Communication and Cognition*, Blackwell; 2nd ed. 1995, with a
24-page postface) define relevance in terms of **cognitive effects** achieved for **processing
effort**, and treat every act of ostensive communication as conveying a presumption of its own
relevance. Comprehension follows a path of least effort and stops when the hearer's expectations of
relevance are satisfied.

Applied: a provenance marker is extra linguistic material, therefore extra processing effort. It is
licensed only when it produces a cognitive effect the bare assertion would not — resolving a doubt,
enabling verification, changing the hearer's credence, or answering a question that was *about*
warrant. Where no such effect exists, the marker is a net cost, and the relevance-theoretic
prediction is that hearers treat it as a signal that something else is going on (see §4.1's
implicature, derived independently).

Two independent theories, Gricean quantity and relevance, converge on the same prediction:

> **In an ordinary answer to an ordinary factual question, provenance is omitted, and its omission
> is the unmarked case.** Marking is the marked case and needs a reason.

### 4.3 What "a reason" is, operationally

The reasons that survive scrutiny are the ones §3.7 already named: the hearer asked about sources;
the fact's reliability is low enough that a bare assertion would misrepresent the speaker's status
(Heritage 2012's congruency); the register is one where warrant is expected (academic/institutional
— see §5); or the fact is contested, so the hearer's vigilance is already engaged (Sperber et al.
2010). Everything else is over-informativeness.

One caveat on scope: Grice's maxims are a normative reconstruction of conversational expectation,
and relevance theory is a cognitive hypothesis about comprehension. Neither is a processing model of
sentence production, and neither licenses the claim that a symbolic agent "is doing what humans do"
by following them. They license a weaker and sufficient claim: **the rules below reproduce the
observable contingency between context and marking**, and can be tested against it.

---

## 5. Saying "according to Wikipedia" out loud

### 5.1 What the move is, mechanically

Goffman (1981, "Footing", in *Forms of Talk*, University of Pennsylvania Press, pp. 124–159)
decomposes the speaker into a **production format**: the **animator** (the body producing the
sounds), the **author** (who selected the words), and the **principal** (whose position, belief or
sentiment the utterance expresses). Normally all three coincide; a footing shift separates them.

"According to Wikipedia" is a footing shift with a specific shape: the agent remains animator,
declines **author** (the words/claims were composed elsewhere), and declines **principal** (it is
not the agent's position, it is the encyclopedia's). Doing this in a context where the hearer
expected a principal is a *withdrawal of accountability*. That is the mechanical reason the phrase
can feel wrong even when it is true.

Bell's referee design (§2.4) names the same move from the audience side: divergence from the
addressee toward an absent reference group.

### 5.2 When naming an encyclopedic source is appropriate

Four conditions, each with support:

1. **The hearer's territory is equal or higher, or the claim is contestable.** Kamio 1997 and
   Okamoto & Kikkawa 2014 (§3.2): weaker right of involvement forces marking, and a citable
   particular should be *named* rather than gestured at. Naming a tertiary source is better than
   "I read somewhere" precisely because it is checkable.
2. **Warrant is the topic.** If the question was "how do you know" or "where's that from", the
   source is the new information and omission would violate Quantity-1 (Grice 1975: 45) and the
   given–new contract (Clark & Haviland 1977).
3. **The register expects citations.** Lindgren (2014, "Crowdsourcing knowledge: Interdiscursive
   flows from Wikipedia into scholarly research", *Culture Unbound* 6(3): 609–627) analysed how
   Wikipedia is cited in scholarly prose and found two framing patterns: **unmodalised** (Wikipedia
   as complement, example, repository, unproblematic source) and **modalised** — "characterised by
   the invocation of various markers that emphasise – in different ways – that Wikipedia can not be
   automatically trusted"; his example is "at least according to" this source, and he notes authors
   using modalised framing "appear to feel obligated to motivate why they have chosen to cite
   Wikipedia", because it "has not yet achieved full legitimacy as a source" (Lindgren 2014).
   So even in the register *most* friendly to citation, citing an encyclopedia is a move that
   demands justification. In conversation it demands more.
4. **The hearer can act on it.** Attribution is worth its cost when it enables verification
   (Sperber et al. 2010's vigilance economy; see the HCI evidence in §5.4). "Wikipedia" as a bare
   noun phrase does not enable verification of a specific claim; it names a corpus. If the agent
   speaks a source, the useful value is the specific page or the claim-level citation, not the
   brand.

### 5.3 When it reads as a machine

Three converging reasons, in decreasing order of evidential support:

- **It is over-informative and therefore implicates** (§4.1). Unrequested, uncontested, the marker
  says "I am not the principal here", which is a strange thing for a competent speaker to say about
  the date of the Battle of Hastings.
- **It is referee design without a referee's warrant** (§2.4, §5.1). The speaker orients to an
  absent authority while the hearer wanted a knower. Bell's account predicts this is marked; the
  footing account predicts it is heard as an accountability dodge.
- **It is the signature of a retrieval system, and hearers know it.** Popular accounts of voice
  assistants describe exactly this: "Ask Amazon's Alexa or Apple's Siri a question, and you're
  likely to get an answer that begins, 'According to Wikipedia'" (Edutopia, "Teaching students how
  to use Wikipedia as a tool for research", edutopia.org — popular press, not a research source
  **[UNVERIFIED]** as evidence about assistant behaviour; cited only as an observation about the
  stereotype).

**The empirical claim "this reads as machine-like to listeners" is [UNVERIFIED].** I found no study
that manipulates spoken provenance in casual conversation and measures perceived humanness. The
claim above is a *derivation* from Gricean quantity, referee design, and footing — three
independently supported mechanisms whose conjunction predicts it. It is stated as a prediction, and
§6 gives the measurement that would settle it.

### 5.4 The HCI evidence, which is about trust rather than about humanness

The nearest empirical work measures how source attribution affects trust in machine answers, and its
results are mixed in a way that is directly useful for the decision table:

- Ding et al. (2025, "Citations and trust in LLM generated responses", *Proceedings of the 39th AAAI
  Conference on Artificial Intelligence*, doi 10.1609/aaai.v39i22.34550): a live QA experiment with
  0, 1 or 5 citations found "a significant increase in trust when citations were present, a result
  that held true even when the citations were random", plus "a significant decrease in trust when
  participants checked the citations."
- Łajewska & Balog (2026, "Trust me on this: A user study of trustworthiness for RAG responses",
  ECIR '26; arXiv:2601.14460): "Source attribution had the strongest positive effect on trust, but
  only in factual or technical contexts, while it was largely ignored in subjective questions"
  (results section of the arXiv HTML version).
- Lenz, Brackey & Liu (2025, "The effects of citations and confirmation bias on trust in chatbots",
  *Proceedings of the Human Factors and Ergonomics Society Annual Meeting*, doi
  10.1177/10711813251357884): with 66 users on politically controversial questions, "citations do
  not significantly affect trust"; what moved trust was whether the response was moderate or
  belief-confirming.

Read together: **attribution buys trust in factual/technical contexts, is ignored in subjective
ones, and buys nothing on contested political topics where prior belief dominates.** That is an
argument for conditioning the marker on task type and contestedness — not for always-on citation,
and not for never.

---

## 6. Computable design

### 6.1 Inputs

All of these already exist in the engine or are cheaply derivable; none requires an LLM.

| Symbol | Source | Type |
|---|---|---|
| `pclass` | `provenance.provenance_class(edge)` → `verified_web` / `curated` / `co_occurrence` / `auto_expand` / `boot` / `inferred` / `unknown` (`ravana/src/ravana/chat/provenance.py`) | enum |
| `rel` | edge confidence after `provenance_adjusted_confidence(edge, converging)`, plus `retrieval_conf` when present | [0,1] |
| `conv` | count of independent converging sources | int |
| `src_name` | `edge.source_metadata["source"]` / `source_url` host | str \| None |
| `asked_source` | turn intent classifier: does the current or previous turn ask for warrant ("how do you know", "source?", "where did you read") | bool |
| `contested` | graph-level flag: negation of the same predicate present, sources disagree, or topic in a *learned* contested set (fit from disagreement rates, not hand-listed) | bool |
| `register` | computed from situation features — channel, turn length distribution, address form, prior turns' citation density (Biber & Conrad 2009's situational characteristics) | enum `casual` / `informational` / `institutional` |
| `listener_territory` | `K+` if the addressee's own prior turns assert this predicate or its domain, else `K−` | enum |
| `given` | is the *proposition* already in common ground for the addressee | bool |
| `role_set` | `{addressee, participants, overhearers}` present in the exchange (Clark & Carlson 1982) | set |

### 6.2 Rules

Each rule states a mechanism and the source it derives from. Rules are ordered by priority; the
first that fires sets the marker and later rules may only *downgrade* it (never upgrade), which keeps
the output monotone and testable.

| # | Condition | Marker decision | Derivation |
|---|---|---|---|
| R1 | `asked_source` | **Name the source** if `src_name` exists; else **hedge + offer** ("I can't point to a specific source") | Given–new: warrant is the new information (Clark & Haviland 1977); Quantity-1 (Grice 1975: 45) |
| R2 | `pclass == verified_web` and `rel ≥ τ_fact` and not `contested` | **None.** Assert bare | Epistemic congruency: high status must not be hedged (Heritage 2012); relevance cost not earned (Sperber & Wilson 1995) |
| R3 | `pclass ∈ {co_occurrence, auto_expand, boot}` | **Hedge** (reliability marker, no source name) | Mode-of-knowing → reliability, and the two axes are separate (Chafe 1986: 266); asserting would misrepresent status (Heritage 2012) |
| R4 | `pclass == inferred` | **Hedge with inferential marker** (`so`, `which suggests`) | Induction/deduction modes have their own markers (Chafe 1986: 263–272) |
| R5 | `contested` and `register != casual` | **Name the source**, plus a scope limiter | Modalised framing is obligatory where the source lacks legitimacy (Lindgren 2014); contested topics need warrant (Sperber et al. 2010) |
| R6 | `contested` and `register == casual` | **Hedge, no name** — mark stance, do not cite | Citations do not move trust on contested topics (Lenz et al. 2025); naming would read as taking sides |
| R7 | `listener_territory == K+` and `rel < τ_fact` | **Hedge + defer to listener** ("you'd know better") | Territory: weaker speaker status forces marking (Kamio 1997; Heritage 2012) |
| R8 | `given` and marker would repeat one used for the same `src_name` in the last N turns | **None** (attribution budget) | Minimization preference; repeated markers are over-informativeness (Sacks & Schegloff 1979; Grice 1975: 45) |
| R9 | `role_set` has a participant for whom the fact is new, addressee for whom it is given | **Name the source once, addressed to the participant** | Informative vs addressee-directed act (Clark & Carlson 1982) |
| R10 | default | **None** | Omission is the unmarked case (§4.2) |

`τ_fact` is not a constant to be chosen by taste. It is the operating point of the same
admit/abstain policy that `provenance.py` already fits with `measure_provenance_admission.py`
(precision on labelled (edge, gold) pairs), and this memo's contribution is only that the *surface*
decision keys on the same fit rather than on a second hand-set threshold. The convergence term
(`conv ≥ CONVERGENCE_FACT_THRESHOLD`) enters the same way.

### 6.3 Decision table

Concrete cells; `—` means "not reached because a higher-priority rule fired".

| asked_source | pclass / rel | register | contested | listener K | Marker spoken |
|---|---|---|---|---|---|
| yes | any | any | any | any | Name source (R1); if no `src_name`, hedge + no-source admission |
| no | verified_web, high | casual | no | K− | none (R2) |
| no | verified_web, high | casual | yes | K− | hedge, no name (R6) |
| no | verified_web, high | informational | yes | K− | name source + scope limiter (R5) |
| no | verified_web, high | institutional | no | K− | name source, first mention only (R5-adjacent register rule; budget R8) |
| no | curated, high | casual | no | K− | none (R2 by rel) |
| no | co_occurrence, low | casual | no | K− | hedge (R3) |
| no | co_occurrence, low | casual | yes | K− | hedge (R3/R6) |
| no | inferred | any | no | K− | inferential hedge (R4) |
| no | any, low | any | no | K+ | hedge + defer (R7) |
| no | any, high | any | no | K+ (fact already known) | none — do not re-assert as news (R7 does not fire; R2/R10) |
| no | any | any | any | given | none, unless participant needs it (R8/R9) |

### 6.4 Pseudocode

```python
# Marker kinds are a closed class; the only content slot is a source name from metadata.
MARKER = Enum("MARKER", "NONE HEDGE INFERENTIAL DEFER NAME_SOURCE NAME_AND_SCOPE OFFER")

def decide_provenance(fact, turn, listener, register, src_name, rel, conv,
                      pclass, contested, asked_source, given,
                      recent_markers, tau_fact, budget_n=4):
    """Return a MarkerSpec. Monotone: first fired rule wins; later rules may only downgrade."""
    spec = MarkerSpec(kind=MARKER.NONE, source=None, span="proposition",
                      reason="default_omission")           # R10

    # R1 — warrant is the topic. Highest priority: the hearer asked.
    if asked_source:
        if src_name:
            return MarkerSpec(MARKER.NAME_SOURCE, src_name, "proposition", "R1_asked")
        return MarkerSpec(MARKER.OFFER, None, "proposition", "R1_asked_no_source")

    # R8 — attribution budget: same source already marked recently.
    if src_name and recent_markers.count(src_name, window=budget_n) >= 1 and given:
        return MarkerSpec(MARKER.NONE, None, "proposition", "R8_budget")

    # R7 — weaker territory than the listener forces marking regardless of provenance.
    if listener.territory == "K+" and rel < tau_fact:
        spec = MarkerSpec(MARKER.DEFER, None, "proposition", "R7_territory")

    # R5/R6 — contested: name it in informational/institutional registers, hedge in casual.
    if contested:
        if register in ("informational", "institutional") and src_name:
            return MarkerSpec(MARKER.NAME_AND_SCOPE, src_name, "proposition", "R5_contested_named")
        return downgrade(spec, MarkerSpec(MARKER.HEDGE, None, "proposition", "R6_contested_hedge"))

    # R4/R3 — provenance class decides the evidential type, not the confidence scalar.
    if pclass == "inferred":
        return downgrade(spec, MarkerSpec(MARKER.INFERENTIAL, None, "proposition", "R4_inferred"))
    if pclass in ("co_occurrence", "auto_expand", "boot"):
        return downgrade(spec, MarkerSpec(MARKER.HEDGE, None, "proposition", "R3_low_provenance"))

    # R2 — verified, reliable, uncontested: assert bare.
    if pclass in ("verified_web", "curated") and rel >= tau_fact:
        return MarkerSpec(MARKER.NONE, None, "proposition", "R2_congruent")

    return spec
```

`downgrade(a, b)` keeps whichever marker claims *less* warrant (ordering
`NAME_AND_SCOPE > NAME_SOURCE > OFFER > INFERENTIAL > DEFER > HEDGE > NONE` by strength of claim
made, and the function returns the weaker of the two) — so a later rule can soften but never
upgrade. Two invariants the tests should assert: (i) `NONE` is returned for `verified_web`+high+uncontested
+unasked, always; (ii) no output ever names a source the fact's metadata does not contain.

### 6.5 Realization without hardcoded prose

The decision yields a marker *type*; the surface form is selected from a small table indexed by
`(register, marker_kind, evidential_type)` — the kind of closed-class lexicon Chafe (1986)
catalogues for English, not free text. The table is data, not code:

| marker_kind | casual | informational | institutional |
|---|---|---|---|
| HEDGE | low-commitment reliability items | reliability items | reliability items + explicit scope |
| INFERENTIAL | consequence connectives | inferential verbs | inferential verbs + premise |
| DEFER | second-person deference | deference | deference + entitlement language |
| NAME_SOURCE | "<src_name> says …" | "according to <src_name>" | "per <src_name>[, …]" |
| NAME_AND_SCOPE | name + "on this" | name + scope limiter | name + scope + date |
| OFFER | offer to look it up | offer + what is missing | offer + what is missing |

Everything in angle brackets is filled from `source_metadata`. The existing `surface_cue(edge,
converging)` in `provenance.py` already returns a realization modifier ("(per source)" vs a hedge
prefix) on this same decision; §6.4 replaces its single boolean-ish branch with the ten-rule
ordering, and the marker table replaces its string constants.

### 6.6 What would falsify this

Three measurements, in order of cheapness:

1. **Marker rate.** Fraction of turns carrying any provenance marker, by register and
   `asked_source`. Prediction from §4.2: near zero in casual/unasked, near one when
   `asked_source`. A system whose marker rate is flat across registers has not implemented §4.
2. **Over-marking penalty.** A/B human ratings of identical content with markers forced on vs
   decided. Prediction from Ding et al. 2025 and Lenz et al. 2025: forced markers help on
   factual/technical items and do nothing or hurt on subjective and contested ones.
3. **Perceived humanness of "according to <tertiary source>" in casual talk.** This is the
   [UNVERIFIED] claim of §5.3. The experiment is a 2×2 (marker present/absent × register
   casual/informational) with humanness and trust as separate dependent measures. Until it is run,
   the rule set should be described as derived, not validated, on this point.

---

## 7. Limits and what this memo does not claim

- **No brain claims.** Heritage, Sacks, Bell, Grice and Sperber & Wilson are theories of talk and
  interpretation. Nothing here says a neural structure computes recipient design; the mapping to
  RAVANA is an engineering analogy, and the only thing being imported is the *contingency structure*
  (which context variable changes which surface decision).
- **Register is the weakest link.** Bell's audience design is a theory of *style variation*, not of
  source marking; extending it to provenance markers (via referee design) is my inference, flagged
  as such. Biber & Conrad give a method for describing situational characteristics, not a
  ready-made register classifier; the three-way `casual/informational/institutional` split in §6.1
  is an operationalisation that must be fit, not asserted.
- **Contestedness × provenance evidence is thin and mixed** (§5.4). Two studies point at trust
  gains, one finds none on political topics. R5/R6 encode the majority reading and should be
  re-derived if the measurement in §6.6 disagrees.
- **Chafe's schema is a descriptive typology**, not a validated feature set; using its four modes as
  an enum is a simplification that ignores the continuum between them (Chafe 1986: 263 notes each
  mode moves up and down the reliability scale).
- **One thing this memo deliberately does not do** is decide *whether the agent should sound
  human*. It decides when a marker is warranted by the hearer's information needs. If the product
  goal is transparency over naturalness, R2 is the rule to invert first — and the inversion is a
  product decision, not a finding from this literature.

---

## Sources

1. Aikhenvald, A. Y. (2004). *Evidentiality*. Oxford University Press. doi:10.1093/oso/9780199263882.001.0001
2. Bell, A. (1984). Language style as audience design. *Language in Society*, 13(2), 145–204. doi:10.1017/S004740450001037X
3. Biber, D., & Conrad, S. (2009). *Register, Genre, and Style*. Cambridge University Press. doi:10.1017/CBO9780511814358
4. Chafe, W. (1986). Evidentiality in English conversation and academic writing. In W. Chafe & J. Nichols (eds), *Evidentiality: The Linguistic Coding of Epistemology* (pp. 261–272). Norwood, NJ: Ablex.
5. Chafe, W., & Nichols, J. (eds) (1986). *Evidentiality: The Linguistic Coding of Epistemology* (Advances in Discourse Processes 20). Norwood, NJ: Ablex.
6. Clark, H. H., & Carlson, T. B. (1982). Hearers and speech acts. *Language*, 58(2), 332–373. doi:10.2307/414102
7. Clark, H. H., & Haviland, S. E. (1977). Comprehension and the given–new contract. In R. O. Freedle (ed.), *Discourse Production and Comprehension* (pp. 1–40). Norwood, NJ: Ablex.
8. Clift, R. (2006). Indexing stance: Reported speech as an evidential marker in American English conversation. *Journal of Pragmatics*, 38. (consulted only via Clift & Holt 2007, ch. 4)
9. Clift, R., & Holt, E. (eds) (2007). *Reporting Talk: Reported Speech in Interaction*. Cambridge University Press.
10. Ding, Y., Facciani, M., Poudel, A., Joyce, E., Aguinaga, S., Veeramani, B., Bhattacharya, S., & Weninger, T. (2025). Citations and trust in LLM generated responses. *Proceedings of the 39th AAAI Conference on Artificial Intelligence*. doi:10.1609/aaai.v39i22.34550
11. Goffman, E. (1981). Footing. In *Forms of Talk* (pp. 124–159). Philadelphia: University of Pennsylvania Press.
12. Grice, H. P. (1975). Logic and conversation. In P. Cole & J. L. Morgan (eds), *Syntax and Semantics, Vol. 3: Speech Acts* (pp. 41–58). New York: Academic Press.
13. Heritage, J. (2012). Epistemics in action: Action formation and territories of knowledge. *Research on Language and Social Interaction*, 45(1), 1–29. doi:10.1080/08351813.2012.646684
14. Holt, E. (1996). Reporting on talk: The use of direct reported speech in conversation. *Research on Language and Social Interaction*, 29(3), 219–245. doi:10.1207/s15327973rlsi2903_2
15. Kamio, A. (1997). *Territory of Information* (Pragmatics & Beyond New Series 48). Amsterdam/Philadelphia: John Benjamins. doi:10.1075/pbns.48
16. Łajewska, W., & Balog, K. (2026). Trust me on this: A user study of trustworthiness for RAG responses. *ECIR '26*; arXiv:2601.14460.
17. Lenz, T., Brackey, R., & Liu, J. (2025). The effects of citations and confirmation bias on trust in chatbots. *Proceedings of the Human Factors and Ergonomics Society Annual Meeting*. doi:10.1177/10711813251357884
18. Lindgren, S. (2014). Crowdsourcing knowledge: Interdiscursive flows from Wikipedia into scholarly research. *Culture Unbound*, 6(3), 609–627. doi:10.3384/cu.2000.1525.146609
19. Mélac, É. (2023). The pragmatic differences between grammatical and lexical evidentiality: A corpus-based study of Tibetan and English. *Journal of Pragmatics*. doi:10.1016/j.pragma.2023.03.017
20. Nass, C., & Moon, Y. (2000). Machines and mindlessness: Social responses to computers. *Journal of Social Issues*, 56(1), 81–103. doi:10.1111/0022-4537.00153
21. Okamoto, S., & Kikkawa, T. (2014). Verbal expressions of risk communication: A case study after the 3.11 crisis. *Journal of Disaster Research*, 9(sp), 644 ff.
22. Sacks, H., & Schegloff, E. A. (1979). Two preferences in the organization of reference to persons in conversation and their interaction. In G. Psathas (ed.), *Everyday Language: Studies in Ethnomethodology* (pp. 15–21). New York: Irvington.
23. Schegloff, E. A. (1972). Notes on a conversational practice: formulating place. In D. Sudnow (ed.), *Studies in Social Interaction*. New York: Free Press. [publisher not independently checked — UNVERIFIED]
24. Sperber, D., & Wilson, D. (1986; 2nd ed. 1995). *Relevance: Communication and Cognition*. Oxford: Blackwell.
25. Sperber, D., Clément, F., Heintz, C., Mascaro, O., Mercier, H., Origgi, G., & Wilson, D. (2010). Epistemic vigilance. *Mind & Language*, 25(4), 359–393. doi:10.1111/j.1468-0017.2010.01394.x
26. Edutopia. Teaching students how to use Wikipedia as a tool for research. edutopia.org. [popular press; UNVERIFIED as evidence]
