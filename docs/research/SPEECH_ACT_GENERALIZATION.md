# Speech Act Generalization: How Greetings, Farewells, Thanks, Apologies and Acknowledgments Are Recognized

Status: research memo. Nothing here is implemented by this document. The design in §4 is a
specification for `SpeechActClassifier.classify_social`; it describes and argues about code that
exists in the working tree, and does not modify it.
Scope: whether the five social acts behave like a closed lexicon or an open, function-defined
class; how humans recognize and produce them; and what a prototype/exemplar decision rule over
sentence vectors can and cannot licence in a non-LLM symbolic system.

---

## 0. Front matter

### 0.1 Purpose

The question this memo answers is narrow and practical: **the classifier is seeded with a finite
list of phrases per social class, and the world produces phrases that are not on any list. Is that
a defect to be patched with more phrases, or is it the correct architecture?** Answering it
requires knowing (a) whether the five acts have a definition independent of their surface forms,
(b) how human speakers recognize a greeting they have never heard, and (c) which part of a
similarity decision can be made data-determined rather than tuned.

### 0.2 The implementation being reasoned about

`ravana/src/ravana/language/prefrontal_workspace.py`, class `SpeechActClassifier` (uncommitted
working tree at time of writing):

- `PROTOTYPES` holds the two core classes, `question` and `statement`.
- `SOCIAL_PROTOTYPES` holds `greeting`, `farewell`, `thanks`, `apology`, `acknowledgment`,
  deliberately kept out of `PROTOTYPES` so the core question/statement boundary does not move.
- `exemplars` and `social_exemplars` are the mutable stores; `add_exemplar` routes a new phrase to
  the social store when the class name is a social class, and invalidates the fitted cache.
- `_social_store()` fits **both** maps together — centroids for the core and social classes in one
  space — and computes a pooled background centroid from the fitted class centroids.
- `classify_social(text)` returns `(act, scores)` where `act` is a social class name or
  `"ABSTAIN"`. Abstention is the *normal* answer for an information question: the caller then falls
  through to the factual/question path.

Two different decision rules are visible in the current file, and this memo evaluates both rather
than assuming either:

| rule | where | form |
|---|---|---|
| z-score margin | `nearest_prototype` (documented mechanism, used by `classify`, `confidence`) | `argmax_c (cos(v, c_c) - mu_c) / sigma_c` |
| cosine margin over background | `classify_social` body (as currently written) | `argmax_c cos(v, c_c)`, accept if that class is social and `cos(v,c_best) - cos(v,bg) > 0` |

They are not equivalent, and §4.5 argues the z-score form is the one that survives the
generalization requirement — with the caveat that at current exemplar counts its `sigma` is noisy
(§4.10a). Where the two disagree, this memo says which and why.

### 0.3 Claim-labelling convention

Every substantive claim carries one of:

- **[T]** argument or conceptual claim from the cited text (philosophy, pragmatics, CA).
- **[E]** empirical finding from the cited study (observation, corpus, experiment).
- **[M]** modelling or machine-learning result. **Not** evidence about human cognition, and not
  evidence about this repository's task.
- **[G]** engineering result — measured in this repository or in a cited dialogue system. Internal
  numbers are labelled *internal* and are not peer-reviewed.
- **[U]** could not be verified, or the assignment in the task brief could not be confirmed.
  These are written `[UNVERIFIED]` in place.

Paraphrase vs. quotation: material in quotation marks is verbatim from the source as retrieved;
everything else is my paraphrase and should not be cited as the author's wording.

### 0.4 Terms

- **Illocutionary force** — the act performed *in* saying (Austin 1962); `F(p)`: force applied to
  propositional content (Searle 1969).
- **Social act** — here, an act whose primary job is to manage the relationship or the interaction
  boundary rather than to transfer propositional content.
- **Exemplar** — a stored utterance instance. **Prototype/centroid** — a summary point (here, the
  normalized mean of a class's exemplar vectors).
- **Anisotropy** — the property that embeddings occupy a narrow cone, so unrelated items have
  non-zero, space-specific baseline cosine. It makes "absolute" cosine thresholds unportable.
- **Joint store** — the decision set containing both core and social classes, so that "is this a
  social act?" is answered by comparison, not by a gate.

---

## 1. Speech act theory foundations

### 1.1 Performatives, felicity, and the three-fold act (Austin 1962)

Austin, J. L. (1962). *How to Do Things with Words*. Oxford: Clarendon Press (2nd ed. 1975, ed.
J. O. Urmson & M. Sbisà). The William James Lectures, delivered 1955.

- **[T]** Utterances such as "I promise…" or "I apologise" do not describe an action, they perform
  it; Austin calls them *performatives* and contrasts them with *constatives*.
- **[T]** Performatives are assessed not by truth but by **felicity conditions** — appropriate
  person, appropriate circumstances, sincerity, and uptake. This is the move that makes "sorry" a
  *doing* and not a *saying*.
- **[T]** Austin then dissolves his own distinction: every utterance has a *locutionary* (what is
  said), *illocutionary* (what is done in saying it), and *perlocutionary* (what is brought about)
  aspect. The illocutionary act is the object the classifier is trying to recover.
- **[T]** Austin explicitly notes that force is context-dependent and can be *etiolated* — the same
  words carry different force in different circumstances (the "etiolation of the performative",
  Lecture VIII). **This is the load-bearing point for §4.7**: no surface form determines force on
  its own, so any recognizer must consult context, not just the string.

### 1.2 Rules, intention, and uptake (Searle 1969)

Searle, J. R. (1969). *Speech Acts: An Essay in the Philosophy of Language*. Cambridge: Cambridge
University Press.

- **[T]** Speaking a language is engaging in a rule-governed form of behaviour; the rules are
  *constitutive* (they create the possibility of the act), not merely regulative.
- **[T]** Illocutionary force is analysed as `F(p)` — a force marker applied to a proposition.
  Meaning is both intention and convention: the hearer recovers force by recognizing the speaker's
  intention to be so understood, against a background of convention.
- **[T]** Greetings, for Searle, are the limiting case: acts with essentially **no propositional
  content**, performed as courteous recognition. Duranti (1997:64) reports this directly —
  greetings are "verbal formulas with virtually no propositional content (Searle 1969)" — and then
  spends the article arguing the claim is too strong. That tension matters for §3.

### 1.3 The taxonomy and where the five acts sit (Searle 1975; Searle 1976)

Searle, J. R. (1975). "A taxonomy of illocutionary acts." In K. Gunderson (ed.), *Language, Mind,
and Knowledge* (Minnesota Studies in the Philosophy of Science, vol. VII), pp. 344–369.
Minneapolis: University of Minnesota Press. Republished as Searle, J. R. (1976). "A classification
of illocutionary acts." *Language in Society*, 5(1), 1–23.

- **[T]** Five basic types, sorted by **illocutionary point**, **direction of fit** (words-to-world
  vs world-to-words), **expressed psychological state**, and **propositional content**:
  assertives, directives, commissives, expressives, declarations.
- **[T]** *Expressives* express a psychological state about a state of affairs that is
  **presupposed**, not asserted: thanking, apologising, congratulating, condoling, deploring,
  welcoming. Their direction of fit is neither words-to-world nor world-to-words, because the fit
  is presupposed — which is exactly why they carry so little checkable content and why a
  similarity classifier has so little to grip.
- **[T]** *Commissives* commit the speaker to a future course of action (promise, offer, vow).

Mapping the five classes onto this taxonomy produces an uncomfortable but important result:

| class | taxonomic home | note |
|---|---|---|
| thanks | expressive (Searle 1975) | presupposes a benefited state of affairs |
| apology | expressive (Searle 1975) | presupposes an offence; see Goffman 1971 for the remedial structure |
| greeting | expressive / "acknowledgment" | Searle & Vanderveken (1985:216) call it "courteous indication of recognition" (quoted in Duranti 1997:64); Bach & Harnish (1979) call greetings "acknowledgments", their reformulation of Austin's *behabitives* |
| farewell | **no home** | not an illocutionary type in the taxonomy; a *sequential* object (Schegloff & Sacks 1973) |
| acknowledgment | **no home** | a receipt token, analysed sequentially (Heritage 1984; Schegloff 1982) |

**[T]/[G] Consequence, and this is the memo's first substantive design claim:** the five-class set
is **not ontologically homogeneous**. Three are illocutionary types defined by expressed
psychological state; two are sequential/structural objects defined by position in the interaction.
A single similarity geometry is therefore doing double duty, and the classes will not be equally
separable in any embedding space — not because the seeds are bad, but because the target concepts
are of different kinds. This predicts the confusion pattern observed in §4.10 (farewell ↔
statement, acknowledgment ↔ answer) and is a reason to keep `ABSTAIN` cheap and the ordering rule
(§4.7) explicit rather than hoping for one clean argmax.

**Commissives and farewells.** Farewells very often *contain* commissive material — "I'll call
you", "see you tomorrow", "talk soon". Under Searle's criteria the embedded clause is a commissive
(commitment to future action), while the act's function is boundary-marking. So the same utterance
is simultaneously commissive in content and closural in force. This is the cleanest available
theoretical statement of why form-based farewell detection is fragile and why a functional
prototype is the right target.

### 1.4 Expressives vs commissives: what actually separates the five

- **[T]** Thanks and apologies are **backward-looking expressives**: they presuppose a completed
  state of affairs (a benefit received / an offence committed) and express the speaker's attitude
  to it. Nothing is committed.
- **[T]** Greetings and farewells are **boundary markers**: they presuppose co-presence (greeting)
  or its imminent end (farewell) and do not express an attitude to a proposition at all.
- **[T]** Acknowledgment is weaker still: it registers receipt of prior talk. Heritage (1984)
  analyses "oh" as a **change-of-state token** — it claims that the prior turn altered the
  recipient's knowledge or orientation. Schegloff (1982) analyses "uh huh" and similar as
  *continuers* that pass on the opportunity to take a full turn. Neither is an illocutionary act in
  Searle's sense; both are **sequential objects**.
- **[T] Practical upshot:** "thanks" and "sorry" are the pair most likely to be confused by a
  bag-of-words vector, because both are politeness formulae that appear in the same positions with
  the same function words. Coulmas (1981) treats them together for exactly this reason — see §2.5.

### 1.5 Why theory alone cannot give a recognition procedure

- **[T]** Searle's taxonomy classifies *types* by constitutive rules. It says what makes something
  a promise; it does not say how a hearer decides, in 300 ms, that this particular string is one.
- **[T]** Austin's etiolation point and Searle's insistence on context mean the decision is
  irreducibly context-sensitive, so no taxonomy-to-string lookup is possible in principle.
- **[T]** Therefore the recognition mechanism has to come from empirical work on interaction
  (§2) and from categorization theory (§3.4), not from the taxonomy.

---

## 2. How humans recognize and produce greetings and farewells

### 2.1 Greetings are recognition, not information exchange (Duranti 1997; Malinowski 1923)

Duranti, A. (1997). "Universal and culture-specific properties of greetings." *Journal of
Linguistic Anthropology*, 7(1), 63–97.

Duranti proposes **six criteria** for identifying greetings across languages and speech
communities (1997:67), quoted verbatim:

> 1. near-boundary occurrence;
> 2. establishment of a shared perceptual field;
> 3. adjacency pair format;
> 4. relative predictability of form and content;
> 5. implicit establishment of a spatio-temporal unit of interaction; and
> 6. identification of the interlocutor as a distinct being worth recognizing.

- **[T]/[E]** Criterion 6 is the functional core: a greeting identifies the other as "a distinct
  being worth recognizing"; its absence marks people as "not worth the attention implied by the use
  of greetings" (1997:74). This is recognition of *acquaintance and standing*, not transfer of
  information.
- **[E]** Criterion 1 carries a warning that directly affects the design: greetings "must then be
  distinguished from closing salutations or leave takings, **despite the fact that in some cases
  the same expression might function as both opening and closing salutation**" (1997:67, n.6).
  **[G] Consequence:** position in the interaction is a *feature*, not a label. "Good night" is a
  farewell; "good evening" is a greeting; "ciao" is both. A recognizer that keys on the string
  alone cannot separate these, and one that keys on position alone mislabels "ciao".
- **[E]** Criterion 4 is often read as "greetings have no content". Duranti rejects the strong
  reading with Samoan data: the "Where are you going?" greeting "blatantly violates the common
  expectation of greetings as phatic, predictable exchanges" and "functions as an
  information-seeking and action-control strategy" (1997:63–64). **[E] So: a greeting can be
  interrogative in form and information-seeking in effect.** This is a direct counterexample to any
  rule of the form "greeting ⇒ non-question", and a reason the classifier must be allowed to return
  *both* a social act and a question (§4.7), not one label.

Malinowski, B. (1923). "The problem of meaning in primitive languages." Supplement I in C. K.
Ogden & I. A. Richards, *The Meaning of Meaning*, pp. 296–336. London: Kegan Paul. (Page citation
315–316 for the phatic passage is as given by Duranti 1997:64; the supplement's exact pagination in
other printings `[UNVERIFIED]`.)

- **[T]** *Phatic communion*: speech used to establish or confirm social relations rather than to
  convey new ideas. This is the origin of the "greetings carry no information" intuition and,
  per Duranti, the source of its over-extension.

### 2.2 Openings are sequenced and jointly achieved (Schegloff 1968)

Schegloff, E. A. (1968). "Sequencing in conversational openings." *American Anthropologist*,
70(6), 1075–1095.

- **[E]** Telephone openings are organized as sequences: **summons–answer**, then
  identification/recognition, then greeting. The greeting is not the first thing that happens; it
  is prepared by prior turns.
- **[E]** Schegloff formulates a **distribution rule** for greetings: a greeting is done once per
  conversation, and repeating it is marked (it signals a new encounter or a repair). **[G]
  Consequence:** "has a greeting already occurred in this conversation?" is a legitimate, cheap
  feature for a dialogue system, and it is *derived from the data*, not invented.
- **[E]** Recognition of the co-participant is itself an interactional achievement — the opening is
  where "who is this" gets settled. A system with persistent speaker identity has already solved
  the part humans spend the opening solving.

### 2.3 Farewells are closing sequences, not a lexical class (Schegloff & Sacks 1973; Knapp et al. 1973; Clark & French 1981)

Schegloff, E. A., & Sacks, H. (1973). "Opening up closings." *Semiotica*, 8(4), 289–327.

- **[T]** Closing is a **jointly achieved** sequence, not a single act. One party proposes closure
  (a *pre-closing*, e.g. "well…", "OK"), the other accepts or declines, and only then does the
  terminal exchange ("bye" / "bye") occur. A closing initiated unilaterally is vulnerable to
  re-opening.
- **[T]** Closure is **contingent on nothing further to say**. The closing implicature is defeated
  by new content: if the other party raises a topic, the closing does not go through. **[G] This is
  the theoretical licence for the ordering rule in §4.7** — an utterance that still asks something
  is not a valid closing, regardless of how farewell-like its opening words are.
- **[T]** "Bye" is therefore the *last* element of a sequence whose validity was established
  earlier. Detecting the word is detecting the tail of an accomplishment.

Knapp, M. L., Hart, R. P., Friedrich, G. W., & Shulman, G. M. (1973). "The rhetoric of goodbye:
Verbal and nonverbal correlates of human leave-taking." *Communication Monographs*, 40(3),
182–198. (Published as *Speech Monographs* to 1975.)

- **[E]** Leave-taking is a **staged** process with recognizable phases (e.g. signalling, summary
  of the encounter, well-wishing, actual separation) and correlated verbal and nonverbal markers,
  not a single utterance.

Clark, H. H., & French, J. W. (1981). "Telephone goodbyes." *Language in Society*, 10(1), 1–19.

- **[E]** In urban American telephone calls, goodbyes are structured multi-turn exchanges; the
  terminal "goodbye" pair is preceded by recognizable pre-closing work.
- **[E]** Some calls end without the canonical terminal exchange; the authors treat these as
  accountable deviations, not as non-farewells.

Adato, A. (1975). "Leave-taking: a study of commonsense knowledge of social structure."
*Anthropological Quarterly*, 48(4), 255–271.

- **[E]** Leave-taking is organized by participants' commonsense knowledge of social structure
  (who may leave, when, with what excuse) — i.e. the act is *socially* specified, not lexically
  specified.

Baehren, L. (2022). "Saying 'goodbye' to the conundrum of leave-taking: a cross-disciplinary
review." *Humanities and Social Sciences Communications*, 9, Article 46.

- **[E]/[T]** Review: leave-taking is treated as a likely human universal providing "ritual
  brackets around interaction", yet is far less studied than greeting; form varies cross-culturally
  and by age, sex, status and context. **[E] This is the best current citation for "farewell forms
  vary"; it does not quantify innovation.**

### 2.4 Boundary work in joint activity (Clark 1996, ch. 2)

Clark, H. H. (1996). *Using Language*. Cambridge: Cambridge University Press. Ch. 2, "Joint
activities" (Part II, Foundations; ch. 3 is "Joint actions", ch. 4 "Common ground").

- **[T]** (paraphrase) Joint activities are bounded: participants must jointly establish that they
  are engaged in the activity and jointly dissolve it. Because the activity is joint, its entry and
  exit are joint accomplishments, which is why openings and closings are collaborative and why a
  unilateral exit is a marked, accountable move.
- **[T]** (paraphrase) A joint activity is organized around a shared goal with participant roles;
  the boundary markers index the activity type, so "hi" in a shop and "hi" on the phone are doing
  different boundary work.
- **[G] Consequence:** the boundary is a *state* (pre-activity / in-activity / post-activity), and
  the classifier's job at a boundary is to detect a transition, not to classify a string. This
  argues for exposing conversation state to `classify_social` rather than calling it statelessly —
  the current caller already does a weak version of this by restricting farewell checks to
  turn-final clauses.

### 2.5 Thanks and apologies as routine formulae (Coulmas 1981; Aijmer 1996; Goffman 1971)

Coulmas, F. (1981). "'Poison to your soul': Thanks and apologies contrastively viewed." In
F. Coulmas (ed.), *Conversational Routine: Explorations in Standardized Communication Situations
and Prepatterned Speech*, pp. 69–92. The Hague: Mouton.

- **[T]/[E]** Thanks and apologies are the paradigm case of **routine formulae**: highly
  standardized, situation-bound expressions whose use is governed by social constraints rather than
  by truth conditions. Treating them contrastively shows they occupy adjacent functional slots —
  which is precisely why they are the confusable pair.

Aijmer, K. (1996). *Conversational Routines in English: Convention and Creativity*. Studies in
Language and Linguistics. London: Longman.

- **[E]** Corpus-based (London–Lund) study of thanking, apologising, requesting, offering and
  related routines. **[T] Her organising thesis is the one this memo needs: routines are
  simultaneously *conventional* and *creative* — speakers exploit and vary the formula rather than
  reproducing it.** This is the single best book-length citation against a closed-lexicon view.

Goffman, E. (1971). *Relations in Public: Microstudies of the Public Order*. New York: Basic Books
(UK: Allen Lane, London).

- **[T]** **Supportive interchanges** (greetings, offers of help, compliments) and **remedial
  interchanges** (apology, excuse, account) are ritual moves that repair or affirm the other's
  *face*. Apology is the remedy half of a two-part structure whose first part is the offence.
- **[T]** Goffman, E. (1967). *Interaction Ritual: Essays on Face-to-Face Behavior*. Garden City,
  NY: Anchor/Doubleday — "On face-work" describes the corrective process (challenge → offering →
  acceptance) that an apology initiates.

Brown, P., & Levinson, S. C. (1987). *Politeness: Some Universals in Language Usage*. Cambridge:
Cambridge University Press.

- **[T]** Thanks and apologies are face-threatening-act redress: they acknowledge a debt (thanks)
  or a imposition/offence (apology). Greetings are positive-politeness moves claiming common
  ground. **[G] Consequence:** the *same* string can be redress for different offences, so the
  class boundary is functional, not lexical.

### 2.6 Summary of the human mechanism

- **[T]** Recognition uses at least four cue families: **position** (near-boundary occurrence),
  **sequential format** (adjacency pair, first vs second pair part, pre-closing vs terminal),
  **formulaic form** (a strong but non-decisive cue), and **relational/social indexicality** (who
  is being recognized, with what standing).
- **[T]** No cue is decisive; all four are defeasible. Form↔function is many-to-many in both
  directions: one form serves several acts ("ciao", "how are you"), and one act has many forms
  (Duranti 1997:67 n.6; Aijmer 1996).
- **[G] The engineering consequence:** the recognizer should be a *similarity to a functional
  prototype* with an explicit ordering rule against content-bearing acts — not a phrase list, and
  not an argmax that is allowed to override a question.

---

## 3. Closed lexicon or open class?

### 3.1 The case for closure

- **[T]** Duranti's criterion 4 (relative predictability of form and content) is a real
  observation: greetings and farewells are, as a class, far more predictable than other talk.
- **[T]** Searle's "no propositional content" characterization, and Malinowski's phatic communion,
  both imply there is very little to vary — if the act expresses nothing, there is nothing to say
  differently.
- **[E]** Petukhova's survey of 14 dialogue-act annotation schemes, reported in Gilmartin et al.
  (2017): 10 schemes include greeting tags, 6 include goodbyes, 5 apology-type and 5 thanking
  functions. **[G] The annotation tradition has consistently treated these as a small closed
  inventory of tags.**
- **[G]** The current `SOCIAL_PROTOTYPES` is a closed inventory of 12/21/11/10/16 phrases. It works
  *because* the inventory is representative, not because it is complete.

### 3.2 The case against closure

- **[T]** Duranti (1997:70) supplies the formulation that settles the question, and it is worth
  quoting because it is exactly the architecture this memo recommends:

  > "if we start from the assumption that what is said and done in any human encounter lives along
  > a formulaic-creative continuum, greetings might simply be interactions that tend to fall toward
  > the formulaic side."

  Membership is **graded along a continuum**, not binary inclusion in a list. A centroid over
  exemplars is a discrete approximation of exactly such a continuum.
- **[E]** Duranti's Samoan "Where are you going?" case: a greeting whose form is an information
  question. **[E] Form does not predict function; function is inferred.**
- **[E]** Aijmer (1996): routines are exploited creatively; the corpus shows variation, not
  reproduction.
- **[T]** Goldberg, A. E. (2006). *Constructions at Work: The Nature of Generalization in Language*.
  Oxford: Oxford University Press. Speakers generalize over form–meaning pairings (constructions)
  and produce novel instances licensed by the pattern, not stored wholes. **[T]/[E]** This is the
  usage-based account of how "catch you later" is producible without having been heard: it is
  licensed by the [VERB you TIME] farewell pattern plus the commissive "catch".
- **[T]** Tomasello, M. (2003). *Constructing a Language: A Usage-Based Theory of Language
  Acquisition*. Cambridge, MA: Harvard University Press. Same argument from acquisition: children
  build abstract constructions from item-based frames.
- **[G] The forms in question.** "catch you later", "peace out", "I'm off", "gotta run", "talk
  soon" are all in the repository's own seed list, i.e. someone had to write them down. The
  interesting question is not whether they exist but **whether a speaker who has never heard "peace
  out" recognizes it.** No study located here measures the rate of novel farewell coinage or
  recognition accuracy for unattested farewells. **`[UNVERIFIED]`**: the "speakers produce novel
  farewells" claim is supported as a *possibility* by Duranti's continuum and Aijmer's creativity
  thesis and is uncontroversial as an observation, but I found no quantified study. Do not cite
  this memo for a number.

### 3.3 Why form-enumeration fails, and what replaces it

Three independent reasons, each with its own citation:

1. **Many-to-many form↔function.** Same expression as opening and closing salutation (Duranti
   1997:67 n.6); "how are you" as greeting substitute (Sacks 1975, discussed in Duranti 1997:65).
2. **Culture- and register-specific forms.** Duranti's Samoan data; Baehren (2022) on
   cross-cultural variation in leave-taking form.
3. **Co-occurrence with content.** "thanks, but what is a river?" — see §4.7. A phrase list has no
   representation for "this turn contains a social act *and* a question"; a score vector does.

**Replacement:** recognize by **similarity to a function-defined prototype**, where the prototype
is the centroid of confirmed exemplars, the decision is a margin in units of that class's own
spread, and the set of classes is a *contrast set* including the non-social alternatives — so that
"not a social act" is a decision the data makes, not a gate someone tuned.

### 3.4 Prototype and exemplar accounts of category membership

Rosch, E., & Mervis, C. B. (1975). "Family resemblances: Studies in the internal structure of
categories." *Cognitive Psychology*, 7(4), 573–605.

- **[E]** Category members share a family resemblance with no single defining feature; membership
  is graded, and typicality predicts verification speed and rating. **[E] Directly supports "social
  act classes have graded membership".**

Rosch, E. (1975). "Cognitive representations of semantic categories." *Journal of Experimental
Psychology: General*, 104(3), 192–233.

- **[E]** Basic-level categories are the most inclusive level at which a single mental image and
  common motor program apply — the basis for the codebase's coarse-then-fine (Stage 1 → Stage 2)
  hierarchy.

Medin, D. L., & Schaffer, M. M. (1978). "Context theory of classification learning."
*Psychological Review*, 85(3), 207–238.

- **[E]** Classification is well predicted by summed similarity to **stored exemplars** in a
  context vector, with no abstraction step. Exemplar storage alone accounts for the classic
  categorization data.

Nosofsky, R. M. (1986). "Attention, similarity, and the identification–categorization
relationship." *Journal of Experimental Psychology: General*, 115(1), 39–61.

- **[E]** The generalized context model: categorization by summed similarity to exemplars, with
  **attention weights** that stretch the dimensions that are diagnostic for the task. Fits
  identification and categorization data with one mechanism.
- **[E]/[T] Crucial caution for §5:** Nosofsky's programme shows that **prototype and exemplar
  models are often empirically indistinguishable** on the same data; the choice between them is a
  modelling convenience, not a discovery about the brain. A memo that claimed "humans classify
  speech acts by centroid" would be overreaching. What is supported is the weaker, sufficient
  claim: **similarity to stored instances, with class-specific scaling, is an adequate mechanism.**

### 3.5 What prototypical networks establish — and what they do not

Snell, J., Swersky, K., & Zemel, R. S. (2017). "Prototypical networks for few-shot learning."
*Advances in Neural Information Processing Systems* 30 (NIPS 2017).

- **[M]** In few-shot classification, computing a per-class mean of embedded support examples and
  assigning by distance to the nearest mean is a strong, simple baseline; the paper's rationale is
  that the embedding function is learned so that each class clusters around a single prototype.
- **[M] Limits, stated plainly:** (i) it is a machine-learning result on benchmark image/text
  tasks, not evidence about human speech-act recognition; (ii) it *assumes* unimodal,
  roughly-isotropic class-conditional clusters in the embedding — an assumption Duranti's
  formulaic-creative continuum and Goldberg's constructions give reason to doubt for pragmatics;
  (iii) it assumes the embedding is trained for the task, whereas a frozen GloVe mean-pool is not.
- **[G] Therefore:** cite Snell et al. as *engineering precedent for the mechanism*, never as
  cognitive evidence. The codebase's own docstring already does this correctly.

---

## 4. A computable design

### 4.1 Representation available without an LLM

- **Input:** the utterance string; a `vector_fn: word -> unit vector` (GloVe-64 in this codebase);
  conversation position (turn index, whether a greeting/farewell already occurred); the previous
  turn's act (optional).
- **Sentence vector:** mean of the unit vectors of known tokens, re-normalized (`_sentence_vector`).
  Variants already in the codebase: first-token weighting (Stage 2 only) and contraction
  normalization before tokenization.
- **Known weaknesses, stated as such:** mean-pooling averages away word order, so "the river is
  what?" and "what is the river" are identical; 64 dimensions crowd near-synonyms (the codebase
  already measures that 12 flat wh-subtypes collapse in GloVe-64); and the space is **anisotropic**.
- **[M]** Anisotropy: Ethayarajh, K. (2019). "How contextual are contextualized word
  representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings." *Proceedings of
  EMNLP-IJCNLP 2019*, 55–65. Contextual representations are anisotropic in all non-input layers —
  representations occupy a narrow cone, so cosine similarity has a high, space-specific baseline.
  The finding is for contextual models; the same qualitative problem affects static embeddings, and
  the fix (subtract the mean vector, or compare against a pooled background) is what
  `classify_social` currently does with `_social_mean` and `_social_bg`.

### 4.2 Data structures

```
core   : {class -> [exemplar strings]}        # question, statement
social : {class -> [exemplar strings]}        # greeting, farewell, thanks, apology, acknowledgment
stat[c]: {centroid: unit vec, mu: float, sigma: float}   # fitted over core ∪ social
bg     : unit vec                             # pooled background centroid of class centroids
```

Invariants that matter:

1. **The two maps stay disjoint** at the level of *fitting intent*, but are fitted **together** so
   the decision is relative. A social exemplar must never be appended to `core`, or every confirmed
   "hi" shifts the question/statement boundary.
2. `sigma[c]` is floored (e.g. `max(sigma, 1e-3)`) so a one-exemplar class cannot divide by zero.
3. Fits are cached and invalidated by `add_exemplar`; refit is O(|exemplars|), which is negligible
   at these sizes but should not run per token.

### 4.3 Step A — fit centroid and exemplar spread

```
fit(exemplars):
    for cls, phrases in exemplars:
        V = [sentence_vector(p) for p in phrases if known words]   # unit vectors
        c = normalize(mean(V))                    # centroid
        s = [cos(v, c) for v in V]                # each exemplar vs its own centroid
        centroid[cls] = c
        mu[cls]    = mean(s)
        sigma[cls] = max(std(s), 1e-3)
    bg = normalize(mean([centroid[c] for c in centroid]))
```

**What `mu` and `sigma` mean, and why they are not tuned constants:** `mu_c` is how tight the seed
set is around its own centre; `sigma_c` is how much individual exemplars deviate from it. Neither
is chosen by the designer — they are summary statistics of the seed data. Consequently the boundary
**moves when the data changes**, which is the "learn by chatting" requirement.

A worked consequence: `farewell` seeds ("bye", "goodbye", "see you", "later", "good night") are
short and mutually close, so `sigma_farewell` will be small. `acknowledgment` seeds ("okay", "got
it", "makes sense", "fair enough", "sounds good") are semantically heterogeneous, so
`sigma_ack` will be larger. **The same raw cosine therefore means different things for the two
classes**, and a single global threshold would systematically over-admit farewells and under-admit
acknowledgments.

### 4.4 Step B — score and decide over the joint store

```
classify_social(text, state):
    v = sentence_vector(text)
    if v is None: return ("ABSTAIN", {})
    v = center(v, mean_vec)                 # anisotropy correction, see 4.5
    z[c]   = (cos(v, centroid[c]) - mu[c]) / sigma[c]      for all c in core ∪ social
    best   = argmax z
    if best in social and z[best] > z_bg:                  # optional background guard
        return (best, z)
    return ("ABSTAIN", z)
```

Two design decisions, each defended below:

- **Decision by `z`, not by raw cosine.** §4.5.
- **`ABSTAIN` when a core class wins.** This is what makes "thanks, but what is a river?" fall
  through to the question path without a phrase list and without a margin constant: the question
  class simply scores higher. The contrast set *is* the gate.

### 4.5 Why z-score against the class's own spread beats a fixed cosine threshold

1. **Class-specific tightness.** As shown in §4.3, `sigma` differs by class by construction. A
   fixed threshold at cosine 0.5 encodes the seed set's arbitrary tightness as if it were a fact
   about language. `z` is dimensionless and comparable across classes.
2. **Anisotropy.** In an anisotropic space the *absolute* cosine carries a space-specific offset
   (Ethayarajh 2019 for contextual models; the same qualitative effect in static embeddings). A
   threshold tuned in one embedding is meaningless in another — and the codebase intends to lift
   this same method onto a different representation (high-D hypervectors). `z` against per-class
   statistics survives the change of space far better than a constant; centring by the mean vector
   removes the shared offset outright.
3. **The boundary re-fits itself.** `z` is recomputed from data each fit. Adding twenty confirmed
   farewells lowers `sigma_farewell` if they are alike or raises it if they are varied — either way
   the boundary tracks reality. A fixed margin is, as the codebase's own comment puts it, "just
   relocated hardcoding". **[G]**
4. **Failure direction is interpretable.** `z < 0` means "less like this class than its own average
   exemplar", which is a meaningful abstain signal for the surprise gate; raw cosine has no such
   reference point.
5. **Honest counter-argument — recorded, not buried.** `z` is *not* threshold-free in a deep sense:
   it assumes the similarity distribution within a class is roughly Gaussian and unimodal, and
   `sigma` estimated from `n` exemplars has relative standard error ≈ `1/sqrt(2(n-1))` — about 29%
   at n = 7 and 16% at n = 21, which are the actual seed-set sizes here. **[M/statistics]** So
   `z` is noisy precisely where the seed sets are smallest. Two mitigations, both cheap:
   (a) shrink `sigma_c²` toward a pooled within-class variance
   `sigma² ← ((n-1)s² + n₀·sigma_pool²) / (n-1+n₀)` with `n₀ ≈ 5`, which is standard variance
   shrinkage and does not introduce a tuned boundary; (b) require the *runner-up* to be beaten by a
   second margin before acting on a social act that would suppress an answer (§4.7).
6. **Why the current body's alternative is weaker, not wrong.** `classify_social` as written takes
   raw centred cosine, then accepts if the winner is a social class and beats the pooled `bg` by
   > 0. That is a *contrast* rule and it does use the joint store — it is a real improvement over a
   global threshold. But `cos(v, c) - cos(v, bg) > 0` is a constant-zero margin applied to
   unnormalised differences, so a diffuse class (large spread) and a tight class (small spread) are
   held to the same absolute standard. It also discards `mu`/`sigma`, which the rest of the class
   already computes and which `confidence()` needs. **Recommendation:** use `z` and keep the `bg`
   guard as a second condition (`z[best] > 0 and cos(v,best) - cos(v,bg) > 0`), not as the only one.

### 4.6 Step C — runtime accretion of confirmed exemplars

```
add_exemplar(cls, text, confirmed_by):
    if not confirmed_by in {USER_EXPLICIT, REPAIR_RESOLVED}: return   # never self-train on a guess
    store = social if cls in social else core
    store[cls].append(text)
    if len(store[cls]) > CAP: store[cls].pop(0)      # FIFO, bounded memory
    invalidate_fit()
```

Rules, each with a reason:

- **[G] Learn only from confirmation, never from the classifier's own verdict.** Adding an
  `ABSTAIN` as if it were a member is self-training on a guess; with a prototype that then
  re-centres on its own output, the class can drift to absorb whatever it saw (the classic
  confirmation-bias failure of pseudo-labelling). The codebase already has the right seam for this
  in `SurpriseGate`, whose docstring names the two failure modes (hyper-stability, hyper-plasticity)
  and which routes only `LEARN`-regime turns to an update.
- **[G] Bound per class.** Unbounded accretion makes `sigma → 0` as a class becomes self-similar,
  which makes `z` explode for any near-miss. FIFO at ~100–200 per class keeps `sigma` estimable.
- **[G] Keep new social classes creatable.** `SOCIAL_PROTOTYPES` is a dict, so a new key is a new
  class with no enum edit. That is the correct answer to "the set may grow" — but note the class
  then has 1–2 exemplars and `sigma` is meaningless; require ≥5 before trusting `z` for it
  (floor it at the pooled `sigma_pool` until then).
- **[T] Why precision-weighted and slow:** Feldman, H., & Friston, K. J. (2010). "Attention,
  uncertainty, and free-energy." *Frontiers in Human Neuroscience*, 4, 215. Precision weighting
  means the size of an update should scale with confidence in the prediction error; a social act
  recognized confidently should barely move the centroid, one recognized marginally should move it
  more. **[G]** This is a principled reason to gate learning on `z`, not a decoration.

### 4.7 Step D — the compound-act failure mode and the ordering rule

**The case:** "thanks, but what is a river?" — a real information question with a social preface.

Evidence that this is not an edge case to be special-cased but a structural property:

- **[T]** Austin (1962, Lecture VIII): force is context-dependent; nothing in the words
  determines it.
- **[T]** Searle (1975): an utterance can carry more than one illocutionary act (the literal act
  and the indirect act), each with its own point.
- **[E]** Clark, H. H. (1979). "Responding to indirect speech acts." *Cognitive Psychology*, 11(4),
  430–477. Hearers demonstrably compute **both** the literal and the indirect force: for "Do you
  know the time?" they answer the request, not the question about knowledge, but response times
  show the literal act is processed too. **[E] A recognizer that returns exactly one label is
  modelling a system humans do not have.**
- **[E]** Gilmartin, E., O'Reilly, M., Spillane, B., Su, K., Saam, C., Cerrato, L., Levacher, K.,
  Clark, L. M. H., Campbell, N., Cowan, B. R., Calvo, A., & Wade, V. (2017). "Annotation of
  greeting and leave-taking in social text dialogues using ISO 24617-2." *Proceedings of the 18th
  Annual SIGdial Meeting on Discourse and Dialogue*, 286–296. On the ISO 24617-2 standard: it "is
  multifunctional and multidimensional — several acts can apply to stretches within the same
  contribution." **[G] The dialogue-act engineering tradition explicitly permits multi-label turns.**
- **[T]** Schegloff & Sacks (1973): a closing is contingent on nothing further to say. A turn that
  still asks something does not close. **[T] So the farewell/thanks reading is not merely less
  important — it is *invalidated* by the presence of an unanswered question.**

**The ordering rule.** The classifier must not be the arbiter of a whole turn; it scores force,
and a separate rule orders the forces. Three tiers, in this order:

1. **Content-bearing force wins.** If the turn contains an interrogative clause (wh-word or
   aux-inversion in clause-initial position) or ends in "?", the question route owns the turn. The
   social act is *recorded* (so the response can acknowledge it) but does not suppress the answer.
   Rationale: the question has a determinate referent and an unsatisfied informational goal; an
   unanswered question is a conversational failure, an unacknowledged "thanks" is a politeness
   lapse. Searle's illocutionary point makes the asymmetry principled, not aesthetic.
2. **Boundary acts must be turn-final and short.** A farewell is recognized only on the last
   content clause, and only if that clause is not a world-reporting clause ("the weather changed"
   is about the world, not the speaker's boundary) and is short. The current caller implements
   exactly this (`_tail_clause`, `_world_report`, ≤ 8 tokens). **[G]**
3. **Pure formulae may preempt.** A turn with no content words at all ("hi", "thanks", "ok") has
   no competing force to protect, so the social argmax decides outright.

Tie-break inside a tier: higher `z`; if the two are within a small fraction of a sigma, return both
forces (multi-label) rather than picking. Multi-label is cheap here — the caller can answer the
question and prepend the acknowledgment.

### 4.8 Pseudocode (complete)

```
# ---------- fitting ----------
def fit_social(self):
    ex = merge(self.exemplars, self.social_exemplars)      # joint contrast set
    cen, mu, sig = {}, {}, {}
    for cls, phrases in ex.items():
        V = [v for v in map(self.sentence_vector, phrases) if v is not None]
        if not V: continue
        c = unit(mean(V))
        s = [cos(v, c) for v in V]
        cen[cls], mu[cls] = c, mean(s)
        sig[cls] = max(std(s), 1e-3)
    # variance shrinkage toward pooled within-class variance
    pool = mean([sig[c]**2 for c in sig])
    for c in sig:
        n = len(ex[c]); n0 = 5
        sig[c] = sqrt(((n-1)*sig[c]**2 + n0*pool) / (n-1+n0))
    self.mean_vec = unit(mean([v for cls in ex for v in V_of(cls)]))   # anisotropy centre
    self.stat = {c: dict(centroid=cen[c], mu=mu[c], sigma=sig[c]) for c in cen}
    self.bg   = unit(mean(list(cen.values())))

# ---------- scoring ----------
def classify_social(self, text):
    v = self.sentence_vector(text)
    if v is None or not self.stat: return ("ABSTAIN", {})
    v = unit(v - self.mean_vec)
    z = {c: (cos(v, s["centroid"]) - s["mu"]) / s["sigma"] for c, s in self.stat.items()}
    best = max(z, key=z.get)
    if best not in self.SOCIAL_PROTOTYPES: return ("ABSTAIN", z)     # core class won
    if z[best] <= 0:                      return ("ABSTAIN", z)       # below its own average
    if cos(v, self.stat[best]["centroid"]) <= cos(v, self.bg): return ("ABSTAIN", z)
    return (best, z)

# ---------- turn-level ordering ----------
def decide_turn(text, state):
    clauses  = split_clauses(text)                     # [,;.] boundaries
    has_q    = ends_with_qmark(text) or any(is_interrogative(c) for c in clauses)
    act, z   = classify_social(text)

    if has_q:                                          # tier 1: content-bearing force wins
        return {"answer": "question", "acknowledge": act if act != "ABSTAIN" else None,
                "z": z}
    if act == "ABSTAIN":                               # nothing social, nothing asked
        return {"answer": "statement", "acknowledge": None, "z": z}
    if act in ("farewell", "greeting"):                # tier 2: boundary acts are positional
        if len(clauses) > 1:                           # not a boundary act if more talk follows
            return {"answer": "statement", "acknowledge": None, "z": z}
        tail = clauses[-1]
        if not short(tail) or world_reporting(tail):
            return {"answer": "statement", "acknowledge": None, "z": z}
        if already_done(act, state):                   # Schegloff 1968 distribution rule
            return {"answer": "statement", "acknowledge": None, "z": z}
    # tier 3: the formula owns the turn (thanks / apology / acknowledgment / clean boundary act)
    return {"answer": act, "acknowledge": act, "z": z}
```

### 4.9 Worked traces

Rows marked **(seeded)** are in the current `SOCIAL_PROTOTYPES` and therefore test the plumbing,
not generalization. Rows marked **(held out)** are not in the seed sets and are the real test.

| utterance | expected | why |
|---|---|---|
| "bye" (seeded) | farewell | short, formulaic, no content words → tier 3 |
| "catch you later" (seeded) | farewell | commissive "catch" + temporal "later" near the farewell centroid |
| "see ya around" (held out) | farewell | unseen variant; "around" pulls toward `where is…` questions, so the joint store has to prefer farewell over question there |
| "i gotta bounce" (held out) | farewell | unseen idiom, no farewell lexeme at all; tests whether the centroid is functional or lexical |
| "i'll let you go" (held out) | farewell | commissive + permission frame; also a plausible *offer*, so this is the hardest held-out case |
| "adios, amigo" (held out) | farewell | non-English lexeme; will only work if GloVe places it near parting, which is an empirical question |
| "good night" (seeded) | farewell | near-neighbour of "good evening" (greeting) in GloVe; only the seed sets and position separate them — see §4.10e |
| "thanks" | thanks | tier 3 |
| "sorry, what's a quasar" | *question*, ack = apology | tier 1: interrogative clause present; apology is a preface, recorded not obeyed |
| "thanks, but what is a river?" | *question*, ack = thanks | tier 1. Under a pure argmax over social classes this is the failure case: "thanks" plus "but" is enough to win the social set |
| "ok but why is the sky blue" | *question* | tier 1 |
| "ok" (after a yes/no question) | answer, **not** acknowledgment | `acknowledgment` seeds contain "ok"/"yes"/"yeah"; a bare "ok" answering a question is a *second pair part*, not a receipt. Needs the previous turn's act as a feature, or "ok" should not be seeded as acknowledgment |
| "i'm off" | farewell | the same string as a statement about location; only the short-turn and boundary conditions separate them |
| "hi, do you know what a glacier is" | *question*, ack = greeting | tier 1 |

### 4.10 Failure modes of this design

**(a) `sigma` is noisy at seed-set scale.** n = 7–21 gives 16–29% relative error on `sigma`
(§4.5.5). Mitigation: variance shrinkage; require larger n before trusting a new class.

**(b) Polysemous seeds poison a class.** "ok", "yes", "yeah", "sure", "right" in
`acknowledgment` are the highest-frequency, most polysemous tokens in the whole set, and they are
answers as often as receipts. Their presence widens `sigma_ack` and makes the class a gravity well
for any short affirmative. **Recommendation:** split `acknowledgment` into receipt-tokens
("got it", "i see", "makes sense", "understood") versus bare affirmatives, or move bare
affirmatives to the core `statement` class where the yes/no-answer logic can own them.

**(c) thanks ↔ apology confusion.** Both are politeness formulae in the same syntactic positions
(Coulmas 1981 treats them contrastively for exactly this reason). "sorry" and "thanks" share almost
no content words, so mean-pooled GloVe relies on the surrounding frame. Expect this to be the
weakest pair and the best candidate for first-token weighting.

**(d) Culture and register.** Duranti's criteria are *his* proposal for universality and his case
study is Samoan; Baehren (2022) documents cross-cultural variation in leave-taking form. A seed set
built from American English chat will misprice other varieties. State this as a scope limit, not a
bug to be fixed by more seeds.

**(e) "good night" vs "good evening".** One content word apart, opposite functions; in any
bag-of-words space they are near-identical. This is the sharpest empirical test of the design: if
the classifier separates them, it is using the seed contrast, not just lexical overlap.

**(f) Negation and modification.** "no thanks" is a refusal, "thanks a lot" said flatly can be
sarcasm, "not sorry" is neither. No similarity method handles polarity or prosody; the design
should abstain or return both.

**(g) Self-training drift.** Covered by §4.6: never learn from an unconfirmed verdict.

---

## 5. LIMITS: what the cited evidence does NOT support

1. **It does not support a claim that humans classify speech acts by centroid.** Nosofsky (1986)
   shows prototype and exemplar models are often indistinguishable on the same data; Medin &
   Schaffer (1978) fit the same data with exemplars only. The centroid is an engineering summary,
   and calling it "the mechanism the brain uses" would be unsupported.
2. **It does not quantify novelty.** No study located here measures the rate at which speakers coin
   novel farewells, or recognition accuracy for unattested farewells. `[UNVERIFIED]`
3. **Albert's leave-taking attribution could not be confirmed.** The task brief asks to check
   Albert (1964). The paper is Albert, E. M. (1964). "'Rhetoric', 'logic', and 'poetics' in
   Burundi: Culture patterning of speech behavior." *American Anthropologist*, 66(6), Part 2,
   35–54. It is a study of Burundi speech norms and greeting/address behaviour; **I could not
   verify that it discusses leave-taking specifically, so any leave-taking claim attributed to
   Albert 1964 remains `[UNVERIFIED]`.** Use Duranti (1997), Knapp et al. (1973), Adato (1975) or
   Baehren (2022) for leave-taking instead.
4. **Duranti's six criteria are a proposal, not a settled result.** He offers them to solve a
   definitional problem and explicitly allows that future work may regroup or eliminate some
   (1997:68).
5. **Snell et al. (2017) is not evidence about people.** Labelled [M] throughout.
6. **The internal accuracies are not benchmark results.** Stage 1 at 86.7% vs 70% for the regex
   cascade, Stage 2 at 90% vs 85%, k = 2.0 abstain at 100% on 80% coverage — these are
   single-repository measurements on small hand-built sets (see
   `experiments/regex_vs_prototype_speechact.py`). **[G, internal]** They justify a design choice
   here; they are not evidence about language.
7. **Nothing here shows the five classes are the right cut.** §1.3 argues they are ontologically
   mixed (three illocutionary types, two sequential objects). A defensible alternative is to model
   boundaries as *state transitions* and thanks/apologies as *expressives*, i.e. two mechanisms, not
   one classifier with five labels. That alternative is not tested here.
8. **GloVe-64 is a weak proxy for pragmatic force.** Mean-pooling loses word order and negation,
   and 64 dimensions crowd near-synonyms; the codebase already measures this for wh-subtypes. A
   positive result on this representation would be encouraging, not conclusive.

---

## 6. References

Austin, J. L. (1962). *How to Do Things with Words*. Oxford: Clarendon Press. (2nd ed. 1975, ed.
J. O. Urmson & M. Sbisà.)

Adato, A. (1975). Leave-taking: a study of commonsense knowledge of social structure.
*Anthropological Quarterly*, 48(4), 255–271.

Aijmer, K. (1996). *Conversational Routines in English: Convention and Creativity*. London:
Longman.

Albert, E. M. (1964). "Rhetoric," "logic," and "poetics" in Burundi: Culture patterning of speech
behavior. *American Anthropologist*, 66(6), Part 2, 35–54. (Leave-taking content `[UNVERIFIED]`.)

Bach, K., & Harnish, R. M. (1979). *Linguistic Communication and Speech Acts*. Cambridge, MA: MIT
Press.

Baehren, L. (2022). Saying "goodbye" to the conundrum of leave-taking: a cross-disciplinary review.
*Humanities and Social Sciences Communications*, 9, Article 46.

Brown, P., & Levinson, S. C. (1987). *Politeness: Some Universals in Language Usage*. Cambridge:
Cambridge University Press.

Clark, H. H. (1979). Responding to indirect speech acts. *Cognitive Psychology*, 11(4), 430–477.

Clark, H. H. (1996). *Using Language*. Cambridge: Cambridge University Press.

Clark, H. H., & French, J. W. (1981). Telephone goodbyes. *Language in Society*, 10(1), 1–19.

Coulmas, F. (1981). "Poison to your soul": Thanks and apologies contrastively viewed. In F. Coulmas
(ed.), *Conversational Routine*, pp. 69–92. The Hague: Mouton.

Duranti, A. (1997). Universal and culture-specific properties of greetings. *Journal of Linguistic
Anthropology*, 7(1), 63–97.

Ethayarajh, K. (2019). How contextual are contextualized word representations? Comparing the
geometry of BERT, ELMo, and GPT-2 embeddings. *Proceedings of EMNLP-IJCNLP 2019*, 55–65.

Feldman, H., & Friston, K. J. (2010). Attention, uncertainty, and free-energy. *Frontiers in Human
Neuroscience*, 4, 215.

Gilmartin, E., O'Reilly, M., Spillane, B., Su, K., Saam, C., Cerrato, L., Levacher, K., Clark,
L. M. H., Campbell, N., Cowan, B. R., Calvo, A., & Wade, V. (2017). Annotation of greeting and
leave-taking in social text dialogues using ISO 24617-2. *Proceedings of SIGdial 2017*, 286–296.

Goffman, E. (1967). *Interaction Ritual: Essays on Face-to-Face Behavior*. Garden City, NY:
Anchor/Doubleday.

Goffman, E. (1971). *Relations in Public: Microstudies of the Public Order*. New York: Basic Books.

Goldberg, A. E. (2006). *Constructions at Work: The Nature of Generalization in Language*. Oxford:
Oxford University Press.

Heritage, J. (1984). A change-of-state token and aspects of its sequential placement. In J. M.
Atkinson & J. Heritage (eds.), *Structures of Social Action: Studies in Conversation Analysis*,
pp. 299–345. Cambridge: Cambridge University Press.

Knapp, M. L., Hart, R. P., Friedrich, G. W., & Shulman, G. M. (1973). The rhetoric of goodbye:
Verbal and nonverbal correlates of human leave-taking. *Communication Monographs*, 40(3), 182–198.

Malinowski, B. (1923). The problem of meaning in primitive languages. Supplement I in C. K. Ogden &
I. A. Richards, *The Meaning of Meaning*, pp. 296–336. London: Kegan Paul.

Medin, D. L., & Schaffer, M. M. (1978). Context theory of classification learning. *Psychological
Review*, 85(3), 207–238.

Nosofsky, R. M. (1986). Attention, similarity, and the identification–categorization relationship.
*Journal of Experimental Psychology: General*, 115(1), 39–61.

Rosch, E. (1975). Cognitive representations of semantic categories. *Journal of Experimental
Psychology: General*, 104(3), 192–233.

Rosch, E., & Mervis, C. B. (1975). Family resemblances: Studies in the internal structure of
categories. *Cognitive Psychology*, 7(4), 573–605.

Sacks, H. (1975). Everyone has to lie. In M. Sánchez & B. G. Blount (eds.), *Sociocultural
Dimensions of Language Use*, pp. 57–79. New York: Academic Press. (Cited here as reported in
Duranti 1997; page range `[UNVERIFIED]`.)

Schegloff, E. A. (1968). Sequencing in conversational openings. *American Anthropologist*, 70(6),
1075–1095.

Schegloff, E. A. (1982). Discourse as an interactional achievement: Some uses of "uh huh" and other
things that come between sentences. In D. Tannen (ed.), *Analyzing Discourse: Text and Talk*,
pp. 71–93. Washington, DC: Georgetown University Press. (Page range `[UNVERIFIED]`.)

Schegloff, E. A., & Sacks, H. (1973). Opening up closings. *Semiotica*, 8(4), 289–327.

Searle, J. R. (1969). *Speech Acts: An Essay in the Philosophy of Language*. Cambridge: Cambridge
University Press.

Searle, J. R. (1975). A taxonomy of illocutionary acts. In K. Gunderson (ed.), *Language, Mind, and
Knowledge* (Minnesota Studies in the Philosophy of Science, vol. VII), pp. 344–369. Minneapolis:
University of Minnesota Press.

Searle, J. R. (1976). A classification of illocutionary acts. *Language in Society*, 5(1), 1–23.

Searle, J. R., & Vanderveken, D. (1985). *Foundations of Illocutionary Logic*. Cambridge: Cambridge
University Press.

Snell, J., Swersky, K., & Zemel, R. S. (2017). Prototypical networks for few-shot learning.
*Advances in Neural Information Processing Systems* 30.

Tomasello, M. (2003). *Constructing a Language: A Usage-Based Theory of Language Acquisition*.
Cambridge, MA: Harvard University Press.

---

## 7. Verification log

| item | how checked | result |
|---|---|---|
| Duranti 1997, *JLA* 7(1):63–97 | Wiley DOI `10.1525/jlin.1997.7.1.63`; author's UCLA PDF of the article read in full (§2.1 quotes) | verified |
| Duranti's six criteria, wording | verbatim from the UCLA PDF, "Criteria for Identifying Greetings across Languages" | verified |
| Duranti 1997:67 n.6 (same expression as opening and closing) | verbatim from PDF, Criterion 1 | verified |
| Schegloff 1968, *Am. Anthropologist* 70(6):1075–1095 | Wiley DOI `10.1525/aa.1968.70.6.02a00030` | verified |
| Schegloff & Sacks 1973, *Semiotica* 8(4):289–327 | De Gruyter DOI `10.1515/semi.1973.8.4.289`, EndNote record | verified |
| Clark 1996, ch. 2 "Joint activities", CUP | CUP book contents page | verified (chapter identity); §2.4 is paraphrase, not quotation |
| Malinowski 1923, phatic communion, Supplement I | Duranti's citation (1997:64, 315–316); supplement text located | verified for existence/sense; exact pagination of other printings `[UNVERIFIED]` |
| Knapp et al. 1973, journal + pages | Baehren 2022 reference list: *Commun Monogr* 40(3):182–198; OpenAlex record | verified (journal was *Speech Monographs* until 1975) |
| Clark & French 1981, *Language in Society* 10(1):1–19 | Stanford PDF of the article (source line: Vol. 10, No. 1, Apr. 1981, pp. 1–19) | verified |
| Adato 1975, *Anthropological Quarterly* 48(4):255–271 | Baehren 2022 reference list with DOI `10.2307/3316636` | verified |
| Baehren 2022, *HSSC* 9:46 | Nature article page | verified |
| Albert 1964, *Am. Anthropologist* 66(6) Pt.2:35–54 | Wiley TOC + publicanthropology.org listing | bibliographic data verified; **leave-taking content `[UNVERIFIED]`** |
| Searle 1975, Gunderson (ed.), pp. 344–369 | PhilPapers record + Chicago PDF of the volume front matter | verified |
| Searle 1976, *Language in Society* 5(1):1–23 | Cambridge Core + APA PsycNet `10.1017/S0047404500006837` | verified |
| Coulmas 1981, pp. 69–92, Mouton | De Gruyter chapter DOI `10.1515/9783110809145.69` | verified |
| Aijmer 1996, Longman | WorldCat record; *English Language and Linguistics* review | verified |
| Goffman 1971 *Relations in Public*; 1967 *Interaction Ritual* | Baehren 2022 ref list; Goffman bibliography (UNLV) | verified at book level |
| Heritage 1984, pp. 299–345, CUP | CUP chapter page; Wiley ref list giving pp. 299–345 | verified |
| Schegloff 1982 "uh huh" | Glottolog + ISCA media archive for the talk | verified; page range `[UNVERIFIED]` |
| Sacks 1975 "Everyone has to lie" | as cited in Duranti 1997:64–65 | existence verified; page range `[UNVERIFIED]` |
| Rosch & Mervis 1975, *Cognitive Psychology* 7(4):573–605 | APA record; PDF header | verified |
| Rosch 1975, *JEP:General* 104(3):192–233 | APA DOI `10.1037/0096-3445.104.3.192` | verified |
| Medin & Schaffer 1978, *Psych. Review* 85(3):207–238 | APA DOI `10.1037/0033-295X.85.3.207`; author PDF | verified |
| Nosofsky 1986, *JEP:General* 115(1):39–61 | PubMed 2937873; APA DOI | verified |
| Snell et al. 2017, NIPS 30 | NeurIPS proceedings page; arXiv 1703.05175 | verified |
| Ethayarajh 2019, EMNLP-IJCNLP, 55–65 | ACL Anthology D19-1006 | verified |
| Feldman & Friston 2010, *Front. Hum. Neurosci.* 4:215 | Frontiers DOI `10.3389/fnhum.2010.00215` | verified |
| Gilmartin et al. 2017, SIGdial, 286–296 | ACL Anthology W17-7405, full text read (§4.7 quote, Petukhova survey figures) | verified |
| Clark 1979, *Cognitive Psychology* 11(4):430–477 | Stanford PDF; DOI `10.1016/0010-0285(79)90020-3` | verified |
| Goldberg 2006, OUP | OUP Academic; Google Books | verified |
| Tomasello 2003, Harvard UP | standard citation, not separately re-checked | `[UNVERIFIED]` (book identity uncontroversial) |
| Bach & Harnish 1979, MIT Press; "acknowledgments" for greetings | MIT Press page; the classification is reported by Duranti 1997:64 | verified via secondary source only |
| Searle & Vanderveken 1985:216 "courteous indication of recognition" | quoted in Duranti 1997:64 | verified as quoted; not checked against the original page |
| Brown & Levinson 1987, CUP | standard citation, not separately re-checked | `[UNVERIFIED]` (book identity uncontroversial) |

Internal code references (`SpeechActClassifier`, `SOCIAL_PROTOTYPES`, `classify_social`,
`_social_store`, `_tail_clause`, `_world_report`, `SurpriseGate`,
`experiments/regex_vs_prototype_speechact.py`) were read from the working tree at the time of
writing. **That file was being edited concurrently while this memo was written**: the documented
`nearest_prototype` z-score mechanism and the `classify_social` body's centred-cosine-plus-background
margin did not agree at the time of reading, and line numbers are therefore omitted here on purpose.
