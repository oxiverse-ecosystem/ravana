# Research: Discourse-grounded participant recall (2026-12-20)

## 1. Problem (measured)

Prior clean LoCoMo conv-0 trace `reports/traces/20261220T045907Z_locomo_33fa9afe`
(`n=154`) scored 34/154 exact (0.221), F1 0.159. Per category:
cat-1 3/32 (0.094), cat-2 20/37 (0.541), cat-3 1/13 (0.077),
cat-4 9/70 (0.129), cat-5 1/2 (0.500). The misses are not missing
world-knowledge tables; they are failures of discourse memory and question
interpretation:

1. **Encoding corruption by query-time reference rewriting.** The dialogue
   focus resolver ran before transcript ingestion and replaced `their` in
   `Caroline: my family's been great - their love...` with `been`.
2. **Question turns discarded wholesale.** Records ending in `?` were excluded
   even when the turn contained assertions and a tag question
   (`Sunflowers mean warmth and happiness, right? ...`).
3. **The question-under-discussion (QUD) bridge was broken.** `add_turn`
   stored raw preceding tokens while scoring compared stems; only one
   preceding turn was available; a question and its answer are one discourse
   unit (Stalnaker, 1978; Roberts, 2012; Grosz, Joshi & Weinstein, 1995).
4. **Participant names were treated as content tokens.** In
   `What book did Caroline recommend to Melanie?` the recipient name
   `Melanie` boosted vocative-addressed turns instead of selecting the agent
   `Caroline`.
5. **Broad category membership dominated non-category questions.** Any
   question token in a seeded attribute category gave a +1.5 bonus even when
   the category was not the asked attribute (`research: research on family`
   beat the meteor-shower answer).
6. **Question focus was matched only topically.** Predicate morphology,
   answer-type congruence, QUD recurrence, short alternative questions, and
   clause packaging were absent: `What did Melanie and her family see during
   their camping trip?` could be beaten by a topical `look forward` turn;
   `What did Mel and her kids make at the pottery workshop?` by a quoted
   title in another clause; `What are the new shoes that Melanie got used
   for?` by the turn introducing the shoes rather than the next turn
   (`These are for running.`) answering the intervening question.

Two further mechanisms are needed for specific missed questions:
- **Possessive-entity bridging across turns** (`my home country` in one turn,
  `my home country, Sweden` in another) - definite descriptions and
  appositions build a shared discourse file (Heim, 1982; Kamp & Reyle, 1993;
  Clark, 1975).
- **Episodic preference inference through semantic category overlap**
  (`Vivaldi` is a baroque composer; `I'm a fan of classical like Bach and
  Mozart`): spreading activation across lexical-semantic definitions
  (Collins & Loftus, 1975; Rosch, 1975; Miller, 1995) plus constructive
  episodic simulation (Schacter & Addis, 2007).

## 2. Mechanisms and computation

### 2.1 Source-preserving dialogue focus (M1)
- `DialogueFocus.resolve` must only substitute a singular pronoun with an
  explicitly **named** same-utterance entity (`who is X`, `is it X`,
  `my <noun> named/called X`) or the stored focus entity, and must not
  substitute plural pronouns (`they/them/their`) with a singular entity
  (number agreement; Chomsky, 1981; Gordon, Grosz & Gilliom, 1993).
- Speaker-prefixed transcript lines (`Name: ...`) are ingested as source
  records, never rewritten by query-time focus resolution.  This preserves
  verbatim source attribution (Johnson, Hashtroudi & Lindsay, 1993) and
  separates the stored record from the query parser's surface form; the
  engine still resolves pronouns on ordinary user questions.

### 2.2 ParticipantRecall scoring (M2)
Let a record `r` have content stems `T(r)`, context stems `C(r)` (the previous
two turns' stems, both speakers, speaker vocatives removed), and a boolean
`Q(r)` indicating the immediately preceding turn was interrogative.
- Remove **all** participant names/aliases from the BM25 query tokens.
- Replace whole-turn `endswith('?')` filtering with `_is_pure_question(r)`, true
  only if every non-empty sentence of the turn is interrogative by
  wh/aux-inversion structure and none is a declarative tag question.
- Expand query terms through 1-hop WordNet synonym + hypernym/hyponym
  spreading (`_wn_spread`) at weight `0.45 * BM25(q_exp, r)`.
- Context QUD terms: `C(r)` is the preceding two turns' stems with `Q(r)`
  marking an immediately preceding question turn. Context hits
  `h = |q_ctx ∩ C(r)|` (plus expansion-only hits not already direct) are
  scored by BM25 IDF: when `Q(r)` and the turn contains a third-person or
  demonstrative anaphor, add `0.4 * sum_{t in hits} IDF(t)`; otherwise an
  anaphor gives `0.35 * h`, and non-anaphoric context gives
  `0.7 * min(h,4)` after a question or `0.25 * min(h,4)` otherwise.
  `Q(r) + anaphor + direct-overlap` adds `0.4`. A declarative turn immediately
  after a question receives a `+3.0` QUD answer-position prior.
- Category membership bonus applies only when the category word is the
  queried attribute: `category_only` (surviving query terms are all class cues
  and not a do-auxiliary verb predicate, e.g. "plans for the summer" but not
  "What did Caroline research?") keeps the full `+3.0` bonus; non-category
  questions get a small `+0.35` tie-break only when the record also has
  lexical overlap with the query.
- Contrastive exclusion (`besides/other than/apart from/excluding/except`):
  the excluded NP is removed from query tokens and records containing that
  stem are skipped as answers ("painting besides pottery").
- Situation-model triple match (`owner` + relation) and the asked-verb
  head-initial clause predicate bonus (`+2.5`) remain as independent
  structural features.

### 2.3 Possessive entity bridge (M3)
During `add_turn`, extract appositive possessive attributes:
`my <NP>, <ProperName>` -> `entity_attrs[owner][space-normalized NP] = value`
(e.g. `home country -> Sweden`).  When a `where/location` question's best
record contains a possessive `my <NP>` whose key exists in the owner's
`entity_attrs`, return the bound value (the span that was stored) instead of
the unresolved definite description.  This is file-change semantics
(Heim, 1982; Kamp & Reyle, 1993), not a word list: any NP/proper-name pair
is indexed.

### 2.4 Hypothetical preference projection (M4)
`simulate_hypothetical` matches the hypothetical entity to the speaker's
preference records using a **WordNet definition bag** (`_gloss_spread`: synset
definitions plus immediate hypernym definitions) mixed with lexical BM25
(`1.0`), `_wn_spread` (`0.45`) and `_gloss_spread` (`0.35`). For a contrastive
X-or-Y question, each option is scored against the owner's preference clauses
using distinctive option terms and compound WordNet synsets. For a yes/no
question, the best record above the floor is returned as
`Likely no — <span>` only when an attribute class applies and at most one of
at least two specific query terms matches directly or through either spread;
otherwise it returns `Yes — <span>`. No answer is asserted when the best
semantic match is below the floor. This implements constructive episodic
simulation from stored preferences (Schacter & Addis, 2007) with spreading
activation (Collins & Loftus, 1975; Rosch, 1975).

### 2.5 Predicate agreement (M5; Rooth 1992; Levelt 1989)
For a non-copula WH question the lexical predicate is extracted after the
subject/auxiliary (`_question_predicate_words`) and expanded to its
alternative lexical forms (`_predicate_forms`): WordNet verb synsets plus
synonyms/entailments, irregular verb groups (`_IRREG_GROUPS`, e.g.
`see/saw/seen`, `make/made`), and morphological variants through `_word_forms`.
A turn whose content words match any predicate form receives `PRED_BOOST=2.5`;
the match is computed on `_word_forms(q_pred) ∩ _word_forms(record_word)`.
This is question-focus/alternative-set agreement (the queried relation is
evidence even when the answer is lexicalized differently).  It is soft
evidence, never a hard filter.

### 2.6 Answer-type congruence and purpose construction (M6; Hamblin 1973;
Groenendijk & Stokhof 1984; Levelt 1989)
Question-answer congruence constrains the semantic type of the focused
constituent:
- **Person (`who/whom/whose`):** a mid-sentence capitalized proper name
  (`_has_mid_proper_name`) not in participant/owner names and not inside a
  quoted title span gives `TYPE_BOOST=4.0`. Quoted spans are removed before
  the proper-name scan because `"Becoming Nicole"` names a work, not a person.
- **Title-bearing thing (`what/which` + book/film/song/album/...):**
  `_question_expects_title` walks WordNet hypernym closures of the question
  nouns (`_wordnet_is_title`) to the lexicalized title categories
  (`publication.n.01`, `book.n.02`, `literary_composition.n.01`,
  `musical_composition.n.01`, `show.n.03`). Only then does a reply with an
  explicit quoted title span get `TYPE_BOOST=4.0`; a quoted title appearing in
  an unrelated reply to `What did Mel make at the pottery workshop?` no longer
  wins by surface quotation.
- **Purpose:** `_question_asks_purpose` recognizes `used for` and
  `what ... for?` (not past-habitual `used to <verb>`), and
  `_has_purpose_answer` recognizes the purpose construction
  `for <V-ing>` or `to <verb>` (`_has_verb`). A purpose question gives
  `PURPOSE_BOOST=5.0` to such a reply. This binds `What are the new shoes used
  for?` to `These are for running` even when the shoe-introducing turn has
  higher topical BM25.

These are soft type-compatibility priors, never hard filters, so an atypical
answer can still win on evidence.

### 2.7 QUD recurrence and short alternative-question echo (M7; Roberts 2012;
Schegloff & Sacks 1973; Sacks, Schegloff & Jefferson 1974)
Two distinct question-under-discussion effects are scored only for a turn that
immediately follows an interrogative turn (`r.prev_question`):
- **QUD recurrence:** if the preceding question shares content stems with the
  current query, `QUD_REF_BOOST=0.5 * min(|q_ctx ∩ prev_tk|, 5)` is added.
  This rewards the reply to a preceding question that asks the same topical
  question (`Sounds great! What kind of counseling and mental health services
  do you want to persue?` followed by the applicant's answer).
- **Short alternative echo:** if the preceding question is short (`<= 6`
  content stems, a focused alternative question like `For walking or
  running?`) and the reply shares a content stem with its alternatives, add
  `ECHO_BOOST=1.5`. The short/focused threshold avoids rewarding arbitrary
  echo in long narrative turns.

### 2.8 Clause-level answer focus (M8; Rooth 1992; Winocur & Moscovitch 2011)
A stored turn may contain several propositions and an interrogative clause
(`I loved reading "Charlotte's Web"...` plus another clause; mixed
assertion+question turns). `_focus_clause`:
1. splits the chosen turn into clauses (`_split_answer_clauses`);
2. drops interrogative clauses (`_is_interrogative_clause`) from answer
   evidence while preserving declarative tag-question assertions;
3. scores remaining clauses by predicate-form agreement with the question
   (including short verbs such as `go` via unfiltered content words) and by
   IDF-weighted topical overlap with the question;
4. prefers clauses satisfying the queried predicate; if none, returns the
   highest-overlap declarative span;
5. resolves a backward pronoun clause (`Highly recommend it`) to an earlier
   clause in the same turn containing an explicit quoted entity or name.

This prevents replaying attitude/lead-in clauses and prevents a mixed
question's interrogative clause from winning as if it were an assertion.

All numeric weights are free parameters fitted only by the ablation protocol
below; no question-specific strings or answer lookup tables are stored.

### 2.9 Human-brain comparison and the RAVANA gap

Humans answer these prompts with an incremental **situation model** coupled to
episodic memory, not by retrieving a single BM25 turn:

1. **Encoding-retrieval context binding.** Humans bind an item to its
   spatiotemporal, speaker, and discourse context; re-experiencing context
   cues recollection (Tulving & Thomson, 1973; Johnson et al., 1993; Teyler &
   DiScenna, 1986 hippocampal indexing). RAVANA stores a flat turn bag with a
   two-turn stem context; M1/M2 add source guards and a context-cue bridge,
   but there is still no persistent per-turn discourse/episode index and no
   consolidation across days.
2. **Incremental reference and centering.** Humans maintain a ranked
   forward-looking center of entities and resolve pronouns/ellipsis by
   grammatical role, number, and recency (Grosz et al., 1995; Gordon et al.,
   1993; Ariel, 1990). RAVANA's dialogue focus resolver is a regex over one
   utterance and lacks a working-memory center stack; M7 adds an anaphor-aware
   QUD bridge and M8 resolves backward within a turn, but cross-turn entity
   stacks (e.g. `shoes -> these`) remain a gap.
3. **Focus alternatives and answer congruence.** Human listeners represent
   the question's focus alternatives (Rooth, 1992; Roberts, 2012) and expect a
   constituent of the question's answer type (Hamblin, 1973; Levelt, 1989).
   RAVANA retrieves predominantly topically; M5-M7 add lexical predicate
   alternatives, WordNet-grounded answer-type priors, and QUD/echo scoring,
   but do not parse full alternative sets, constituent structure, or prosody.
   The remaining gap is a compositional semantics that can infer the
   question's semantic type for arbitrary predicates and constructions.
4. **Clause packaging and proposition memory.** Humans store propositions
   (who did what to whom, where, when) and retrieve the proposition satisfying
   the question's focus, rather than replaying raw turns (Winocur &
   Moscovitch, 2011; Zwaan & Radvansky, 1998). RAVANA stores raw turns plus a
   light deictic-triple layer; M8 selects the predicate-bearing clause via
   local focus scoring, but does not fully segment every turn into
   propositions or track event participants/relations across turns.
5. **Pattern completion and consolidation.** Hippocampal-cortical replay
   reconstructs a full episode from a partial cue and consolidates schemas
   (Marr, 1971; McClelland et al., 1995; Schacter & Addis, 2007). RAVANA has
   no replay/consolidation loop; multi-hop/compositional LoCoMo misses are
   expected to remain until it adds learned event/schema graphs with
   cross-turn pattern completion.

| LoCoMo failure mode | Human-brain mechanism | Implemented in RAVANA | Remaining gap |
|---|---|---|---|
| Source corruption at ingestion | Encoding-specificity + source monitoring bind the verbatim trace to speaker/context (Tulving & Thomson 1973; Johnson et al. 1993) | M1: `Speaker:` transcript lines are exempt from query-time pronoun rewriting; plural pronouns never collapse to a singular focus | No full source-monitoring record per proposition or echo-tag endorsement |
| QUD-adjacent answer missed | Conversation maintains a question-under-discussion stack; reply inherits topical context (Stalnaker 1978; Roberts 2012; Grosz et al. 1995) | M2/M7: two-turn stem context, IDF-weighted anaphoric context bridge, answer-position prior, QUD recurrence and focused-echo score | No explicit persistent QUD stack or rhetorical relations; topic drift across >2 turns is not tracked |
| Topical distractor beats predicate answer | Listener's focus alternatives privilege the queried relation (Rooth 1992; Levelt 1989) | M5/M8: predicate morphological/WordNet forms and clause-level predicate-agreement focus | No compositional syntax/semantics or prosodic focus; frame matching is lexical-semantic |
| Wrong answer semantic type | Answer congruence constrains constituent type (Hamblin 1973; Groenendijk & Stokhof 1984) | M6: WordNet hypernym title congruence, person proper-name congruence, purpose construction, quoted-title exclusion | No typed parser: role/date/number/causal answer types are still partly heuristic |
| Wrong clause replayed from long turn | Propositions, not raw strings, are encoded under a situation model (Zwaan & Radvansky 1998; Winocur & Moscovitch 2011) | M8: clause splitting, interrogative-clause drop, predicate/topic clause focus, intra-turn backward pronoun resolution | No full proposition/event graph with cross-turn participants, time, causal links |
| Person mentioned ≠ person who did it | Agent/patient role binding in episodic encoding | Owner-scoped records, name removal from content tokens, proper-name type check | Cross-turn co-reference stack and passive/role alternations remain incomplete |
| Multi-hop / preference inference | Hippocampal-cortical pattern completion and schematic integration (Marr 1971; McClelland et al. 1995; Schacter & Addis 2007) | M4: WordNet definition-bag spreading activation + constructive preference projection; set-valued integration across top records | No learned event/schema graph or offline replay/consolidation; broad multi-hop LoCoMo questions remain expected failures |

These gaps are hypotheses to test, not excuses: the falsifiers in §3
require each implemented mechanism to improve exact/F1 on held-out questions
and to be ablated cleanly; unfilled gaps are reported as known failures, not
papered over with per-question rules.

## 3. Falsifiers (pre-registered ablations)

1. **M2 QUD context:** if removing the context weight does not reduce exact/F1
   on the QUD-adjacent subset (questions whose gold-answer turn is immediately
   after a question turn), the QUD term is not doing work and must be dropped.
2. **M2 name/tag/category changes:** each must be ablated separately on
   conv-0; any change that lowers exact or F1 beyond ±1 item is rejected.
3. **M3 possessive bridge:** if no held-out question returns a bridged span
   that matches gold and the bridge fires on <2% of turns, remove it.
4. **M4 semantic preference:** if WordNet definition matching does not beat
   the lexical-only selector on held-out hypothetical questions, or if it
   lowers cat-3 exact, revert it.
5. **M5 predicate agreement:** zeroing `PRED_BOOST` must reduce exact on the
   predicate-agreement subset (questions whose queried relation is expressed
   with a morphological/synonymous form); if it adds losses without gains,
   revert.
6. **M6 answer-type/purpose:** ablating `TYPE_BOOST` must remove the
   who/title gains (`Matt Patterson`, `"Becoming Nicole"`, `"Charlotte's
   Web"`) without recovering equal or more unrelated items; ablating
   `PURPOSE_BOOST` must remove the purpose binding without harming

   past-habitual `used to` questions.
7. **M7 QUD recurrence / short echo:** zeroing `QUD_REF_BOOST` or `ECHO_BOOST`
   must reduce the corresponding subset; the short echo must remain limited
   to focused questions (`<= 6` content stems) and not add long-turn echo
   false positives.
8. **M8 clause focus:** interrogative-clause removal must improve mixed
   question+assertion turns without dropping a declarative tag-question
   answer; predicate-clause selection must not lower exact on multi-clause
   replies.
9. **All mechanisms:** evaluated with `RAVANA_OFFLINE=1`, seeded 42, isolated
   `RAVANA_DATA_DIR`, full conv-0 (`n=154`) and LongMemEval-50; report point
   deltas and Wilson 95% CIs; no claim of significance for overlapping
   intervals.

## 4. References
- Ariel, M. (1990) *Accessing Noun-Phrase Antecedents*. Routledge.
- Chomsky, N. (1981) *Lectures on Government and Binding*. Foris.
- Clark, H. H. (1975) Bridging. In *Syntax and Semantics 6*, 65-89.
- Clark, H. H. & Haviland, S. E. (1977) Comprehension and the given-new
  contract. In Freedle (ed.) *Discourse Production and Comprehension*, 1-40.
  Ablex.
- Collins, A. M. & Loftus, E. F. (1975) A spreading-activation theory of
  semantic processing. *Psychological Review* 82, 407-428.
- Ginzburg, J. (2012) *The Interactive Stance*. Oxford University Press.
- Gordon, P. C., Grosz, B. J. & Gilliom, L. A. (1993) Pronouns, names, and
  the centering of attention in discourse. *Cognitive Science* 17, 311-347.
- Groenendijk, J. & Stokhof, M. (1984) *Studies on the Semantics of Questions
  and the Pragmatics of Answers*. PhD thesis, University of Amsterdam.
- Grosz, B. J., Joshi, A. K. & Weinstein, S. (1995) Centering: a framework
  for modeling the local coherence of discourse. *Computational Linguistics*
  21, 203-225.
- Hamblin, C. L. (1973) Questions in Montague English. *Foundations of
  Language* 10, 41-53.
- Heim, I. (1982) *The Semantics of Definite and Indefinite Noun Phrases*.
  PhD thesis, University of Massachusetts Amherst.
- Hobbs, J. R. (1979) Coherence and coreference. *Cognitive Science* 3, 67-90.
- Huddleston, R. & Pullum, G. K. (2002) *The Cambridge Grammar of the English
  Language*. Cambridge University Press.
- Johnson, M. K., Hashtroudi, S. & Lindsay, D. S. (1993) Source monitoring.
  *Psychological Bulletin* 114, 3-28.
- Kamp, H. & Reyle, U. (1993) *From Discourse to Logic*. Kluwer.
- Levelt, W. J. M. (1989) *Speaking: From Intention to Articulation*. MIT
  Press.
- Mann, W. C. & Thompson, S. A. (1988) Rhetorical Structure Theory: toward a
  functional theory of text organization. *Text* 8, 243-281.
- Marr, D. (1971) Simple memory: a theory for archicortex. *Philosophical
  Transactions of the Royal Society B* 262, 23-81.
- McClelland, J. L., McNaughton, B. L. & O'Reilly, R. C. (1995) Why there are
  complementary learning systems in the hippocampus and neocortex.
  *Psychological Review* 102, 419-457.
- Miller, G. A. (1995) WordNet: a lexical database for English.
  *Communications of the ACM* 38, 39-41.
- Prince, E. F. (1981) On the inferencing of indefinite-this NPs. In *Radical
  Pragmatics*, 224-255.
- Roberts, C. (2012) Information structure in discourse: towards an
  integrated formal theory of pragmatics. *Semantics and Pragmatics* 5, 1-69.
- Rooth, M. (1992) A theory of focus interpretation. *Natural Language
  Semantics* 1, 75-116.
- Rosch, E. (1975) Cognitive representations of semantic categories.
  *Journal of Experimental Psychology: General* 104, 192-233.
- Sacks, H., Schegloff, E. A. & Jefferson, G. (1974) A simplest systematics
  for the organization of turn-taking for conversation. *Language* 50,
  696-735.
- Schacter, D. L. & Addis, D. R. (2007) The cognitive neuroscience of
  constructive memory: remembering the past and imagining the future.
  *Nature Reviews Neuroscience* 8, 657-661.
- Schegloff, E. A. & Sacks, H. (1973) Opening up closings. *Semiotica* 8,
  289-327.
- Stalnaker, R. (1978) Assertion. *Syntax and Semantics* 9, 315-332.
- Teyler, T. J. & DiScenna, P. (1986) The hippocampal memory indexing theory.
  *Behavioral Neuroscience* 100, 147-154.
- Tulving, E. & Thomson, D. M. (1973) Encoding specificity and retrieval
  processes in episodic memory. *Psychological Review* 80, 352-373.
- Winocur, G. & Moscovitch, M. (2011) Memory transformation and systems
  consolidation. *Journal of the International Neuropsychological Society*
  17, 766-780.
- Zwaan, R. A. & Radvansky, G. A. (1998) Situation models in language
  comprehension and memory. *Psychological Bulletin* 123, 162-185.
