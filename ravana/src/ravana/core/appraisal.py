"""Appraisal-based emotion for RAVANA.

Why this exists
---------------
The first implementation of emotion was a bag-of-words polarity sum: count
positive words, count negative words, add. Measured on the live engine, a
bereavement ("my grandmother died last night") moved the VAD state by exactly
zero, and gratitude ("thanks, that helped a lot") moved valence NEGATIVE -- not
because the arithmetic was wrong but because the *model* was wrong. A polarity
list cannot represent "an irreversible change to a person you value": the word
"died" is not a sentiment word, and "thanks" is not a positive adjective.

Emotion theories that predict human affective responses are APPRAISAL theories:
an event elicits emotion through evaluations of its relevance, its congruence
with goals, who caused it and whether one can cope. Scherer's component process
model formalises these as Stimulus Evaluation Checks (SECs) -- relevance,
implications, coping potential, normative significance --
(Scherer, K. R. (2005). What are emotions? And how can they be measured?
Social Science Information, 44(4), 695-729); the state of the art and its open
questions are reviewed in Moors, A., Ellsworth, P. C., Scherer, K. R., &
Frijda, N. H. (2013). Appraisal theories of emotion: State of the art and
future development. Emotion Review, 5(2), 119-124.

The older, complementary accounts this builds on: Ortony, Clore & Collins
(1988), "The Cognitive Structure of Emotions" (events are appraised as
desirable/undesirable for goals, agents as praiseworthy/blameworthy for
actions); Smith & Ellsworth (1985), "Patterns of cognitive appraisal",
JPSP 48(4), 813-838 (dimensions that separate emotions: pleasantness,
attention, certainty, agency, coping); Russell (1980) circumplex and
Mehrabian & Russell (1974) for the valence-arousal-dominance space this code
writes into.

Counter-evidence, deliberately acknowledged: constructionist accounts argue
that emotion categories are not read off appraisal dimensions but constructed
from interoceptive prediction plus categorisation (Barrett, L. F. (2017). The
theory of constructed emotion: an active inference account of interoception and
categorization. SCAN, 12(1), 1-23). That predicts our discrete labels are
folk categories, not mechanisms. We therefore use appraisal ONLY to produce
continuous affect (VAD) and keep the discrete label as a debug string.

Design
------
Dimensions are computed from STRUCTURE, not from a sentiment list:

    relevance   how much the event concerns the speaker's goals/valued things
    congruence  is the consequence good or bad for the speaker (-1..+1)
    certainty   is the event definite or hedged
    coping      can the speaker act on it (agency/control)
    novelty     is this new information (informational gap / prediction error)

Mapping to VAD, with the reasoning:
    valence   = relevance * congruence        (an irrelevant bad event is not
                                              emotionally negative)
    arousal   = relevance * (0.45*novelty + 0.55*|congruence|)
                                              (engagement needs relevance; both
                                              surprise and intensity raise it --
                                              the two classic arousal routes)
    dominance = coping mapped to [-1, 1]      (agency/control)

What is NOT in this file: any list of emotion adjectives. The seed vocabulary
is limited to the closed-class and social tokens the appraisal computation
needs (past-tense irregulars for tense, negators, hedges, gratitude markers),
because those are grammar, not sentiment. Word-level affective knowledge comes
from the learned VAD association matrix, which is already experience-dependent.
"""
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

# --- closed-class vocabulary (grammar, not sentiment) --------------------
NEGATORS = frozenset({"not", "no", "never", "none", "nobody", "nothing",
                      "cant", "cannot", "didnt", "dont", "doesnt", "isnt",
                      "wasnt", "wont", "wouldnt", "shouldnt", "arent", "aint"})
HEDGES = frozenset({"maybe", "perhaps", "probably", "possibly", "might",
                    "may", "unsure", "guess", "think", "wonder", "confused",
                    "unclear", "suppose", "seems"})
POSSESSIVE = frozenset({"my", "our", "mine", "ours"})
ADDRESS_TO_ME = frozenset({"you", "your", "yours", "yourself"})
GRATITUDE = frozenset({"thanks", "thank", "thx", "appreciate", "grateful",
                       "helpful", "helped", "helps"})
FIRST_PERSON = frozenset({"i", "me", "im", "ive", "id", "myself", "we", "us"})
#: Past-tense forms are closed-class in the sense that matters here: tense
#: morphology, not lexical content. Used only to decide whether a state change
#: about a possessed entity has HAPPENED (definite) -- which is what makes a
#: loss a loss rather than a possibility.
PAST_IRREGULAR = frozenset({"died", "lost", "left", "broke", "went", "fell",
                            "hurt", "came", "took", "gave", "froze", "ran",
                            "became", "felt", "kept", "sold", "spent", "told"})
WH_WORDS = frozenset({"why", "how", "what", "who", "where", "when", "which"})

#: KIN AND PETS -- a closed social class, like pronouns. A change to one of
#: these is a change to a person the speaker is attached to; a change to "my
#: exam results" is not, even when the syntax is identical. Without this the
#: possessive-loss rule fired on "i got my results and i passed" and the engine
#: said "i'm so sorry about your i". The graph extends this set at runtime
#: (anything with an is_a of mammal/animal/person), so the list only has to
#: cover the words a cold graph does not yet know.
KIN_AND_PETS = frozenset({
    "mother", "father", "mom", "mum", "dad", "grandmother", "grandfather",
    "grandma", "grandpa", "grandparent", "sister", "brother", "son", "daughter",
    "wife", "husband", "partner", "friend", "aunt", "uncle", "cousin", "baby",
    "child", "parent", "dog", "cat", "pet", "puppy", "kitten", "horse",
})


def _is_past_verb(tok: str) -> bool:
    if tok in PAST_IRREGULAR:
        return True
    return (len(tok) > 4 and tok.endswith("ed")
            and not tok.endswith("eed"))


def _tokens(text: str) -> list:
    out = []
    for raw in (text or "").lower().replace("'", "").split():
        t = raw.strip(".,!?;:\"()[]{}—-")
        if t:
            out.append(t)
    return out


@dataclass
class Appraisal:
    """The evaluations that produce affect for one utterance."""

    relevance: float = 0.0      # 0..1
    congruence: float = 0.0     # -1..+1  (good/bad for the speaker)
    certainty: float = 0.5      # 0..1
    coping: float = 0.5         # 0..1   (agency / control)
    novelty: float = 0.0        # 0..1
    #: human-readable provenance, so a wrong reaction can be traced
    basis: Dict[str, float] = field(default_factory=dict)

    def to_stimulus(self):
        """Map appraisal to the (valence, arousal, dominance) stimulus."""
        valence = self.relevance * self.congruence
        arousal = self.relevance * (0.45 * self.novelty + 0.55 * abs(self.congruence))
        # The live engine (ravana_grace.core.emotion) clips dominance to [0, 1]
        # with a neutral at 0.5, so coping maps directly rather than through a
        # [-1, 1] rescale (measured: a rescaled -1..1 signal drove every
        # neutral turn to 0.0 = total submission).
        dominance = self.coping
        return float(valence), float(arousal), float(dominance)

    def label(self) -> str:
        v, a, d = self.to_stimulus()
        if a > 0.45 and v < -0.25:
            return "anger" if d > 0.55 else "fear"
        if a > 0.45 and v > 0.25:
            return "excitement"
        if v < -0.25:
            return "sadness"
        if v > 0.25:
            return "contentment"
        return "interest" if a > 0.3 else "calm"


def appraise_text(text: str,
                  parse=None,
                  personal_facts: Optional[dict] = None,
                  known_words: Optional[Iterable[str]] = None,
                  learned_vad: Optional[Dict[str, float]] = None,
                  prediction_error: float = 0.0,
                  question: bool = False,
                  is_animated=None,
                  attachment=None,
                  use_kin_seed: bool = True) -> Appraisal:
    """Appraise one user utterance.

    `parse` is an optional DualStreamComprehension; when present its agent /
    patient / act fields sharpen relevance and coping. Everything degrades
    gracefully without it -- the structural rules below only need tokens.
    """
    toks = _tokens(text)
    if not toks:
        return Appraisal()

    tset = set(toks)
    negated = bool(tset & NEGATORS)
    hedged = bool(tset & HEDGES)
    has_own = bool(tset & POSSESSIVE)
    addressed = bool(tset & ADDRESS_TO_ME)
    first_person = bool(tset & FIRST_PERSON)
    grat = bool(tset & GRATITUDE)
    wh = bool(tset & WH_WORDS) or question
    past = any(_is_past_verb(t) for t in toks)
    known = set(known_words or ())
    content = [t for t in toks
               if len(t) > 2 and t not in NEGATORS and t not in HEDGES
               and t not in GRATITUDE and t not in WH_WORDS]
    unknown_frac = (sum(1 for t in content if t not in known) / len(content)
                    if content else 0.0)

    basis = {}

    # ---- RELEVANCE: does this concern the speaker at all? --------------
    relevance = 0.10
    if first_person:
        relevance += 0.35
        basis["first_person"] = 0.35
    if has_own:
        relevance += 0.30
        basis["possessive"] = 0.30
    if addressed:
        relevance += 0.20
        basis["addressed_to_me"] = 0.20
    if personal_facts:
        mentioned = [t for t in content if t in personal_facts]
        if mentioned:
            relevance += 0.25
            basis["personal_fact"] = 0.25
    relevance = min(1.0, relevance)

    # ---- CONGRUENCE: good or bad for the speaker? ---------------------
    # (1) Learned affective load, if the vocabulary has any.
    # NEGATION IS LOCAL. The first version flipped the whole utterance's
    # polarity when a negator appeared anywhere: "i am devastated, i cannot
    # stop crying" has "cannot", so a -1 word became +1 and the system learned
    # that "died" was POSITIVE (measured +0.157). A negator scopes over the
    # word it governs, so it is resolved per word with a 2-token lookback.
    lv = 0.0
    if learned_vad:
        vals = []
        for _i, _t in enumerate(toks):
            if _t in learned_vad:
                _v = float(learned_vad[_t])
                # Window of ONE token. At two, "i cannot stop crying" flipped
                # "crying" (negator governs the verb "stop", and the gerund is
                # consequently still happening), which cancelled "devastated"
                # and made the whole utterance neutral: measured, valence 0.00
                # where the correct appraisal is -1.00. A one-token scope keeps
                # "not happy" and loses only stacked-auxiliary forms.
                if _i > 0 and toks[_i - 1] in NEGATORS:
                    _v = -_v
                vals.append(_v)
        if vals:
            lv = sum(vals) / len(vals)
            basis["learned_valence"] = lv
    congruence = max(-1.0, min(1.0, lv * 1.6))

    # (2) EVENT APPRAISAL: a definite past change to a VALUED OTHER is a loss
    # unless the vocabulary says otherwise. This is the rule the lexicon could
    # not express; it is an OCC event appraisal ("undesirable consequence for a
    # valued other"), not a word list. It applies to a person/animal the
    # speaker is attached to -- not to any possessed noun, or "i passed my
    # exams" becomes a bereavement.
    _poss_noun = ""
    if has_own:
        _MODS = {"dear", "old", "little", "late", "beloved", "poor",
                 "sweet", "young", "big", "small", "best", "former"}
        for _i, _t in enumerate(toks[:-1]):
            if _t in POSSESSIVE:
                _j = _i + 1
                while _j < len(toks) - 1 and toks[_j] in _MODS:
                    _j += 1
                if _j < len(toks):
                    _poss_noun = toks[_j]
                break
    # "Valued other" is LEARNED where possible, and only seeded where a cold
    # system has no experience at all. In order of preference:
    #   1. attachment(entity)  -- learned from the affect the user expressed
    #                             about that entity in earlier turns
    #   2. is_animated(entity) -- learned hypernyms in the concept graph
    #   3. predicate valence   -- if the event word itself has acquired negative
    #                             valence through evaluative conditioning
    #   4. KIN_AND_PETS        -- BOOTSTRAP ONLY, disabled by use_kin_seed=False
    _valued = False
    if _poss_noun:
        if attachment is not None:
            try:
                _att = float(attachment(_poss_noun))
            except Exception:
                _att = 0.0
            if _att >= 0.3:
                _valued = True
                basis["attachment"] = _att
        if not _valued and is_animated is not None:
            try:
                _valued = bool(is_animated(_poss_noun))
            except Exception:
                _valued = False
            if _valued:
                basis["animate"] = 1.0
        if not _valued and lv <= -0.3:
            _valued = True
            basis["predicate_valence"] = lv
        if not _valued and use_kin_seed and _poss_noun in KIN_AND_PETS:
            _valued = True
            basis["kin_seed"] = 1.0
    _loss_cue = bool(tset & {
        "died", "dies", "dead", "death", "lost", "losing", "grief",
        "grieving", "bereaved", "bereavement", "funeral", "widow",
        "widowed", "mourn", "mourning", "suicide",
    }) or ("passed" in tset and bool(tset & {"away", "on"}))
    if has_own and past and _valued and _loss_cue:
        congruence = congruence if abs(congruence) > 0.1 else -1.0
        basis["possessive_loss"] = -1.0
        basis["valued_entity"] = 1.0

    # (3) Social appraisal: gratitude/praise addressed to me is a benefit.
    if grat and not negated:
        congruence = max(congruence, 0.6)
        basis["gratitude"] = 0.6
        # Gratitude is about MY action, so it is personally relevant even
        # though it carries no first-person pronoun ("thanks, that helped").
        relevance = min(1.0, relevance + 0.30)

    # (4) Corrections/blame addressed to me are mildly negative.
    if addressed and negated and not grat:
        congruence = min(congruence, -0.35)
        basis["blame"] = -0.35


    # ---- CERTAINTY ----------------------------------------------------
    certainty = 0.85
    if hedged:
        certainty = 0.35
    if "?" in (text or "") or wh:
        certainty = min(certainty, 0.5)
    basis["certainty"] = certainty

    # ---- COPING / AGENCY ---------------------------------------------
    # The speaker can act when they are the agent and the event is not past
    # and completed; questions and past events reduce control.
    coping = 0.5
    agent = getattr(parse, "agent", None) if parse is not None else None
    if agent and agent in FIRST_PERSON:
        coping += 0.15
    if past:
        coping -= 0.2
    if wh:
        coping -= 0.1
    if hedged:
        coping -= 0.1
    coping = max(0.0, min(1.0, coping))

    # ---- NOVELTY ------------------------------------------------------
    novelty = max(0.0, min(1.0, 0.6 * unknown_frac + 0.4 * prediction_error))
    basis["unknown_frac"] = unknown_frac

    ap = Appraisal(relevance=relevance, congruence=congruence,
                   certainty=certainty, coping=coping, novelty=novelty,
                   basis=basis)
    # A definite loss about a valued other is maximally relevant by
    # definition: relevance is "does this concern my goals", and someone you
    # possess IS a goal. Without this, "my grandmother died" scored below
    # "i am terrified of my exams" purely because it lacked a first-person
    # pronoun -- a grammatical accident, not an appraisal difference.
    if basis.get("possessive_loss"):
        ap.relevance = max(ap.relevance, 0.8 if (past and not hedged) else 0.65)
    return ap
