"""Speech planning and surface composition for social acts.

Why this module exists
======================
The social composers in ``response_gen.py`` returned whole authored sentences
picked with ``random.choice`` from per-mood pools. That is *retrieval of a
sentence*, not production: nothing in the system could ever change the wording
through experience, and the same state could produce a different sentence on
every call for no communicative reason.

Humans do not store "i am doing wonderful" as a reply. They (a) appraise the
situation, (b) choose a small set of semantic MOVES (greet, state, reciprocate,
acknowledge, invite, empathize, close), and (c) realize those moves with the
grammar of the language, where the content words come from the current state.
This module implements exactly that split:

    affect + relationship + referent  ->  Plan (ordered Moves)
    Plan + surface constructions      ->  utterance

Two design rules, both load-bearing:

1. **Content comes from state, never from a pool of sentences.** State words
   (mood, warmth, referent, information gap) are selected by the live VAD /
   relationship / curiosity state. A change in state changes the words.
2. **Surface forms are grammatical constructions with slots, and selection is
   deterministic** from the utterance's own state. There is no dice roll.

The remaining surface vocabulary (greeting words, question forms, warmth
markers) is *closed-class functional language*, the same category as the
auxiliary list in ``comprehension.py``: finite, grammatical, and not a claim
about the world. World knowledge is never stored here.

Neuroscience / linguistics grounding
------------------------------------
- Levelt (1989, 1999): speaking is macroplanning (what to say) -> microplanning
  (propositional shape) -> grammatical encoding -> phonological encoding. The
  plan precedes words; this module makes that ordering explicit.
- Searle (1969) / Austin (1962): a greeting, an acknowledgement, an expression
  of thanks and a farewell are distinct illocutionary acts with different
  felicity conditions; they are not interchangeable "social replies".
- Scherer (2001, 2005) Component Process Model: an emotion is a synchronized
  appraisal (relevance, implication, coping potential, norm compatibility);
  its expression follows from that appraisal, not from a lookup.
- Brown & Levinson (1987): warmth/positive politeness scales with relational
  closeness, which is why the close marker is chosen from relationship depth
  rather than from a random pool.
- Clark & Brennan (1991): grounding moves (acknowledgements, backchannels)
  exist to keep mutual understanding updated -- so an acknowledgement move is
  followed by an invitation to continue only when the conversation is open.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class Affect:
    """Live affective state (VAD).  Defaults are the neutral mid-point."""
    valence: float = 0.5
    arousal: float = 0.3
    dominance: float = 0.5


@dataclass(frozen=True)
class Appraisal:
    """The four-component appraisal of an event (Scherer's CPM).

    All fields are computed from signals the engine already has; none is
    authored prose.  ``agency`` says whose event it is, which decides whether a
    reciprocal disclosure is even polite.
    """
    relevance: float = 0.5      # novelty x goal-relevance x pleasantness
    implication: float = 0.0    # goal conduciveness (signed): the event's valence
    coping: float = 0.5         # control + power + adjustment
    normative: float = 0.0      # norm compatibility (safety valence)
    certainty: float = 0.6      # confidence in the reading (FOK)
    agency: str = "self"        # self | other | circumstance


@dataclass
class Move:
    """One semantic move in a response plan.

    ``kind`` is the illocutionary shape; ``target`` is the referent the move is
    about (empty when the move is purely relational); ``intensity`` carries the
    graded appraisal dimension (0..1) the realization scales with.
    """
    kind: str
    target: str = ""
    intensity: float = 0.5
    #: Sign of the appraisal the move is about: -1 negative event, +1 positive,
    #: 0 neutral.  Content polarity comes from THIS, never from RAVANA's mood
    #: (a low mood must not turn a user's good news into "that sounds hard").
    sign: int = 0

    def __repr__(self) -> str:  # keeps trace output readable
        return f"Move({self.kind!r}, {self.target!r}, {self.intensity:.2f}, {self.sign:+d})"


@dataclass
class Plan:
    """Ordered moves plus the appraisal context that produced them."""
    act: str
    moves: List[Move] = field(default_factory=list)
    affect: Affect = field(default_factory=Affect)
    relationship: float = 0.0

    def kinds(self) -> List[str]:
        return [m.kind for m in self.moves]


# ---------------------------------------------------------------------------
# Word selection: state -> content word
# ---------------------------------------------------------------------------

# Mood words keyed by (valence band, arousal band).  These are single lexical
# items, not sentences: the sentence is built around them.
_MOOD_WORDS: Dict[str, List[str]] = {
    "high_high": ["great", "energised", "bright"],
    "high_mid": ["good", "well", "calm"],
    "high_low": ["good", "settled", "easy"],
    "mid_high": ["engaged", "curious", "alert"],
    "mid_mid": ["fine", "steady", "here"],
    "mid_low": ["fine", "steady", "quiet"],
    "low_high": ["wound up", "unsettled", "restless"],
    "low_mid": ["a bit low", "quiet", "off"],
    "low_low": ["quiet", "low", "tired"],
}

_INTENSIFIERS = {"strong": "really ", "mild": "", "soft": "a little "}


def _band(value: float, mid: float = 0.5, spread: float = 0.12) -> str:
    if value > mid + spread:
        return "high"
    if value < mid - spread:
        return "low"
    return "mid"


def mood_word(affect: Affect, variant: int = 0) -> str:
    """Pick a mood adjective from the live VAD state (deterministic per state)."""
    key = f"{_band(affect.valence)}_{_band(affect.arousal)}"
    pool = _MOOD_WORDS.get(key) or _MOOD_WORDS["mid_low"]
    return pool[variant % len(pool)]


def intensity_marker(affect: Affect) -> str:
    """Distance from neutral -> how strongly the state is expressed."""
    distance = abs(affect.valence - 0.5) + abs(affect.arousal - 0.5)
    if distance > 0.55:
        return _INTENSIFIERS["strong"]
    if distance < 0.15:
        return _INTENSIFIERS["soft"]
    return _INTENSIFIERS["mild"]


def warmth_marker(relationship: float, affect: Affect) -> str:
    """Positive-politeness marker scaled by relational closeness (B&L 1987)."""
    if relationship > 0.6:
        return "take care of yourself"
    if relationship > 0.3:
        return "take care"
    return "see you around"


_AFFECT_WORDS = {
    "negative": {False: ["hard", "rough", "a lot"], True: ["really hard", "a real weight"]},
    "positive": {False: ["good to hear", "nice"], True: ["really good to hear", "great to hear"]},
}


def _intensity_affect_word(intensity: float, positive: bool) -> str:
    """Select an affect adjective from the appraised intensity (not a pool).

    One lexical item per band; the band comes from the appraisal weight, so a
    change in state changes the word rather than drawing another sentence.
    """
    band = intensity >= 0.5
    key = "positive" if positive else "negative"
    return _AFFECT_WORDS[key][band][0]


def ack_word(affect: Affect, variant: int = 0) -> str:
    words = (["of course", "anytime", "you're welcome", "no problem"]
             if affect.valence >= 0.5 else
             ["anytime", "you're welcome", "no problem"])
    return words[variant % len(words)]


# Ignorance realization: graded lexical inventories (WORDS / short phrases,
# never whole sentences).  Each clause is ASSEMBLED from three independently
# chosen slots -- a discourse opener, an epistemic stance, and a temporal tail.
# The *band* of each slot is a function of a different state dimension (gap
# strength / affective distance / arousal-relationship); the surface variant
# inside a band is a deterministic hash of the utterance seed, rotated across
# turns by the engine's recency window.  Because the slots recombine, novel
# combinations are production, not recall of a pre-authored sentence.  No
# world content enters any slot, so nothing can be confabulated.
_IGNORANCE_STANCE: Dict[str, Sequence[str]] = {
    "strong": ("i don't have a solid grasp on", "i don't have a firm handle on"),
    "mid": ("i don't really have a handle on", "i'm honestly not sure about"),
    "weak": ("i'm not sure about", "not totally sure about"),
}
_IGNORANCE_OPENER: Dict[str, Sequence[str]] = {
    "high": ("honestly,", "to be straight with you,"),
    "mid": ("well,", ""),
    "low": ("", "hmm,"),
}
_IGNORANCE_TAIL: Dict[str, Sequence[str]] = {
    "high": ("right now", "at the moment"),
    "mid": ("yet", "so far"),
    "low": ("",),
}


def _pick_variant(seq: Sequence[str], seed: str, salt: str) -> str:
    """Deterministic index into a graded word inventory (no RNG).

    Salted with a real hash so each slot varies INDEPENDENTLY with the seed.
    A plain character-sum made adjacent seeds shift every slot in lockstep,
    collapsing the combinations back down to the size of one slot.
    """
    import hashlib
    h = hashlib.sha256(f"{seed}{salt}".encode("utf-8")).digest()
    return seq[int.from_bytes(h[:4], "big") % len(seq)]


def compose_ignorance(referent: str, affect: Affect, relationship: float,
                      intensity: float, seed: str = "") -> str:
    """Compose an honest 'i don't know X' clause from graded state features.

    ``intensity`` is the strength of the knowledge gap (1 = total unknown); the
    caller derives it from real support/FOK, never from a topic flag.  Same
    state -> same utterance; a change in any driving dimension changes the
    wording.  Only closed-class epistemic operators + the referent are used, so
    the clause is a statement about the system's own access, never a claim about
    the world.
    """
    x = (referent or "").strip() or "that"
    if len(x.split()) > 2:
        x = "that"          # never echo a whole clause back at the user
    if intensity >= 0.75:
        sband = "strong"
    elif intensity >= 0.4:
        sband = "mid"
    else:
        sband = "weak"
    stance = _pick_variant(_IGNORANCE_STANCE[sband], seed, "|s")
    dist = abs(affect.valence - 0.5) + abs(affect.arousal - 0.5)
    if dist > 0.5:
        oband = "high"
    elif dist < 0.15:
        oband = "low"
    else:
        oband = "mid"
    opener = _pick_variant(_IGNORANCE_OPENER[oband], seed, "|o")
    if affect.arousal > 0.6:
        tband = "high"
    elif relationship > 0.5 or affect.valence < 0.4:
        tband = "mid"
    else:
        tband = "low"
    tail = _pick_variant(_IGNORANCE_TAIL[tband], seed, "|t")
    head = (opener + " ") if opener else ""
    end = (" " + tail) if tail else ""
    return f"{head}{stance} {x}{end}"


# ---------------------------------------------------------------------------
# Planner: appraisal + speech act -> moves
# ---------------------------------------------------------------------------

class SpeechPlanner:
    """Turn (speech act, referent, affect, relationship, information gap) into moves.

    The planner has no sentences in it.  It decides *what* to do, in order, and
    which referent each move bears on; the composer decides how to say it.
    """

    #: Thresholds from the appraisal spec.  They gate WHICH move exists, never
    #: the wording; the wording comes from the state.
    THETA_IMPLICATION = 0.2
    THETA_STRONG = 0.5

    def plan(self, act: str, referent: str = "", affect: Optional[Affect] = None,
             relationship: float = 0.0, information_gap: str = "",
             open_conversation: bool = True,
             appraisal: Optional[Appraisal] = None,
             has_history: bool = False,
             gap_strength: float = 1.0,
             user_text: str = "") -> Plan:
        affect = affect or Affect()
        referent = (referent or "").strip()
        # THE USER'S OWN WORD, NOT A CANONICAL ONE. Measured: "losing the hive to
        # foulbrood last year broke me for months" produced "feeling hurting is a
        # lot" -- the referent had been canonicalised to a feeling word the user
        # never used. Naming their word is the acknowledgement (Heritage 1984);
        # naming a different one is putting words in their mouth. When the referent
        # is not verbatim in their turn, the move falls back to the intensity word
        # ("that sounds hard"), which is still a receipt.
        _own = referent.lower()
        if user_text and _own and _own not in user_text.lower():
            referent = ""
        plan = Plan(act=act, affect=affect, relationship=relationship)

        if act == "greeting":
            plan.moves.append(Move("greet", intensity=affect.arousal))
            if referent:
                plan.moves.append(Move("reference", target=referent, intensity=0.5))
            plan.moves.append(Move("invite", target=information_gap, intensity=affect.valence))

        elif act == "wellbeing":
            plan.moves.append(Move("state", intensity=abs(affect.valence - 0.5) * 2))
            plan.moves.append(Move("reciprocate", intensity=relationship))

        elif act == "gratitude":
            plan.moves.append(Move("ack", intensity=affect.valence))
            if open_conversation:
                plan.moves.append(Move("invite", target=information_gap,
                                       intensity=affect.valence))

        elif act == "decline":
            # Unable to answer: honesty is its own illocutionary act. The moves
            # are (1) acknowledge the gap about the REFERENT, (2) turn the floor
            # back only if the conversation is open. Nothing about the world is
            # asserted, so nothing can be confabulated.
            plan.moves.append(Move("acknowledge_ignorance", target=referent,
                                   intensity=max(0.0, min(1.0, gap_strength))))
            if open_conversation:
                plan.moves.append(Move("ask_information", target=referent))

        elif act == "verify":
            # A claim was offered for confirmation. The honest moves are to
            # report the epistemic status of the CLAIM (not of its subject) and
            # to offer the action that would settle it.
            plan.moves.append(Move("acknowledge_claim", target=referent,
                                   intensity=0.5))
            plan.moves.append(Move("offer_lookup", target=referent, intensity=0.5))

        elif act == "farewell":
            plan.moves.append(Move("farewell", intensity=affect.valence))
            plan.moves.append(Move("warmth", intensity=relationship))

        elif act == "affect":
            # The user disclosed an affective state.  The APPRAISAL decides the
            # move inventory (validate / celebrate / ask), and the VAD only sets
            # how strongly it is marked -- that split is what makes the reply
            # contentful rather than a mood-shaped formula.
            a = appraisal or Appraisal(implication=(affect.valence - 0.5) * 2,
                                       relevance=abs(affect.valence - 0.5) * 2)
            weight = min(1.0, abs(a.implication))
            _sign = 1 if a.implication > 0 else (-1 if a.implication < 0 else 0)
            plan.moves.append(Move("acknowledge_event", target=referent,
                                   intensity=weight, sign=_sign))
            if a.implication <= -self.THETA_IMPLICATION:
                # History is a discourse move: acknowledge, note that it has
                # come up before, take a stance, then ask only if a gap exists.
                # Another's negative event: acknowledge, then take a stance
                # toward it.  A question is admitted ONLY when a gap is named
                # (invariant: no INFO_NEED without a named slot) -- asking a
                # bereaved person "what happened" is an imposition.
                plan.moves.append(Move("validate", target=referent,
                                       intensity=weight, sign=-1))
                if has_history:
                    plan.moves.append(Move("recall_reference", intensity=0.5,
                                           sign=-1))
                if information_gap:
                    plan.moves.append(Move("ask_detail", target=information_gap,
                                           intensity=weight))
            elif a.implication >= self.THETA_IMPLICATION:
                plan.moves.append(Move("celebrate", target=referent,
                                       intensity=weight, sign=1))
                if information_gap:
                    plan.moves.append(Move("ask_detail", target=information_gap,
                                           intensity=weight * 0.8))
            else:
                # Neutral or unreadable affect: ask for the cause, which is the
                # honest move when the state is named but the event is not.
                plan.moves.append(Move("ask_detail", target=referent or "cause",
                                       intensity=0.4))

        else:
            plan.moves.append(Move("ack", intensity=0.5))

        return plan


# ---------------------------------------------------------------------------
# Composer: plan -> utterance
# ---------------------------------------------------------------------------

class SurfaceComposer:
    """Realize a Plan as one utterance.

    Every method is a *construction*: a grammatical frame with slots.  Slot
    fills come from the plan (state) and from ``lexicon`` (closed-class
    function words).  Variant selection is deterministic in the state, so the
    same state always produces the same utterance, and a state change produces
    different wording.
    """

    GREETING_WORDS: Sequence[str] = ("hello", "hi", "hey")
    #: Invitations differ by whether the system has a concrete open question.
    INVITE_PLAIN: Sequence[str] = (
        "what's on your mind?",
        "what would you like to talk about?",
        "what are you thinking about?",
    )
    INVITE_TOPIC = "what's on your mind about {topic}?"
    INVITE_GAP = "i've been curious about {topic} — want to go there?"

    def __init__(self, lexicon=None) -> None:
        self.lexicon = lexicon

    @staticmethod
    def _variant(text: str, n: int) -> int:
        """Deterministic index from the utterance's own text (no RNG)."""
        return (sum(ord(c) for c in text) if text else 0) % max(n, 1)

    def realize(self, plan: Plan, seed: str = "") -> str:
        parts: List[str] = []
        _prev_target = ""
        for move in plan.moves:
            # Coreference: a move that refers back to the immediately preceding
            # referent uses a pronoun. Repeating the full NP in two adjacent
            # clauses ("…about X. what's your take on X?") is what a text
            # generator does, not what a speaker does.
            if (move.kind in ("ask_information", "ask_detail")
                    and _prev_target and move.target == _prev_target):
                move = Move(move.kind, target="it", intensity=move.intensity,
                            sign=move.sign)
            phrase = self.realize_move(move, plan, seed)
            if move.target and move.target != "it":
                _prev_target = move.target
            if phrase:
                parts.append(phrase)
        return self._join(parts)

    @staticmethod
    def _join(parts: List[str]) -> str:
        """Join clauses with correct sentence punctuation, never '..' or ', .'."""
        out: List[str] = []
        for p in parts:
            p = p.strip().rstrip(" .,!;:-")
            if not p:
                continue
            out.append(p)
        if not out:
            return ""
        text = out[0]
        for nxt in out[1:]:
            text += (" " if text.endswith(("?", "!")) else ". ") + nxt
        # A question mark on a non-final clause keeps its own punctuation.
        return text.rstrip(".") + "." if not text.endswith(("?", "!", ".")) else text

    def realize_move(self, move: Move, plan: Plan, seed: str = "") -> str:
        kind = move.kind

        if kind == "greet":
            word = self.GREETING_WORDS[self._variant(seed or "greet", len(self.GREETING_WORDS))]
            return f"{word}!" if move.intensity > 0.45 else f"{word}."

        if kind == "reference":
            # NEVER REFER BACK TO A NON-CONCEPT. Topic continuity tracked graph
            # nodes, and junk nodes ('next', 'outside', 'parts') exist from before
            # node creation was gated. Saying "we were on next" is worse than
            # saying nothing, so the reference move degrades to silence here.
            try:
                from ravana.language.comprehension import _ADVERBIALS
            except Exception:
                _ADVERBIALS = frozenset()
            _tgt = (move.target or "").strip().lower()
            if not _tgt or _tgt in _ADVERBIALS or len(_tgt) < 3:
                return ""
            return f"we were on {move.target}"

        if kind == "state":
            adjective = mood_word(plan.affect, self._variant(seed or "state", 3))
            return f"i'm {intensity_marker(plan.affect)}{adjective}"

        if kind == "reciprocate":
            if move.intensity > 0.5:
                return "how are you doing?"
            return "how about you?"

        if kind == "ack":
            return ack_word(plan.affect, self._variant(seed or "ack", 4))

        if kind == "invite":
            if move.target:
                # A concrete information gap outranks a generic open question.
                return self.INVITE_GAP.format(topic=move.target)
            pool = self.INVITE_PLAIN
            return pool[self._variant(seed or "invite", len(pool))]

        if kind == "farewell":
            if move.intensity > 0.6:
                return "goodbye"
            return "bye"

        if kind == "warmth":
            return warmth_marker(plan.relationship, plan.affect)

        if kind == "validate":
            if move.target:
                # Name the user's OWN felt word instead of judging it: the word
                # they chose is the ground truth, and repeating it back is what
                # acknowledgement does (Heritage 1984).
                # ONE EMPATHY CLAUSE, NOT TWO. Measured: "i'm anxious about the
                # exam" got "i hear you. feeling anxious is a lot — that sounds
                # really hard. what's behind it?" -- the ack, then a validate move
                # that itself contained a receipt ("that sounds really hard") on
                # top of the named feeling. Naming the user's own word is the
                # acknowledgement (Heritage 1984); the generic tail repeated it.
                return f"feeling {move.target} is a lot"
            word = _intensity_affect_word(move.intensity, positive=(move.sign > 0))
            return f"that sounds {word}"

        if kind == "celebrate":
            if move.target:
                return f"glad you're feeling {move.target}"
            word = _intensity_affect_word(move.intensity, positive=(move.sign >= 0))
            return f"that's {word}"

        if kind == "acknowledge_ignorance":
            # Composed from graded state (gap strength / VAD / relationship),
            # not selected from a pool of whole sentences.  Slot inventories
            # recombine, so a changed state changes the wording.  The clause
            # only ever asserts the system's own (lack of) access — no world
            # content — so it cannot confabulate.  ``move.intensity`` carries
            # the gap strength, set by the caller from real support / FOK.
            return compose_ignorance(
                move.target, plan.affect, plan.relationship,
                move.intensity, seed=seed or (move.target or "that"))

        if kind == "acknowledge_claim":
            _claim = (move.target or "that").strip().rstrip("?.!")
            _variants = (
                f"i don't know whether {_claim} is true",
                f"i can't confirm that {_claim}",
                f"i'm not able to verify whether {_claim}",
            )
            return _variants[self._variant(seed or _claim, len(_variants))]

        if kind == "offer_lookup":
            _variants = (
                "want me to look it up?",
                "i can check that if you want.",
                "should i go find out?",
            )
            return _variants[self._variant(seed or (move.target or "x"), len(_variants))]

        if kind == "offer_partial":
            # The one grounded thing a failed lookup DID yield, marked as
            # partial: "from what i looked up — <snippet>."
            return f"from what i looked up — {move.target}"

        if kind == "ask_information":
            _x = move.target or "it"
            _variants = (
                f"what made you think of {_x}?",
                f"what's your take on {_x}?",
                f"what made you bring up {_x}?",
                f"i'd like to hear your take on {_x}?",
            )
            return _variants[self._variant(seed or _x, len(_variants))]

        if kind == "recall_reference":
            # A grounding move about the CONVERSATION, not the event: it says
            # this has come up before, which is what makes a reply feel
            # remembered rather than generated.
            return "you've mentioned this before — is it still the same?"

        if kind == "ask_detail":
            if not move.target:
                return ""      # invariant: no question without a named slot
            if move.target == "cause":
                return "what's behind it?"
            return f"what's the story with {move.target}?"

        if kind == "acknowledge_event":
            # A RECEIPT, not a stance.  The stance is its own move
            # (validate/celebrate); letting the receipt also judge the event
            # produced two clauses saying the same thing ("that sounds hard.
            # that sounds really hard.").  Receipt wording follows the event's
            # sign only, so it never duplicates the following stance.
            # The receipt's polarity follows the EVENT (appraisal sign), not
            # RAVANA's own mood.
            return "oh nice" if move.sign > 0 else "i hear you"

        return ""


def compose_social(act: str, affect: Optional[Affect] = None, referent: str = "",
                   relationship: float = 0.0, information_gap: str = "",
                   seed: str = "", appraisal: Optional[Appraisal] = None,
                   has_history: bool = False, gap_strength: float = 1.0,
                   user_text: str = "") -> str:
    """Convenience entry point used by the engine's social composers."""
    planner = SpeechPlanner()
    plan = planner.plan(act, referent=referent, affect=affect,
                        relationship=relationship, information_gap=information_gap,
                        appraisal=appraisal, has_history=has_history,
                        gap_strength=gap_strength, user_text=user_text)
    return SurfaceComposer().realize(plan, seed=seed)


# ---------------------------------------------------------------------------
# Phase 50: Levelt Conceptualizer -> PreverbalIntent
# ---------------------------------------------------------------------------
# A non-linguistic communicative intent emitted by reasoning/recall/comparison
# paths before any words are chosen. Realized incrementally by short-token
# structural assembly (and in Phase 51+, by the usage-based ConstructionStore).

_REL_VERB_PHRASE: Dict[str, str] = {
    "is_a": "are kinds of",
    "causal": "lead to",
    "part_of": "are part of",
    "contrastive": "push against",
    "analogical": "work like",
    "temporal": "come before",
    "semantic": "connect to",
}


@dataclass(frozen=True)
class PreverbalIntent:
    """Non-linguistic communicative intent (Levelt Conceptualizer output)."""
    act: str                    # compare_shared | recall_miss | uncertain | disambiguate | ask_curiosity
    target: str = ""            # primary entity/concept
    secondary: str = ""         # secondary entity (for comparisons/pairs)
    relation: str = ""          # relation family (is_a, causal, ...)
    evidence: str = "none"      # none | partial | ambiguous
    question: bool = False      # whether to invite user input


def realize_intent(intent: PreverbalIntent,
                   construction_store=None,
                   speech_ledger=None,
                   turn: int = 0) -> str:
    """Realize a PreverbalIntent without pre-authored prose sentences.

    Phase 50 provides the structural short-token realization; Phase 51+ plugs
    `construction_store` and `speech_ledger` in for learned construction
    selection and recency variety.
    """
    if construction_store is not None:
        try:
            picked = construction_store.realize(
                intent, speech_ledger=speech_ledger, turn=turn
            )
            if picked:
                return picked
        except Exception:
            pass

    act = (intent.act or "").strip().lower()
    tgt = (intent.target or "").strip()

    if act == "compare_shared":
        vp = _REL_VERB_PHRASE.get(intent.relation, _REL_VERB_PHRASE["semantic"])
        return f"they both {vp} {tgt}." if tgt else f"they both {vp} that."

    if act == "recall_miss":
        subj = tgt or "that"
        return f"no record of {subj} yet." + (" what was it?" if intent.question else "")

    if act == "disambiguate":
        subj = tgt or "that"
        return f"{subj} has multiple senses — which one?"

    if act == "uncertain":
        subj = tgt or "that"
        tail = " — your take?" if intent.question else "."
        return f"not sure about {subj} yet{tail}"

    if act == "ask_curiosity":
        subj = tgt or "that"
        return f"curious about {subj} — what is it?"

    return tgt or ""
