"""Dual-Stream Brain-Faithful Comprehension (Ventral Chunks + Dorsal Syntax).

Neuroscience & Linguistic Grounding
-----------------------------------
1. **Ventral Stream — Formulaic / Construction Chunks** (Goldberg 1995;
   Wray 2002; Van Lancker Sidtis 2018; Hickok & Poeppel 2007):
   High-frequency framing expressions like "Have you ever heard of [X]?" or
   "Do you know about [X]?" are stored and retrieved as holistic multiword
   constructions with an open slot, rather than analyzed word-by-word.
   Constructions are *usage-based*: induced online from recurring prefix+slot
   patterns in chat and web text, with minimal structural seeds.

2. **Dorsal Stream — Incremental Argument Structure & Thematic Roles**
   (Bornkessel & Schlesewsky 2006 eADM; Hagoort 2005 MUC; LIFG/pMTG/AG):
   Sentences are parsed incrementally left-to-right into constituent chunks
   (NP, VP, PP). Verbs project argument structures (e.g. ``hear of <Theme>``,
   ``cause <Patient>``) learned from chat and web experience. Prepositional
   complements and post-verbal NPs fill the ``Theme`` / ``Patient`` slot, and
   DLPFC attention locks onto ``Theme`` as the informational ``focus``—never
   confusing predicate verbs/adverbs ("heard", "ever") with their referent.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")
_SENT_SPLIT_RE = re.compile(r"[.!?\n;]+")

# Closed-class grammatical markers used for incremental constituent chunking
# (not a hardcoded stop-list of topics — purely structural boundary cues).
_AUXILIARIES: Set[str] = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
}
_WH_WORDS: Set[str] = {
    "what", "who", "whom", "whose", "which", "where", "when", "why", "how",
}
_PRONOUNS: Set[str] = {
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those", "something", "anything", "nothing",
}
_DETERMINERS: Set[str] = {
    "a", "an", "the", "some", "any", "no", "every", "each", "either", "neither",
    "many", "much", "more", "most", "few", "several", "all", "both",
}
_PREPOSITIONS: Set[str] = {
    "of", "about", "in", "on", "at", "to", "for", "with", "by", "from",
    "into", "onto", "upon", "through", "over", "under", "between", "among",
    "against", "around", "near", "without", "within", "during", "before",
    "after", "like", "as",
}
_ADVERBS_MOD: Set[str] = {
    "ever", "never", "already", "yet", "still", "just", "really", "actually",
    "literally", "basically", "simply", "even", "only", "also", "too", "very",
    "quite", "rather", "perhaps", "maybe", "probably", "possibly", "always",
    "often", "sometimes", "usually", "recently", "lately", "today", "now",
    "then", "here", "there", "not", "n't",
}
_CONJUNCTIONS: Set[str] = {
    "and", "or", "but", "yet", "so", "for", "nor", "while", "whereas",
    "although", "though", "because", "since", "if", "when", "unless",
}


_S_CLITIC_RE = re.compile(
    r"\b(what|that|who|where|when|why|how|it|he|she|there|here)'s\b")

#: Contractions are two grammatical words; collapsing them into one token makes
#: the pronoun test miss ("i've" is not "i") and the wh-test miss ("what's").
_CONTRACTIONS = {
    "i've": ("i", "have"), "i'm": ("i", "am"), "i'd": ("i", "would"),
    "i'll": ("i", "will"), "you're": ("you", "are"), "we're": ("we", "are"),
    "they're": ("they", "are"), "don't": ("do", "not"), "doesn't": ("does", "not"),
    "didn't": ("did", "not"), "can't": ("can", "not"), "won't": ("will", "not"),
    "isn't": ("is", "not"), "aren't": ("are", "not"), "wasn't": ("was", "not"),
    "weren't": ("were", "not"), "haven't": ("have", "not"),
    "hasn't": ("has", "not"), "hadn't": ("had", "not"), "couldn't": ("could", "not"),
    "shouldn't": ("should", "not"), "wouldn't": ("would", "not"),
}


def _tokenize(text: str) -> List[str]:
    """Lowercase word tokens preserving apostrophes and hyphens.

    Possessive/contracted ``'s`` is split off wh-words and pronouns first so
    ``"what's the difference"`` yields the wh-word ``what``; otherwise a whole
    class of questions is misclassified as statements.
    """
    low = (text or "").lower()
    low = _S_CLITIC_RE.sub(r"\1", low)
    toks: List[str] = []
    for tok in _TOKEN_RE.findall(low):
        toks.extend(_CONTRACTIONS.get(tok, (tok,)))
    return toks


#: Closed-class adverbials: grammatical function words, not concepts. A concept
#: is a THING; "next"/"soon"/"again" are not, and nothing else in the codebase
#: knew that -- so every one of them that had a GloVe vector became a permanent
#: graph node and then steered topic continuity ("hello. we were on next.").
#: This is closed-class vocabulary (allowed by doctrine), not topic knowledge.
_ADVERBIALS = frozenset("""
about above across afterwards again ago ahead almost already also always anyway
anywhere apart around aside away back backwards before behind below beneath
beside besides beyond both briefly by certain close down earlier early else
enough especially even eventually ever far fast first forever forth forward
frequently further here however immediately instead just last late later least
less likewise long maybe meanwhile more most mostly much nearly never next
nowadays now often once online otherwise out outside over perhaps please
probably quite rather really right seldom several since slowly soon still
straight suddenly surely then thereafter therefore thus together tomorrow
tonight too twice under up upon upstairs usually very well whatever when
wherever whether while yet
""".split())


def _normalize_verb(v: str) -> str:
    """Lightweight morphological stemmer for common English verb inflections."""
    v = v.lower().strip()
    irregular = {
        "heard": "hear", "known": "know", "knew": "know",
        "thought": "think", "felt": "feel", "seen": "see", "saw": "see",
        "said": "say", "told": "tell", "made": "make", "found": "find",
        "gave": "give", "taken": "take", "took": "take", "came": "come",
        "went": "go", "gone": "go", "led": "lead", "did": "do", "done": "do",
        "had": "have", "has": "have", "was": "be", "were": "be", "are": "be",
        "is": "be", "am": "be", "got": "get", "gotten": "get",
        "ran": "run", "sat": "sit", "stood": "stand", "lost": "lose",
        "paid": "pay", "met": "meet", "spent": "spend", "grew": "grow",
        "grown": "grow", "won": "win", "held": "hold", "brought": "bring",
        "wrote": "write", "written": "write", "began": "begin", "begun": "begin",
        "spoke": "speak", "spoken": "speak", "fell": "fall", "fallen": "fall",
        "kept": "keep", "left": "leave", "built": "build", "sent": "send",
    }
    if v in irregular:
        return irregular[v]
    if len(v) > 4 and v.endswith("ing"):
        base = v[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(v) > 3 and v.endswith("ed"):
        return v[:-2] if not v.endswith("ied") else v[:-3] + "y"
    # ROOT CAUSE (measured 2026-12-14): this used a hand-maintained list of
    # endings to EXCLUDE, so every other -es word lost a letter it needed:
    #     moves -> "mov", carries -> "carri", lives -> "liv", drives -> "driv"
    # None of those ever match _BASE_VERBS ("move", "carry"), so EVERY 3sg verb
    # failed the lexicon test -- in the parser, in curiosity's topic filter, in
    # gap detection and in episode encoding. One wrong suffix rule, silently
    # destroying verb detection everywhere.
    #
    # The correct test is the other way round: strip "es" only where "es" really
    # is the suffix (stem ends in a sibilant: watchES, fixES, buzzES, washES);
    # otherwise the "e" belongs to the stem and only the "s" goes.
    if len(v) > 4 and v.endswith("ies"):
        return v[:-3] + "y"
    if len(v) > 4 and v.endswith("es"):
        stem = v[:-2]
        if stem.endswith(("s", "x", "z", "ch", "sh")):
            return stem
        return v[:-1]
    if len(v) > 3 and v.endswith("s") and not v.endswith("ss"):
        return v[:-1]
    return v


@dataclass
class ConstructionFrame:
    """A learned or seed Ventral-stream multiword construction with a slot."""
    prefix: Tuple[str, ...]
    slot_role: str = "Theme"       # Thematic role bound to the slot filler
    intent: str = "epistemic"      # epistemic | opinion | definition | causal | general
    count: int = 1
    fillers: Set[str] = field(default_factory=set)
    source: str = "seed"           # seed | chat | web

    @property
    def key(self) -> Tuple[str, ...]:
        return self.prefix

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prefix": list(self.prefix),
            "slot_role": self.slot_role,
            "intent": self.intent,
            "count": int(self.count),
            "fillers": sorted(list(self.fillers))[:50],
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConstructionFrame":
        return cls(
            prefix=tuple(d.get("prefix", ())),
            slot_role=d.get("slot_role", "Theme"),
            intent=d.get("intent", "general"),
            count=int(d.get("count", 1)),
            fillers=set(d.get("fillers", [])),
            source=d.get("source", "learned"),
        )


@dataclass
class ParsedUtterance:
    """Output of Dual-Stream Comprehension.

    ``focus`` is the REFERENT the utterance is about (the given/anchor
    constituent a human would take as the thing being talked about), never a
    predicate, adverb, or indefinite pronoun.  ``queried`` names what is being
    asked ABOUT that referent (definition / property / cause / relation /
    confirmation / opinion / action / none), which is a different question from
    ``intent`` (the speech act).  A question with no referent ("what do you
    want to learn next?") is legal: focus is empty and queried says what the
    speaker wants.
    """
    raw_text: str
    route: str                     # "ventral_chunk" | "dorsal_syntax" | "none"
    construction: Optional[str] = None
    intent: str = "general"        # speech act: question|statement|epistemic|...
    agent: str = ""
    predicate: str = ""
    preposition: str = ""
    theme: str = ""
    focus: str = ""                # DLPFC informational focus (referent)
    confidence: float = 0.0
    speech_act: str = "statement"  # social|gratitude|farewell|affect|self_query|
                                   # verify|epistemic|imperative|wh|yesno|statement
    queried: str = "none"          # definition|property|cause|relation|confirmation|
                                   # opinion|action|location|time|person|manner|none
    given: str = ""                # presupposed clause for verify/cleft utterances
    referents: List[str] = field(default_factory=list)  # all NP referents found


#: Tokens that can never denote a referent.  Indefinites and pronouns are
#: grammatical placeholders: a topic extracted from one of them is always a
#: parsing error, because the speaker has not named anything (this is the
#: failure that produced subjects like "something" and "anything").
_NON_REFERENTIAL: Set[str] = _PRONOUNS | {
    "something", "anything", "nothing", "everything", "someone", "anyone",
    "everyone", "no one", "thing", "things", "stuff", "it", "there", "here",
}


def is_referent(phrase: str) -> bool:
    """True when ``phrase`` can name something a human could talk about."""
    p = (phrase or "").strip().lower()
    if not p:
        return False
    words = [w for w in _TOKEN_RE.findall(p)]
    if not words:
        return False
    # A phrase made only of function words / indefinites denotes nothing.
    if all(w in _NON_REFERENTIAL or w in _DETERMINERS or w in _ADVERBS_MOD
           or w in _PREPOSITIONS or w in _WH_WORDS for w in words):
        return False
    return True


# Speech-act cues.  These are *closed-class* framing markers (structural
# vocabulary), not topic lists: they classify what the speaker is DOING, which
# is a finite, grammatical inventory (Searle 1969; Austin 1962).
_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|yo|hiya|howdy|greetings|sup|wassup|what'?s up|"
    r"good (?:morning|afternoon|evening|night))\b")
_FAREWELL_RE = re.compile(
    r"^(?:bye|goodbye|bye-bye|farewell|see you|later|good night|"
    r"catch you later|talk to you later|i'?m off)\b")
_GRATITUDE_RE = re.compile(
    r"^(?:thanks|thank you|thx|ty|cheers|much appreciated|appreciate it)\b")
_ACK_RE = re.compile(r"^(?:ok(?:ay)?|gotcha|sure|alright|right|mm+|hmm+|yeah|yep)\b")
#: Closed-class discourse-level openers/transition markers (vmPFC / RH pragmatic
#: framing). They signal topic-shift, hedge, or turn-taking rather than
#: syntactic arguments of the main clause, so they are stripped only when a
#: substantive clause follows.
_DISCOURSE_OPENER_RE = re.compile(
    r"^(?:by the way|btw|anyway|anyhow|incidentally|"
    r"on (?:a |another |the )?side note|side note|speaking of which|"
    r"quick question|just wondering|just curious|"
    r"to be honest|tbh|honestly|frankly|actually|"
    r"if you don'?t mind|wait|well|oh)\b[\s,:\-;]*",
    re.IGNORECASE,
)


def strip_discourse_opener(text: str, learned_openers: Optional[Set[str]] = None) -> str:
    """Strip a turn-initial discourse marker when a substantive clause follows.

    Models pre-syntactic pragmatic segregation: ``"by the way, what is
    gravitational lensing?"`` -> ``"what is gravitational lensing?"``, while a
    bare ``"by the way"`` or ``"well water"`` (no comma and not followed by a
    wh/aux/pronoun/imperative clause) is left intact.
    """
    s = (text or "").strip()
    if not s:
        return s
    low = s.lower()
    if learned_openers:
        for op in sorted(learned_openers, key=len, reverse=True):
            m_op = re.match(r"^" + re.escape(op) + r"(?:,|\s+)(.+)$", low)
            if m_op and len(m_op.group(1).strip().split()) >= 2:
                return s[m_op.start(1):].strip()
    m = _DISCOURSE_OPENER_RE.match(s)
    if m:
        rest = s[m.end():].strip()
        rest_toks = _TOKEN_RE.findall(rest.lower())
        if len(rest_toks) >= 2:
            had_punct = "," in s[:m.end()] or ":" in s[:m.end()] or ";" in s[:m.end()]
            _CLAUSE_START = (
                _WH_WORDS | _AUXILIARIES | _PRONOUNS | _DETERMINERS | _IMPERATIVE_VERBS
            )
            if had_punct or (rest_toks[0] in _CLAUSE_START):
                return rest
    return s
_IMPERATIVE_VERBS: Set[str] = {
    "tell", "explain", "describe", "define", "compare", "show", "help",
    "give", "make", "write", "list", "name", "summarise", "summarize",
    "imagine", "pretend", "suppose", "calculate", "compute", "translate",
    "remind", "teach", "walk", "break", "say", "spell", "count", "recite",
}
#: Verbs that take a clause/propositional complement rather than a referent.
_CLAUSE_VERBS: Set[str] = {
    "think", "believe", "feel", "want", "need", "know", "hope", "wish",
    "guess", "suppose", "say", "say", "mean", "wonder", "decide", "learn",
}
_SELF_STATE_ADJ: Set[str] = {
    "conscious", "alive", "aware", "sentient", "real", "happy", "sad",
    "tired", "okay", "ok", "fine", "good", "bad", "curious", "afraid",
    "scared", "lonely", "angry", "excited", "bored", "wrong", "right",
    "sure", "certain", "confident", "human",
}
_AFFECT_CUES: Set[str] = {
    "sad", "happy", "angry", "anxious", "afraid", "scared", "lonely",
    "tired", "exhausted", "stressed", "overwhelmed", "excited", "grateful",
    "hurt", "upset", "depressed", "worried", "ashamed", "guilty", "proud",
    "hopeful", "frustrated", "calm", "content", "great", "good", "bad",
    "nervous", "awful", "terrible", "horrible", "miserable", "terrified",
    "thrilled", "relieved", "disappointed", "heartbroken",
}
#: Base-form verbs that carry no inflectional cue.  A closed, high-frequency
#: grammatical inventory (like the auxiliary list), not a topic lexicon: it only
#: lets the chunker tell "want TO LEARN next" (clause complement) from a noun.
_BASE_VERBS: Set[str] = {
    "be", "have", "do", "go", "come", "get", "make", "take", "give", "know",
    "think", "see", "look", "want", "need", "use", "find", "tell", "ask",
    "work", "seem", "feel", "try", "leave", "call", "keep", "let", "begin",
    "help", "show", "hear", "play", "run", "move", "live", "believe", "hold",
    "bring", "happen", "write", "write", "provide", "sit", "stand", "lose",
    "pay", "meet", "include", "continue", "set", "learn", "change", "lead",
    "understand", "watch", "follow", "stop", "create", "speak", "read",
    "spend", "grow", "open", "walk", "win", "offer", "remember", "love",
    "consider", "appear", "buy", "wait", "serve", "die", "send", "expect",
    "build", "stay", "fall", "cut", "reach", "kill", "remain", "suggest",
    "raise", "pass", "sell", "require", "report", "decide", "pull", "explain",
    "form", "cause", "compare", "define", "describe", "mix", "avoid", "add",
    "rely", "absorb", "consist", "contain", "occur", "produce", "receive",
    "care", "look", "pay", "seem", "turn", "put", "plan", "handle", "cope",
    "reduce", "increase", "improve", "develop", "affect", "depend", "differ",
    "relate", "connect", "apply", "exist", "involve", "enable", "allow",
    "prevent", "protect", "support", "carry", "cover", "spread", "divide",
    "combine", "replace", "represent", "express", "measure", "detect",
}
_ADJECTIVAL_SUFFIXES: Tuple[str, ...] = (
    "ful", "ous", "ive", "able", "ible", "al", "ic", "ish", "less", "ary",
    "ent", "ant", "y",
)



class VentralConstructionStore:
    """Phase 1: Usage-based Ventral-stream multiword construction memory.

    Stores holistic multiword framing prefixes (e.g. ``("have", "you", "ever",
    "heard", "of")``) that directly bind the following constituent as ``Theme``.
    Learns *new* constructions from recurring prefix+filler patterns in chat
    and web corpora without hardcoding domain phrases.
    """

    # Minimal structural epistemic/interrogative seeds (closed-class framing).
    _SEED_FRAMES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
        (("have", "you", "ever", "heard", "of"), "epistemic"),
        (("have", "you", "heard", "of"), "epistemic"),
        (("did", "you", "ever", "hear", "of"), "epistemic"),
        (("do", "you", "know", "about"), "epistemic"),
        (("do", "you", "know", "anything", "about"), "epistemic"),
        (("what", "do", "you", "know", "about"), "epistemic"),
        (("what", "do", "you", "think", "of"), "opinion"),
        (("what", "do", "you", "think", "about"), "opinion"),
        (("how", "do", "you", "feel", "about"), "opinion"),
        (("tell", "me", "about"), "definition"),
        (("can", "you", "explain"), "definition"),
    )

    def __init__(self, min_promote_count: int = 2, min_distinct_fillers: int = 2) -> None:
        self.min_promote_count = min_promote_count
        self.min_distinct_fillers = min_distinct_fillers
        self.frames: Dict[Tuple[str, ...], ConstructionFrame] = {}
        # Candidate prefixes observed during chat/web intake before promotion:
        # prefix_tuple -> set of distinct fillers observed
        self._candidates: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
        self._candidate_counts: Counter = Counter()

        for pref, intent in self._SEED_FRAMES:
            self.frames[pref] = ConstructionFrame(
                prefix=pref, slot_role="Theme", intent=intent,
                count=5, source="seed",
            )

    def observe(self, tokens: List[str], source: str = "chat") -> List[Tuple[str, ...]]:
        """Induce candidate multiword framing constructions from a token sequence.

        Any 2..5 token prefix starting with a Wh-word or Auxiliary/Pronoun
        and ending in a Preposition (``of``, ``about``, ``in``, ``to``, ``for``)
        followed by a non-trivial content filler is tracked. Once seen with
        ``min_distinct_fillers`` distinct fillers, it promotes to a full
        Ventral ConstructionFrame.
        """
        promoted: List[Tuple[str, ...]] = []
        if len(tokens) < 4:
            return promoted
        if tokens[0] not in (_WH_WORDS | _AUXILIARIES | {"tell", "explain", "can", "could"}):
            return promoted

        for end_idx in range(2, min(6, len(tokens))):
            if tokens[end_idx - 1] not in _PREPOSITIONS:
                continue
            pref = tuple(tokens[:end_idx])
            filler_toks = [
                t for t in tokens[end_idx:]
                if t not in _DETERMINERS and t not in _ADVERBS_MOD
            ]
            if not filler_toks:
                continue
            filler = " ".join(filler_toks[:3])
            if filler in _PRONOUNS or len(filler) < 3:
                continue

            if pref in self.frames:
                self.frames[pref].count += 1
                self.frames[pref].fillers.add(filler)
                continue

            self._candidates[pref].add(filler)
            self._candidate_counts[pref] += 1
            if (self._candidate_counts[pref] >= self.min_promote_count
                    and len(self._candidates[pref]) >= self.min_distinct_fillers):
                intent = "opinion" if any(w in pref for w in ("think", "feel")) else "epistemic"
                self.frames[pref] = ConstructionFrame(
                    prefix=pref,
                    slot_role="Theme",
                    intent=intent,
                    count=self._candidate_counts[pref],
                    fillers=set(self._candidates[pref]),
                    source=source,
                )
                promoted.append(pref)
        return promoted

    def match(self, tokens: List[str]) -> Optional[Tuple[ConstructionFrame, str]]:
        """Match the longest Ventral construction prefix and extract its slot filler."""
        if not tokens:
            return None
        best_frame: Optional[ConstructionFrame] = None
        best_len = 0
        for pref, frame in self.frames.items():
            n = len(pref)
            if n < len(tokens) and tuple(tokens[:n]) == pref and n > best_len:
                best_frame = frame
                best_len = n
        if best_frame is None:
            return None

        # Strip leading determiners/modifiers from the slot filler
        slot_toks = list(tokens[best_len:])
        while slot_toks and (slot_toks[0] in _DETERMINERS or slot_toks[0] in _ADVERBS_MOD):
            slot_toks.pop(0)
        # Stop at trailing clause boundaries or question-tail fillers
        clean_slot: List[str] = []
        for tok in slot_toks:
            if tok in _CONJUNCTIONS:
                break
            clean_slot.append(tok)
        if not clean_slot:
            return None
        filler = " ".join(clean_slot)
        if filler in _PRONOUNS:
            return None
        return (best_frame, filler)

    def get_state(self) -> Dict[str, Any]:
        return {
            "learned_frames": [
                f.to_dict() for f in self.frames.values() if f.source != "seed"
            ],
            "candidates": {
                " ".join(k): sorted(list(v))[:20]
                for k, v in list(self._candidates.items())[:200]
            },
            "candidate_counts": {
                " ".join(k): int(v)
                for k, v in list(self._candidate_counts.items())[:200]
            },
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        for fd in state.get("learned_frames", []):
            cf = ConstructionFrame.from_dict(fd)
            if cf.prefix:
                self.frames[cf.prefix] = cf
        for k_str, fillers in (state.get("candidates") or {}).items():
            k = tuple(k_str.split())
            if k:
                self._candidates[k] = set(fillers)
        for k_str, cnt in (state.get("candidate_counts") or {}).items():
            k = tuple(k_str.split())
            if k:
                self._candidate_counts[k] = int(cnt)


class DorsalArgumentParser:
    """Phase 2: Incremental Dorsal-stream syntactic & thematic-role parser.

    Models pMTG / Angular Gyrus / LIFG incremental processing:
    - Chunks tokens left-to-right into ``NP`` / ``VP`` / ``PP`` constituents.
    - Learns verb argument frames ``(verb_lemma, prep) -> count`` from chat & web.
    - Assigns ``Agent/Experiencer``, ``Predicate``, and ``Theme/Patient`` roles,
      locking DLPFC attention onto ``Theme`` as the informational ``focus``.
    """

    def __init__(self) -> None:
        # Learned verb argument frames: (verb_lemma, prep_or_empty) -> count
        self.verb_frames: Counter = Counter({
            ("hear", "of"): 3,
            ("know", "about"): 3,
            ("think", "of"): 3,
            ("think", "about"): 3,
            ("learn", "about"): 3,
            ("cause", ""): 3,
            ("lead", "to"): 3,
        })
        # Usage-based CxG / Basal Ganglia procedural chunking: maps learned
        # slang/constructions (e.g. "catch you later" -> "farewell") acquired
        # from conversation without hardcoding slang lists.
        self.learned_constructions: Dict[str, str] = {}
        # Learned turn-initial discourse openers (e.g. "quick question")
        self.learned_discourse_openers: Set[str] = set()
        self._discourse_opener_counts: Counter = Counter()
        # Learned deverbal/ambiguous tokens observed in unambiguous NP slots
        # (e.g. "lensing" in "what is gravitational lensing", "walk" in
        # "the morning walk was...") so syntactic experience shapes lexical bias.
        self.nominal_forms: Counter = Counter()

    @staticmethod
    def _is_function_token(tok: str) -> bool:
        return (
            tok in _AUXILIARIES
            or tok in _WH_WORDS
            or tok in _PRONOUNS
            or tok in _DETERMINERS
            or tok in _PREPOSITIONS
            or tok in _ADVERBS_MOD
            or tok in _CONJUNCTIONS
        )

    # --- constituent helpers ------------------------------------------------

    def _is_verb(self, tok: str, nxt: str = "", prev: str = "",
                 in_copula_wh: bool = False) -> bool:
        """Syntactic-context-gated verb cue (Friederici Phase 1 ELAN + Gleitman).

        Word category (Noun vs. Verb) is constrained by surrounding phrase
        structure, not a context-free dictionary lookup:
        - A non-auxiliary token immediately followed by a finite auxiliary or
          copula (``"the morning walk was..."``) is in a pre-verbal NP slot,
          never the finite main verb.
        - A ``-ing``/``-ed`` token inside a determiner/preposition NP, after an
          adjectival modifier, or as the tail referent of a copular wh-question
          (``"what is gravitational lensing?"``) without a following object/PP
          is a nominal/gerund, not a progressive verb.
        """
        if tok in _AUXILIARIES:
            return True
        # Right-context constraint: a non-auxiliary followed by a finite
        # auxiliary/copula ("walk was", "lensing is") is an NP head, not a verb.
        if nxt in _AUXILIARIES:
            return False
        _BE_AUX = {"am", "is", "are", "was", "were", "be", "been", "being"}
        # Nominal/gerund check for `-ing` BEFORE `_BASE_VERBS`:
        # "what is machine learning?", "what is gravitational lensing?" ->
        # `learning` / `lensing` in a nominal NP slot is a noun, even though
        # `learn` is in `_BASE_VERBS`.
        if tok.endswith("ing") and tok not in _PREPOSITIONS:
            if in_copula_wh and prev and prev not in _BE_AUX and (
                not nxt or nxt in _PREPOSITIONS or nxt in _CONJUNCTIONS
            ):
                return False
            if prev and prev not in _BE_AUX and prev not in _PRONOUNS and (
                prev in _DETERMINERS
                or prev in _PREPOSITIONS
                or prev.endswith(_ADJECTIVAL_SUFFIXES)
                or not nxt
            ):
                return False
            if self.nominal_forms.get(tok, 0) > 0 and prev not in _BE_AUX:
                return False
        lemma = _normalize_verb(tok)
        if (lemma, "") in self.verb_frames and tok not in _PREPOSITIONS:
            return True
        if lemma in _BASE_VERBS:
            # In a determiner/preposition-headed NP followed by end-of-clause,
            # preposition, or conjunction ("the morning walk", "a long run in"),
            # a verb-noun homograph is nominal unless preceded by an auxiliary
            # or pronoun ("i walk", "do walk").
            if (prev in _DETERMINERS or prev in _PREPOSITIONS) and (
                not nxt or nxt in _PREPOSITIONS or nxt in _CONJUNCTIONS
            ):
                return False
            return True
        if tok.endswith(("ed", "ing")):
            if tok in _PREPOSITIONS:
                return False
            return True
        if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            # Third-person -s is a WEAK cue: a plural noun is followed by the
            # verb it agrees with ("creatures rely on X").
            # Syntactic bootstrapping (Gleitman 1990 / Dorsal stream): when a
            # non-closed-class `-s` word sits in the post-subject slot before a
            # directional/resultative preposition ("weathers into", "flows
            # through", "turns into"), the syntactic frame itself identifies
            # it as a verb even when its lemma is not in _BASE_VERBS.
            if nxt in _BASE_VERBS or nxt in _AUXILIARIES:
                return False
            if nxt in _PREPOSITIONS:
                _RESULTATIVE_PREPS = {
                    "into", "onto", "through", "across", "toward", "towards",
                    "upon", "against", "away", "out", "off",
                }
                if nxt in _RESULTATIVE_PREPS and not tok.endswith(("ness", "less", "ous", "ics", "sis")):
                    return True
                return lemma in _BASE_VERBS
            if (nxt and _normalize_verb(nxt), "") in self.verb_frames:
                return False
            if lemma in _BASE_VERBS:
                return True
            return any(v == lemma for (v, _p) in self.verb_frames)
        return False

    @staticmethod
    def _take_np(tokens: List[str], idx: int) -> Tuple[str, int]:
        """Consume a noun phrase: skip determiners/modifiers, keep members.

        Stops at a preposition, conjunction, or auxiliary (constituent
        boundaries), so ``"the krebs cycle"`` stays one phrase and
        ``"krebs cycle? no"`` does not swallow the next clause.
        """
        toks: List[str] = []
        n = len(tokens)
        while idx < n:
            tok = tokens[idx]
            if tok in _PREPOSITIONS or tok in _CONJUNCTIONS or tok in _AUXILIARIES:
                break
            if tok in _WH_WORDS:
                break
            if tok in _PRONOUNS:
                # A pronoun starts a new clause ("something you don't know
                # about"): it is not part of this object NP.
                break
            if tok in _DETERMINERS or tok in _ADVERBS_MOD:
                idx += 1
                continue
            toks.append(tok)
            idx += 1
        return " ".join(toks), idx

    def _parse_pp(self, tokens: List[str], idx: int) -> Tuple[str, str, int]:
        """Read a prepositional phrase; return (preposition, object NP, next)."""
        n = len(tokens)
        if idx >= n or tokens[idx] not in _PREPOSITIONS:
            return "", "", idx
        prep = tokens[idx]
        obj, idx = self._take_np(tokens, idx + 1)
        # Coordinated PP object: "between a cat and a dog"
        if idx < n and tokens[idx] in ("and", "or"):
            second, idx = self._take_np(tokens, idx + 1)
            if second:
                obj = f"{obj} and {second}" if obj else second
        return prep, obj, idx

    def _chunk_sentence(self, tokens: List[str]) -> Dict[str, Any]:
        """Incremental left-to-right constituent & thematic-role chunker.

        Returns structural slots only (no speech-act decision): the caller
        classifies the act.  Roles follow eADM/MUC conventions closely enough
        for the engine's purposes: ``agent`` is the subject NP, ``predicate``
        the head verb (or copula), ``theme`` the referent the predicate bears
        on, ``prep`` the preposition that introduces a PP Theme.
        """
        if not tokens:
            return {}

        n = len(tokens)
        idx = 0
        wh = ""
        if tokens[0] in _WH_WORDS:
            wh = tokens[0]
            idx += 1

        aux = ""
        if idx < n and tokens[idx] in _AUXILIARIES:
            aux = tokens[idx]
            idx += 1

        agent = ""
        predicate = _normalize_verb(aux) if aux in {"am", "is", "are", "was",
                                                    "were", "be", "been", "being"} else ""
        # Imperative head: "tell me a joke", "compare a river and a road".
        imperative = False
        if idx == 0 and tokens and tokens[0] in _IMPERATIVE_VERBS:
            imperative = True
            predicate = _normalize_verb(tokens[0])
            idx = 1
            # Skip only the RECIPIENT pronoun ("tell ME a joke"); an indefinite
            # ("tell me SOMETHING you don't know") is the object, not a filler.
            while idx < n and tokens[idx] in {"me", "us", "him", "her", "them",
                                              "yourself", "it"}:
                idx += 1
        complement = ""
        prep = ""
        theme = ""
        obj = ""
        wh_subject = False

        copula = aux in {"am", "is", "are", "was", "were", "be", "been", "being"}

        # --- Wh-subject questions: "what makes you curious", "who wrote this"
        if wh and idx < n and not aux and self._is_verb(tokens[idx]):
            wh_subject = True
            predicate = _normalize_verb(tokens[idx])
            idx += 1

        # --- Subject NP (inverted questions) or clause subject (statements)
        if not wh_subject and not imperative:
            if idx < n and tokens[idx] in _PRONOUNS:
                agent = tokens[idx]
                idx += 1
            else:
                start_i = idx
                toks: List[str] = []
                while idx < n:
                    tok = tokens[idx]
                    if tok in _PREPOSITIONS or tok in _CONJUNCTIONS:
                        break
                    if tok in _AUXILIARIES:
                        if not predicate:
                            predicate = _normalize_verb(tok)
                        idx += 1
                        break
                    _nxt_tok = tokens[idx + 1] if idx + 1 < n else ""
                    if (toks and aux in ("do", "does", "did")
                            and tok not in _DETERMINERS and tok not in _PREPOSITIONS
                            and tok not in _AUXILIARIES
                            and (idx + 1 >= n or _nxt_tok in _WH_WORDS or _nxt_tok in _CONJUNCTIONS or _nxt_tok in _PREPOSITIONS)):
                        # "how does rain form" / "why do people cry when ...":
                        # content token before end or clause boundary is the verb.
                        if not predicate:
                            predicate = _normalize_verb(tok)
                        idx += 1
                        break
                    # Syntactic bootstrapping fallback: if toks is non-empty,
                    # tok has verbal inflection (-s/-ed/-ing) and is followed by
                    # a preposition, and no known verb appears later in this
                    # clause, promote tok to predicate.
                    _has_v_infl = (
                        (tok.endswith("s") and not tok.endswith(("ss", "us", "is", "ness", "less", "ous", "ics", "sis")))
                        or tok.endswith(("ed", "ing"))
                    )
                    if (toks and _has_v_infl and _nxt_tok in _PREPOSITIONS
                            and tok not in _DETERMINERS and tok not in _CONJUNCTIONS
                            and tok not in _WH_WORDS and tok not in _PRONOUNS):
                        _rest_clause = []
                        for _j in range(idx + 1, n):
                            if tokens[_j] in _CONJUNCTIONS or tokens[_j] in _WH_WORDS:
                                break
                            _rest_clause.append(tokens[_j])
                        _has_later_verb = any(
                            self._is_verb(_rest_clause[_k], _rest_clause[_k + 1] if _k + 1 < len(_rest_clause) else "")
                            for _k in range(len(_rest_clause))
                        )
                        if not _has_later_verb and not predicate:
                            predicate = _normalize_verb(tok)
                            self.verb_frames[(predicate, _nxt_tok)] += 1
                            idx += 1
                            break
                    _prev_tok = tokens[idx - 1] if idx > 0 else ""
                    if toks and self._is_verb(
                        tok, _nxt_tok, prev=_prev_tok,
                        in_copula_wh=bool(copula and wh),
                    ):
                        if not predicate:
                            predicate = _normalize_verb(tok)
                        idx += 1
                        break
                    if tok in _DETERMINERS or tok in _ADVERBS_MOD:
                        idx += 1
                        continue
                    toks.append(tok)
                    idx += 1
                agent = " ".join(toks)

        # --- Skip adverbs between subject and predicate ("have you EVER heard")
        while idx < n and tokens[idx] in _ADVERBS_MOD:
            idx += 1

        # --- Predicate: copula complement vs main verb
        if idx < n and tokens[idx] not in _PREPOSITIONS and tokens[idx] not in _CONJUNCTIONS:
            tok = tokens[idx]
            nxt = tokens[idx + 1] if idx + 1 < n else ""
            if imperative:
                pass
            elif copula:
                # "are you familiar with X" -> complement=familiar, PP later.
                # "why is the sky blue" -> complement=blue (nothing follows).
                complement = tok
                idx += 1
            elif not predicate:
                # A main verb found during the subject scan (e.g. the lexical
                # "have" in "do octopuses HAVE three hearts") is the predicate;
                # the content token after it is an object, not a second verb.
                predicate = _normalize_verb(tok)
                idx += 1
            elif nxt in _PREPOSITIONS:
                # Trailing bare noun after a realised predicate is an object.
                pass

        # Copula + bare adjective with no following PP: "is the sky blue" is
        # det+noun+adj, so the last token is the complement and the NP before
        # it is the subject.
        if copula and not complement and agent:
            pass

        while idx < n and tokens[idx] in _ADVERBS_MOD:
            idx += 1
        # Progressive/perfect auxiliaries are semantically empty here:
        # "i HAVE BEEN reading ABOUT octopus cognition" -> read about X.
        while idx < n and tokens[idx] in _AUXILIARIES:
            idx += 1

        # --- Prepositional Theme: "heard of X", "familiar with X", "about X"
        prep, pp_obj, idx = self._parse_pp(tokens, idx)
        _p_head = pp_obj.split()
        if prep == "to" and _p_head and self._is_verb(_p_head[0]):
            # "how do you raise a kid TO CARE ABOUT the ocean"
            if idx < n and tokens[idx] in _PREPOSITIONS:
                prep2, pp_obj2, idx = self._parse_pp(tokens, idx)
                if pp_obj2:
                    prep, pp_obj = prep2, pp_obj2

        # --- Bare object NP / coordinated objects
        obj = ""
        if idx < n and tokens[idx] not in _CONJUNCTIONS:
            obj, idx = self._take_np(tokens, idx)
            if idx < n and tokens[idx] in ("and", "or"):
                second, idx = self._take_np(tokens, idx + 1)
                if second:
                    obj = f"{obj} and {second}" if obj else second
            # A PP AFTER a realized bare object is the Theme ("help me with X").
            # Do NOT overwrite an already-extracted argument PP ("to basalt")
            # with a trailing temporal/adjunct PP ("over time") when obj is empty.
            if (obj or not pp_obj) and idx < n and tokens[idx] in _PREPOSITIONS:
                prep2, pp_obj2, idx = self._parse_pp(tokens, idx)
                if pp_obj2:
                    prep, pp_obj = prep2, pp_obj2
                    # "to care about the ocean": a verb-headed PP is a clause
                    # complement, so the referent is whatever the NEXT PP names.
                    _p_to = pp_obj2.split()
                    if prep2 == "to" and _p_to and self._is_verb(_p_to[0]):
                        if idx < n and tokens[idx] in _PREPOSITIONS:
                            prep3, pp_obj3, idx = self._parse_pp(tokens, idx)
                            if pp_obj3:
                                prep, pp_obj = prep3, pp_obj3

        theme = pp_obj or obj or ""

        return {
            "wh": wh,
            "aux": aux,
            "copula": copula,
            "wh_subject": wh_subject,
            "agent": agent,
            "predicate": predicate,
            "complement": complement,
            "prep": prep,
            "theme": theme,
            "object": obj,
            "pp_object": pp_obj,
        }

    def observe(self, text: str) -> int:
        """Learn verb argument frames ``(verb, prep)`` and usage-based social
        constructions (``"<slang> means <act>"``) from chat or web sentences.
        """
        learned = 0
        for sent in _SENT_SPLIT_RE.split(text or ""):
            _s_low = (sent or "").lower().strip(" .!?")
            _cx_m = re.match(
                r"^([a-z][a-z'\s]{1,40}?)\s+(?:means|is slang for|is another way to say)\s+([a-z][a-z'\s]{1,30})$",
                _s_low,
            )
            if _cx_m:
                _src_p = _cx_m.group(1).strip()
                _tgt_p = _cx_m.group(2).strip()
                if _GREETING_RE.match(_tgt_p):
                    self.learned_constructions[_src_p] = "greeting"
                    learned += 1
                elif _FAREWELL_RE.match(_tgt_p):
                    self.learned_constructions[_src_p] = "farewell"
                    learned += 1
                elif _GRATITUDE_RE.match(_tgt_p):
                    self.learned_constructions[_src_p] = "gratitude"
                    learned += 1
            toks = _tokenize(sent)
            if len(toks) < 3:
                continue
            # Learn recurring turn-initial discourse openers before wh/aux clauses:
            # "<1-3 words>, <wh/aux> ..."
            _op_m = re.match(
                r"^([a-z][a-z'\s]{1,25}?),\s+(?:what|who|whom|whose|which|where|when|why|how|"
                r"is|are|was|were|do|does|did|can|could|would|will|have|has)\b",
                _s_low,
            )
            if _op_m:
                _cand_op = _op_m.group(1).strip()
                if 1 <= len(_cand_op.split()) <= 3:
                    self._discourse_opener_counts[_cand_op] += 1
                    if self._discourse_opener_counts[_cand_op] >= 2:
                        self.learned_discourse_openers.add(_cand_op)
            parsed = self._chunk_sentence(toks)
            pred = parsed.get("predicate", "")
            prep = parsed.get("prep", "")
            theme = parsed.get("theme", "")
            agent_toks = (parsed.get("agent", "") or "").split()
            if len(agent_toks) >= 2 and agent_toks[-1].endswith(("ing", "ed")):
                self.nominal_forms[agent_toks[-1]] += 1
                learned += 1
            if pred and theme and theme not in _PRONOUNS:
                self.verb_frames[(pred, prep)] += 1
                learned += 1
        return learned

    # Cleft / verification frames: the presupposed proposition is the Given,
    # its subject is the referent, and the act is a request for confirmation.
    _CLEFT_RE = re.compile(
        r"^(?:is|was|were|are)\s+(?:it|that|this)\s+"
        r"(?:true|correct|right|the case|possible|a fact|accurate|"
        r"fair to say|really the case)(?:\s+that)?\s+(.+)$")

    def parse(self, text: str) -> ParsedUtterance:
        """Classify the speech act, then extract the referent (Given) and the
        queried dimension (New).  Deterministic, no ML, no authored replies."""
        # Pre-syntactic pragmatic segregation: strip turn-initial discourse
        # markers ("by the way, ...", "anyway, ...") before tokenization so
        # they are never misparsed as syntactic PPs.
        _cleaned_text = strip_discourse_opener(text, self.learned_discourse_openers)
        toks = _tokenize(_cleaned_text)
        if not toks:
            toks = _tokenize(text)
        if not toks:
            return ParsedUtterance(raw_text=text, route="none")

        low = " ".join(toks)
        n = len(toks)

        # ---- -1. Strip a leading social opener from a mixed utterance ------
        # "thanks, what is entropy?" is a knowledge question with a social
        # preface.  The preface must not become the referent ("thanks what"),
        # so it is removed before structural parsing and the remainder is read.
        # Guard: "thanks for talking with me" is pure gratitude (a `for` PP
        # complement, not a new question/statement), so do not strip when the
        # remainder begins with `for`/`to`/`about` without a question mark.
        for _re in (_GREETING_RE, _GRATITUDE_RE, _FAREWELL_RE):
            _m = _re.match(low)
            if _m:
                _rest = low[_m.end():].strip(" ,.!?-")
                _rest_words = _rest.split()
                _FILLER = {"so", "much", "very", "a", "lot", "see", "you",
                           "again", "there", "all", "then", "too", "friend",
                           "buddy", "mate", "ravana"}
                _is_pp_gratitude = (
                    _re is _GRATITUDE_RE
                    and _rest_words
                    and _rest_words[0] in ("for", "to")
                    and not (text or "").strip().endswith("?")
                )
                if (not _is_pp_gratitude and len(_rest_words) >= 2
                        and any(w not in _FILLER for w in _rest_words)):
                    toks = _tokenize(_rest)
                    low = " ".join(toks)
                    n = len(toks)
                break

        # ---- -0.5 It-cleft: "it was Marie Curie who discovered radium" -----
        # The clefted XP carries the new information; the relative clause is
        # the presupposition (Lambrecht 2001).
        _cleft = re.match(r"^it\s+(?:is|was|were)\s+(.+?)\s+(?:who|that|which)\s+(.+)$", low)
        if _cleft:
            _focus = _cleft.group(1).strip()
            return ParsedUtterance(
                raw_text=text, route="dorsal_syntax", intent="statement",
                speech_act="statement", queried="none", agent=_focus,
                given=_cleft.group(2), focus=_focus if is_referent(_focus) else "",
                referents=[_focus] if is_referent(_focus) else [], confidence=0.7,
            )

        # ---- 0. Cleft / verification: "is it true that octopuses have 3 hearts"
        m = self._CLEFT_RE.match(low)
        if m:
            inner_text = m.group(1)
            inner = self._chunk_sentence(_tokenize(inner_text))
            _subj = inner.get("agent", "")
            _theme = inner.get("theme", "")
            refs = [r for r in (_subj, _theme) if is_referent(r)]
            focus = _subj if is_referent(_subj) else (_theme if is_referent(_theme) else "")
            return ParsedUtterance(
                raw_text=text, route="dorsal_syntax",
                intent="question", speech_act="verify", queried="confirmation",
                agent=_subj, predicate=inner.get("predicate", ""),
                preposition=inner.get("prep", ""), theme=_theme,
                focus=focus, given=inner_text, referents=refs,
                confidence=0.78 if focus else 0.55,
            )

        ch = self._chunk_sentence(toks)
        agent = ch.get("agent", "")
        predicate = ch.get("predicate", "")
        prep = ch.get("prep", "")
        complement = ch.get("complement", "")
        pp_object = ch.get("pp_object", "")
        obj = ch.get("object", "")
        wh = ch.get("wh", "")
        aux = ch.get("aux", "")
        imperative = bool(toks and toks[0] in _IMPERATIVE_VERBS)

        # Wh-causal-subject questions ("what causes coral bleaching?",
        # "what controls sleep?"): `what` is the wh-subject, `toks[1]` is the
        # 3sg transitive verb, and the rest is the patient/object NP.
        if (len(toks) >= 3 and toks[0] == "what"
                and (toks[1] in ("causes", "cause", "makes", "make",
                                 "triggers", "trigger", "drives", "drive")
                     or (toks[1].endswith("s")
                         and not toks[1].endswith(("ss", "us", "is", "ness", "less", "ous", "ics", "sis"))
                         and toks[1] not in _AUXILIARIES
                         and toks[1] not in _PRONOUNS
                         and toks[2] not in _AUXILIARIES))):
            predicate = _normalize_verb(toks[1])
            _rest = [t for t in toks[2:] if t not in ("to", "happen", "occur")]
            if _rest:
                agent = " ".join(_rest)
                obj = agent
                ch["agent"] = agent
                ch["predicate"] = predicate
                ch["object"] = obj

        # An embedded wh-clause ("explain how photosynthesis works", "have you
        # ever wondered why the sky is blue") puts the referent inside the
        # subordinate clause; the matrix slot holds only the wh-word, so the
        # matrix parse alone yields "how photosynthesis works" or "why sky".
        _wh_pos = next((i for i, t in enumerate(toks) if t in _WH_WORDS and i > 0), None)
        if _wh_pos is not None and _wh_pos < len(toks) - 1:
            _inner = self._chunk_sentence(toks[_wh_pos:])
            _inner_agent = _inner.get("agent", "")
            if is_referent(_inner_agent):
                agent = _inner_agent
                ch["agent"] = agent
                if is_referent(_inner.get("theme", "")):
                    obj = _inner["theme"]
                    ch["object"] = obj

        # ---- 1. Speech act ------------------------------------------------
        act = "statement"
        queried = "none"
        given = ""

        # Copula questions put the subject before an adjective: "is the sky
        # blue" / "why is the sky blue".  Split the trailing modifier off the
        # subject so the referent is "sky", not "sky blue".
        _subj_toks = agent.split()
        if ch.get("copula") and len(_subj_toks) >= 2 and wh in ("why", "how"):
            complement = complement or _subj_toks[-1]
            agent = " ".join(_subj_toks[:-1])
        # "the Krebs cycle THE SAME AS ..." — a copular predicate adjective is
        # not part of the subject NP.
        _COPULAR_ADJ = {"same", "similar", "different", "true", "false",
                        "equal", "identical", "right", "wrong"}
        _st = agent.split()
        while _st and _st[-1] in _COPULAR_ADJ:
            _st.pop()
        agent = " ".join(_st)

        # A bare self-state adjective in the object slot is a Complement, not a
        # referent: "what makes you curious" is about RAVANA, not "curious".
        _first_obj = (obj or pp_object or "").split()
        if (_first_obj and _first_obj[0] in _SELF_STATE_ADJ
                and ("you" in toks or "your" in toks)):
            complement = complement or _first_obj[0]
            obj = "" if obj else obj
            pp_object = "" if pp_object else pp_object

        # A social act must BE the utterance, not open it: "good morning" is a
        # greeting, "good morning, what is a black hole?" is a knowledge
        # question that happens to start with a greeting.  Allow at most one
        # trailing word (a vocative, e.g. "good morning ravana").
        _SOCIAL_FILLER = {
            "see", "you", "so", "much", "very", "a", "lot", "again", "there",
            "all", "then", "too", "friend", "buddy", "mate", "later", "night",
            "morning", "afternoon", "evening", "ravana", "everyone", "all",
        }

        def _is_pure(match) -> bool:
            """The whole utterance is the act plus at most filler words."""
            if not match:
                return False
            rest = [w for w in low[match.end():].split() if w not in ("!", ".", ",")]
            return all(w in _SOCIAL_FILLER for w in rest) and len(rest) <= 4

        if _is_pure(_GREETING_RE.match(low)):
            act = "greeting"
        elif _is_pure(_FAREWELL_RE.match(low)):
            act = "farewell"
        elif _is_pure(_GRATITUDE_RE.match(low)):
            act = "gratitude"
        elif low.strip(" !.,?") in self.learned_constructions:
            act = self.learned_constructions[low.strip(" !.,?")]
        elif _ACK_RE.match(low) and n <= 3:
            act = "social"
        elif (not wh and not aux and not (text or "").strip().endswith("?")
              and not any(t in ("wait", "misspoke", "meant") for t in toks[:8])
              and (any(t in ("i", "i'm", "im", "we", "we're", "my") for t in toks[:4])
                   or len(toks) <= 10)
              and any(t in _AFFECT_CUES and (i == 0 or toks[i - 1] not in ("not", "no", "never"))
                      for i, t in enumerate(toks))):
            act = "affect"
        elif toks[0] in ("i", "i'm", "im", "we", "we're") and \
                any(t in ("think", "believe", "feel", "guess", "suppose") for t in toks):
            act = "opinion"
            given = " ".join(toks[1:])
        elif imperative:
            act = "imperative"
        elif "you" in toks and (aux or wh):
            _request_verbs = {"help", "show", "tell", "give", "explain", "find",
                              "get", "write", "make", "do", "walk"}
            if aux and predicate in _request_verbs:
                act = "request"
            elif (complement in _SELF_STATE_ADJ
                  or predicate in {"feel", "think", "know", "want", "learn",
                                   "be", "remember", "like", "have", "believe"}
                  or wh in ("what", "how", "why", "who")):
                act = "self_query"
            elif {"hear", "know", "learn", "read", "be"} & {predicate} and prep in ("of", "about"):
                act = "epistemic"
        if act == "self_query" and (complement in ("familiar", "aware")
                                    or predicate in ("hear",) or prep in ("of", "with")):
            # "are you familiar with X" / "have you heard of X" ask about
            # familiarity, not about RAVANA's inner state.
            act = "epistemic"
        if act == "statement" and wh:
            act = "wh"
        elif act == "statement" and aux:
            act = "yesno"

        # "give an OVERVIEW OF machine learning": the metalinguistic frame noun
        # is part of the directive, not the referent; the following PP names it.
        _FRAME_NOUNS = {"overview", "summary", "definition", "description",
                        "explanation", "example", "list", "account", "sense",
                        "idea", "breakdown", "introduction"}
        if act in ("imperative", "request") and (obj or "").strip() in _FRAME_NOUNS:
            if is_referent(pp_object):
                obj = ""

        # ---- 2. Queried dimension ----------------------------------------
        if act in ("verify", "yesno"):
            queried = "confirmation"
        elif act == "imperative":
            queried = "action"
        elif act == "epistemic":
            queried = "familiarity"
        elif act == "opinion":
            queried = "opinion"
        elif act in ("greeting", "farewell", "gratitude", "social"):
            queried = "social"
        elif act == "self_query":
            queried = "state" if complement in _SELF_STATE_ADJ else "action"
            if wh == "who" or (wh == "what" and predicate in ("be", "do")
                               and not ch.get("theme")):
                queried = "identity"
        elif act == "request":
            queried = "action"
        elif act == "wh":
            queried = {
                "what": "relation" if prep in ("of", "between", "in") else "definition",
                "why": "cause", "how": "manner", "where": "location",
                "when": "time", "who": "person", "which": "choice",
            }.get(wh, "entity")
            if wh == "what" and prep in ("of", "between") and is_referent(pp_object):
                queried = "relation"

        # ---- 3. Referent (Given) -----------------------------------------
        def _clause_like(phrase: str, prep_used: str = "") -> bool:
            """A PP whose head is a verb is a clause complement, not a referent:
            "what do you want to learn next" -> 'to learn next' is an action."""
            toks_p = phrase.split()
            if not toks_p:
                return True
            if prep_used == "to" and self._is_verb(toks_p[0]):
                return True
            return False

        referents: List[str] = []
        if act not in ("social", "greeting", "farewell", "gratitude",
                       "affect", "self_query", "request", "verify"):
            for cand, _prep_used in ((pp_object, prep), (obj, ""), (agent, "")):
                if is_referent(cand) and not _clause_like(cand, _prep_used) \
                        and cand not in referents:
                    referents.append(cand)
            # Multi-clause comma elaboration ("i've had a long day, my exam
            # got moved up a week"): recover referents from subsequent clauses
            # so they are not dropped when the first clause fills agent/obj.
            if "," in _cleaned_text:
                for _sub_clause in _cleaned_text.split(",")[1:]:
                    _sub_toks = _tokenize(_sub_clause)
                    if len(_sub_toks) >= 2:
                        _sub_ch = self._chunk_sentence(_sub_toks)
                        for _sc in (_sub_ch.get("agent", ""), _sub_ch.get("pp_object", ""), _sub_ch.get("object", "")):
                            if is_referent(_sc) and _sc not in referents:
                                referents.append(_sc)

        if act == "verify":
            focus = agent if is_referent(agent) else ""
        elif act in ("imperative", "wh") and " and " in (obj or pp_object or "") \
                and prep in ("between", "of", ""):
            _parts = [x.strip() for x in (obj or pp_object).split(" and ")]
            referents = [x for x in _parts if is_referent(x)]
            focus = referents[0] if referents else ""
        elif act == "wh":
            # The anchor is the PP object for relational questions
            # ("capital OF france").  For a wh-ADJUNCT (why/how) about an event,
            # the anchor is the event's participant -- the subject -- because
            # the question asks for its cause/manner, not about the object.
            if wh in ("why", "how") and is_referent(agent):
                focus = agent
            else:
                focus = (pp_object if is_referent(pp_object)
                         else obj if is_referent(obj)
                         else agent if is_referent(agent) else "")
        elif act in ("epistemic", "request"):
            focus = pp_object if is_referent(pp_object) else (
                obj if is_referent(obj) and not _clause_like(obj) else
                agent if is_referent(agent) else "")
        elif act == "imperative":
            focus = obj if is_referent(obj) else (
                pp_object if is_referent(pp_object) else "")
            # Coordinated imperative objects are separate referents.
            if " and " in focus:
                referents = [r.strip() for r in focus.split(" and ") if is_referent(r.strip())]
                focus = referents[0] if referents else ""
        elif act in ("affect", "social", "greeting", "farewell", "gratitude"):
            focus = ""
        elif act == "self_query":
            focus = pp_object if (is_referent(pp_object) and not _clause_like(pp_object, prep)) else ""
        elif act == "opinion":
            focus = (obj if is_referent(obj) and not _clause_like(obj)
                     else agent if is_referent(agent) else "")
        else:
            focus = agent if is_referent(agent) else (
                pp_object if is_referent(pp_object) else obj if is_referent(obj) else "")

        conf = 0.0
        if focus:
            conf = 0.60 + (0.10 if prep else 0.0) + (0.08 if (predicate, prep) in self.verb_frames else 0.0)
            conf = min(0.90, conf)
        elif act in ("social", "greeting", "farewell", "gratitude",
                     "affect", "verify", "request", "self_query"):
            conf = 0.55

        intent = {
            "social": "social", "greeting": "social", "farewell": "social",
            "gratitude": "social", "affect": "statement", "opinion": "statement",
            "imperative": "request", "request": "request", "self_query": "question",
            "wh": "question", "yesno": "question", "verify": "question",
            "epistemic": "epistemic",
        }.get(act, "statement")

        return ParsedUtterance(
            raw_text=text,
            route="dorsal_syntax" if (focus or act != "statement") else "none",
            intent=intent,
            agent=agent,
            predicate=predicate,
            preposition=prep,
            theme=ch.get("theme", ""),
            focus=focus,
            confidence=conf,
            speech_act=act,
            queried=queried,
            given=given,
            referents=referents,
        )

    def get_state(self) -> Dict[str, Any]:
        return {
            "verb_frames": {
                f"{v}|{p}": int(c) for (v, p), c in self.verb_frames.most_common(300)
            },
            "nominal_forms": {
                k: int(c) for k, c in self.nominal_forms.most_common(200)
            },
            "learned_discourse_openers": sorted(self.learned_discourse_openers),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        for k, c in (state.get("verb_frames") or {}).items():
            if "|" in k:
                v, p = k.split("|", 1)
                self.verb_frames[(v, p)] = max(self.verb_frames[(v, p)], int(c))
        for k, c in (state.get("nominal_forms") or {}).items():
            self.nominal_forms[str(k)] = max(self.nominal_forms[str(k)], int(c))
        for op in (state.get("learned_discourse_openers") or []):
            if op:
                self.learned_discourse_openers.add(str(op).lower())


class DualStreamComprehender:
    # ROOT CAUSE (measured 2026-12-14): `_is_verb` lives on DorsalArgumentParser,
    # but every caller in the chat layer probes `getattr(self.comprehender,
    # "_is_verb", None)` -- curiosity.candidate_terms, gap observation, episode
    # encoding. That getattr returned None, so all three filters silently did
    # nothing: no crash, no log, just junk concepts ("found", "next", "outside",
    # "parts" as research topics; "moves" and "bare" as replay episodes).
    # A fail-open typo is the worst kind of bug in a filter, so the delegation is
    # here: one accessor, correct for every caller, present or future.
    def _is_verb(self, tok: str, nxt: str = "") -> bool:
        dorsal = getattr(self, "dorsal", None)
        test = getattr(dorsal, "_is_verb", None)
        if test is None:
            return False
        return bool(test(tok, nxt))

    """Phase 3: Unified Dual-Stream Comprehension (Ventral + Dorsal).

    1. Ventral stream (`VentralConstructionStore`) tries holistic multiword
       construction matching first (fast procedural route).
    2. Dorsal stream (`DorsalArgumentParser`) performs incremental constituent
       and thematic-role parsing when no Ventral chunk matches.
    3. Both streams learn continuously from chat and web text.
    """

    def __init__(self) -> None:
        self.ventral = VentralConstructionStore()
        self.dorsal = DorsalArgumentParser()

    def observe_utterance(self, text: str, source: str = "chat") -> Dict[str, int]:
        """Learn constructions and verb argument frames from chat or web text."""
        if not text or len(text.strip()) < 6:
            return {"constructions_promoted": 0, "verb_frames_observed": 0}
        promoted_total = 0
        for sent in _SENT_SPLIT_RE.split(text):
            toks = _tokenize(sent)
            if len(toks) >= 4:
                promoted_total += len(self.ventral.observe(toks, source=source))
        vf_count = self.dorsal.observe(text)
        return {
            "constructions_promoted": promoted_total,
            "verb_frames_observed": vf_count,
        }

    def parse(self, text: str) -> ParsedUtterance:
        """Parse an utterance via Ventral construction chunking, then Dorsal syntax."""
        toks = _tokenize(text)
        if not toks:
            return ParsedUtterance(raw_text=text, route="none")

        # 1. Ventral fast-path: holistic construction chunk
        v_hit = self.ventral.match(toks)
        if v_hit is not None:
            frame, filler = v_hit
            # "can you explain HOW photosynthesis works" -- the construction's
            # slot holds an embedded wh-clause, so the referent is that
            # clause's subject, not the whole clause.
            _ft = filler.split()
            if len(_ft) > 1 and _ft[0] in _WH_WORDS:
                _inner = self.dorsal._chunk_sentence(_ft[1:])
                if is_referent(_inner.get("agent", "")):
                    filler = _inner["agent"]
            _act = {"epistemic": "epistemic", "opinion": "wh",
                    "definition": "request"}.get(frame.intent, "wh")
            _queried = {"epistemic": "familiarity", "opinion": "opinion",
                        "definition": "action"}.get(frame.intent, "entity")
            return ParsedUtterance(
                raw_text=text,
                route="ventral_chunk",
                construction=" ".join(frame.prefix),
                intent=frame.intent,
                predicate=frame.prefix[-1] if frame.prefix else "",
                theme=filler,
                focus=filler if is_referent(filler) else "",
                confidence=0.90,
                speech_act=_act,
                queried=_queried,
                referents=[filler] if is_referent(filler) else [],
            )


        # 2. Dorsal incremental argument-structure & thematic-role parse
        return self.dorsal.parse(text)

    def get_state(self) -> Dict[str, Any]:
        return {
            "ventral": self.ventral.get_state(),
            "dorsal": self.dorsal.get_state(),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self.ventral.set_state(state.get("ventral", {}))
        self.dorsal.set_state(state.get("dorsal", {}))
