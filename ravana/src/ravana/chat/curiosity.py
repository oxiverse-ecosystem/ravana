"""Curiosity: an information gap becomes a QUESTION, not just a background job.

WHY THIS EXISTS
---------------
RAVANA already picks topics to learn in the background and it already abstains
honestly ("i don't know X yet"). What it did not do is ASK -- a curious system
that hears a term it cannot resolve and says nothing about it is not curious, it
is merely ignorant. Selection without a question is a scheduler, not curiosity.

THEORY
------
Curiosity is driven by an information gap: a felt discrepancy between what one
knows and what one wants to know, which is aversive and motivates information
seeking (Loewenstein, G., 1994, "The psychology of curiosity: A review and
reinterpretation", Psychological Bulletin 116(1), 75-98). The gap is not the
same as novelty: a gap requires METACOGNITION -- knowing that you do not know --
and the feeling-of-knowing that accompanies it (Hart, J. T., 1965, "Memory and
the memory-monitoring process", Journal of Verbal Learning and Verbal Behavior
4(4), 297-300). Curiosity states also raise later learning (Kang et al., 2009,
Psychological Science 20(8), 963-973; Gruber, Gelman & Ranganath, 2014, Neuron
84(2), 486-496), which is why asking is not merely polite: a gap that is
verbalised is a gap that gets consolidated.

DESIGN
------
A gap is registered only when all three hold:
  1. the user mentioned a content word the system cannot resolve (no definition,
     no proposition rows, no typed graph neighbourhood),
  2. the word is nameable -- it could be the subject of a question (the same
     band the background selector uses),
  3. it has not just been asked about.

The tracker then answers one question per turn at most, with a cooldown, because
interrogating the user every sentence is not curiosity either. Asked terms are
remembered so a gap is probed once, and resolved terms are forgotten.
"""
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

#: Never worth asking about. Function words, discourse markers, and the small
#: closed classes that carry no referent.
_SKIP = frozenset("""
a an the and or but if then than so because as of in on at to for with from by
about into over after before between during without within across
i me my mine we us our you your yours he she it its they them their this that
these those who whom whose which what when where why how
is are was were be been being am do does did done have has had having
can could will would shall should may might must
not no never none nobody nothing yes yeah yep nope ok okay hmm oh ah um uh
just very really quite pretty rather too also only even still yet again more most much many
some any all both each every few other another such same own other
im ive id ill youre theyre dont doesnt didnt cant couldnt wont wouldnt isnt
thanks thank please sorry hi hello hey bye goodbye
here there where when else again back down over under out off away
today tomorrow yesterday tonight morning afternoon evening night
monday tuesday wednesday thursday friday saturday sunday
brother sister mother father mom dad friend parent cousin
tell show give take make come want need know think feel look seem call help
mean meant matter happen stay keep find put let say said says get got go goes going
much little big small long short new old good bad well better best
like love hate prefer enjoy need want
""".split())

#: Suffixes that make a token a verb or adverb rather than a nameable thing.
_VERBISH = ("ing", "ed", "ly")

#: Question forms, realized via PreverbalIntent / short tokens.
_ASK_STATEMENT = "mentioned"
_ASK_QUERY = "unknown"


@dataclass
class Gap:
    concept: str
    score: float
    first_seen: float
    asked: int = 0


class InformationGapTracker:
    """Tracks what the system noticed it does not know, and asks about it."""

    #: One question every N turns at most. Asking more makes the agent feel
    #: like an interrogation rather than a conversation.
    COOLDOWN_TURNS = 4

    def __init__(self, path: Optional[str] = None) -> None:
        self.gaps: Dict[str, Gap] = {}
        self._origin_turn: Dict[str, int] = {}
        self._asked: Set[str] = set()
        self._last_ask_turn = -10_000
        self._mod_heads: Dict[str, Set[str]] = {}
        self.path = path
        if path and os.path.exists(path):
            self._load()

    def learned_modifiers(self, min_heads: int = 3) -> Set[str]:
        """Words seen in the pre-predicate modifier slot across >= min_heads heads."""
        return {w for w, heads in getattr(self, "_mod_heads", {}).items() if len(heads) >= min_heads}

    def _observe_modifiers(self, text: str) -> None:
        if not hasattr(self, "_mod_heads"):
            self._mod_heads = {}
        for _clause in re.split(r"[.!?;]+", (text or "").lower()):
            if re.match(r"\s*(?:what|who|which|where|when|why|how)\b", _clause):
                continue
            for _m in re.finditer(
                r"\b(?:is|are|was|were|be|been|being|seem|seems|seemed|feel|feels|"
                r"felt|look|looks|looked|sound|sounds|sounded)\s+"
                r"([a-z][a-z'\-]{2,})\s+([a-z][a-z'\-]{2,})\b",
                _clause,
            ):
                mod, head = _m.group(1), _m.group(2)
                if mod in ("a", "an", "the", "my", "your", "his", "her", "its",
                           "our", "their", "this", "that", "some", "any", "not"):
                    continue
                self._mod_heads.setdefault(mod, set()).add(head)

    # ── observation ────────────────────────────────────────────────────
    @staticmethod
    def candidate_terms(text: str, is_verb=None,
                        learned_modifiers: Optional[Set[str]] = None) -> List[str]:
        """Nameable content words, in order of appearance, deduped.

        `is_verb` is injected rather than hardcoded: the reader already owns a
        structural verb test (`comprehension._is_verb`), and a second private
        verb list here would be one more vocabulary to drift out of sync. With
        no callable supplied, only morphology is used.
        """
        # A COPULAR COMPLEMENT IS A PREDICATE, NOT A TOPIC. Measured: after the
        # turn "i think you are wrong about that", the next "what should we learn
        # next?" answered "two things are pulling at me: basalt and wrong" -- the
        # system offered to research an adjective the user used to judge it.
        # "X is <adj>" is one of the few frames a shallow parser reads reliably,
        # so it is a structural exclusion: the word filling the predicate slot
        # names a property of the subject, never a thing to go and learn about.
        # (Degree adverbs are skipped inside the frame: "i am really tired".)
        _predicates = set()
        _slot_mods = set(learned_modifiers or ())
        for _clause in re.split(r"[.!?;]+", (text or "").lower()):
            # ...but only in a DECLARATIVE clause. In "what is basalt used for"
            # the wh-word is the subject and `basalt` is the theme -- excluding
            # it would hide a real learning target, which is the opposite error
            # (measured: basalt disappeared from the curiosity queue).
            if re.match(r"\s*(?:what|who|which|where|when|why|how)\b", _clause):
                continue
            _predicates.update(re.findall(
                r"\b(?:is|are|was|were|be|been|being|seem|seems|seemed|feel|feels|"
                r"felt|look|looks|looked|sound|sounds|sounded)\s+"
                r"(?:(?:really|very|so|too|quite|pretty|rather|kind\s+of|sort\s+of)\s+)?"
                r"([a-z][a-z'\-]+)", _clause))
            for _mm in re.finditer(
                r"\b(?:is|are|was|were|be|been|being|seem|seems|seemed|feel|feels|"
                r"felt|look|looks|looked|sound|sounds|sounded)\s+"
                r"([a-z][a-z'\-]{2,})\s+([a-z][a-z'\-]{2,})\b",
                _clause,
            ):
                _m1, _m2 = _mm.group(1), _mm.group(2)
                if _m1 not in ("a", "an", "the", "my", "your", "his", "her", "its",
                               "our", "their", "this", "that", "some", "any", "not"):
                    _slot_mods.add(_m1)
                    _predicates.add(_m2)
        seen, out = set(), []
        for raw in re.findall(r"[a-zA-Z][a-zA-Z'\-]+", (text or "").lower()):
            w = raw.strip("'-")
            # A CONTRACTION IS GRAMMAR, NOT A CONCEPT. Measured: "that's" became a
            # curiosity gap and the self-report said "i'm currently trying to learn
            # that's". Any internal apostrophe is an inflection of a function word
            # or a possessive; the head noun is what could be a concept.
            if "'" in w:
                w = w.split("'")[0]
                if len(w) < 4:
                    continue
            if len(w) < 4 or w in _SKIP or w.endswith(_VERBISH):
                continue
            if w in _predicates or w in _slot_mods:
                continue
            if is_verb is not None:
                try:
                    if is_verb(w):
                        continue
                except Exception:
                    pass
            if w in seen:
                continue
            seen.add(w)
            out.append(w)
        return out

    @staticmethod
    def is_unknown(word: str, definitions, concept_keywords, props_rows=None,
                   has_edges=None) -> bool:
        """Unresolvable by every store the answer path can reach."""
        w = (word or "").lower()
        if not w:
            return False
        if definitions is not None:
            try:
                if (definitions.get(w) or "").strip():
                    return False
            except Exception:
                pass
        if props_rows:
            try:
                for row in props_rows:
                    if row and row[0] == w:
                        return False
            except Exception:
                pass
        ids = (concept_keywords or {}).get(w)
        if ids:
            # A NODE IS NOT KNOWLEDGE. The learning path creates a node for
            # almost every noun it hears, so treating "in _concept_keywords" as
            # known made every gap invisible (measured: six turns, zero gaps).
            # A concept counts as known only if it has a typed neighbourhood.
            if has_edges is not None:
                try:
                    return not bool(has_edges(w))
                except Exception:
                    return False
            return False
        return True

    def observe(self, text: str, turn: int, definitions=None,
                concept_keywords=None, props_rows=None,
                has_edges=None, is_verb=None) -> List[Gap]:
        """Register the gaps this utterance opened. Returns the new ones."""
        if not hasattr(self, "_origin_turn"):
            self._origin_turn = {}
        new: List[Gap] = []
        self._observe_modifiers(text)
        for w in self.candidate_terms(
            text, is_verb=is_verb, learned_modifiers=self.learned_modifiers()
        ):
            if w in self.gaps or w in self._asked:
                continue
            if not self.is_unknown(w, definitions, concept_keywords, props_rows,
                                   has_edges=has_edges):
                continue
            g = Gap(concept=w, score=1.0, first_seen=time.time())
            self.gaps[w] = g
            new.append(g)
            # Which turn opened this gap. A gap is only worth ASKING about while
            # it is still what we are talking about; otherwise the queue surfaces
            # a stale concept from an earlier topic ("what is water?" appended
            # "i don't have penguins yet").
            self._origin_turn.setdefault(w, turn)
        return new

    # ── asking ─────────────────────────────────────────────────────────
    def should_ask(self, turn: int) -> Optional[Gap]:
        """The single gap worth asking about THIS turn, or None.

        Scoped to the turn: a gap from an earlier topic is not a question about
        what is being discussed now. Measured defect: "what is water?" appended
        "i don't have penguins yet. what should I know about it?" because the gap
        queue is global while the conversation is not.
        """
        if not self.gaps:
            return None
        if turn - self._last_ask_turn < self.COOLDOWN_TURNS:
            return None
        live = [(w, g) for w, g in self.gaps.items()
                if self._origin_turn.get(w) == turn]
        if not live:
            return None
        best = max((g for _, g in live), key=lambda g: (g.score, g.first_seen))
        if best.score < 0.3:
            return None
        return best

    def ask_text(self, gap: Gap, statement: bool = True) -> str:
        if statement:
            return f"you mentioned {gap.concept} — what?"
        from ravana.chat.speech_plan import PreverbalIntent, realize_intent
        return realize_intent(PreverbalIntent(
            act="ask_curiosity", target=gap.concept, question=True
        ))

    def mark_asked(self, concept: str, turn: int) -> None:
        c = (concept or "").lower()
        self._asked.add(c)
        self._last_ask_turn = turn
        # A probed gap leaves the queue: `_asked` is the memory that keeps it
        # from being probed again. Keeping it in `pending` (halved) made the
        # queue grow forever and offered the same concept back on every cycle.
        g = self.gaps.get(c)
        if g is not None:
            g.asked += 1
        self.gaps.pop(c, None)
        self._save()

    def resolve(self, concept: str) -> None:
        """The system learned the term: the gap is closed."""
        c = (concept or "").lower()
        self.gaps.pop(c, None)
        self._save()

    def pending(self) -> List[str]:
        return [g.concept for g in
                sorted(self.gaps.values(), key=lambda g: -g.score)]

    # ── persistence ────────────────────────────────────────────────────
    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump({"asked": sorted(self._asked),
                           "gaps": {k: {"score": g.score,
                                        "asked": g.asked,
                                        "first_seen": g.first_seen}
                                    for k, g in self.gaps.items()}}, fh)
        except Exception:
            pass

    def _load(self) -> None:
        if not self.path:
            return
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            self._asked = set(data.get("asked", []))
            for k, v in (data.get("gaps", {}) or {}).items():
                self.gaps[k] = Gap(concept=k, score=float(v.get("score", 1.0)),
                                   first_seen=float(v.get("first_seen", 0.0)),
                                   asked=int(v.get("asked", 0)))
        except Exception:
            pass
