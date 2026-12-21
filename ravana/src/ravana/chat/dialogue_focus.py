"""Dialogue focus: what the last turns were about, so pronouns and "that" resolve.

Measured 2026-12-16, three turns deep:

    U: i have a dog named biscuit
    A: noted - i'll remember your dog is biscuit.
    U: how old is he?
    A: Old habits can be like old friends.        <- "he" resolved to nothing, and
                                                     "old" became the topic
    U: why do rivers flood?
    A: A flood happens when water overflows ...
    U: and why does that matter?
    A: ... what i do know: matter is In physical science, matter is anything
       that has mass ...                          <- "that" became the WORD "matter"

Both failures are the same one: a deictic term is treated as a content word. A
listener resolves it against the discourse focus before parsing (Clark 1996,
*Using Language*, on given/new and bridging; Grosz, Joshi & Weinstein 1995 on
centering - the CENTER of the previous utterance is what a pronoun most likely
denotes). **[M]** the mapping to a focus stack is engineering, not a claim about
brains.

Nothing here is authored prose: the tracker stores what the user named and what the
last answer was about, and substitution is mechanical.
"""
from __future__ import annotations

import re
from typing import Optional

_PRONOUNS = ("he", "she", "him", "her", "his", "hers", "they", "them", "their")
_NAMED = re.compile(r"\b(?:named|called)\s+([a-z][a-z'-]{1,20})\b", re.I)
_PROPER = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,15})\b")
#: A follow-up frame whose subject is anaphoric: "why does THAT matter", "what
#: about THIS", "how is THAT possible".
_DEICTIC_FRAME = re.compile(
    r"\b(?:why|how|what|when|where|does|do|did|is|was|about)\b[^?.!]{0,24}?"
    r"\b(that|this|it)\b", re.I)


class DialogueFocus:
    """Two slots and two rules. Small on purpose: a focus stack that cannot be
    inspected is worse than none."""

    def __init__(self) -> None:
        self.entity: str = ""       # what the user last named ("biscuit")
        self.topic: str = ""        # what the last answer was about ("rivers flood")

    # ── observe ──────────────────────────────────────────────────────────────
    def observe(self, user_text: str, answer_text: str, question_topic: str = "") -> None:
        m = _NAMED.search(user_text or "")
        if m:
            self.entity = m.group(1)
        else:
            # fall back to a proper noun that is not sentence-initial
            for cand in _PROPER.findall(user_text or ""):
                if cand.lower() not in ("i",):
                    self.entity = cand
                    break
        if question_topic:
            # A topic is a short noun phrase, not a clause: a 6-word topic that is
            # itself a mangled sentence is how the snowball started. Keep at most
            # four content words, and never extend an existing topic.
            words = [w for w in re.findall(r"[a-z][a-z'-]+", question_topic.lower())
                     if w not in ("the", "a", "an", "of", "in", "on", "for", "and",
                                  "or", "to", "by", "with", "from", "as", "at",
                                  "does", "do", "did", "is", "are", "was", "were",
                                  "that", "this", "it", "any", "them", "they")]
            if words:
                self.topic = " ".join(words[:4])

    # ── resolve ──────────────────────────────────────────────────────────────
    def resolve(self, text: str) -> str:
        t = (text or "").strip()
        if not t:
            return t
        # Source-monitoring invariant (Johnson et al. 1993): a `Speaker: text`
        # transcript line is an episodic record, not the current addressee's
        # query. Rewriting its pronouns corrupts the evidence before ingestion
        # (measured: "my family's ... their love" -> "been love"). Leave the
        # recorded surface form untouched.
        if re.match(r"^\s*[A-Z][a-z]{1,20}:\s+\S", t):
            return t
        low = t.lower()
        # 1) "how old is he?" -> "how old is biscuit?"
        # Only singular pronouns have a singular named entity antecedent; plural
        # `they/them/their` must not collapse onto one entity (number agreement,
        # Chomsky 1981; centering, Gordon et al. 1993).
        _singular = ("he", "she", "him", "her", "his", "hers")
        _pron = re.search(r"\b(?:%s)\b" % "|".join(_singular), low)
        if _pron:
            # SAME-UTTERANCE ANTECEDENT WINS. Measured: "who is pora and where is
            # she?" bound "she" to the PREVIOUS turn's entity (mochi), producing
            # "i don't know where mochi is yet" -- while the sentence itself named
            # pora two words earlier. A pronoun prefers the nearest preceding
            # mention in its own sentence (centering: the centre of the CURRENT
            # utterance), and only falls back to the cross-turn focus.
            _pre = low[: _pron.start()]
            _cand = re.findall(
                r"\b(?:who\s+is|is\s+it)\s+([a-z][a-z'-]{2,20})"
                r"|\bmy\s+[a-z][a-z'-]*\s+(?:is\s+)?(?:named|called)\s+([a-z][a-z'-]{2,20})"
                r"|\bmy\s+[a-z][a-z'-]*\s+([a-z][a-z'-]{2,20})\s*,",
                _pre,
            )
            _same = ""
            for _a, _b, _c in _cand:
                _same = _a or _b or _c or _same
            if _same and _same not in ("been", "being", "having"):
                t = t[: _pron.start()] + _same + t[_pron.end():]
                return t
            # only when the pronoun stands for the focus entity, not when the user
            # is naming a second one ("she said she likes it" is left alone)
            if self.entity and not _NAMED.search(low) and len(low.split()) <= 8:
                t = re.sub(r"\b(?:%s)\b" % "|".join(_singular),
                           self.entity, t, count=1, flags=re.I)
                return t
        # 2) A deictic is NOT rewritten into the text.
        #
        # MEASURED DEFECT (baseline run, 6-turn thread): substituting the topic
        # string produced "and how does rivers flood affect the farmland around
        # them?" -- ungrammatical, and worse, that text became the NEXT turn's
        # focus topic, so by turn 4 the "topic" was a whole mangled clause
        # ("the soil rivers flood affect the farmland around them gets left
        # behind"). A proper noun substitutes cleanly; a clause does not.
        #
        # So the deictic stays in the surface string and travels as a HINT that
        # grounding may use when its own parse yields no content subject.
        return t

    def deictic_subject(self, text: str) -> str:
        """The focus topic, if this turn refers back with that/this/it."""
        if not self.topic:
            return ""
        m = _DEICTIC_FRAME.search(text or "")
        if m and m.group(1).lower() in ("that", "this", "it"):
            return self.topic
        return ""
