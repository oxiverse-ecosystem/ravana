"""Programming-construct knowledge, with sense tagging.

Why this exists
---------------
`code_learning.py` can explain a function it has learned verbatim, but it holds
no knowledge about *constructs* ("what does a for loop do"), so a coding question
returned whatever the general definition store had. Measured failure: "explain
what a for loop does" answered "a loop (knot) is one of the fundamental
structures used to tie knots" — the homograph, not a coding answer.

The mechanism
-------------
Code comprehension engages a domain-general reasoning system rather than the
language network (Ivanova et al. 2020, eLife 9:e58906; Liu & Bedny 2020, eLife
9:e59340), so construct knowledge is *declarative knowledge about a machine*, not
a lexical paraphrase. It is stored here as propositions keyed by construct, and
it is only reachable when the question is in the programming sense — otherwise
`loop` keeps meaning the knot, which is correct.

Sense rule
----------
  unambiguous  ("for loop", "if statement", "recursion", ...) -> always code
  ambiguous    ("loop", "list", "function", ...)               -> code only with
               a programming cue in the question, or a coding-domain default
  otherwise    -> Never answer: fall through to the normal definition path, so
               "what is a loop" still returns the knot.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

# Constructs that cannot mean anything else in ordinary English.
_UNAMBIGUOUS: Tuple[str, ...] = (
    "for loop", "while loop", "if statement", "else clause", "list comprehension",
    "recursion", "return statement", "boolean", "integer", "array",
)
# Constructs whose name is shared with another domain. These need a cue, except
# where the coding sense is the default reading of the bare question.
_AMBIGUOUS: Tuple[str, ...] = (
    "loop", "function", "variable", "list", "string", "class", "object",
    "module", "exception", "debugging", "syntax", "algorithm", "index",
    "argument", "parameter", "condition",
)
# Asked bare ("what is a function"), these read as coding to a person in a
# technical conversation; anything else requires a cue so ordinary English wins.
_CODING_DEFAULT: Tuple[str, ...] = ("function", "variable", "recursion")

# Domain cues. Construct names are deliberately NOT cues — "loop" was in this
# list at first, so "what is a loop" triggered its own code sense and answered
# with the programming definition instead of the knot. A construct cannot be
# evidence for its own disambiguation.
_CUES: Tuple[str, ...] = (
    "python", "code", "coding", "program", "programming", "script", "compile",
    "syntax", "algorithm", "debug", "runtime", "in code", "as code",
    "source code", "javascript", "java", "c++", "sql", "html", "api",
)


def _find_root() -> Optional[str]:
    """Walk up until data/corpora/programming_concepts.txt exists.

    Counting dirname() calls resolved one level short once and produced zero
    rows with no error; this cannot silently miss.
    """
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(d, "data", "corpora", "programming_concepts.txt")
        if os.path.exists(cand):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


class ProgrammingLexicon:
    """Construct -> definition, with a sense decision."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.concepts: Dict[str, str] = {}
        self.loaded = 0
        if path is None:
            root = _find_root()
            if not root:
                return
            path = os.path.join(root, "data", "corpora", "programming_concepts.txt")
        try:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 2:
                        continue
                    k, v = parts[0].strip().lower(), parts[1].strip()
                    if k and v:
                        self.concepts[k] = v
            self.loaded = len(self.concepts)
        except OSError:
            self.loaded = 0

    # -- sense ---------------------------------------------------------
    @staticmethod
    def _has_cue(question: str) -> bool:
        q = " " + question.lower().strip() + " "
        return any(" %s" % c in q or "%s " % c in q for c in _CUES)

    def subject_of(self, question: str) -> Optional[str]:
        """Longest construct named in the question, if it is in coding sense."""
        q = " " + " ".join(question.lower().split()) + " "
        cue = self._has_cue(question)
        best: Optional[str] = None
        for name in self.concepts:
            if " %s " % name not in q:
                continue
            if name in _UNAMBIGUOUS:
                ok = True
            elif name in _CODING_DEFAULT:
                # Bare coding default only when no other-domain word is present.
                ok = cue or not any(w in q for w in (
                    " knot", " rope", " wave", " math", " mathematical",
                    " shopping", " grocery", " dna", " gene", " organ",
                    " protein", " cell", " biology", " wine", " bridle",
                ))
            else:
                ok = cue
            if ok and (best is None or len(name) > len(best)):
                best = name
        return best

    def answer(self, question: str, max_words: int = 34) -> Optional[str]:
        """The construct's definition as a sentence, or None if not code sense."""
        name = self.subject_of(question)
        if not name:
            return None
        definition = self.concepts.get(name)
        if not definition:
            return None
        words = definition.split()
        if len(words) > max_words:
            definition = " ".join(words[:max_words]).rstrip(",;:") + "."
        return definition

    def names(self) -> List[str]:
        return sorted(self.concepts)
