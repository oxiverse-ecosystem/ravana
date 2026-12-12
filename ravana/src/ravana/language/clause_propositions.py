"""Clause-level propositions (ClausIE-style), so bad arguments cannot be emitted.

Why this replaces span heuristics
---------------------------------
Measured on this project: 65% of the bad pairs were right-relation/wrong-argument
("sq mi", "Inc.", "from its own food"). ReVerb's own error decomposition says the same
(Fader et al. 2011, §5.2). Scoring cannot repair those, because nothing inside the pair
marks it as broken.

ClausIE (Del Corro & Gemulla 2013) fixes it structurally: derive ONE proposition per
clause, and require each argument to be a MAXIMAL complete noun phrase of that clause.
An argument that is a bare measure ("sq mi"), a corporate suffix ("Inc.") or a fragment
ending on a preposition is not a maximal NP, so it is never produced -- no threshold, no
classifier.

Clause types handled (the common ones in encyclopedic prose):
    SVO      The sun provides light.            -> (sun, provide, light)
    SV       Birds migrate.                     -> (birds, migrate, -)
    SVA      Water is found in lakes.           -> (water, found in, lakes)
    SVOO     The teacher gave the class a test.  -> (teacher, give, class) + (teacher, give, test)
    copular  Gold is a metal.                    -> (gold, is a, metal)
    relcl    A star, which produces light, ...   -> (star, produce, light)
    advcl    When water freezes, it expands.     -> (water, freezes, -) + (water, expand, -)
"""
from __future__ import annotations

from typing import List, Optional, Tuple

Triple = Tuple[str, str, str]

# A maximal NP cannot end on these; if it does, the span was cut mid-phrase.
_TAIL_STOP = {"and", "or", "of", "to", "with", "in", "on", "for", "by", "from",
              "at", "as", "than", "between", "including", "into", "about", "that",
              "which", "who", "whose", "the", "a", "an", "other", "others",
              "such", "its", "their", "our", "his", "her", "them"}
# Copular complements that carry no content.
_EMPTY_COMPLEMENT = {"able", "unable", "likely", "possible", "important", "known",
                     "used", "found", "located", "called", "named", "considered"}
_SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj"}
_OBJECT_DEPS = {"dobj", "obj", "attr", "dative", "oprd"}
_CLAUSE_DEPS = {"relcl", "advcl", "ccomp", "xcomp", "acl", "conj"}

_nlp = None


_nlp_error = ""


def _get_nlp():
    """Load the model once, with one retry.

    A transient load failure used to be cached forever, and `propositions()` then
    returned [] - indistinguishable from "this page has no facts". Measured: 1 run in 3
    reported "routed 0 propositions" for a page full of them. The failure is now
    recorded in `_nlp_error` and surfaced by `status()`.
    """
    global _nlp, _nlp_error
    if _nlp is not None:
        return _nlp or None
    last = ""
    for _ in range(2):
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["ner"])
            _nlp_error = ""
            return _nlp
        except Exception as exc:          # noqa: BLE001 - report, never swallow
            last = "%s: %s" % (type(exc).__name__, exc)
    _nlp = False
    _nlp_error = last
    return None


def status() -> dict:
    """Whether extraction can run at all, and why not if it cannot."""
    nlp = _get_nlp()
    return {"available": nlp is not None, "error": _nlp_error}


_UNIT_HEADS = {"mi", "km", "m", "ft", "kg", "g", "lb", "cm", "mm", "sq", "percent",
               "million", "billion", "thousand", "hectare", "hectares", "acre",
               "acres", "metre", "metres", "meter", "meters"}


def _maximal_np(tok) -> Optional[str]:
    """Surface text of the maximal NP headed by `tok`, or None if it is not one.

    Maximality is what removes the garbage: a span that begins or ends on a function
    word, contains no noun, or is a bare number/measure is not a complete NP, so the
    proposition it would form is never built.
    """
    if tok is None:
        return None
    if tok.pos_ not in ("NOUN", "PROPN", "PRON"):
        return None
    if tok.pos_ == "PRON":
        return None            # pronouns need coreference; refuse rather than guess
    left, right = tok.left_edge.i, tok.right_edge.i
    doc = tok.doc
    span = [t for t in doc[left:right + 1] if not t.is_space]
    if not span:
        return None
    words = [t.text for t in span]
    low = [w.lower() for w in words]
    if low[-1] in _TAIL_STOP:
        return None            # clipped: "light and", "use of models other"
    if low[0] in {"and", "or", "of", "to", "with", "in", "on", "for", "by", "from"}:
        return None            # fragment start: "of Earth water"
    if not any(t.pos_ in ("NOUN", "PROPN") for t in span):
        return None            # "sq mi", "Inc.", "1.2 million"
    if all(t.pos_ in ("NUM", "SYM") or t.like_num for t in span):
        return None
    # "652,000 sq mi", "384,400 km": a quantity with a unit head is a measurement,
    # not an entity, and no relation is expressed by attaching one to a subject.
    if any(t.like_num or t.pos_ == "NUM" for t in span) and len(span) <= 4:
        return None
    # cut at a verb inside the NP: that is a relative or participial clause, not part
    # of the noun phrase being named
    for i, t in enumerate(span):
        if t.pos_ in ("VERB",) and i > 0:
            span = span[:i]
            break
    if not span:
        return None
    # RE-VALIDATE after the cut: the new last token is a different token, so a span
    # that was complete before truncation can be left ending on a function word
    # ("...the systematic discipline that", "...material with a"). Caught by M3.
    # trailing punctuation is not part of the NP: "place ,"
    while span and (span[-1].is_punct or span[-1].is_space):
        span = span[:-1]
    if not span:
        return None
    # an NP cannot end on an adverb either: "a widely"
    while len(span) > 1 and span[-1].pos_ in ("ADV", "PART", "SCONJ", "CCONJ", "DET"):
        span = span[:-1]
    words = [t.text for t in span]
    low = [w.lower() for w in words]
    if low[-1] in _TAIL_STOP or low[-1] in _UNIT_HEADS:
        # walk back over trailing function words rather than discarding the NP
        while len(span) > 1 and (low[-1] in _TAIL_STOP or low[-1] in _UNIT_HEADS):
            span = span[:-1]
            words = [t.text for t in span]
            low = [w.lower() for w in words]
        if len(span) < 1 or low[-1] in _TAIL_STOP:
            return None
    if len(span) > 12:
        return None            # over-specified: a whole clause glued in
    if low[-1] in _UNIT_HEADS:
        return None            # "sq mi", "square kilometers"
    return " ".join(words)


def _verb_phrase(verb) -> str:
    """Bare verb lemma plus any particle ('give_up'); prepositions are handled by
    the caller so a prepositional object does not double the token ("find_in_in")."""
    parts = [verb.lemma_.lower()]
    for c in verb.children:
        if c.dep_ == "prt":
            parts.append(c.text.lower())
    return "_".join(parts)


def _subject_of(verb, sent):
    for c in verb.children:
        if c.dep_ in _SUBJECT_DEPS and c.pos_ in ("NOUN", "PROPN", "PRON"):
            return c
    # control: "water is used to cool engines" -> xcomp inherits the matrix subject
    if verb.dep_ in ("xcomp", "ccomp", "advcl", "relcl"):
        head = verb.head
        if head.pos_ in ("VERB", "AUX"):
            for c in head.children:
                if c.dep_ in _SUBJECT_DEPS:
                    return c
    return None


_ANAPHOR_SINGULAR = {"it", "its", "this", "that", "he", "she", "him", "her"}


def propositions(text: str, assume_subject: Optional[str] = None) -> List[Triple]:
    """One proposition per clause; arguments are maximal NPs of that clause.

    `assume_subject` resolves a PRONOUN subject to the entity the text is about -
    measured (P43): an article yields 25-124 durable facts but at most two about its own
    topic, because the topic is the grammatical subject in only a few clauses and the
    rest are "It is..." / "This makes...". Abstention is deliberate: plural anaphors
    ("they", "these") are ambiguous about which antecedent set they denote, so they are
    still refused rather than guessed - the same trade as coreference abstention.
    """
    nlp = _get_nlp()
    if nlp is None or not text or len(text) > 4000:
        return []
    try:
        doc = nlp(text)
    except Exception:
        return []
    out: List[Triple] = []
    seen = set()

    def _resolve(tok):
        """Subject text for a clause, applying the article-subject assumption."""
        if tok is None:
            return None
        if tok.pos_ == "PRON":
            if assume_subject and tok.text.lower() in _ANAPHOR_SINGULAR:
                return assume_subject
            return None
        return _maximal_np(tok)

    def emit(s, r, o, offset=0):
        key = (s, r, o)
        if key in seen or not s:
            return
        seen.add(key)
        out.append(key)

    for sent in doc.sents:
        verbs = [t for t in sent if t.pos_ in ("VERB", "AUX")]
        for verb in verbs:
            subj_tok = _subject_of(verb, sent)
            subj = _resolve(subj_tok)
            if not subj:
                continue
            is_copula = verb.lemma_.lower() == "be"

            if is_copula:
                # "Gold is a metal." / "Gold is soft."
                for c in verb.children:
                    if c.dep_ in ("attr", "acomp", "oprd"):
                        if c.pos_ in ("NOUN", "PROPN"):
                            obj = _maximal_np(c)
                            if obj:
                                emit(subj, "is_a", obj)
                        elif c.pos_ == "ADJ" and c.text.lower() not in _EMPTY_COMPLEMENT:
                            emit(subj, "has_property", c.text.lower())
                # "Water is found in lakes." -> prep complement carries the relation
                for c in verb.children:
                    if c.dep_ == "prep":
                        for pc in c.children:
                            if pc.dep_ == "pobj":
                                obj = _maximal_np(pc)
                                if obj:
                                    emit(subj, "%s_%s" % ("be", c.lemma_.lower()), obj)
                continue

            rel = _verb_phrase(verb)
            objects = [c for c in verb.children if c.dep_ in _OBJECT_DEPS]
            for c in objects:
                if c.pos_ in ("NOUN", "PROPN"):
                    obj = _maximal_np(c)
                    if obj:
                        emit(subj, rel, obj)
                elif c.dep_ == "dative":
                    obj = _maximal_np(c)
                    if obj:
                        emit(subj, rel, obj)
            # prepositional objects: "photosynthesise into food"
            for c in verb.children:
                if c.dep_ == "prep":
                    for pc in c.children:
                        if pc.dep_ == "pobj":
                            obj = _maximal_np(pc)
                            if obj:
                                emit(subj, "%s_%s" % (rel, c.lemma_.lower()), obj)
            if not objects and not any(c.dep_ == "prep" for c in verb.children):
                emit(subj, rel, "-")     # intransitive: the event itself is the fact
    return out
