"""Propositions learned at runtime — so a new fact can be COMPOSED, not recited.

The gap this closes
-------------------
Everything learned at inference time is stored as a whole definition string in
`engine._definitions`. The composer reads `data/props.jsonl`, a file built
offline, so a subject learned in conversation can only be answered by reciting
its stored sentence — recitation measured at 1.00 for exactly those subjects.

Harvesting turns each new definition into (subject, relation, target) rows so the
composer can build an answer from parts. Deliberately regex-based and offline of
spaCy: this runs inside a chat turn, and spaCy is a build-time dependency of the
extractor, not a runtime one.

Precision over recall: a missed relation costs a recitation, an invented one
costs a false answer. Every frame here is a narrow surface pattern.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

STORE = "props_learned.jsonl"

# (pattern, relation, group index holding the target)
_FRAMES: Tuple[Tuple[str, str, int], ...] = (
    (r"\bmade (?:of|from)\s+(.+?)(?:[.;,]|$)", "made_of", 1),
    (r"\b(?:is|are) (?:composed|formed) (?:of|from)\s+(.+?)(?:[.;,]|$)", "made_of", 1),
    # "is used for X" and the bare "tool used for X" both occur: the definition
    # stored at runtime is often the taught fragment WITHOUT the copula
    # ("a small metal tool used for cutting rope"), and requiring "is used" made
    # the extractor return NOTHING for those subjects — measured: a taught term
    # produced 0 propositions and could only ever be recited.
    (r"\bused (?:for|to)\s+(.+?)(?:[.;,]|$)", "used_for", 1),
    (r"\bserves (?:to|as)\s+(.+?)(?:[.;,]|$)", "used_for", 1),
    (r"\b(?:causes?|results? in|leads? to|produces?)\s+(.+?)(?:[.;,]|$)", "causes", 1),
    (r"\b(?:contains?|consists? of|includes?|comprises?)\s+(.+?)(?:[.;,]|$)", "has_part", 1),
    (r"\b(?:is|are) (?:found|located) in\s+(.+?)(?:[.;,]|$)", "located_in", 1),
    (r"\bpart of\s+(.+?)(?:[.;,]|$)", "part_of", 1),
)

# A relation whose "target" is a bare verb phrase reads badly: "used to eat" is
# fine, "used for eating quickly before winter" is a sentence fragment. Cap it.
MAX_TARGET_WORDS = 8
_BAD_TAIL = {"the", "a", "an", "of", "to", "and", "or", "with", "in", "on", "for",
             "by", "as", "that", "which", "it", "its", "their", "his", "her"}


def _clean(target: str) -> Optional[str]:
    t = " ".join(target.strip().strip(",;.").split())
    if not t:
        return None
    # A TARGET IS A NOUN PHRASE, NOT A CLAUSE. Measured: correcting the system
    # ("that's wrong, bees eat honey not nectar") stored the target
    # "honey not nectar you are wrong", which was then ASSERTED back as
    # "Bees eat honey not nectar you are wrong." A clause marker, a contrastive
    # "not", or a subject+auxiliary pair ends the phrase.
    import re as _re2
    _cut = _re2.search(r"\b(?:not|but|and|because|which|that|who|you|we|they|"
                       r"i)\s+(?:are|is|am|was|were|do|does|did|have|has|"
                       r"had|will|would|can|could)\b|\b(?:not|but)\b", t, _re2.I)
    if _cut:
        t = t[:_cut.start()].strip(" ,;.")
        if not t:
            return None
    words = t.split()
    if len(words) > MAX_TARGET_WORDS:
        words = words[:MAX_TARGET_WORDS]
        # CUT AT A PHRASE BOUNDARY. A blind 8-word cut severed modifiers from
        # their heads: "viscosity due to its relatively low" (silica content
        # lost), "precipitation in the form of drizzle or very". Back off to the
        # last preposition/conjunction so the stored phrase is complete.
        # The whole closed-class preposition set, not a sample: "within" was
        # missing, so a 15-word target cut at "of" five words later and stored
        # "upstream water within the confines" -- the dangling PP this rule
        # exists to prevent. A closed class is structural vocabulary, so listing
        # it fully costs nothing and closes the gap by construction.
        _CUT = {"of", "in", "on", "to", "for", "with", "by", "from", "as",
                "at", "due", "and", "or", "such", "within", "into", "onto",
                "over", "under", "through", "about", "upon", "across", "along",
                "around", "behind", "beyond", "during", "without", "between",
                "among", "against", "toward", "towards", "per", "via"}
        # CUT AT THE HEAD PHRASE, NOT "AT" THE PREPOSITION.
        # Measured 2026-12-16: "Drainage divides keep rivers separated ... and
        # causes upstream water within the confines of the divide to fall ..."
        # stored the target "upstream water within the confines" -- the old rule
        # backed off TO the last preposition, which keeps a PP whose own
        # complement was severed ("within the confines" of WHAT?). That fragment
        # was then served as the CAUSE in "why do rivers flood?". Stopping at the
        # first preposition after the head keeps a complete noun phrase
        # ("upstream water") and never leaves a dangling modifier.
        _end = None
        for _i in range(1, len(words)):
            if words[_i].lower() in _CUT:
                _end = _i
                break
        if _end:
            words = words[:_end]
        while words and words[-1].lower() in (_CUT | {"the", "a", "an"}):
            words.pop()
        t = " ".join(words)
    # Truncation can land on a function word. Dropping the whole row was the
    # wrong repair: "the highest density of any stable element and" ends on
    # "and" only because the cap fell there, and the sentence was thrown away.
    while t.split() and t.split()[-1].lower() in _BAD_TAIL:
        t = " ".join(t.split()[:-1])
    if not t:
        return None
    if len(t) < 3:
        return None
    return t


#: A hypernym is a NOUN PHRASE. Measured junk stored as is_a targets:
#: "zorblat causes rust when it touches iron" (the whole clause), "small metal
#: tool used for cutting rope" (a fragment of someone else's definition). Both
#: were rendered as identity claims ("zorblat is a small metal tool").
_HYPERNYM_MAX_WORDS = 5
_HYPERNYM_CLAUSE_CUES = (" causes ", " when ", " that ", " which ", " if ",
                         " because ", " while ", " then ", " is ", " are ")


def _norm_surface(text: str) -> str:
    """Fold orthographic variation before a containment test (see composer)."""
    t = (text or "").lower()
    t = re.sub(r"[\u2010-\u2015/\u2019'\u201c\u201d]", " ", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


def evidence_names_subject(subject: str, evidence: str) -> bool:
    """Does the evidence actually name the subject it is filed under?

    WRITE-TIME INVARIANT. Measured: en.wikipedia rows had 6.9% subject support
    and corpus rows 0%, because a page-summary pipeline extracted the subject
    from one part of the page and stored a 120-char snippet from another. Such a
    row can never be verified, so it can never be spoken -- storing it only
    guarantees it will be filtered again on every read.
    """
    s = _norm_surface(subject)
    e = _norm_surface(evidence)
    if not s or not e:
        return False
    return s in e


def plausible_hypernym(target: str) -> bool:
    t = " " + (target or "").strip().lower() + " "
    words = [w for w in t.split() if w]
    if not words or len(words) > _HYPERNYM_MAX_WORDS:
        return False
    if any(cue in t for cue in _HYPERNYM_CLAUSE_CUES):
        return False
    # A clause boundary inside the phrase means it was never a noun phrase.
    if any(w in {"causes", "cause", "leads", "makes", "becomes", "touches"}
           for w in words):
        return False
    return True


def extract(subject: str, definition: str) -> List[Tuple[str, str]]:
    """(relation, target) pairs for a definition. Narrow frames only."""
    low = " " + definition.lower().strip() + " "
    out: List[Tuple[str, str]] = []
    seen = set()
    # identity: "X is a Y" -> is_a Y (head noun plus modifiers, before any that/which)
    m = re.search(r"\b(?:is|are)\s+(?:a|an|the)\s+([^.;,]+)", low)
    if not m:
        # A definition stored from conversation is often just the fragment "a
        # small metal tool used for cutting rope", with no copula at all.
        m = re.match(r"\s*(?:a|an|the)\s+([^.;,]+)", low)
    if m:
        # is_a is a HYPERNYM edge, so the target is the head noun plus its
        # modifiers, cut before complements and relative clauses. Measured
        # trade-off (14,344 rows, 6,327 is_a): 2,595 rows would keep their full
        # complement ("luminous sphere of plasma held together by gravity").
        # The full phrase reads fine in a sentence but never links to another
        # node -- "of plasma ..." is not a concept, "sphere" is -- and the
        # connectedness of the graph is what makes it usable for analogy and
        # inference. The full text is NOT lost: `_definitions` keeps the
        # original definition string, which is what definition answers render.
        head = re.split(r"\b(?:that|which|who|with|used|found|made|of)\b",
                        m.group(1))[0]
        head = head[:60].strip()
        h = _clean(head)
        if h and plausible_hypernym(h):
            out.append(("is_a", h))
            seen.add(("is_a", h))
    for pattern, rel, gi in _FRAMES:
        m = re.search(pattern, low)
        if not m:
            continue
        t = _clean(m.group(gi))
        if t and (rel, t) not in seen:
            out.append((rel, t))
            seen.add((rel, t))
    return out


_REL_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    (" causes ", "causes"), (" cause ", "causes"),
    (" produces ", "causes"), (" produce ", "causes"),
    (" leads to ", "causes"), (" results in ", "causes"),
    (" is used for ", "used_for"), (" are used for ", "used_for"),
    (" is used to ", "used_for"), (" are used to ", "used_for"),
    # VOICE MATTERS. "is used for" is passive (the subject is the instrument);
    # "X uses Y" is active (the subject is the user). Mapping both to used_for
    # inverted the argument order, and the composer then asserted
    # "It is used for <user>" -- a false proposition manufactured by the cue
    # table. Active voice maps to `use`, which _GENERIC already renders as
    # "X uses Y".
    (" uses ", "use"), (" use ", "use"),
    (" is made of ", "made_of"), (" are made of ", "made_of"),
    (" is made from ", "made_of"), (" are made from ", "made_of"),
    (" contains ", "has_part"), (" contain ", "has_part"),
    (" includes ", "has_part"), (" include ", "has_part"),
    (" have ", "has_part"), (" has ", "has_part"),
    (" is found in ", "located_in"), (" are found in ", "located_in"),
    (" is part of ", "part_of"), (" are part of ", "part_of"),
)

_SUBJECT_STOP = {"a", "an", "the", "this", "that", "these", "those", "it", "they",
                 "i", "we", "you", "he", "she"}
_QUESTION_START = ("what", "who", "why", "how", "when", "where", "which", "does",
                   "do", "did", "is", "are", "was", "were", "can", "could", "should")


_NON_VERB_STOP = {
    "a", "an", "the", "this", "that", "these", "those", "it", "they", "i", "we",
    "you", "he", "she", "my", "your", "our", "their", "his", "her", "its",
    "is", "are", "was", "were", "be", "am", "been", "being",
    "can", "could", "will", "would", "should", "may", "might", "must",
    "do", "does", "did", "not", "no", "yes", "and", "or", "but", "so", "yet",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "through", "over", "under", "around", "about", "between", "among",
    "which", "who", "whom", "whose", "what", "why", "how", "when", "where",
    "very", "too", "also", "just", "often", "always", "never", "usually",
    "sometimes", "typically", "generally", "there", "here", "more", "most",
    "some", "many", "few", "all", "every", "each", "both", "such",
}
_SVO_PREPS = {
    "in", "at", "on", "with", "to", "for", "by", "into", "through", "from",
    "over", "under", "around", "of", "near", "across", "against", "during",
}
#: Tokens that open the OBJECT, so the word before them is the predicate.
_OBJ_OPENERS = {
    "a", "an", "the", "many", "much", "some", "all", "more", "most", "several",
    "every", "each", "any", "no", "every", "its", "their", "his", "her", "our",
    "your", "my", "this", "these", "those", "what",
}

_ADVERB_SKIP = {
    "often", "always", "never", "usually", "typically", "generally",
    "sometimes", "also", "just", "really", "actually", "mostly", "only",
}


def _extract_svo_construction(
    t: str, pos_map: Optional[Dict[str, str]] = None
) -> List[Tuple[str, str, str]]:
    """Construction-Grammar SVO fallback for arbitrary verbs (LIFG/pSTG analog).

    Extracts (subject, verb[_prep], object) when a declarative sentence uses
    an open-vocabulary verb outside `_REL_KEYWORDS` (e.g. "bees pollinate
    flowers", "cheetahs run at 70 mph", "dolphins sleep with one eye open").
    """
    raw_tokens = [w.strip(",;:!.") for w in t.split()]
    tokens = [w for w in raw_tokens if w]
    if len(tokens) < 3:
        return []
    first_low = tokens[0].lower()
    # "A cell membrane controls ..." and "The heart pumps blood" are the most
    # ordinary declaratives there are; rejecting a determiner-initial sentence
    # here made the SVO path unreachable for them.
    if first_low in _QUESTION_START:
        return []
    if first_low in (_SUBJECT_STOP - {"a", "an", "the"}):
        return []

    pm = pos_map or {}
    # HYPOTHESES, then one choice. Scanning slots left to right and taking the
    # first "verb" made "coral reefs support many species" a claim about coral
    # (verb "reefs"). Every slot that could carry the predicate is scored, and
    # the object opener decides.
    best = None
    best_score = -99.0
    limit = min(len(tokens) - 1, 6)
    for idx in range(1, limit):
        w_low = tokens[idx].lower()
        if not re.match(r"^[a-z]{2,}$", w_low):
            continue
        if w_low in _ADVERB_SKIP or w_low in _NON_VERB_STOP:
            continue
        pos = (pm.get(w_low) or "").lower()
        if pos in ("adj", "adv", "prep", "det", "pron", "conj", "noun"):
            continue
        subj_words = [
            w.lower() for w in tokens[:idx]
            if w.lower() not in _SUBJECT_STOP and w.lower() not in _ADVERB_SKIP
        ]
        if not subj_words:
            continue
        nxt = tokens[idx + 1].lower() if idx + 1 < len(tokens) else ""
        # POSITION DOMINATES. The predicate of an English declarative is almost
        # always the first verb after the subject NP, so an early slot must beat
        # a later one that merely happens to sit before a preposition. Measured
        # before this: "trees absorb water through their roots" chose "water"
        # as the verb (it is followed by "through") and stored the subject as
        # "trees absorb".
        if idx == 1:
            score = 2.5
        elif idx == 2:
            score = 1.0
        else:
            score = 0.2
        if pos == "verb":
            score += 1.5                      # the lexicon knows this word
        if nxt in _OBJ_OPENERS:
            score += 2.0                      # pumps | blood, support | many
        if nxt in _SVO_PREPS:
            score += 0.8                      # sleep | with one eye
        if w_low.endswith(("s", "ed", "ize", "ise", "ify")):
            score += 0.6                      # 3sg / past morphology
        if w_low in _SVO_PREPS:
            # A preposition is not the predicate. Measured: "Tundra is found
            # near the poles" chose "near" as the verb because a determiner
            # followed it, and stored the subject as "is found".
            score -= 1.5
        if len(subj_words) >= 2:
            score += 0.3                      # prefer a real NP over one word
        if score > best_score:
            best_score = score
            best = (idx, w_low, subj_words)
    if best is None or best_score < 1.5:
        return []
    idx, w_low, subj_words = best
    subj = " ".join(subj_words[-2:])
    if len(subj) < 3 or subj in ("there", "here"):
        return []

    rel = w_low
    tgt_start = idx + 1
    if tgt_start + 1 < len(tokens) and tokens[tgt_start].lower() in _SVO_PREPS:
        rel = f"{w_low}_{tokens[tgt_start].lower()}"
        tgt_start += 1
    target = _clean(" ".join(tokens[tgt_start:]))
    if not target:
        return []
    return [(subj, rel, target)]



#: Auxiliaries that leak into the subject when the predicate is passive.
#: Measured both ways: "Basalt is formed from lava" -> subject "basalt is", and
#: "Tundra is found near the poles" -> subject "is found".
_AUX_TAIL = {"is", "are", "was", "were", "am", "be", "been", "being",
             "has", "have", "had", "can", "could", "will", "would", "may",
             "might", "must", "should", "does", "do", "did"}

#: Verb+particle forms that mean a relation the composer already knows how to
#: say. Passive voice states the same relation, so it is folded rather than
#: stored as a new one ("grows_on" and "grows_in" are one fact about location).
_REL_CANON = {
    "formed_from": "made_of", "formed_by": "made_of", "made_from": "made_of",
    "made_out_of": "made_of", "composed_of": "made_of", "consists_of": "made_of",
    "comprised_of": "made_of", "built_from": "made_of",
    "used_in": "used_for", "used_as": "used_for", "used_to": "used_for",
    "used_by": "used_for", "utilized_for": "used_for",
    "grows_on": "grows_in", "grow_on": "grows_in", "grows_at": "grows_in",
    "grow_in": "grows_in", "grow_at": "grows_in", "grows_near": "grows_in",
    "found_in": "located_in", "located_at": "located_in",
    "situated_in": "located_in", "occurs_in": "located_in",
    "found_near": "located_in", "found_on": "located_in",
    "found_at": "located_in",
    "lives_on": "lives_in", "live_in": "lives_in", "inhabits": "lives_in",
    "feeds_on": "eats", "feeds": "eats",
    "is_part_of": "part_of", "belongs_to": "part_of",
}

#: Relation names that are VOCABULARY, not surface morphology: never lemmatised.
_CANON_RELATIONS = {
    "is_a", "subclass_of", "instance_of", "kind_of", "type_of", "causes",
    "used_for", "has_part", "part_of", "located_in", "made_of",
    "has_property", "produces", "requires", "eats", "lives_in", "border_to",
    "grows_in", "composed_of",
}

#: Framing that makes a predicate a PROPERTY claim rather than an identity:
#: "Osmium has the highest density" is not "osmium is a density".
_SUPERLATIVE_OPEN = ("the highest", "the lowest", "the largest", "the smallest",
                     "the biggest", "the longest", "the deepest", "the widest",
                     "the heaviest", "the fastest", "the slowest", "the oldest",
                     "the most", "the least", "a high", "a low", "a very high",
                     "a very low", "an unusually")

#: Copula predicates that belong to another rule, so the identity rule must not
#: swallow them into "X is a used for Y".
_NOT_IDENTITY_OPEN = ("used", "made", "formed", "found", "located", "situated",
                      "known", "called", "named", "part of", "able", "likely",
                      "also", "not", "one of", "the same", "about", "in ", "on ",
                      "at ", "with ", "from ", "by ", "for ", "of ")

#: Relations whose object is a NOUN PHRASE (not a clause, not an attribute).
_NP_OBJECT_RELATIONS = {
    "is_a", "subclass_of", "instance_of", "kind_of", "type_of", "has_part",
    "part_of", "made_of", "located_in", "grows_in", "lives_in", "eats",
    "used_for", "composed_of", "border_to",
}

#: Tokens that PROVE a participle opened a clause rather than modifying a noun.
_DET_TAIL = {"the", "a", "an", "its", "their", "his", "her", "it", "them",
             "this", "that", "these", "those", "which", "who", "and", "or"}

#: Finite verb forms that cannot sit inside a noun phrase.
_FINITE_TARGET = {"is", "are", "was", "were", "has", "have", "had", "will",
                  "would", "could", "should", "may", "might", "be", "been",
                  "being", "do", "does", "did", "can",
                  # Frequent finite verbs that survive inside a captured span.
                  # Structural vocabulary (grammar), not knowledge: a noun
                  # phrase cannot contain a verb that agrees with a subject.
                  "consist", "consists", "contain", "contains", "include",
                  "includes", "describe", "describes", "described", "refer",
                  "refers", "occur", "occurs", "form", "forms", "vary",
                  "varies", "depend", "depends", "come", "comes", "make",
                  "makes", "give", "gives", "show", "shows", "remain",
                  "remains", "reach", "reaches", "cover", "covers",
                  "classified", "known", "regarded", "considered", "characterized"}

_DET_RE = re.compile(r"^(?:a|an|the)\s+", re.I)


def _strip_aux(phrase: str) -> str:
    """Drop trailing auxiliaries from a noun phrase ("basalt is" -> "basalt")."""
    words = phrase.split()
    while words and words[-1].lower() in _AUX_TAIL:
        words.pop()
    return " ".join(words)


def _cut_clause(phrase: str) -> str:
    """Keep the main predicate: a relative clause is not part of the category."""
    m = re.split(r"\s+(?:that|which|who|whom|whose|where|when|because|while)\s+",
                 " " + phrase.strip() + " ", maxsplit=1, flags=re.I)
    return m[0].strip() if m else phrase.strip()


def _canonicalize(rows: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
    """One fact, one relation name, and never an auxiliary for a subject."""
    out: List[Tuple[str, str, str]] = []
    seen = set()
    for subj, rel, tgt in rows:
        subj = _strip_aux(subj).strip(",;:")
        while subj.split() and subj.split()[0].lower() in _AUX_TAIL:
            subj = " ".join(subj.split()[1:])
        if len(subj) < 3:
            continue
        if any(ch in subj for ch in "()[]<>|:"):
            continue
        # "first discovered mid-ocean ridge" -- an ordinal opener is a modifier
        # of the sentence, not part of the name.
        if subj.split()[0].lower() in ("first", "second", "third", "fourth",
                                       "next", "last", "main", "major"):
            subj = " ".join(subj.split()[1:])
            if len(subj) < 3:
                continue
        # A noun phrase does not end with a preposition: "research on | in China"
        # was stored as a subject. Structural, not lexical knowledge.
        while subj.split() and subj.split()[-1].lower() in _SVO_PREPS:
            subj = " ".join(subj.split()[:-1])
        # ...and it does not end on a relative pronoun either ("movements which
        # | causes | uplift" was stored with the relativiser inside the subject).
        while subj.split() and subj.split()[-1].lower() in (
                "which", "who", "that", "whose", "whom", "commonly", "often",
                "usually", "generally", "typically", "also", "sometimes",
                "and", "or", "but", "with"):
            subj = " ".join(subj.split()[:-1])
        # LEADING subordinators are not part of the subject ("Since soil has ..."
        # was stored with the subject "since soil").
        # "opposite to tributary", "similar to X": the subject carries a
        # comparison, so the sentence is about a relation between two things.
        _sl = subj.lower().split()
        if len(_sl) > 2 and _sl[0] in ("opposite", "similar", "unlike", "like",
                                       "compared", "relative", "contrary") and \
                _sl[1] in ("to", "with", "of"):
            continue
        while subj.split() and subj.split()[0].lower() in (
                "since", "because", "although", "while", "when", "if", "as",
                "once", "after", "before", "however", "therefore", "thus",
                # leading prepositions and conjunctions: "and silt", "for bogs",
                # "of bogs", "of oasis" were stored as subjects on holdout pages
                "and", "or", "but", "for", "of", "in", "on", "at", "by", "from",
                "with", "to", "than", "such"):
            subj = " ".join(subj.split()[1:])
        # "the word canyon" is a comment about the WORD, not about canyons.
        _sw = subj.lower().split()
        if len(_sw) > 1 and _sw[0] in ("word", "term", "name", "phrase") and \
                _sw[1] in ("of", "for"):
            subj = " ".join(subj.split()[2:])
        elif len(_sw) > 1 and _sw[0] in ("word", "term"):
            subj = " ".join(subj.split()[1:])
        subj = subj.replace('"', "").strip()
        if len(subj) < 3:
            continue
        rel_l = rel.lower()
        # 1. A superlative predicate is a PROPERTY, whoever produced the row.
        if rel_l in ("has_part", "has", "is_a") and \
                tgt.lower().startswith(_SUPERLATIVE_OPEN):
            rel_out = "has_property"
            low = tgt.lower()
            for pre in _SUPERLATIVE_OPEN:
                if low.startswith(pre):
                    tgt = tgt[len(pre):].strip(" ,") or tgt
                    break
        # 2. Vocabulary relations are never lemmatised.
        elif rel_l in _CANON_RELATIONS:
            rel_out = rel_l
        else:
            # 3. Open-class verb: lemma the verb part, then fold known spellings.
            head, _, rest = rel_l.partition("_")
            if head.endswith("s") and not head.endswith(("ss", "us", "is")):
                head = head[:-1]
            rel_lem = f"{head}_{rest}" if rest else head
            rel_out = _REL_CANON.get(rel_lem, _REL_CANON.get(rel_l, rel_lem))
        # ── is_a must be a CATEGORY, not a clause ────────────────────────────
        # Measured on real articles: "Volcanic plateaus is_a produced by
        # volcanic activity", "Piedmont plateaus is_a bordered on one side by
        # mountains", "Dissected plateaus is_a highly eroded plateaus cut by
        # rivers". An identity claim whose object has an AGENT ("by") or opens
        # with a participle is a clause the splitter grabbed, not a category.
        if rel_out == "is_a":
            _tw = tgt.split()
            # "Dunes is_a most common in desert environments" -- a category is a
            # kind of thing, not a place where the subject is usually found.
            if len(_tw) > 4 and any(x in ("in", "on", "at", "near", "than")
                                    for x in [w.lower() for w in _tw[1:]]):
                rel_out = "has_property"
            _head = _tw[0].lower() if _tw else ""
            if not _tw or len(_tw) > 8:
                continue
            # An identity phrase with an AGENT is a clause. A participle that
            # MODIFIES a noun is fine ("elevated flat areas", "warm-blooded
            # animals"), so the agent is the test, not the participle.
            if " by " in f" {tgt.lower()} ":
                continue
            if len(_tw) == 1 and _tw[0].lower().endswith(
                    ("ive", "ous", "ful", "al", "ic", "ish", "y", "ant", "ent",
                     "ar", "ed")):
                # "Sinkholes is_a common" -- an adjective is not a category.
                rel_out = "has_property"
            if _head in ("called", "known", "named") or _tw[-1].lower() in (
                    "called", "known", "named", "described"):
                continue
            # "unique water chemistry of fens is_a result of the ground water
            # input" -- an effect is not a kind of thing, and neither is a
            # process noun followed by "of".
            if _head in ("result", "effect", "process", "consequence", "product",
                         "outcome", "means") and " of " in f" {tgt.lower()} ":
                continue
            # META-COMMENT ABOUT THE WORD, not a category: "straits is_a converse
            # of isthmuses", "isthmus and land bridge is_a related terms, with
            # isthmus having a broader meaning".
            if _head in ("converse", "opposite", "related", "similar", "synonym",
                         "antonym", "term", "terms", "word", "words", "name"):
                continue
            if " related terms" in f" {tgt.lower()} ":
                continue
        # A NOUN-PHRASE OBJECT CANNOT OPEN WITH A PARTICIPLE. Measured on a live
        # Bee article: "bee populations | has_part | increased the demand and
        # value of domesticated pollination" -- the splitter took a verb phrase
        # as the object. This is the same shape error as the is_a clause rule,
        # applied to every relation whose object must be a noun phrase.
        if rel_out in _NP_OBJECT_RELATIONS:
            # A COMMA does not end every noun phrase: "a hard, brittle,
            # bluish-white transition metal" is one category. It ends an OBJECT
            # list only where the tail is a new clause ("seven isotopes, five of
            # which ..."), so the cut is limited to the relations where objects
            # are counted things.
            if rel_out in ("has_part", "part_of") and "," in tgt:
                tgt = tgt.split(",")[0].strip()
                if not tgt:
                    continue
            _tw0 = tgt.split()
            _t0 = _tw0[0].lower() if _tw0 else ""
            _t1 = _tw0[1].lower() if len(_tw0) > 1 else ""
            # A participle OPENS A CLAUSE only when what follows it is a
            # determiner, pronoun or preposition ("increased the demand",
            # "appeared in mythology"). A participle that MODIFIES a noun is an
            # adjective in a noun phrase and must be kept -- the gold set caught
            # this over-reach immediately ("elevated flat areas",
            # "warm-blooded animals" were being thrown away).
            _IRREG = {"built", "made", "known", "called", "given", "taken",
                      "shown", "written", "found", "seen", "done", "said",
                      "held", "kept", "used", "formed", "produced", "not",
                      "being", "having"}
            # A PART is a noun: "rivers has_part sustained human and animal
            # life" is a clause. For has_part the participle test needs no
            # determiner to follow -- a physical component is never a participle.
            if rel_out in ("has_part", "part_of") and \
                    (_t0.endswith("ed") or _t0 in _IRREG):
                continue
            if (_t0.endswith("ed") or _t0 in _IRREG) and \
                    _t1 in (_DET_TAIL | _SVO_PREPS):
                continue
            if _t1 in ("from", "by", "of", "as") and (_t0.endswith("ed")
                                                     or _t0 in _IRREG):
                continue
            # A leading adverb is never the head of an object.
            if _t0 in ("sometimes", "often", "usually", "generally", "typically",
                       "mainly", "mostly", "largely", "partly", "not"):
                continue
            # A FINITE VERB ANYWHERE means the span is a clause: "has_part |
            # since been recognized as important actors", "has_part | the same
            # chemical composition and mineralogy". Measured on lichen/basalt.
            if any(x in _FINITE_TARGET for x in _tw0):
                continue
            # An object does not open on a subordinator or adverb.
            if _t0 in _SVO_PREPS:
                # "faults causes of most earthquakes": the span began at the
                # preposition, so the real object was never captured.
                continue
            if _t0 in ("since", "because", "although", "however", "therefore",
                       "thus", "also", "still", "yet", "due", "as", "including",
                       "described", "caused", "known", "such"):
                continue
            if len(_tw0) > 8:
                continue
            # A phrase that ENDS on a function word is a truncation: "a wide
            # range of shapes and forms this" (wrapped text) and "... and
            # mineralogy a" (5000-char cut mid-word).
            if _tw0[-1].lower() in (
                    "this", "that", "which", "who", "it", "they", "their", "its",
                    "was", "were", "is", "are", "and", "or", "of", "in", "on",
                    "by", "for", "with", "to", "as", "than", "a", "an", "the"):
                continue
            # An adverb MODIFIES an adjective inside a noun phrase
            # ("partially enclosed coastal body") and only OPENS a verb phrase
            # ("varied significantly in strength"). Position, not presence.
            if _t0.endswith("ly") and not _t1.endswith(("ed", "ing")):
                continue
            if _t0.endswith("ed") and _t1.endswith("ly"):
                continue
            if any(x.endswith("ly") for x in _tw0[2:4]):
                continue
            if _t1 == "to" and not _t0.endswith(("tion", "ment", "ance")):
                continue
        # "X has a great effect on the landscape" / "has a sufficient impact on
        # the climate" / "has a mean density of 10 per gram": a long phrase
        # carrying its own preposition describes the subject, it does not
        # enumerate a part. Measured on river/permafrost/soil prose.
        if rel_out == "has_part":
            _w = tgt.split()
            if len(_w) > 4 and any(x in ("of", "on", "in", "to", "for", "with")
                                   for x in _w[1:]):
                rel_out = "has_property"
        if rel_out == "has_property":
            # "Sand grains has_property smaller" -- smaller than what? A bare
            # comparative asserts nothing without its complement.
            _pw = [w.lower() for w in tgt.split()]
            if len(_pw) == 1 and _pw[0] in ("smaller", "larger", "greater",
                                            "higher", "lower", "bigger",
                                            "longer", "shorter", "faster",
                                            "slower" "'" "deeper", "wider"):
                continue
        if rel_out == "has_property":
            # A PROPERTY is a noun phrase or an adjective phrase, never a
            # clause. Measured on holdout pages: "Common types described based
            # on the dominant", "decomposed and consist of intact fibre".
            if any(x in _FINITE_TARGET for x in tgt.split()):
                continue
        if rel_out == "has_property" and len(tgt.split()) > 8:
            # "the highest density of any stable element and one of the lowest
            # ..." -- a coordinated clause, not one attribute.
            tgt = re.split(r"\s+and\s+|\s*;\s*", tgt, maxsplit=1)[0].strip(" ,;")
        key = (subj.lower(), rel_out, tgt.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append((subj, rel_out, tgt))
    return out


def _extract_copula(t: str) -> List[Tuple[str, str, str]]:
    """`NP is/are <predicate NP>` -> identity or property.

    This rule was missing entirely: "Osmium is a transition metal" returned
    nothing, so the commonest sentence shape in any encyclopedia taught the
    system nothing. Identity keeps the whole predicate phrase (the store trims
    it to a hypernym head); a superlative or bare-adjective predicate is a
    PROPERTY, not a category.
    """
    m = re.match(r"^(?P<subj>[A-Za-z][\w\-' ]{0,60}?)\s+(?:is|are|was|were)\s+"
                 r"(?P<pred>.+)$", t.strip(), re.I)
    if not m:
        return []
    subj_raw = m.group("subj").strip()
    if _DET_RE.match(subj_raw):
        subj_raw = _DET_RE.sub("", subj_raw)
    if subj_raw.split()[0].lower() in (_SUBJECT_STOP - {"a", "an", "the"}) \
            or subj_raw.split()[0].lower() in ("there", "here"):
        return []
    subj = _strip_aux(" ".join(w for w in subj_raw.split()
                               if w.lower() not in _SUBJECT_STOP))
    pred = m.group("pred").strip().strip(".!;,")
    low = pred.lower()
    if not pred or low.startswith(_NOT_IDENTITY_OPEN):
        return []
    # "The density of osmium is slightly greater than that of iridium" states an
    # attribute OF osmium, not of "the density of osmium". Encyclopedic prose
    # uses this shape constantly; keeping it whole makes every such question
    # miss ("what is the density of osmium?" -> nothing).
    _poss = re.match(r"^(?:the\s+)?(?P<attr>[a-z][\w-]*(?:\s+[a-z][\w-]*)?)\s+"
                     r"of\s+(?:the\s+)?(?P<own>[a-z][\w-]*(?:\s+[a-z][\w-]*)?)$",
                     subj, re.I)
    if _poss and not _DET_RE.match(pred):
        _p = re.split(r"\s+than\s+", pred)[0].strip(" .")
        # "slightly greater" says nothing on its own: the attribute is the
        # property, the comparison is how it stands ("The density of osmium is
        # slightly greater than iridium" -> osmium has_property density).
        _p = re.sub(r"^(?:slightly|much|far|significantly|a bit|rather|very)\s+",
                    "", _p)
        _p = re.sub(r"^(?:greater|smaller|larger|higher|lower|more|less)\b",
                    "", _p).strip(" ,")
        _tgt = f"{_poss.group('attr')} {_p}".strip()
        return [(_poss.group("own"), "has_property", _tgt)] if _tgt else []
    if low.startswith(("slightly", "much ", "far ", "significantly", "a bit",
                       "more ", "less ", "greater", "smaller", "larger",
                       "higher", "lower", "better", "worse", "similar")):
        # "The density of osmium is slightly greater than that of iridium" is a
        # comparison, not an identity -- storing "is_a slightly greater than"
        # made the composer say osmium IS a comparison.
        return [(subj, "has_property", re.split(r"\s+than\s+", pred)[0].strip())] \
            if pred else []
    if low.startswith(_SUPERLATIVE_OPEN):
        for pre in _SUPERLATIVE_OPEN:
            if low.startswith(pre):
                pred = pred[len(pre):].strip(" ,")
                break
        return [(subj, "has_property", pred)] if pred else []
    pred = _cut_clause(pred)
    # PROPERTY, NOT CATEGORY. "Loess grains are angular, with little polishing"
    # is not "loess grains are a kind of angular". If the predicate's first
    # segment is a bare adjective (no noun head before the comma), the sentence
    # asserts an attribute.
    _first = pred.split(",")[0].strip().lower()
    if len(_first.split()) == 1 and _first.endswith(
            ("ive", "ous", "ful", "al", "ic", "ish", "ar", "ant", "ent", "y",
             "ed", "able", "ible")):
        return [(subj, "has_property", pred)]
    if len(pred.split()) == 1 and not _DET_RE.match(pred):
        if pred.lower().endswith(("ive", "ous", "ful", "al", "ic", "ish")):
            return [(subj, "has_property", pred)]
    pred = _DET_RE.sub("", pred)
    if not pred:
        return []
    return [(subj, "is_a", pred)]


_COMPARE_MARKERS = ("the same ", "similar to", "compared to", "just as ",
                    "rather than", "as much as", "more than", "less than")
_QUANTITY_ONLY = {"billions", "millions", "thousands", "hundreds", "dozens",
                  "many", "several", "few", "most", "half", "none"}


def _row_target_is_unquotable(relation: str, target: str) -> bool:
    """True when a row's TARGET cannot name a part/property, whatever the sentence.

    Measured on the frozen precision set (17/31 = 55%, floor 70%):
      (basalt, has_part, "the same chemical composition")   <- a comparison
      (soil, has_part, "billions")                          <- a bare quantity
    A part is a THING: a comparative phrase and a number are not, so the row is
    dropped. Row-local on purpose -- filtering whole sentences also deleted
    acceptable rows that merely MENTIONED a comparison.
    """
    rel = (relation or "").lower()
    if rel not in ("has_part", "has_property", "made_of"):
        return False
    tl = (target or "").strip().lower()
    if not tl:
        return True
    if tl.startswith(tuple(_COMPARE_MARKERS)) or any(m in tl for m in _COMPARE_MARKERS):
        return True
    # A bare "different from"/"similar" is a comparison with its marker stripped
    # ("properties different from those of their component organisms"). A comma is
    # NOT itself a defect: the fixture judges "angular, with little polishing or
    # rounding" acceptable, so comma handling belongs to canonicalisation.
    if re.search(r"\b(?:different\s+from|similar|versus|vs)\b", tl):
        return True
    words = tl.split()
    if len(words) == 1 and (words[0] in _QUANTITY_ONLY or words[0].isdigit()):
        return True
    if re.match(r"^\d[\d,.]*\s*(?:%|trees/ha|kg|g|m|km)?$", tl):
        return True
    return False


def extract_sentence(
    text: str, pos_map: Optional[Dict[str, str]] = None
) -> List[Tuple[str, str, str]]:
    """(subject, relation, target) from an arbitrary declarative sentence.

    This is the general ingest path the standing rule requires: a learner that
    only accepts "X is a Y" cannot learn most of what a page or a chat message
    says. Subject is the noun phrase immediately before the relation keyword.

    Deliberately conservative: questions are rejected outright (a question states
    no fact), and a subject must be a plausible noun phrase, not a pronoun.
    """
    t = " ".join(text.strip().split())
    if not t or t.endswith("?"):
        return []

    # Strip a discourse prefix ("i think ...", "honestly ...") — it is the
    # speaker's stance, not part of the fact, and it otherwise becomes the
    # subject ("i think quindles" was stored as the subject of a made_of edge).
    low0 = t.lower()
    for p in ("i think ", "i guess ", "honestly ", "actually ", "apparently ",
              "i read that ", "i heard that ", "it seems that "):
        if low0.startswith(p):
            t = t[len(p):]
            low0 = t.lower()
            break
    low = " " + t.lower() + " "
    # split() drops the leading space, so [0] is the first word; reading [1] here
    # rejected every sentence whose second word was a copula ("obsidian is used
    # for ..." -> "is" seen as the opener -> rejected as a question).
    first = low.split()[0] if low.split() else ""
    if first in _QUESTION_START:
        return []
    out: List[Tuple[str, str, str]] = []
    seen = set()
    for kw, rel in _REL_KEYWORDS:
        i = low.find(kw)
        if i <= 1:
            continue
        subj_raw = low[1:i].strip()
        target_raw = low[i + len(kw):].strip().rstrip(" .!;,")
        if kw in (" have ", " has ") and target_raw.startswith(("been ", "to ", "had ")):
            continue
        # subject: last few words (the NP adjacent to the verb), minus articles
        words = [w for w in subj_raw.split() if w not in _SUBJECT_STOP]
        if not words:
            continue
        subj = " ".join(words[-2:]) if len(words) > 1 else words[0]
        subj = subj.strip(",;:")
        if len(subj) < 3 or subj in ("there", "here"):
            continue
        target = _clean(target_raw)
        if not target:
            continue
        key = (subj, rel, target.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append((subj, rel, target))
    if not out:
        out.extend(_extract_copula(t))
    if not out:
        out.extend(_extract_svo_construction(t, pos_map=pos_map))
    # Row-local filter, AFTER canonicalisation: the raw target can carry a trailing
    # clause ("billions of organisms, belonging to thousands of species") that
    # canonicalisation legitimately trims to a noun phrase, so filtering first
    # discarded rows the fixture had already judged acceptable.
    out = _canonicalize(out)
    out = [r for r in out if not _row_target_is_unquotable(r[1], r[2])]
    return out



# NOTE the `\s+` after the optional determiner: without it the pattern matched
# the leading "A" of a NAME ("Aristotle is ..." -> det="a", np="ristotle") and
# turned a proper noun into a two-letter fragment. Measured by the repair
# dry-run, which proposed "aristotle is_a ristotle".
_CLAUSE_NP_RE = re.compile(
    r"^(?:(?P<det>a|an|the)\s+)?"
    r"(?P<np>[A-Za-z][\w\-']*(?:\s+[A-Za-z][\w\-']*){0,4})"
    r"\s+(?:is|are|was|were)\s+\S", re.I)


def clause_predicate(definition: str, subject: str = "") -> str:
    """If a definition is itself a CLAUSE about another subject, return its
    subject NP (with article); otherwise "".

    "A metasyntactic variable is a specific word or set of words" describes
    QUUX by WAY OF "metasyntactic variable" -- so the `is_a` target is
    "a metasyntactic variable", not "a specific word or set". Storing the
    latter inverted the relation (measured: quux is_a 'specific word or set').
    """
    d = (definition or "").strip()
    m = _CLAUSE_NP_RE.match(d)
    if not m:
        return ""
    np = (m.group("np") or "").strip()
    if not np or np.lower().startswith((subject or "").lower() or "\x00"):
        return ""
    if np.split()[0].lower() in {"it", "this", "that", "there", "which"}:
        return ""
    det = (m.group("det") or "").strip().lower()
    return f"{det} {np}".strip()


class LearnedProps:
    """Append-only store of runtime propositions, deduped by (subject, rel, target)."""

    def __init__(self, root: str = "") -> None:
        if not root:
            # RAVANA_DATA_DIR wins. Measured: the root was found by walking UP from
            # __file__ looking for data/props.jsonl, so it is anchored to the SOURCE
            # TREE, not the working directory -- which means `os.chdir` does not
            # isolate anything. Tests and probes silently wrote into the real store,
            # and an invented fact ("a zorblat is a zorbling") then failed a later
            # test that asserted it did not exist.
            _env_root = os.environ.get("RAVANA_DATA_DIR")
            if _env_root:
                # Fall through to the NORMAL initialisation. The first version of
                # this branch set self.path and called self._load(), a method that
                # does not exist -- so constructing the store raised AttributeError
                # inside the caller's bare except and the whole learning path became
                # a silent no-op on a fresh data dir. Measured blocker.
                root = _env_root
            here = os.path.dirname(os.path.abspath(__file__))
            if not root:
                root = here
            for _ in range(0 if _env_root else 8):
                if os.path.exists(os.path.join(here, "data", "props.jsonl")):
                    root = here
                    break
                parent = os.path.dirname(here)
                if parent == here:
                    break
                here = parent
        self.root = root
        self.path = os.path.join(root, "data", STORE)
        self._keys = set()
        self._evidence: Dict[Tuple[str, str, str], str] = {}
        self._load_keys()

    def _load_keys(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    key = (e.get("subject"), e.get("relation"),
                           (e.get("target") or "").lower())
                    # Tombstones must be applied at load, or a retracted fact
                    # returns on the next restart — the retraction would look
                    # like it worked and quietly undo itself.
                    if e.get("retracted"):
                        self._keys.discard(key)
                        self._evidence.pop(key, None)
                        continue
                    self._keys.add(key)
                    # Keep the evidential sentence beside the key: consumers
                    # that want to say "sources disagree" must be able to check
                    # that each competing target is actually grounded in the
                    # sentence it came from.
                    if isinstance(e.get("evidence"), str) and e["evidence"].strip():
                        self._evidence.setdefault(key, e["evidence"])
        except OSError:
            pass

    def _sense_conflict(self, subject: str, target: str) -> list:
        """Existing is_a targets that share NOTHING with this one.

        A concept usually has one sense. When a subject already carries two or
        more hypernyms and a newly added one shares no content word with any of
        them, it is more likely contamination than polysemy -- measured: rain
        had "kind of precipitation" and then acquired "leading all-in-one
        financial health platform" from a web snippet about a fintech company
        called Rain. The row is kept (history is not deleted) but flagged, and
        the composer will not speak a minority sense.
        """
        s2 = (subject or "").strip().lower()
        t = (target or "").strip().lower()
        if not s2 or not t:
            return []
        toks = set(re.findall(r"[a-z]{3,}", t))
        existing = []
        for (k_s, k_r, k_t) in self._keys:
            if k_s != s2 or k_r != "is_a":
                continue
            if k_t and k_t != t:
                existing.append(k_t)
        if len(existing) < 2:
            return []
        for e in existing:
            if toks & set(re.findall(r"[a-z]{3,}", e)):
                return []
        return existing

    def add(self, subject: str, definition: str) -> int:
        """Harvest one definition. Returns how many NEW propositions were stored."""
        s = (subject or "").strip().lower()
        if not s or not definition:
            return 0
        # Relation direction: a clause definition predicates the subject via its
        # OWN subject ("A metasyntactic variable is ..." -> is_a that NP).
        _cp = clause_predicate(definition, s)
        if _cp:
            definition = _cp
        rows = []
        for rel, target in extract(s, definition):
            key = (s, rel, target.lower())
            if key in self._keys:
                continue
            self._keys.add(key)
            # The evidence for a proposition is the CLAUSE that asserts it, not
            # the bare definition fragment: a fragment like "a small green bird"
            # names no subject, so any provenance check ("is this sentence about
            # X?") fails for every row learned this way. Reconstructed from the
            # stored fields only -- no new content.
            _ev = f"{s} {str(rel).replace('_', ' ')} {target}"[:300]
            self._evidence.setdefault(key, _ev)
            _row = {"subject": s, "relation": rel, "target": target,
                    "evidence": _ev, "source": "runtime"}
            if rel == "is_a":
                _conf = self._sense_conflict(s, target)
                if _conf:
                    _row["conflicts_with"] = _conf[:3]
            rows.append(_row)
        if not rows:
            return 0
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        except OSError:
            return 0
        return len(rows)

    def add_sentence(
        self, text: str, source: str = "chat", pos_map: Optional[Dict[str, str]] = None
    ) -> int:
        """Ingest an arbitrary declarative sentence (chat turn or fetched page).

        Provenance is stored per row so a bad fact can be traced to the turn or
        URL that supplied it and withdrawn, instead of living on untraceable.
        """
        rows = []
        for subj, rel, target in extract_sentence(text, pos_map=pos_map):
            key = (subj, rel, target.lower())
            if key in self._keys:
                continue
            # A row whose own evidence does not name its subject can never be
            # verified and therefore never be spoken. Storing it guarantees it
            # is re-filtered on every read.
            if not evidence_names_subject(subj, text):
                continue
            self._keys.add(key)
            _row = {"subject": subj, "relation": rel, "target": target,
                    # KEEP THE WHOLE SENTENCE. Measured 2026-12-16: 2,411 rows
                    # in the store carry evidence cut at EXACTLY 100 chars, mid
                    # word ("...includes the behavio"), so the text that justifies
                    # the target is gone -- the row can never be verified,
                    # re-derived or cited. A 300-char cap has the same failure mode
                    # for long sentences. The caller already splits into single
                    # sentences, so the natural bound is the sentence itself; the
                    # 2000 guard only stops a pathological paste.
                    "evidence": text[:2000], "source": source}
            if rel == "is_a":
                _conf = self._sense_conflict(subj, target)
                if _conf:
                    _row["conflicts_with"] = _conf[:3]
            rows.append(_row)
            # 300 chars, not 120: the read-time evidence gates
            # (relation cue / subject / target) can only judge a
            # row when the sentence that produced it is intact.
            # At 120 the target often sat past the cut and the gate
            # had to fail open, so a junk row could never be
            # rejected. Existing rows keep their 120-char evidence
            # and stay unjudgeable until re-ingested.
        if not rows:
            return 0
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        except OSError:
            return 0
        return len(rows)

    # ---- conflict + retraction -------------------------------------------
    def add_row(self, subject: str, relation: str, target: str,
                source: str = "web", confidence: Optional[float] = None) -> bool:
        """Append an already-extracted proposition.

        The two-tier pipeline produces (subject, relation, target) with its own audit
        trail; re-parsing a synthesised sentence through add_sentence would re-run
        extraction on our own output and could change the relation. This writes the
        row as given.
        """
        subj = (subject or "").strip().lower()
        rel = (relation or "").strip().lower()
        tgt = (target or "").strip()
        if not subj or not rel or not tgt or tgt == "-":
            return False
        key = (subj, rel, tgt.lower())
        if key in self._keys:
            return False
        row = {"subject": subj, "relation": rel, "target": tgt,
               "evidence": "", "source": source}
        if confidence is not None:
            row["confidence"] = round(float(confidence), 3)
        try:
            _parent = os.path.dirname(self.path)
            if _parent:
                os.makedirs(_parent, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError:
            return False
        self._keys.add(key)
        return True

    def targets_for(self, subject: str, relation: str) -> List[str]:
        """Distinct live targets for (subject, relation).

        CASE-INSENSITIVE. Measured: a sentence-initial subject is capitalised
        ("Pangolins are mammals of the order Pholidota") and was stored as
        "Pangolins", while every lookup asks for the lowercase concept -- so the
        row existed and was invisible, and the taxonomy could never be walked.
        Lowercasing the comparison repairs historical rows too, instead of only
        fixing new writes.
        """
        want = (subject or "").strip().lower()
        if not want:
            return []
        # NUMBER VARIANTS. A sentence about a kind says "Pangolins are mammals",
        # so the row is keyed on the PLURAL, while callers ask about the singular
        # concept. Measured: the row existed and was invisible to
        # targets_for('pangolin') -- the same silent-invisibility pattern as the
        # case bug, and just as fatal to taxonomy recall.
        forms = {want}
        if want.endswith("ies"):
            forms.add(want[:-3] + "y")
        if want.endswith("y"):
            forms.add(want[:-1] + "ies")
        if want.endswith(("s", "x", "z", "ch", "sh")):
            forms.add(want + "es")
        forms.add(want + "s")
        if want.endswith("es"):
            forms.add(want[:-2])
        if want.endswith("s"):
            forms.add(want[:-1])
        out = []
        for s, r, t in self._keys:
            if r == relation and t not in out and (s or "").strip().lower() in forms:
                out.append(t)
        return out

    def evidence_for(self, subject: str, relation: str, target: str) -> str:
        """The sentence a stored proposition came from ("" when unknown)."""
        key = (subject, relation, (target or "").lower())
        return self._evidence.get(key, "") or self._evidence.get(
            (subject, relation, target), "")

    def conflicts(self) -> Dict[str, List[str]]:
        """(subject|relation) -> targets, for every pair with more than one.

        Two sources claiming different targets for the same relation is the normal
        state of a growing fact base, not an error to hide. Recording it is what
        lets an answer say "sources disagree" instead of asserting one confidently.
        """
        by: Dict[str, List[str]] = {}
        for s, r, t in self._keys:
            if not s or not r or not t:
                continue
            by.setdefault("%s|%s" % (s, r), [])
            if t not in by["%s|%s" % (s, r)]:
                by["%s|%s" % (s, r)].append(t)
        return {k: v for k, v in by.items() if len(v) > 1}

    def retract(self, subject: str, relation: Optional[str] = None,
                target: Optional[str] = None, reason: str = "",
                contains: bool = False) -> int:
        """Append a tombstone. Facts are never deleted, only withdrawn.

        Provenance is the point of the store: a fact that is wrong must be
        traceable to what supplied it. A tombstone keeps that history and stops the
        fact being used, which a delete cannot do.
        """
        s = (subject or "").strip().lower()
        if not s:
            return 0
        def _norm(t: str) -> str:
            # Stored targets keep their article ("the deep ocean"); a caller names
            # the fact without it. Without this, retract() silently matched nothing
            # and the disagreement keot being reported — measured in the D3 probe.
            return " ".join(w for w in (t or "").lower().split()
                            if w not in ("a", "an", "the"))

        want = _norm(target) if target is not None else None
        # `contains` is for a user correction, which names the wrong VALUE
        # ("no, it's not blue") rather than a stored target ("blue bird"): an
        # exact match would find nothing and the correction would be lost.
        _match = ((lambda tt: want in _norm(tt)) if contains
                  else (lambda tt: _norm(tt) == want))
        victims = [(ss, rr, tt) for ss, rr, tt in list(self._keys)
                   if ss == s
                   and (relation is None or rr == relation)
                   and (want is None or _match(tt))]
        if not victims:
            return 0
        # A tombstone must carry the SOURCE it withdraws, or the source's
        # reliability never drops: retraction happened, and the domain that supplied
        # the false fact kept full weight. Found by a failing source-weighting test.
        sources = {}
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if e.get("retracted"):
                        continue
                    k = (e.get("subject"), e.get("relation"),
                         (e.get("target") or "").lower())
                    if k in victims:
                        sources[k] = e.get("source", "")
        except OSError:
            pass
        rows = []
        for ss, rr, tt in victims:
            self._keys.discard((ss, rr, tt))
            rows.append({"subject": ss, "relation": rr, "target": tt,
                         "retracted": True, "source": sources.get((ss, rr, tt), ""),
                         "reason": reason[:120]})
        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        except OSError:
            return 0
        return len(rows)

    @staticmethod
    def is_retracted(entry: dict) -> bool:
        return bool(entry.get("retracted"))

    # ---- source weighting -------------------------------------------------
    @staticmethod
    def _domain(source: str) -> str:
        """Host of a source URL, or the source label (chat/web/runtime)."""
        s = (source or "").strip().lower()
        if "://" in s:
            s = s.split("://", 1)[1]
        host = s.split("/", 1)[0]
        return host[4:] if host.startswith("www.") else host

    def source_stats(self) -> Dict[str, Dict[str, int]]:
        """Per-domain counts of live facts and retractions.

        Truth discovery proper (Yin, Han & Yu 2007; Dong et al. 2015) alternates
        between fact confidence and source reliability. This is the smallest honest
        piece of that: a source that has had facts withdrawn is worth less than one
        that has not, and a claim held by several DISTINCT domains is worth more
        than the same claim repeated by one.
        """
        stats: Dict[str, Dict[str, int]] = {}
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    dom = self._domain(e.get("source", "")) or "unknown"
                    row = stats.setdefault(dom, {"live": 0, "retracted": 0})
                    if e.get("retracted"):
                        row["retracted"] += 1
                    elif (e.get("subject"), e.get("relation"),
                          (e.get("target") or "").lower()) in self._keys:
                        row["live"] += 1
        except OSError:
            pass
        return stats

    def source_weight(self, domain: str, stats: Optional[Dict[str, Dict[str, int]]] = None) -> float:
        """Weight in (0, 1]: 1.0 for a clean source, lower per retraction."""
        st = (stats if stats is not None else self.source_stats()).get(domain, {})
        bad = st.get("retracted", 0)
        # Base 0.5, not 1.0: a single clean source is evidence, not proof. With 1.0
        # every claim saturated at the cap and ranking became a no-op — measured by
        # the first run of test_source_weighting (all targets returned 1.0).
        return round(0.5 / (1.0 + bad), 3)

    def confidence(self, subject: str, relation: str, target: str) -> float:
        """Support-weighted confidence: distinct domains, each discounted by its
        retraction history. Additive over sources, capped at 1.0."""
        doms: Dict[str, float] = {}
        stats = self.source_stats()
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if e.get("retracted"):
                        continue
                    if (e.get("subject") == subject and e.get("relation") == relation
                            and (e.get("target") or "").lower() == (target or "").lower()):
                        dom = self._domain(e.get("source", "")) or "unknown"
                        doms[dom] = self.source_weight(dom, stats)
        except OSError:
            return 0.0
        # Noisy-OR over distinct domains: independent corroboration compounds
        # without any single source ever reaching certainty.
        miss = 1.0
        for w in doms.values():
            miss *= (1.0 - w)
        return round(1.0 - miss, 3)

    def ranked_targets(self, subject: str, relation: str) -> List[Tuple[str, float]]:
        """Live targets for (subject, relation), best-supported first."""
        scored = [(t, self.confidence(subject, relation, t))
                  for t in self.targets_for(subject, relation)]
        return sorted(scored, key=lambda x: (-x[1], x[0]))

    def count(self) -> int:
        return len(self._keys)
