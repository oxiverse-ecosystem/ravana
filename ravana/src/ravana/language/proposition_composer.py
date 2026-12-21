"""Compose an answer from propositions instead of reciting a stored sentence.

Two rewriting attempts failed identically: they could only rearrange text they
were given (recitation 0.52 -> 0.28 at best, connectives lost). This composes.

Sources (both already on disk):
  data/props.jsonl      - 2,308 clean (subject, relation, target_np) rows parsed
                          from the stored definitions (extract_definitions_props)
  data/edges_dep.jsonl  - wider coverage from dependency extraction; its spans
                          clip mid-list, so it yields to the clean rows above.

Design follows the explanation-structure literature:
  * identity from the GRAPH hypernym, never the stored sentence (quoting it put
    recitation at 0.65 in measurement);
  * then the relation the question actually asked;
  * then a fixed hierarchy (made_of -> used_for -> causes -> located_in ->
    has_part), ONE proposition per relation type;
  * satisficing stop (Grice quantity; Keil 2003): identity + one kind-constitutive
    relation is enough unless the ask was for a specific relation;
  * continuation sentences take a pronoun subject (given-new chaining / Chafe's
    one-new-idea), no connective on iconic cause-first order (Sanders et al.).

Deterministic: no RNG, no sampling.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

#: Function words that carry no specificity. Closed class, not content.
_SPEC_STOP = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or",
    "that", "which", "who", "is", "are", "was", "were", "be", "being", "been",
    "it", "its", "this", "these", "those", "from", "by", "as", "into", "than",
    "their", "they", "them", "some", "any", "such", "very", "more", "most",
})

#: Discourse-meta heads. A target whose only content is one of these says
#: nothing about the subject: "music is used for similar phrases", "photosynthesis
#: is in general outline", "it plays a critical role". They are extracted from
#: sentences ABOUT the description rather than about the concept.
_VACUOUS_HEADS = frozenset({
    "role", "roles", "outline", "phrase", "phrases", "term", "terms", "word",
    "words", "concept", "concepts", "aspect", "aspects", "way", "ways",
    "thing", "things", "something", "anything", "point", "points", "case",
    "cases", "type", "types", "kind", "kinds", "sense", "senses", "degree",
    "context", "example", "examples", "general", "particular", "certain",
    # Bare evaluative modifiers: "a critical role", "similar phrases",
    # "various aspects" are descriptions OF a description.
    # Only modifiers that are empty when they are the WHOLE target: "a critical
    # role", "similar phrases". "vital", "useful" and "main" can be a real
    # property of a subject and must not be filtered.
    "critical", "key", "similar", "various", "several", "overall", "general",
})


#: Finite-verb cues inside a noun phrase: they mark a clipped CLAUSE, not an NP.
_NP_VERB_CUES = frozenset({
    "causes", "cause", "includes", "include", "makes", "make", "comes", "come",
    "goes", "goes", "uses", "use", "seems", "appears", "happens", "occurs",
    "means", "become", "becomes", "leads", "lead", "produce", "produces",
    "contains", "contain", "consists", "consist", "refers", "refer",
})


def _wellformed_np(target: str) -> bool:
    """Is this span a noun phrase a sentence can use?

    Measured failure class (a): "lightning static electricity electric heating
    electric" -- the words are right, the span is clipped, and every other guard
    passes it. Checks that need no tagger: bounded length, no finite-verb cue,
    no part-word tail, no repeated token.
    """
    toks = [w for w in re.findall(r"[A-Za-z][\w'\-]*", (target or ""))]
    if not toks or len(toks) > 6:
        return False
    low = [w.lower() for w in toks]
    if any(w in _NP_VERB_CUES for w in low):
        return False
    if toks[-1].lower().endswith(("ed", "ing")) and len(toks[-1]) > 4:
        return False          # participle: the complement was clipped off
    if len(set(low)) < len(low):
        return False          # "electric heating electric"
    return True


def _vacuous_target(target: str) -> bool:
    toks = [w for w in re.findall(r"[a-z][a-z'\-]+", (target or "").lower())
            if w not in _SPEC_STOP]
    if not toks:
        return True
    content = [w for w in toks if w not in _VACUOUS_HEADS]
    return not content


TYPE_ORDER = ["made_of", "used_for", "causes", "located_in", "has_part", "part_of"]

# The dependency corpus speaks a DIFFERENT relation vocabulary from the hand-curated one:
# it yields is_a / has_property / have / include / consist_of / use / use_in / border_to,
# none of which TYPE_ORDER contains. Measured (P62): compose() produced an answer for
# 0 of the 60 heaviest subjects even with the full corpus loaded - the facts could never be
# rendered, so the precision work on them could not reach a user. These are phrasing
# templates (singular, plural), not answers: the content still comes from the store.
_GENERIC = {
    "has_property": ("is", "are"),
    "be": ("is", "are"),
    "have": ("has", "have"),
    "include": ("includes", "include"),
    "contain": ("contains", "contain"),
    "consist_of": ("consists of", "consist of"),
    "use": ("uses", "use"),
    "use_in": ("is used in", "are used in"),
    "border_to": ("borders", "border"),
    "border": ("borders", "border"),
    "share": ("shares", "share"),
    "involve": ("involves", "involve"),
    "produce": ("produces", "produce"),
    "grow_in": ("grows in", "grow in"),
    # alias is a NAME relation: the generic verb fallback rendered it as "aliass"
    "alias": ("is also known as", "are also known as"),
}
_VERB_IRREGULAR = {"be": "is", "have": "has", "do": "does", "go": "goes",
                   "fly": "flies", "say": "says", "rely": "relies"}


def _inflect(lemma: str, plural: bool = False) -> str:
    """Third-person form of an extracted verb lemma.

    Measured (P67): the generic fallback rendered "It studys forces" - the store keeps
    lemmas, so the renderer has to inflect. Plural subjects take the bare lemma ("They
    study forces").
    """
    w = (lemma or "").lower()
    if not w:
        return w
    if plural:
        return w
    if w in _VERB_IRREGULAR:
        return _VERB_IRREGULAR[w]
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(("s", "x", "z", "ch", "sh", "o")):
        return w + "es"
    return w + "s"


_TRAIL = {"as", "of", "to", "in", "on", "for", "with", "and", "or", "the", "a", "an",
          "its", "their", "other", "such", "than", "from", "by", "at"}


def _trim_span(target: str, max_tokens: int = 6) -> str:
    """Trim a parsed span to something renderable.

    Failures the fallback produced: "artifacts objects as buildings machines objects",
    "numbers quantifiable phenomena as mass time" - dependency spans that bundled several
    noun phrases.

    Token-level, deliberately: an earlier version split with a regex containing , which
    arrived in the file as literal backspace characters (0x08) and silently never matched -
    the same defect that broke a retrieval regex in this project before.
    """
    BOUNDARY = {"as", "that", "which", "where", "when", "like", "such"}
    toks = (target or "").split()
    out = []
    for t in toks:
        if t.lower() in BOUNDARY:
            break
        out.append(t)
    while out and out[-1].lower() in _TRAIL:
        out.pop()
    if len(out) > max_tokens:
        out = out[:max_tokens]
        while out and out[-1].lower() in _TRAIL:
            out.pop()
    return " ".join(out)


_SINGULAR_PROPER = {"mars", "venus", "athens", "paris", "brussels", "naples", "dallas",
                    "kansas", "texas", "arkansas", "illinois", "massachusetts", "louis"}


def _singularise(word: str) -> str:
    """Naive English singularisation for a single-word class noun."""
    w = word or ""
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ses", "xes", "ches", "shes")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        return w[:-1]
    return w


def _is_plural_phrase(phrase: str) -> bool:
    """Plurality from the phrase's own head, not a 10-word hand list.

    The old rule (`s.split()[-1] in PLURAL`) missed every regular plural: "plants",
    "birds", "languages". English regular plurals end in -s (not -ss), and a determiner
    or quantifier in front doesn't change the head.
    """
    toks = [t for t in re.findall(r"[a-z][a-z'\-]+", (phrase or "").lower())
            if t not in {"and", "or", "of", "to", "with", "the", "a", "an", "in", "on"}]
    if not toks:
        return False
    head = toks[-1]
    if head in PLURAL:
        return True
    # Proper nouns that END in -s but are singular. A blanket "capitalised means proper"
    # rule broke "Plants" (a common plural that happens to be capitalised at sentence
    # start), so this is a narrow list of the names the corpus actually contains. It is a
    # heuristic, documented as one - the general case needs a POS tagger.
    if head in _SINGULAR_PROPER:
        return False
    return head.endswith("s") and not head.endswith(("ss", "us", "is"))


PLURAL = {"fish", "sheep", "deer", "series", "species", "means", "people", "data",
          "mice", "geese", "children"}

_ASK_CUES = (
    ("made_of", ("made of", "made from", "composed of", "consists of")),
    ("part_of", ("part of",)),
    ("located_in", ("where", "found in", "located")),
    ("used_for", ("use", "used for", "used to")),
    ("causes", ("cause", "causing", "produce", "why")),
    ("has_part", ("contain", "include")),
)


def _clean_target(txt: str) -> Optional[str]:
    """A surface-usable noun phrase; refuses obviously truncated spans."""
    t = (txt or "").strip()
    t = re.sub(r"\s*[,;:]\s*$", "", t)
    for sep in (",", ";", " that ", " which ", " and "):
        i = t.find(sep)
        if i > 8:
            t = t[:i]
            break
    words = t.split()
    if len(words) > 7:
        t = " ".join(words[:7])
    if not t or len(t) < 3:
        return None
    if t.split()[-1].lower() in ("the", "a", "an", "of", "to", "and", "or", "than",
                                 "with", "in", "on", "for", "by", "as"):
        return None
    return t


#: A relation the evidence does not cue is not a proposition that sentence
#: asserted. Measured on the store: 50 of 60 sampled `used_for` rows had NO use
#: cue anywhere in their own evidence (83%), and several pair a subject with a
#: noun it never took as an instrument ("gravity -> Earth"). Rendering those is
#: how a stored extraction error becomes a confident false statement. Rows with
#: no evidence string are left alone (they come from the audited two-tier path).
_REL_CUE = {
    # Gate ONLY the relations whose defect was measured on this store:
    #   used_for  50/60 sampled rows unsupported by their own evidence (83%)
    #   border_to tight, unambiguous surface cue
    # causes / made_of / part_of / located_in / has_part are deliberately
    # UNGATED: their evidence legitimately realises them through paraphrase
    # ("Parachute is made of durable fabrics" has no "made of" in the fetched
    # sentence), and gating them deleted true facts. Do not widen on a hunch.
    "used_for": re.compile(r"\bused (?:for|to)\b|\buses?\b|\bserves? (?:to|as)\b",
                           re.IGNORECASE),
    "border_to": re.compile(r"\bborders?\b", re.IGNORECASE),
}


#: A/B switch: RAVANA_EVIDENCE_GATE=0 restores the ungated behaviour so the
#: cost of the gate can be measured on the same store rather than assumed.
_EVIDENCE_GATE = __import__("os").environ.get("RAVANA_EVIDENCE_GATE", "1") != "0"


def _evidence_cues_relation(rel: str, evidence: str, target: str = "") -> bool:
    """True when the row's own evidence can support its relation.

    The test is CUE-ONLY, deliberately. A "target appears in the evidence"
    fallback was tried and had to be removed: gravity's evidence is "…draws
    objects toward its centre; on Earth it gives…", so "Earth" occurs in it
    while the sentence never says gravity is USED FOR Earth. Containment proves
    co-mention, not the relation; for a direction-sensitive relation that is
    exactly the wrong evidence to accept.
    """
    pat = _REL_CUE.get(rel)
    if pat is None or not evidence:
        return True          # no cue defined / no evidence: leave unchanged
    return bool(pat.search(evidence))


#: Predicate ADJECTIVES that subcategorise a preposition: "fond OF", "aware OF",
#: "based ON", "made OF". Used as a bare complement they produce a sentence that
#: is grammatical but semantically dangling ("It is fond."), because the object
#: of the adjective was dropped upstream. They are a closed class (relational
#: adjectives), not a topic list, and the rule is: no bare use.
_RELATIONAL_ADJ = {
    "fond", "aware", "capable", "full", "based", "similar", "different",
    "dependent", "related", "afraid", "sure", "made", "composed", "part",
    "known", "used", "found", "located", "covered", "filled", "involved",
    "associated", "connected", "known", "responsible", "characterized",
    "defined", "known", "typical", "composed",
}


_PRONOUN_OPEN = {"it", "they", "he", "she", "this", "that", "these", "those",
                 "its", "their", "his", "her", "there"}


def _norm_surface(text: str) -> str:
    """Fold orthographic variation before a containment test.

    A subject and its evidence are produced by different tokenisers, so
    "super heated highly pressurized rock" never matched the page's
    "super-heated, highly pressurized rock": the gate reported 6.9% subject
    support for en.wikipedia rows and 0% for corpus rows, and (once identity
    required subject support) would have deleted true facts. Hyphens, slashes,
    punctuation and decorative quotes are folded here; word identity is not.
    """
    t = (text or "").lower()
    t = re.sub(r"[\u2010-\u2015/\u2019'\u201c\u201d]", " ", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


def _evidence_judgeable(ev: str) -> bool:
    """Can this evidence sentence be checked against the stored subject at all?

    A fragment whose own subject was elided upstream ("It is 60 miles south-west
    of London") cannot confirm or refute the stored subject; measured, 26% of
    rows are of that kind. Judging them would delete true facts.
    """
    e = (ev or "").strip()
    if not e or e.startswith("infobox"):
        return False
    first = e.split()[0].strip("\u201c\"!?.,:'").lower()
    return first not in _PRONOUN_OPEN


def _subject_supported(subject: str, evidence: str) -> bool:
    """True when the stored subject is named in the evidence's opening.

    Measured on 200 rows: where the evidence is judgeable, the subject occurs in
    its first ~120 characters in 88% of cases; the remaining 12% are genuine
    captures from a different article ("igneous rock" evidenced by a sentence
    about pumice). Restricting the test to the OPENING is what separates
    "co-mentioned somewhere" (which proves nothing) from "is what the sentence
    is about".
    """
    if not _evidence_judgeable(evidence):
        return True                      # cannot judge -> do not delete
    words = (subject or "").strip().lower().split()
    if not words:
        return True
    if len(words) > 1:
        # A multi-word subject must appear WHOLE. Accepting just its head let
        # "igneous rock" be supported by a sentence about PUMICE ("a volcanic
        # rock"), which is the misattribution this check exists to catch.
        forms = [subject.lower()]
    else:
        forms = [words[0]]
        if words[0].endswith("s") and len(words[0]) > 3:
            forms.append(words[0][:-1])
    opening = _norm_surface(evidence.strip().lower()[:200])
    return any(f and _norm_surface(f) in opening for f in forms)


#: Identity is the most load-bearing assertion the composer makes ("X is a Y"),
#: so it is the one that must be supported by its own evidence. Measured: 35 of
#: the 100 column's absent-target rows are is_a. Other relations are left
#: ungated for now -- gating everything cost 17% of composed answers.
_TARGET_GATED_RELATIONS = {"is_a", "define_as", "alias", "called"}


def _target_supported(target: str, evidence: str) -> bool:
    """True when the row's target actually occurs in its own evidence.

    Measured over 266 non-truncated rows: the target occurs in its evidence in
    62% of cases. The other 38% are spans captured from a neighbouring sentence
    or another article ("policy is_a statement", "kuomintang is_a right",
    "cross is_a symbol" from a definition that never says symbol), and they are
    what produces confident false claims like "Kuomintang is a right."

    Fail-open on evidence that cannot be judged: absent evidence, or evidence
    stored at the 120-character cap (the target may sit past the cut).
    """
    ev = (evidence or "").strip().lower()
    if not ev or len(ev) >= 118:
        return True
    t = re.sub(r"^(?:the|a|an)\s+", "", (target or "").strip().lower())
    t = re.sub(r"\s+", " ", t)
    if not t:
        return True
    if t in ev:
        return True
    # singular/plural pair is the same referent
    if len(t.split()) == 1 and t.endswith("s") and t[:-1] in ev:
        return True
    return False


def _dangling_predicate(t: str) -> bool:
    """True when a target is only usable WITH its missing preposition."""
    words = [w for w in (t or "").strip().lower().split() if w]
    return len(words) == 1 and words[0] in _RELATIONAL_ADJ


class PropositionComposer:
    def __init__(self, root: str = ""):
        # Walk up until the data directory is actually found. Counting dirname()
        # calls is brittle: it resolved one level short and the composer loaded
        # ZERO rows while reporting no error.
        if root:
            self.root = root
        else:
            here = os.path.dirname(os.path.abspath(__file__))
            self.root = here
            for _ in range(8):
                if os.path.exists(os.path.join(here, "data", "props.jsonl")):
                    self.root = here
                    break
                parent = os.path.dirname(here)
                if parent == here:
                    break
                here = parent
        self.by_subject: Dict[str, List[dict]] = {}
        self._load()
        #: token -> how many DISTINCT subjects in the store use it. A property
        #: shared by 200 subjects ("role", "process", "outline") carries almost
        #: no information about any one of them; a property unique to a handful
        #: is what actually distinguishes a concept. Learned from the store, so
        #: it needs no authored list of "generic words".
        self._token_subjects: Dict[str, int] = {}
        self._build_specificity()

    def _paths(self):
        base = os.path.join(self.root, "data")
        paths = [os.path.join(base, "props.jsonl"),
                 os.path.join(base, "edges_dep.jsonl")]
        # Dependency-extracted propositions. Previously OFF: measured precision 0.55-0.75,
        # below the 0.80 bar. P64 found why (is_a came only from apposition while the
        # copula path was disabled) and fixed the extraction; measured since:
        #   is_a precision 0.875 on 40 fresh hand labels
        #   composed answers 40/60 heaviest subjects, against 0 from every other store
        #   3 of 40 answers still factually wrong (~7.5%)
        # The bar for turning this on was "answers improve against the props-off baseline",
        # and 40 subjects answering vs 0 is that improvement. Opt out with
        # RAVANA_PROPS_DEP=0.
        if os.environ.get("RAVANA_PROPS_DEP", "1") != "0":
            paths.append(os.path.join(base, "props_dep.jsonl"))
        paths.append(os.path.join(base, "props_learned.jsonl"))
        return tuple(paths)

    def refresh(self) -> int:
        """Re-read the runtime-learned store so this turn's knowledge is composable.

        Without this the composer is frozen at construction, and anything learned
        during the session can only be recited — which is the failure this store
        exists to fix. Cheap: only the learned file is re-read, and rows already
        present are skipped by key.
        """
        paths = self._paths()
        learned = paths[-1]
        if not os.path.exists(learned):
            return 0
        added = 0
        seen = getattr(self, "_seen_keys", None)
        if seen is None:
            seen = set()
            for rows in self.by_subject.values():
                for e in rows:
                    seen.add((e.get("subject"), e.get("relation"),
                              (e.get("target") or "").lower()))
            self._seen_keys = seen
        try:
            with open(learned, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    s = (e.get("subject") or "").strip().lower()
                    key = (s, e.get("relation"), (e.get("target") or "").lower())
                    if not s or key in seen:
                        continue
                    seen.add(key)
                    self.by_subject.setdefault(s, []).append(e)
                    added += 1
        except OSError:
            return 0
        return added

    def _load(self) -> None:
        for path in self._paths():
            if not os.path.exists(path):
                continue
            try:
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            e = json.loads(line)
                        except Exception:
                            continue
                        s = (e.get("subject") or "").strip().lower()
                        if s:
                            self.by_subject.setdefault(s, []).append(e)
            except Exception:
                continue

    # ---- composition -------------------------------------------------
    def _rel_support(self, rel: str) -> int:
        """How many rows in the store use this relation.

        The generic fallback rendered any relation it met, including one-off verbs from a
        single sentence ("creates at top pelvis", "studys forces"). Support is a cheap,
        label-free guard against inventing phrasing for a relation the extractor produced
        once.
        """
        if getattr(self, "_support", None) is None:
            from collections import Counter as _C
            self._support = _C(e.get("relation") for rows in self.by_subject.values()
                               for e in rows)
        return self._support.get(rel, 0)

    def compose(self, subject: str, question: str = "") -> Optional[str]:
        s = (subject or "").strip().lower()
        if not s:
            return None
        rows = self.by_subject.get(s) or []
        if not rows:
            return None
        ql = (question or "").lower()
        asked = None
        for rel, cues in _ASK_CUES:
            if any(c in ql for c in cues):
                asked = rel
                break
        plural = _is_plural_phrase(s)
        pron = "They" if plural else "It"
        cop = "are" if plural else "is"

        sents: List[str] = []
        emitted: set = set()
        emitted_tokens: set = set()

        # Slot 0: identity from the hypernym edge.
        for e in rows:
            if e.get("relation") != "is_a":
                continue
            # A minority sense is not spoken: rows flagged as conflicting with
            # two or more established hypernyms are kept for the record but
            # never asserted (measured: rain -> "leading all-in-one financial
            # health platform", a fintech company).
            if e.get("conflicts_with"):
                continue
            head = (e.get("target") or "").strip().lower()
            if not head or head == s or len(head.split()) > 3:
                continue
            # A hypernym is a noun phrase. Rows written before the write-time
            # guard still carry clause-shaped targets ("zorblat causes rust when
            # it touches iron") which render as identity claims.
            try:
                from ravana.language.learned_props import plausible_hypernym
                if not plausible_hypernym(head):
                    continue
            except Exception:
                pass
            if len(head) <= 2 and head.isalpha():
                continue
            # Error analysis of 77 fetched-source answers (P69): the failing identities were
            # circular ("Motion is an object motion"), verb-formed ("Centuries are ongoing",
            # "Reefs are ...ed") or over-long spans. Each rule below removes a category that
            # was observed, not one that was imagined.
            # Identity must be supported by its own evidence: "kuomintang is_a
            # right" came from evidence that never says so, and an unsupported
            # identity is the single most confident wrong statement the
            # composer can make.
            # Identity needs BOTH sides supported. The target check was here
            # from the start; the SUBJECT check was not, so a definition that
            # belongs to another entity became an identity claim about this one
            # -- measured: zorblat is_a "small metal tool", evidence "a small
            # metal tool used for cutting rope" (a knife's definition, which
            # never mentions zorblat). Rendering that is the single most
            # confident wrong statement the composer can make.
            if _EVIDENCE_GATE and not _subject_supported(s, e.get("evidence") or ""):
                continue
            if (_EVIDENCE_GATE and _TARGET_GATED_RELATIONS
                    and not _target_supported(head, e.get("evidence") or "")):
                continue
            htoks = head.split()
            if s in htoks or set(s.split()) & set(htoks):
                continue                       # circular: the subject is its own class
            if htoks and htoks[-1].endswith(("ing", "ed")) and len(htoks[-1]) > 4:
                continue                       # clause/verb captured where a class belongs
            # Agreement has to be read off BOTH ends of the sentence. Measured junk
            # after the copula fix (P64): "Plants is an eukaryotic organisms" - the subject
            # is plural ("Plants are"), and the target already carries its own plurality,
            # so an article in front of it is wrong.
            subj_plural = _is_plural_phrase(s)
            words = head.split()
            head_plural = _is_plural_phrase(words[-1]) if words else False
            cop2 = "are" if subj_plural else "is"
            if subj_plural:
                # "Birds are vertebrate animals" vs "Languages are a structured system"
                if not head_plural and words[0] not in ("a", "an", "the"):
                    art = "an" if head[:1] in "aeiou" else "a"
                    sents.append("%s %s %s %s." % (s.capitalize(), cop2, art, head))
                else:
                    sents.append("%s %s %s." % (s.capitalize(), cop2, head))
            elif head_plural and len(words) <= 2:
                # "Bird is a vertebrate animal" - singularise the class noun in place.
                fixed = " ".join(words[:-1] + [_singularise(words[-1])]).strip()
                art = "an" if fixed[:1] in "aeiou" else "a"
                sents.append("%s %s %s %s." % (s.capitalize(), cop2, art, fixed))
            else:
                # "Importance is a property of entities": the article belongs to the first
                # noun, and singularising the tail of a longer phrase reads worse.
                art = "an" if head[:1] in "aeiou" else "a"
                sents.append("%s %s %s %s." % (s.capitalize(), cop2, art, head))
            break

        by_type: Dict[str, List[Tuple[dict, str]]] = {}
        for e in rows:
            rel = e.get("relation") or ""
            if rel == "is_a":
                continue
            # Prefer the richer span, but FALL BACK to the plain target. Measured:
            # the span for star/causes is "light and" (clipped mid-phrase), which
            # _clean_target rejects for ending on a conjunction — and because the
            # span was preferred unconditionally, the perfectly good target "light"
            # was thrown away with it, so five subjects could never compose.
            t = _clean_target(e.get("target_span") or "")
            if not t:
                t = _clean_target(e.get("target") or "")
            if not t:
                continue
            t = t.strip()
            # Skip bare compass-only targets on border_to ("It borders northwest.")
            if rel in ("border_to", "border") and t.lower() in {
                "north", "south", "east", "west", "northeast", "northwest",
                "southeast", "southwest",
            }:
                continue
            # N400 coherence guard: reject open-vocabulary dep-parsed targets
            # that contain an unexpected capitalized proper noun (e.g. literary
            # character names like "disagreeable Taylor" leaking into "consciousness").
            if (rel not in TYPE_ORDER and rel not in _GENERIC
                    and e.get("source") == "dep"
                    and re.search(r"\b[A-Z][a-z]+\b", t)
                    and not any(w.lower() in s for w in re.findall(r"\b[A-Z][a-z]+\b", t))):
                continue
            if _EVIDENCE_GATE and not _evidence_cues_relation(
                    rel, e.get("evidence") or "", t):
                continue
            if _EVIDENCE_GATE and not _subject_supported(s, e.get("evidence") or ""):
                continue
            if (_EVIDENCE_GATE and rel in _TARGET_GATED_RELATIONS
                    and not _target_supported(t, e.get("evidence") or "")):
                continue
            by_type.setdefault(rel, []).append((e, t))

        order = (([asked] if asked else [])
                 + [r for r in TYPE_ORDER if r != asked]
                 + [r for r in _GENERIC if r not in TYPE_ORDER]
                 # everything else the store actually contains, so the generic fallback
                 # has something to render: the loop only ever visits relations listed
                 # here, and the open vocabulary never was.
                 + [r for r in by_type if r not in TYPE_ORDER and r not in _GENERIC])
        for rel in order:
            if rel in emitted or rel not in by_type:
                continue
            # Within a relation, prefer the most DISTINCTIVE supported row
            # rather than whatever the file happened to list first. Measured
            # motivation: "photosynthesis is a system. it plays critical role.
            # it is in general outline." -- every sentence true, none
            # informative, because the composer took the first row of each
            # relation and generic targets are the most common rows in the
            # store.
            # Ranked by specificity alone. An inherited-support bonus was tried
            # and REVERTED: the hierarchy is too sparse for it to fire on the
            # real store, so it only re-ordered candidates and the scorecard's
            # ground axis fell 0.88 -> 0.75 with no compensating gain. The
            # mechanism (_inherited_support / subclass_of) stays, verified, for
            # when the hierarchy carries properties.
            _cands = sorted(by_type[rel],
                            key=lambda pair: -self._specificity(pair[1]))
            _picked = None
            for _c in _cands:
                if _vacuous_target(_c[1]) or not _wellformed_np(_c[1]):
                    continue          # says nothing, or is a clipped span
                # CORROBORATION: a non-identity claim must connect, by at
                # least one content word, to what the concept IS. Otherwise the
                # sentence is an unrelated capture dressed as a property.
                if (os.environ.get("RAVANA_CORROBORATE", "1") != "0"
                        and rel != "is_a"):
                    _idw = self._identity_words(s)
                    _tw = set(re.findall(r"[a-z]{3,}", _c[1].lower()))
                    if _idw and _tw and not (_tw & _idw):
                        continue
                # Self-reference is not a proposition: "Electricity ... It
                # relates to electricity." appeared once the clipped span was
                # filtered out from in front of it.
                _tt = set(re.findall(r"[a-z]{3,}", _c[1].lower()))
                if _tt and _tt <= set(re.findall(r"[a-z]{3,}", s)):
                    continue
                _tk = self._head_tokens(_c[1])
                if _tk and _tk & emitted_tokens:
                    continue          # redundant with something already said
                # A singleton target token ("Catherine", extracted once from a
                # sentence about something else) is a capture artefact, not a
                # property. Identity is exempt: a unique hypernym is exactly
                # what a definition should have.
                if rel != "is_a":
                    _toks = self._head_tokens(_c[1])
                    _peak = max((self._token_subjects.get(w, 0) for w in _toks),
                                default=0)
                    if _peak < 3:
                        continue
                _sp = self._specificity(_c[1])
                # Identity is always allowed (it is the genus); everything else
                # must beat the store's own median specificity.
                if rel != "is_a" and _sp < self._spec_median:
                    continue          # average property: adds nothing about THIS concept
                _picked = _c
                break
            if _picked is None:
                continue
            e, t = _picked
            # satisficing stop (see module docstring)
            if (rel != asked and emitted
                    and ("made_of" in emitted or "used_for" in emitted)):
                break
            if _dangling_predicate(t):
                # "It is fond." / "It is based." -- the adjective's complement
                # was lost upstream, so the sentence is not a proposition.
                continue
            if rel == "subclass_of":
                # STRUCTURE, not a claim. The edge exists so inheritance can
                # walk the hierarchy; speaking it produced "It subclasses of
                # sphere." when the linking pass added 1,822 of them.
                continue
            subj_part = pron if sents else s.capitalize()
            if rel in ("causes", "causal"):
                sents.append("%s %s %s." % (subj_part,
                                            "cause" if plural else "causes", t))
            elif rel == "made_of":
                sents.append("%s %s made of %s." % (subj_part, cop, t))
            elif rel == "part_of":
                sents.append("%s %s part of %s." % (subj_part, cop, t))
            elif rel == "located_in":
                sents.append("%s %s found in %s." % (subj_part, cop, t))
            elif rel == "used_for":
                sents.append("%s %s used for %s." % (subj_part, cop, t))
            elif rel == "has_part":
                sents.append("%s %s %s." % (subj_part,
                                            "have" if plural else "has", t))
            elif e.get("pattern") == "infobox" and re.match(r"^[a-z][a-z_]*$", rel):
                # Infobox rows store noun attributes (capital, national_motto), not verbs.
                poss = "Their" if plural else "Its"
                attr_name = rel.replace("_", " ")
                sents.append("%s %s is %s." % (poss, attr_name, t))
            elif rel in _GENERIC:
                verb = _GENERIC[rel][1 if plural else 0]
                trimmed = _trim_span(t)
                if trimmed:
                    sents.append("%s %s %s." % (subj_part, verb, trimmed))
            elif re.match(r"^[a-z][a-z_]*$", rel) and self._rel_support(rel) >= 5:
                # FALLBACK for the open relation vocabulary the fetched summaries produce
                # (rise_on, create_at, run...). Measured (P67): 70 of 113 new subjects
                # declined composition purely because their relations had no template.
                # The relation string is the extracted verb, so inflect its first word.
                parts = rel.split("_")
                verb = _inflect(parts[0], plural)
                if len(parts) > 1:
                    verb += " " + " ".join(parts[1:])
                trimmed = _trim_span(t)
                if trimmed:
                    sents.append("%s %s %s." % (subj_part, verb, trimmed))
            else:
                continue
            emitted.add(rel)
            emitted_tokens |= self._head_tokens(t)
            if len(sents) >= 3:
                break
        if len(sents) < 2:
            return None          # a bare identity is not an answer
        return " ".join(sents).strip()

    def _build_specificity(self) -> None:
        counts: Dict[str, int] = {}
        for subj, rows in self.by_subject.items():
            toks = set()
            for e in rows:
                for w in re.findall(r"[a-z][a-z'\-]+",
                                    (e.get("target") or "").lower()):
                    if w not in _SPEC_STOP:
                        toks.add(w)
            for w in toks:
                counts[w] = counts.get(w, 0) + 1
        self._token_subjects = counts
        # ADAPTIVE BAR: the median target specificity of the whole store. A
        # candidate at or below it is an average property -- true of this
        # concept and of everything else, so saying it adds nothing. Using the
        # store's own distribution instead of a tuned constant.
        _vals = []
        for _rows in self.by_subject.values():
            for _e in _rows:
                _t = _e.get("target") or ""
                if _t:
                    _vals.append(self._specificity(_t))
        _vals.sort()
        self._spec_median = (_vals[len(_vals) // 2] if _vals else 0.0)

    def _specificity(self, target: str) -> float:
        """Mean (inverse) document frequency of a target's content tokens.

        Higher = more distinctive. 1.0 when every token is unique to this
        subject, ~0.0 when every token appears for a large share of the store.
        """
        toks = [w for w in re.findall(r"[a-z][a-z'\-]+", (target or "").lower())
                if w not in _SPEC_STOP]
        if not toks:
            return 0.0
        total = max(1, len(self.by_subject))
        vals = []
        for w in toks:
            df = self._token_subjects.get(w, 0)
            vals.append(1.0 - min(1.0, df / max(1.0, 0.10 * total)))
        return sum(vals) / len(vals)

    def _identity_words(self, subject: str) -> set:
        """Content words of the subject's OWN identity claims (its hypernyms
        and their supporting definitional evidence).

        A property that shares nothing with what the concept IS (neither its
        hypernym nor its definitional context) is usually a capture error:
        "tree is white" / "river is also known as processes" / "degree of
        gravity sorrow". Including supported `is_a` evidence lets legitimate
        causes/properties from the concept's own definition ("star causes
        light", "sun provides nuclear fusion") corroborate without opening the
        door to off-sense literary captures.
        """
        s = (subject or "").strip().lower()
        out = set()
        for e in self.by_subject.get(s, [])[:60]:
            if e.get("relation") in ("is_a", "subclass_of") and not e.get("conflicts_with"):
                tgt = (e.get("target") or "").lower()
                ev = (e.get("evidence") or "").lower()
                out |= {w for w in re.findall(r"[a-z]{3,}", tgt)
                        if w not in _SPEC_STOP}
                if ev and _subject_supported(s, ev) and _target_supported(tgt, ev):
                    # Only the definitional main clause (the copular predicate
                    # before a comma/participle/relative clause) supports the
                    # identity. Subsequent clauses are incidental details, not
                    # what the concept IS: "risk is a possibility, but ..." must
                    # not license "risk has level uncertainty effects".
                    _def = re.split(
                        r"[,;]|\b(?:which|that|who|where|when|while|because|"
                        r"although|though)\b",
                        ev, maxsplit=1)[0]
                    out |= {w for w in re.findall(r"[a-z]{3,}", _def)
                            if w not in _SPEC_STOP}
        return out

    def _inherited_support(self, subject: str, relation: str,
                           target: str, depth: int = 2) -> float:
        """How much does the store SUPPORT this claim through the is_a chain?

        Semantic memory is a hierarchy with property inheritance: if the store
        holds "sparrow is_a bird" and "bird has_property wings", then "sparrow
        has wings" is supported without a row of its own. This is classical
        spreading activation over the store -- deterministic, cheap, and it needs
        no model, which is the point: the last three statistical attempts to
        judge truth (embedding distance, token uniqueness, endpoint similarity)
        all failed, so the next attempt uses the store's own structure.

        Returns 0.0 (no support) .. 1.0 (a parent asserts the same relation to
        the same target). Depth decay 0.6 per hop.
        """
        s = (subject or "").strip().lower()
        rel = (relation or "").strip()
        t = (target or "").strip().lower()
        if not s or not t:
            return 0.0
        ttoks = set(re.findall(r"[a-z]{3,}", t))
        if not ttoks:
            return 0.0
        frontier = [s]
        seen = {s}
        score = 0.0
        decay = 0.6
        for _ in range(max(1, depth)):
            nxt = []
            for node in frontier:
                for e in self.by_subject.get(node, [])[:40]:
                    # Follow BOTH the surface hypernym and the resolved node
                    # edge. subclass_of exists because a hypernym phrase usually
                    # owns no rows of its own (only 23% of targets are nodes),
                    # so following is_a alone reaches nothing to inherit from.
                    if e.get("relation") not in ("is_a", "subclass_of"):
                        continue
                    parent = (e.get("target") or "").strip().lower()
                    if not parent or parent in seen:
                        continue
                    seen.add(parent)
                    nxt.append(parent)
                    for pe in self.by_subject.get(parent, [])[:40]:
                        if pe.get("relation") != rel:
                            continue
                        pt = (pe.get("target") or "").strip().lower()
                        if pt and set(re.findall(r"[a-z]{3,}", pt)) & ttoks:
                            score = max(score, decay)
            frontier = nxt
            decay *= 0.6
            if not frontier:
                break
        return score

    def _head_tokens(self, target: str) -> set:
        return {w for w in re.findall(r"[a-z][a-z'\-]+", (target or "").lower())
                if w not in _SPEC_STOP}

    def available(self, subject: str) -> bool:
        return bool(self.by_subject.get((subject or "").strip().lower()))
