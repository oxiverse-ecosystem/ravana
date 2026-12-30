"""Episodic relational slots and QUD-adjacent question->reply binding.

Implements `docs/RESEARCH_RELATIONAL_SLOT_QUD.md`: a brain-inspired dialogue
memory view derived from stored conversational episodes.  Two coupled
computations turn a question into an answer without a bag-of-words competition
between the question and whole conversational turns:

* Syntactic bootstrapping (Gleitman 1990; Fisher, Gleitman & Gleitman 1991):
  closed-class dependency frames (nsubj, dobj/attr/pobj, verb/preposition)
  yield typed propositions ``(owner, frame, value, speaker, source)``.  Value
  categories are learned distributionally from the head nouns filling each
  frame, never from a hand-written topic or entity lexicon.
* Encoding specificity / adjacency pairs (Tulving & Thomson 1973; Schegloff &
  Sacks 1973; Clark & Schaefer 1989; Roberts 2012; McClelland et al. 1995):
  a stored interrogative is bound to its conditionally relevant reply.  The
  incoming question cues the *stored question*; pattern completion returns the
  *stored reply* even when the two share no content words.

The index is a pure, picklable projection of ``ParticipantRecall.records``:
no spaCy pipeline or model object is retained, so replay snapshots need no
format change and the view can be rebuilt lazily when records grow.
"""
from __future__ import annotations

import functools
import math
import os
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ravana.chat.participant_recall import stem, toks

# Closed-class grammar only: auxiliaries, pronouns, specifiers and wh-operators.
_AUX = frozenset({
    "be", "am", "is", "are", "was", "were", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "can",
    "could", "may", "might", "must", "used",
})
_WH = frozenset({"what", "which", "who", "whom", "whose", "where", "when", "why", "how"})
_CLOSED = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by",
    "from", "about", "into", "over", "after", "before", "during", "and",
    "or", "but", "that", "this", "these", "those", "it", "its", "i", "we",
    "you", "he", "she", "they", "my", "our", "your", "his", "her", "their",
    "me", "us", "him", "them", "there", "here", "so", "also", "just", "very",
    "not", "no", "some", "any", "all", "other", "another", "besides", "except",
    "than", "as", "if", "then", "when", "while", "because", "really", "much",
    "got", "get", "like", "kind", "type", "sort", "ways", "thing", "things",
})
_POSS_PRON = frozenset({"my", "our", "your", "his", "her", "their", "its"})
_ANAPHORA = frozenset({"he", "she", "they", "it", "them", "him", "his", "her", "their", "its"})
# Closed-class spatial prepositions: grammatical locative case (Hickok &
# Poeppel 2007 dorsal stream maps prepositional case onto semantic roles).
# Used only to match a "where" wh-operator to locative argument frames.
_LOCATIVE_PREPS = frozenset({
    "at", "in", "on", "inside", "into", "to", "from", "through", "over",
    "under", "near", "around", "across", "along", "behind", "between",
    "beside", "outside", "within", "upon", "off", "onto", "toward",
    "towards", "throughout", "beyond", "above", "below",
})
_TEMPORAL_PREPS = frozenset({
    "in", "on", "at", "during", "after", "before", "since", "until", "by",
    "for", "throughout",
})
# Prepositions that introduce a direct-object-like stimulus/theme rather than
# a spatial/instrumental adjunct (used for wh-object case agreement).
_OBJECT_PREPS = frozenset({"for", "about", "of", "as"})
_INSTRUMENT_PREPS = frozenset({"with", "by"})
_ACK = re.compile(
    r"^\s*(?:oh|ah|wow|cool|nice|great|awesome|lovely|sure|yes|yeah|yep|yup|"
    r"thanks|thank you|that'?s (?:great|nice|awesome|wonderful|amazing|so sweet)|"
    r"i (?:love|like) that|sounds (?:great|good|fun|amazing|wonderful))[\s!.,?]*$",
    re.I,
)
_LINE = re.compile(r"[.!?]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_TAG_QUESTION = re.compile(
    r",\s*(?:right|correct|huh|okay|ok|yeah|isn't it|aren't they|don't you|"
    r"didn't you|doesn't it|won't you|wouldn't you|can't you)\s*\??\s*$",
    re.I,
)
_QUESTION_START = re.compile(
    r"^\s*(?:" + "|".join(sorted(_WH | _AUX)) + r")\b", re.I
)


def _question_clauses(text: str) -> List[str]:
    """Extract genuine interrogative clauses from a possibly mixed turn.

    LoCoMo turns frequently combine phatic/context statements with one real
    question, or end a declarative with a tag question ("Cute, right?").
    Treating the whole turn as the stored question lets statements masquerade
    as QUD antecedents (e.g. a reply turn containing "right?" paired with the
    next turn's unrelated answer).  We isolate sentence-level questions and
    reject tag questions, which are confirmation checks on a declarative.
    """
    out: List[str] = []
    for sent in _SENTENCE_SPLIT.split((text or "").strip()):
        s = sent.strip()
        if not s:
            continue
        if _TAG_QUESTION.search(s):
            continue
        if _QUESTION_START.match(s) or s.rstrip().endswith("?"):
            out.append(s)
    return out


def _is_interrogative(text: str) -> bool:
    """Syntactic interrogative detection independent of final punctuation.

    LoCoMo dialogue ingestion strips final '?', so a punctuation-only test
    misses virtually every stored question.  Closed-class wh-operators and
    auxiliary-initial inversion identify the same speech act structurally.
    """
    t = (text or "").strip()
    if not t:
        return False
    if "?" in t:
        return True
    return bool(_QUESTION_START.match(t))


def _enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) != "0"


def _norm(v: Optional[Sequence[float]]) -> Optional[List[float]]:
    # _glove_vector returns a numpy ndarray; `not v` raises ValueError there.
    if v is None or len(v) == 0:
        return None
    n = math.sqrt(sum(float(x) * float(x) for x in v))
    if n < 1e-9:
        return None
    return [float(x) / n for x in v]


def _cos(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    return sum(float(x) * float(y) for x, y in zip(a, b))


@functools.lru_cache(maxsize=4096)
def _wordnet_closure(word: str, max_depth: int = 5) -> frozenset:
    """Synset names on the hypernym closure of ``word`` (general ontology).

    Only the two most frequent noun senses enter the closure (WordNet orders
    synsets by frequency).  Including all senses conflates homonyms: ``cat``
    acquires ``activity`` through the rare CAT-scan sense, ``carrot`` through
    its incentive sense, and ``violin`` through its player sense (Rosch 1976
    basic-level sense selection).
    """
    w = (word or "").lower().strip()
    if len(w) < 2:
        return frozenset()
    try:
        from nltk.corpus import wordnet as wn  # type: ignore
    except Exception:
        return frozenset()
    out = set()
    try:
        for syn in wn.synsets(w, pos=wn.NOUN)[:2]:
            out.add(syn.name().split(".", 1)[0])
            frontier = [(syn, 0)]
            seen = {syn}
            while frontier:
                cur, depth = frontier.pop()
                if depth >= max_depth:
                    continue
                for h in cur.hypernyms():
                    if h in seen:
                        continue
                    seen.add(h)
                    out.add(h.name().split(".", 1)[0])
                    frontier.append((h, depth + 1))
    except Exception:
        return frozenset()
    return frozenset(out)


@functools.lru_cache(maxsize=4096)
def _wordnet_own(word: str) -> frozenset:
    """Primary (most frequent) non-unique-beginner noun sense of ``word``.

    WordNet orders noun synsets by frequency; unique beginners (`noun.Tops`,
    e.g. entity/event/person) are too abstract to license category membership
    (Rosch et al. 1976 basic-level categories).  Using only the primary
    non-Tops sense keeps taxonomy conservative: ``activity`` licenses
    ``pottery`` via ``activity.n.01`` while ``event`` does not license
    ``growth`` via the Top root ``event.n.01``.
    """
    w = (word or "").lower().strip()
    if len(w) < 2:
        return frozenset()
    try:
        from nltk.corpus import wordnet as wn  # type: ignore
        for s in wn.synsets(w, pos=wn.NOUN):
            if s.lexname() == "noun.Tops":
                continue
            return frozenset({s.name().split(".", 1)[0]})
        return frozenset()
    except Exception:
        return frozenset()


@functools.lru_cache(maxsize=8192)
def _wordnet_taxonomic(a: str, b: str) -> float:
    """Direct WordNet subsumption between category ``a`` and value ``b``.

    The category's own synset must occur in the value's hypernym closure, not
    merely a shared distant root (so every noun does not match every noun).
    """
    if not a or not b:
        return 0.0
    own = _wordnet_own(a)
    closure = _wordnet_closure(b)
    if not own or not closure:
        return 0.0
    return 1.0 if (own & closure) else 0.0


@functools.lru_cache(maxsize=2048)
def _wordnet_eventive_category(word: str) -> bool:
    """Does the wh-category subsume event/activity nominals in WordNet?"""
    closure = _wordnet_closure(word)
    if not closure:
        return False
    return bool(closure & {"event", "act", "activity", "happening", "action"})


@functools.lru_cache(maxsize=2048)
def _wordnet_person(word: str) -> bool:
    """Is the candidate nominal's lexical class a person/agent?"""
    closure = _wordnet_closure(word)
    return bool(closure & {"person", "causal_agent"})


@functools.lru_cache(maxsize=4096)
def _verb_similarity(a: str, b: str) -> float:
    """WordNet Wu–Palmer predicate similarity between two verb lemmas."""
    a = (a or "").lower().strip()
    b = (b or "").lower().strip()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    try:
        from nltk.corpus import wordnet as wn  # type: ignore
        sa = wn.synsets(a, pos=wn.VERB)[:4]
        sb = wn.synsets(b, pos=wn.VERB)[:4]
        best = 0.0
        for x in sa:
            for y in sb:
                try:
                    val = x.wup_similarity(y) or 0.0
                except Exception:
                    val = 0.0
                if val > best:
                    best = float(val)
        return best
    except Exception:
        return 0.0


def _mean_norm(vecs: Iterable[Sequence[float]]) -> Optional[List[float]]:
    acc: List[float] = []
    n = 0
    for v in vecs:
        nv = _norm(v)
        if nv is None:
            continue
        if not acc:
            acc = [0.0] * len(nv)
        for i, x in enumerate(nv):
            acc[i] += x
        n += 1
    return _norm(acc) if n else None


class DialogueSlotIndex:
    """Derived relational-slot and QUD index over an episode record sequence."""

    def __init__(self, vector_fn: Optional[Callable[[str], Any]] = None) -> None:
        self.vector_fn = vector_fn
        self.slots: List[dict] = []
        self.qud: List[dict] = []
        self.frame_values: Dict[str, Counter] = defaultdict(Counter)
        self.frame_centroids: Dict[str, List[float]] = {}
        self.type_threshold: float = 0.28
        self._n_records = -1

    # -- pickling: never retain an engine-bound vector callback ------------
    def __getstate__(self) -> dict:
        st = dict(self.__dict__)
        st["vector_fn"] = None
        return st

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.vector_fn = None

    # -- distributional projection -----------------------------------------
    def _vec(self, phrase: str) -> Optional[List[float]]:
        """Distributional category centroid for a phrase (GloVe when available).

        _glove_vector is a word lookup returning None for multiword phrases, so
        compose by additive averaging of the content-word vectors (Mitchell &
        Lapata 2010).  This yields a category centroid for both slot heads and
        whole interrogatives without any phrase-list memorization.
        """
        if not phrase or self.vector_fn is None:
            return None
        try:
            v = self.vector_fn(phrase)
            nv = _norm(v)
            if nv is not None:
                return nv
        except Exception:
            pass
        words = [w for w in toks(phrase) if w not in _CLOSED and w not in _WH and len(w) > 2]
        if not words:
            return None
        try:
            return _mean_norm(self.vector_fn(w) for w in words)
        except Exception:
            return None

    def _update_frame_centroids(self) -> None:
        self.frame_centroids = {
            frame: c for frame, cnt in self.frame_values.items()
            if (c := _mean_norm(
                self._vec(w) for w, k in cnt.items() if k >= 1
            )) is not None
        }

    # -- syntactic bootstrapping -------------------------------------------
    @staticmethod
    def _nlp():
        try:
            from ravana.chat.dense_semantic import get_spacy_nlp
            return get_spacy_nlp()
        except Exception:
            return None

    @staticmethod
    def _join_tokens(tokens) -> str:
        text = " ".join(t.text for t in tokens if t.dep_ != "punct")
        text = re.sub(r"\s+([’']s|n[’']t)\b", r"\1", text)
        return re.sub(r"\s+", " ", text).strip(" ,.;:!?")

    @staticmethod
    def _span_tokens(tok) -> str:
        """Clean constituent span of a noun-phrase head.

        Determiners and stray conjunctions are excluded; only the head's own
        nominal modifiers (amod/compound/nummod/flat/fixed) and a named
        possessor are included.  Possessive pronouns (my/our/your/...) are
        stripped so values canonicalize to the possessed noun ("my violin"
        -> "violin").
        """
        allowed = {
            "amod", "compound", "nummod", "quantmod", "clf", "flat", "fixed",
        }
        inds = {tok.i}

        def gather(t):
            for c in t.children:
                if c.dep_ in allowed:
                    inds.add(c.i)
                    gather(c)
                elif (c.dep_ == "acl" and c.tag_ == "VBG"
                      and len(c.text) > 4 and c.text.lower().endswith("ing")):
                    # Post-modifying gerund inside the NP ("poetry reading").
                    inds.add(c.i)
                    gather(c)

        gather(tok)
        for c in tok.children:
            if c.dep_ == "poss":
                if c.text.lower() in _POSS_PRON:
                    continue
                inds.add(c.i)
                gather(c)
                # spaCy attaches the "'s" clitic to the possessor rather than
                # the possessed head; include it so "Charlotte's Web" keeps
                # its possessive form instead of collapsing to "Charlotte Web".
                for cc in c.children:
                    if cc.dep_ == "case" and cc.text.lower() in {"'s", "’s"}:
                        inds.add(cc.i)
        toks_ = sorted((tok.doc[i] for i in inds), key=lambda t: t.i)
        return DialogueSlotIndex._join_tokens(toks_)

    @staticmethod
    def _owner_of(tok, speaker: str, known_speakers: set) -> str:
        """Resolve a subject/possessor to a speaker or addressee.

        First/second person are grammatical role mappings.  In a two-party
        dialogue, "you/your" refers to the interlocutor (the other known
        speaker).  Anaphoric third-person subjects in a speaker's own turn are
        resolved by discourse continuity to the current speaker unless a named
        participant is present (Grosz, Joshi & Weinstein 1995 centering).
        """
        if tok is None:
            return speaker
        low = tok.text.lower()
        if low in {"i", "we", "my", "our", "me", "us"} or low.startswith(("i'", "we'")):
            return speaker
        if low in {"you", "your", "yours", "yourself"}:
            others = [sp for sp in known_speakers if sp and sp != speaker]
            return others[0] if len(others) == 1 else ""
        for sp in sorted(known_speakers, key=len, reverse=True):
            if low == sp or low.startswith(sp + "'") or low.startswith(sp + "’"):
                return sp
            if len(sp) >= 4 and (low.startswith(sp[:4]) or sp.startswith(low[:4])) and len(low) >= 4:
                return sp
        if low in {"he", "she", "they", "his", "her", "their", "it", "its",
                   "him", "them"}:
            return speaker
        return ""

    @staticmethod
    def _is_gerund_event(tok) -> bool:
        """Morphological gerund/event noun whose PP complement marks an event."""
        low = tok.text.lower()
        if len(low) <= 4 or not low.endswith("ing"):
            return False
        if tok.pos_ not in {"NOUN", "PROPN", "VERB"}:
            return False
        if any(c.dep_ == "prep" and any(g.dep_ == "pobj" for g in c.children)
               for c in tok.children):
            return True
        if tok.dep_ == "compound" and tok.head is not None:
            return any(c.dep_ == "prep" and any(g.dep_ == "pobj" for g in c.children)
                       for c in tok.head.children)
        if tok.dep_ == "pobj" and tok.head is not None and tok.head.lemma_.lower() == "of":
            root = tok
            seen = set()
            while root.head is not root and root.i not in seen:
                seen.add(root.i)
                root = root.head
            return any(c.dep_ == "prep" and c is not tok.head
                       and any(g.dep_ == "pobj" for g in c.children)
                       for c in root.children)
        return False

    @staticmethod
    def _prep_objs(tok):
        for c in tok.children:
            if c.dep_ in {"prep", "agent"}:
                for g in c.children:
                    if g.dep_ == "pobj":
                        yield c.lemma_.lower(), g

    @staticmethod
    def _value_heads(v):
        """Expand one argument head into coordinated/appositive value heads."""
        vals = []
        appos = [c for c in v.children if c.dep_ == "appos"]
        roots = appos if appos else [v]
        for r in roots:
            vals.append(r)
            for c in r.children:
                if c.dep_ == "conj" and c.pos_ in {"NOUN", "PROPN", "NUM"}:
                    vals.append(c)
        return vals

    def _extract_caption_slots(self, caption: str, add_slot) -> None:
        """Extract depictive event->theme relations from image captions.

        Captions are nominal clauses ("a painting of a sunset..."); the
        deverbal noun's "of" complement is its theme.  The morphological stem
        of the event noun (painting -> paint) links it to verbal predicates in
        questions without any topic lexicon.
        """
        if not caption:
            return
        nlp = self._nlp()
        if nlp is None:
            return
        try:
            doc = nlp(caption)
        except Exception:
            return
        for tok in doc:
            low = tok.text.lower()
            if tok.pos_ not in {"NOUN", "PROPN"} or len(low) <= 4 or not low.endswith("ing"):
                continue
            preps = [c for c in tok.children
                     if c.dep_ == "prep" and c.lemma_.lower() in {"of", "about"}
                     and any(g.dep_ == "pobj" for g in c.children)]
            if not preps:
                continue
            pred = stem(low)
            for prep in preps:
                for pobj in [g for g in prep.children if g.dep_ == "pobj"]:
                    # "a bunch of flowers": the inner theme is flowers.
                    inner = [g for c in pobj.children
                             if c.dep_ == "prep" and c.lemma_.lower() == "of"
                             for g in c.children if g.dep_ == "pobj"]
                    for vt in (inner or [pobj]):
                        add_slot(pred, prep.lemma_.lower(), vt,
                                 frame=f"{pred}:{prep.lemma_.lower()}",
                                 cue_text=caption, kind="caption_slot")
            # The depicted event nominal itself is an activity instance
            # ("a painting of a sunset" -> depicted activity: painting).
            add_slot("depict", "", tok, value_tok=tok, frame="depict",
                     cue_text=caption, kind="caption_slot")

    def _extract_slots(self, records: Sequence[dict], speakers: set) -> List[dict]:
        nlp = self._nlp()
        if nlp is None:
            return []
        out: List[dict] = []
        seen_slots = set()

        def resolve_owner(subj, speaker):
            if subj is None:
                return speaker, ""
            owner = self._owner_of(subj, speaker, speakers)
            nested = ""
            if subj.pos_ in {"NOUN", "PROPN"}:
                poss = next((t for t in subj.children if t.dep_ == "poss"), None)
                if poss is not None:
                    p_owner = self._owner_of(poss, speaker, speakers)
                    if p_owner:
                        nested = f"{p_owner}::{subj.lemma_.lower()}"
                        owner = nested
            if not owner:
                owner = speaker
            return owner, nested

        def subj_head_of(subj) -> str:
            if subj is None:
                return ""
            low = subj.text.lower()
            if subj.pos_ in {"NOUN", "PROPN"}:
                return subj.lemma_.lower()
            if low in {"they", "them"}:
                return "they"
            if low in {"he", "him"}:
                return "he"
            if low in {"she", "her"}:
                return "she"
            if low in {"i", "me"}:
                return "i"
            if low in {"we", "us"}:
                return "we"
            if low in {"you"}:
                return "you"
            return ""

        for idx, rec in enumerate(records):
            text = rec.get("text") or ""
            if rec.get("ack") and not rec.get("caption"):
                continue
            if not text and not rec.get("caption"):
                continue
            speaker = rec.get("owner") or ""
            ses = rec.get("session", 0)
            date = rec.get("date", "")

            def add_slot(pred, prep, v, *, frame=None, owner=speaker, nested="",
                         cue_text=None, kind="slot", value_tok=None, subj_head=""):
                if v is None:
                    return
                vtok = value_tok or v
                if vtok.pos_ not in {"NOUN", "PROPN", "NUM", "VERB"}:
                    return
                span = self._span_tokens(vtok)
                if not span or len(span.split()) > 8:
                    return
                head = vtok.lemma_.lower()
                if head in _CLOSED or head in _WH:
                    return
                fr = frame or (f"{pred}:{prep}" if prep else pred)
                key = (idx, fr, head, span)
                if key in seen_slots:
                    return
                seen_slots.add(key)
                self.frame_values[fr][head] += 1
                span_words = {w.lower() for w in re.findall(r"[A-Za-z]+", span)}
                eventive = bool(
                    vtok.tag_ == "VBG"
                    or any(
                        (t.tag_ == "VBG" and t.pos_ in {"VERB", "NOUN"})
                        or (t.pos_ in {"NOUN", "PROPN"} and t.tag_ in {"NN", "NNS"}
                            and len(t.text) > 4 and t.text.lower().endswith("ing"))
                        for t in vtok.doc if t.text.lower() in span_words
                    )
                )
                out.append({
                    "owner": owner, "speaker": speaker, "frame": fr,
                    "value": span, "head": head, "source": idx,
                    "session": ses, "date": date,
                    "text": cue_text if cue_text is not None else text,
                    "nested": nested, "q_cue": "", "q_vec": None, "kind": kind,
                    "subj_head": subj_head, "eventive": eventive,
                })

            # Captions describe the image turn's depicted events/objects.
            if rec.get("caption"):
                self._extract_caption_slots(rec.get("caption") or "", add_slot)

            if not text:
                continue
            try:
                doc = nlp(text)
            except Exception:
                continue
            for sent in doc.sents:
                # Skip only the interrogative sentence, not an entire mixed
                # turn that contains a question and a declarative statement.
                if _is_interrogative(sent.text):
                    continue
                sent_subj = next(
                    (t for t in sent if t.dep_ in {"nsubj", "nsubjpass", "csubj"}), None
                )
                for pred_tok in sent:
                    is_copula = (
                        pred_tok.lemma_.lower() == "be"
                        and pred_tok.pos_ in {"AUX", "VERB"}
                        and any(c.dep_ in {"attr", "oprd"} for c in pred_tok.children)
                    )
                    is_verb = (pred_tok.pos_ == "VERB" or pred_tok.tag_ == "VBG"
                               or is_copula)
                    if not is_verb:
                        continue
                    pred = pred_tok.lemma_.lower()
                    if pred in _AUX and pred != "be":
                        continue
                    subj = next(
                        (t for t in sent if t.dep_ in {"nsubj", "nsubjpass", "csubj"}
                         and t.head.i == pred_tok.i),
                        sent_subj,
                    )
                    owner, nested = resolve_owner(subj, speaker)
                    subj_head = subj_head_of(subj)
                    vals = []
                    for t in pred_tok.children:
                        if t.dep_ in {"dobj", "attr", "oprd", "xcomp"}:
                            if t.pos_ in {"NOUN", "PROPN", "NUM", "VERB"} or t.tag_ == "VBG":
                                vals.extend(self._value_heads(t))
                    # Conjoined gerund complement ("love dinosaurs and being
                    # out in nature"): its PP object belongs to the same frame.
                    conj_preps = []
                    for c in pred_tok.children:
                        if c.dep_ == "conj" and c.pos_ in {"AUX", "VERB"} and c.tag_ == "VBG":
                            conj_preps.extend(self._prep_objs(c))
                    for v in vals:
                        add_slot(pred, "", v, owner=owner, nested=nested,
                                 cue_text=sent.text, subj_head=subj_head)
                    # Matrix verb + gerund object + locative PP ("took my fam
                    # camping in the mountains"): the locative belongs to the
                    # embedded event (camp:in), not the matrix verb (take:in).
                    for gt in pred_tok.children:
                        if gt.dep_ not in {"dobj", "obj", "xcomp", "advcl"}:
                            continue
                        glow = gt.text.lower()
                        if (len(glow) <= 4 or not glow.endswith("ing")
                                or gt.pos_ not in {"NOUN", "PROPN", "VERB"}):
                            continue
                        ev = stem(glow)
                        for prep, pobj in self._prep_objs(pred_tok):
                            for v in self._value_heads(pobj):
                                add_slot(ev, prep, v, owner=owner, nested=nested,
                                         cue_text=sent.text, subj_head=subj_head)
                    for prep, pobj in self._prep_objs(pred_tok):
                        for v in self._value_heads(pobj):
                            add_slot(pred, prep, v, owner=owner, nested=nested,
                                     cue_text=sent.text, subj_head=subj_head)
                        # Nested PP ("trip in the forest") and compound event
                        # nominal ("camping trip in the forest" -> camp:in).
                        for nprep, npobj in self._prep_objs(pobj):
                            for v in self._value_heads(npobj):
                                add_slot(pred, nprep, v, owner=owner, nested=nested,
                                         cue_text=sent.text, subj_head=subj_head)
                                for comp in pobj.children:
                                    if comp.dep_ == "compound" and self._is_gerund_event(comp):
                                        ev = stem(comp.text.lower())
                                        add_slot(ev, nprep, v, owner=owner, nested=nested,
                                                 cue_text=sent.text, subj_head=subj_head)
                    for prep, pobj in conj_preps:
                        for v in self._value_heads(pobj):
                            add_slot(pred, prep, v, owner=owner, nested=nested,
                                     cue_text=sent.text, subj_head=subj_head)
                    # Possessive sub-entity bridge inside a subject ("my kids love ...")
                    if nested and (vals or any(True for _ in self._prep_objs(pred_tok))):
                        add_slot("have", "", subj, owner=speaker, nested="",
                                 frame="have", kind="slot", cue_text=sent.text)

                # Gerund / event nominal predications ("family camping at the
                # beach") not parsed as finite verbs.
                for tok in sent:
                    if not self._is_gerund_event(tok) or tok.tag_ == "VBG" and tok.pos_ == "VERB":
                        continue
                    ev = stem(tok.text.lower())
                    poss = next((t for t in tok.children if t.dep_ == "poss"), None)
                    eowner = self._owner_of(poss, speaker, speakers) if poss is not None else speaker
                    if not eowner:
                        eowner = speaker
                    preps = list(self._prep_objs(tok))
                    if not preps and tok.head is not None and tok.head.lemma_.lower() == "of":
                        # Repair a matrix-attached adjunct: "Here's a pic of my
                        # family camping at the beach." (at -> beach attached
                        # to the existential 's rather than to 'camping').
                        root = sent.root
                        if root is not None:
                            preps = [(p, g) for p, g in self._prep_objs(root)
                                     if p != tok.head.lemma_.lower()]
                    if not preps and tok.dep_ == "compound" and tok.head is not None:
                        preps = list(self._prep_objs(tok.head))
                    for prep, pobj in preps:
                        for v in self._value_heads(pobj):
                            add_slot(ev, prep, v, owner=eowner, nested="",
                                     cue_text=sent.text,
                                     subj_head=subj_head_of(sent_subj))
        self._update_frame_centroids()
        return out

    # -- QUD / adjacency-pair binding --------------------------------------
    @staticmethod
    def _content_stems(text: str, names: set) -> set:
        return {
            stem(w) for w in toks(text)
            if w not in names and stem(w) not in _CLOSED and stem(w) not in _WH
            and len(w) > 2
        }

    def _build_qud(self, records: Sequence[dict], speakers: set) -> List[dict]:
        pairs: List[dict] = []
        n = len(records)
        for i, rec in enumerate(records):
            full_text = rec.get("text") or ""
            if not full_text:
                continue
            if rec.get("question"):
                clauses = [full_text.strip()]
            else:
                clauses = _question_clauses(full_text)
            if not clauses:
                continue
            q_text = " ".join(clauses)
            q_clause_stems = self._content_stems(q_text, speakers)
            if not q_clause_stems:
                continue
            # Keep the full turn's content stems as associative context (e.g.
            # "Pets sure do bring so much joy... What are their names?"), but
            # require any query match to share at least one content stem with
            # the interrogative clause itself (checked in _qud_match).
            q_stems = self._content_stems(full_text, speakers)
            if len(q_stems) < 2:
                continue
            for gap in (1, 2):
                j = i + gap
                if j >= n:
                    break
                ans = records[j]
                a_text = ans.get("text") or ""
                if (ans.get("question")
                        or _question_clauses(a_text)
                        or ans.get("ack") or ans.get("owner") == rec.get("owner")):
                    continue
                if _ACK.match(a_text.strip()):
                    continue
                a_stems = self._content_stems(a_text, speakers)
                pairs.append({
                    "q_idx": i, "a_idx": j, "q_text": q_text, "q_full_text": full_text,
                    "a_text": a_text,
                    "q_stems": q_stems, "q_clause_stems": q_clause_stems,
                    "a_stems": a_stems, "q_vec": self._vec(q_text),
                    "owner": ans.get("owner") or "", "speaker": ans.get("owner") or "",
                    "session": ans.get("session", 0), "date": ans.get("date", ""),
                    "gap": gap, "kind": "qud",
                    # Corpus-internal grounding weight is kept for the paper's
                    # adjacency semantics; it is not a query-time lexical shortcut.
                    "grounding": len(q_stems & a_stems) / max(len(q_stems), 1),
                })
                break
        return pairs

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        return len(a & b) / max(len(a | b), 1)

    # -- build / lazy refresh ----------------------------------------------
    def build(self, records: Sequence[dict], speakers: set,
              vector_fn: Optional[Callable[[str], Any]] = None) -> None:
        if vector_fn is not None:
            self.vector_fn = vector_fn
        if self._n_records == len(records) and self.slots:
            return
        self.frame_values.clear()
        self.frame_centroids.clear()
        self.qud = self._build_qud(records, speakers)
        self.slots = self._extract_slots(records, speakers)
        self._n_records = len(records)
        self._calibrate_type_threshold(speakers)
        # Derive per-slot distributional vectors once (cheap, picklable floats).
        # Compositional max-pooling over the full phrase, head and content
        # words keeps multi-word values ("pottery class", "dinosaur exhibit")
        # from being flattened away by the head token.
        for s in self.slots:
            vecs: List[List[float]] = []
            for phrase in [s["value"], s["head"]]:
                if not phrase or len(str(phrase)) <= 2:
                    continue
                v = _norm(self._vec(str(phrase)))
                if v is None:
                    continue
                if not any(_cos(v, old) > 0.999 for old in vecs):
                    vecs.append(v)
            s["val_vecs"] = vecs
            s["val_vec"] = vecs[0] if vecs else None
            s["cue_vec"] = self._vec(s["text"])

    def _calibrate_type_threshold(self, speakers: set) -> None:
        """Learn the answer-type gate from the corpus's own QUD pairs.

        Positive pairs are (stored interrogative wh-restrictor, stored reply).
        The 15th percentile is a robust lower quantile: broad questions such as
        "what inspired you" have abstract wh-heads and set the floor, while
        idiosyncratic discourse still cannot drag it to zero.  No per-topic
        threshold table is used.
        """
        pos = []
        for p in self.qud:
            q = self._parse_question(p["q_text"], "", speakers)
            if not q["wh_nouns"]:
                continue
            av = self._vec(p["a_text"])
            if av is None:
                continue
            pos.append(self._type_agreement("", av, q))
        if len(pos) >= 8:
            pos.sort()
            self.type_threshold = max(0.08, min(0.32, pos[max(0, int(0.15 * len(pos)))]))

    # -- question parsing ---------------------------------------------------
    @staticmethod
    def _phrase_of(tok) -> str:
        """Surface noun phrase headed by ``tok`` including left/right modifiers."""
        inds = {tok.i}

        def gather(t):
            for c in t.children:
                if c.dep_ in {"amod", "compound", "npadvmod", "nummod",
                              "flat", "fixed", "conj", "nmod"}:
                    if c.pos_ in {"PUNCT", "DET", "ADP"}:
                        continue
                    inds.add(c.i)
                    gather(c)

        gather(tok)
        words = [tok.doc[i].text for i in sorted(inds)
                 if tok.doc[i].pos_ not in {"PUNCT", "DET"}]
        return " ".join(words).strip()

    @staticmethod
    def _main_clause_verb(tok) -> bool:
        """True when ``tok`` is a predicate of the question's main clause.

        Verbs inside relative clauses, participial modifiers, adverbial
        clauses, or infinitival complements ("her children enjoying the Grand
        Canyon") specify a participant/event, not the asked argument frame.
        Walking the dependency path to ROOT keeps only main-clause predicates
        (root and coordinated main verbs).
        """
        blockers = {"relcl", "acl", "advcl", "ccomp", "xcomp",
                     "csubj", "csubjpass", "parataxis", "appos"}
        cur = tok
        seen = set()
        while cur is not None and cur.i not in seen:
            seen.add(cur.i)
            if cur.dep_ in blockers:
                return False
            if cur.dep_ == "ROOT" or cur.head is cur:
                return True
            cur = cur.head
        return True

    def _parse_question(self, question: str, owner: str, speakers: set) -> dict:
        nlp = self._nlp()
        wh_nouns: List[str] = []
        preds: List[str] = []
        nested = ""
        nested_plural = False
        nested_stems: set = set()
        wh_plural = False
        wh_role = ""
        wh_phrase = ""
        perfect = False
        if nlp is not None:
            try:
                doc = nlp(question)
                # Copular "What is X a reminder of?": the wh-word is the
                # complement of the predicate nominal's stranded preposition
                # (a reminder of __), not the category of X.  Its nominalization
                # ("reminder" -> remind) supplies the lexical predicate frame.
                copula_wh_pp = False
                for t in doc:
                    if (t.lower_ in {"what", "which"} and t.dep_ == "attr"
                            and t.head.lemma_ == "be"):
                        for a in t.head.children:
                            if (a.i != t.i and a.dep_ in {"attr", "oprd"}
                                    and a.pos_ in {"NOUN", "PROPN"}
                                    and any(c.dep_ == "prep"
                                            and not any(g.dep_ == "pobj" for g in c.children)
                                            for c in a.children)):
                                copula_wh_pp = True
                for tok in doc:
                    # Perfect aspect: "Where has Melanie camped?" quantifies
                    # over an experience set, unlike a definite past event.
                    if (tok.lemma_ == "have" and tok.dep_ in {"aux", "auxpass"}
                            and tok.head is not None and tok.head.tag_ == "VBN"):
                        perfect = True
                    if tok.lower_ == "where":
                        wh_role = "locative"
                    elif tok.lower_ == "when":
                        wh_role = "temporal"
                    elif tok.lower_ in {"who", "whom", "whose"}:
                        wh_role = wh_role or "person"
                    elif tok.lower_ == "why":
                        wh_role = "reason"
                    elif tok.lower_ == "how":
                        wh_role = wh_role or "manner"
                    if tok.lower_ in {"what", "which"}:
                        # Predicate-nominal "what": the wh-head is the copula's
                        # nsubj noun ("what are Melanie's pets' names?" -> names).
                        if tok.dep_ == "attr" and tok.head.lemma_ == "be":
                            if not copula_wh_pp:
                                for ch in tok.head.children:
                                    if ch.dep_ in {"nsubj", "nsubjpass"} and ch.pos_ in {"NOUN", "PROPN"}:
                                        wh_nouns.append(ch.lemma_.lower())
                                        if not wh_phrase:
                                            wh_phrase = self._phrase_of(ch)
                        # Wh-determiner + noun ("what instruments", "what kind
                        # of art", "what transgender-specific events"): the noun
                        # head is a determiner child of the wh-word.
                        if tok.dep_ == "det" and tok.head.pos_ in {"NOUN", "PROPN"}:
                            h = tok.head
                            if h.lemma_.lower() in {"kind", "type", "sort"}:
                                for c in h.children:
                                    if c.dep_ == "prep" and c.lemma_.lower() == "of":
                                        for g in c.children:
                                            if g.dep_ == "pobj" and g.pos_ in {"NOUN", "PROPN"}:
                                                wh_nouns.append(g.lemma_.lower())
                                                if not wh_phrase:
                                                    wh_phrase = self._phrase_of(g)
                            else:
                                wh_nouns.append(h.lemma_.lower())
                                if not wh_phrase:
                                    wh_phrase = self._phrase_of(h)
                            if ("Plur" in h.morph.get("Number", [])
                                    or h.tag_ == "NNS"):
                                wh_plural = True
                        # Modifier-child fallback (older parses / compounds).
                        for c in tok.children:
                            if c.dep_ in {"compound", "attr", "nmod"} and c.pos_ in {"NOUN", "PROPN"}:
                                wh_nouns.append(c.lemma_.lower())
                                if not wh_phrase:
                                    wh_phrase = self._phrase_of(c)
                        if tok.dep_ in {"dobj", "obj", "attr"}:
                            if not wh_role:
                                wh_role = "object"
                        elif tok.dep_ == "det" and tok.head.dep_ in {"dobj", "obj"}:
                            if not wh_role:
                                wh_role = "object"
                        elif (tok.dep_ == "det" and tok.head.head is not None
                              and tok.head.dep_ in {"dobj", "obj"}):
                            if not wh_role:
                                wh_role = "object"
                    # Copular questions ("what are their names?", "what is your
                    # favorite book?"): the predicate nominal is the wh-head and
                    # `be` is a lexical frame, not a dropped auxiliary.
                    if (tok.lemma_ == "be" and tok.lower_ in {"is", "are", "was", "were"}
                            and tok.dep_ not in {"aux", "auxpass"}):
                        preds.append("be")
                        for ch in tok.children:
                            if ch.dep_ in {"attr", "oprd"} and ch.pos_ in {"NOUN", "PROPN"}:
                                has_prep = any(c.dep_ == "prep" for c in ch.children)
                                if has_prep:
                                    # Nominal predicate frame ("a reminder of").
                                    preds.append(stem(ch.lemma_.lower()))
                                elif not copula_wh_pp:
                                    wh_nouns.append(ch.lemma_.lower())
                    if (tok.pos_ == "VERB" and tok.lemma_.lower() not in _AUX
                            and tok.dep_ not in {"amod", "partmod", "npadvmod",
                                                 "compound", "poss", "dobj", "pobj"}
                            and self._main_clause_verb(tok)):
                        preds.append(tok.lemma_.lower())
                    # Do-support: the lexical head after do/does/did is the
                    # predicate regardless of tagger ambiguity ("research",
                    # or an ADP-tagged "like" in "What do the kids like?").
                    if tok.lower_ in {"do", "does", "did"}:
                        h = tok.head
                        if h is not None and h.i != tok.i and h.lemma_.lower() not in _AUX \
                                and h.lower_ not in _WH:
                            preds.append(h.lemma_.lower())
                        elif tok.i + 1 < len(doc):
                            nxt = doc[tok.i + 1]
                            if (nxt.lower_ not in _AUX and nxt.lower_ not in speakers
                                    and nxt.lower_ not in _WH):
                                preds.append(nxt.lemma_.lower())
                poss_cands = []
                for tok in doc:
                    if tok.dep_ == "poss" and tok.head.pos_ in {"NOUN", "PROPN"}:
                        p_owner = self._owner_of(tok, owner, speakers)
                        if p_owner:
                            poss_cands.append((tok, p_owner))
                if poss_cands:
                    chosen = None
                    wh_set = set(wh_nouns)
                    # The possessor that modifies the wh-head noun belongs to
                    # the asked entity ("Melanie's reaction ..." -> nested
                    # reaction).  An embedded possessive ("her children") must
                    # not overwrite it.
                    for tok, p_owner in poss_cands:
                        if tok.head.lemma_.lower() in wh_set:
                            chosen = (tok, p_owner)
                            break
                    if chosen is None:
                        for tok, p_owner in poss_cands:
                            if tok.pos_ == "PROPN":
                                chosen = (tok, p_owner)
                                break
                    if chosen is None:
                        chosen = poss_cands[0]
                    tok, p_owner = chosen
                    nested = f"{p_owner}::{tok.head.lemma_.lower()}"
                    nested_plural = bool(
                        "Plur" in tok.head.morph.get("Number", [])
                        or tok.head.tag_ == "NNS"
                    )
                    nested_stems = {
                        stem(w.lower())
                        for w in re.findall(r"[A-Za-z]+",
                                            self._phrase_of(tok.head))
                    }
            except Exception:
                pass
        # Closed-class wh projection fallback when spaCy is unavailable.
        if not wh_nouns:
            m = re.search(r"\b(?:what|which)\s+(?:kind|type|sort)?\s*(?:of\s+)?([a-z]+)\b", question.lower())
            if m and m.group(1) not in _WH and m.group(1) not in _AUX:
                wh_nouns.append(m.group(1))
                wh_phrase = m.group(1)
        if not wh_phrase and wh_nouns:
            wh_phrase = " ".join(wh_nouns)
        stems = self._content_stems(question, speakers)
        wh_cat_stems = {stem(w) for w in wh_nouns}
        pred_stems = {stem(p) for p in preds}
        topic_stems = {
            s for s in stems
            if s not in wh_cat_stems and s not in pred_stems
            and s not in nested_stems
        }
        return {
            "owner": owner, "nested": nested, "nested_plural": nested_plural,
            "nested_stems": sorted(nested_stems),
            "wh_nouns": list(dict.fromkeys(wh_nouns)),
            "wh_plural": wh_plural,
            "wh_phrase": wh_phrase, "wh_role": wh_role,
            "perfect": perfect,
            "preds": list(dict.fromkeys(preds)),
            "stems": stems,
            "topic_stems": sorted(topic_stems),
            "vec": self._vec(" ".join(dict.fromkeys(wh_nouns))) if wh_nouns else None,
            "q_vec": self._vec(question),
        }

    # -- retrieval ----------------------------------------------------------
    def _type_agreement(self, value_head: str, val_vec, q: dict,
                        value_text: str = "", eventive: bool = False) -> float:
        """Distributional answer-type agreement with the question's wh-restrictor.

        Combines (a) lexical ontology subsumption from WordNet (a violin is in
        the hypernym closure of instrument; pottery/painting/swimming are
        activities), (b) eventive nominal compatibility (a gerund/event noun
        denotes an event/activity), and (c) distributional cosine between the
        value's compositional vectors and the wh-phrase/wh-head vectors.
        """
        if not q.get("wh_nouns"):
            return 0.0  # no encoded wh-restrictor: absence of evidence, not neutrality
        val_vecs = []
        if val_vec is not None:
            if (isinstance(val_vec, (list, tuple)) and val_vec
                    and isinstance(val_vec[0], (list, tuple))):
                val_vecs = list(val_vec)
            else:
                val_vecs = [val_vec]
        targets = []
        qvec = q.get("vec")
        if qvec is not None:
            targets.append(qvec)
        for wn in q["wh_nouns"]:
            wv = self._vec(wn)
            if wv is not None:
                targets.append(wv)
        best = 0.0
        for vv in val_vecs:
            for wv in targets:
                if wv is not None and vv is not None:
                    best = max(best, _cos(vv, wv))
        for wn in q["wh_nouns"]:
            if stem(value_head) == stem(wn):
                best = max(best, 1.0)
            if _wordnet_taxonomic(wn, value_head) > 0.0:
                best = max(best, 1.0)
            if eventive and _wordnet_eventive_category(wn):
                best = max(best, 0.75)
        return min(1.0, best)

    def _frame_agreement(self, frame: str, q: dict) -> float:
        verb = frame.split(":", 1)[0]
        # Copular "be" is a light predicate (no lexical frame/theta role):
        # "Caroline is a counselor" must not count as an agreeing lexical
        # predicate for every "What is Caroline ...?" question.
        if (verb == "be" and q.get("preds")
                and all(p == "be" for p in q["preds"])):
            return 0.15
        if verb in q["preds"]:
            return 1.0
        if q["preds"] and any(stem(p) == stem(verb) for p in q["preds"]):
            return 0.9
        # Raw verb vectors, frame centroids and WordNet verb path similarity
        # are not discriminative between common verbs (shared ancestors make
        # most verbs look ~0.25-0.5 similar); no lexical shortcut is used.
        return 0.0

    @staticmethod
    def _case_prep_is_locative(frame: str) -> bool:
        return ":" in frame and frame.split(":", 1)[1] in _LOCATIVE_PREPS

    def _case_agreement(self, frame: str, q: dict) -> float:
        """Syntactic-case agreement between the wh-operator and the frame PP."""
        role = q.get("wh_role") or ""
        if not role:
            return 0.5
        prep = frame.split(":", 1)[1] if ":" in frame else ""
        if role == "locative":
            return 1.0 if prep in _LOCATIVE_PREPS else 0.0
        if role == "temporal":
            if prep in _TEMPORAL_PREPS:
                return 1.0
            return 0.5 if prep == "" else 0.0
        if role == "object":
            if prep == "":
                return 1.0
            if prep in _OBJECT_PREPS:
                return 0.5
            if prep == "to":
                # Goal/destination PP can host an event/theme argument
                # ("go to a conference" answers "what events ... attended").
                return 0.4
            if prep in {"at", "in", "on"}:
                return 0.3
            if prep in _INSTRUMENT_PREPS:
                return 0.15
            return 0.0
        if role == "person":
            return 1.0 if prep in {"with", "to", "for", "by", "from", "of"} else 0.5
        return 0.5

    def _role_match(self, s_owner: str, q: dict, subj_head: str = "") -> float:
        s_base = (s_owner or "").split("::", 1)[0]
        q_base = (q["owner"] or "").split("::", 1)[0]
        if q["nested"]:
            tail = q["nested"].split("::", 1)[-1]
            if s_owner == q["nested"]:
                return 1.0
            if subj_head and stem(subj_head) == stem(tail):
                return 1.0
            # A third-person pronoun inherits the salient antecedent in the
            # immediately preceding context only when grammatical number
            # agrees with the possessed head (they -> kids, not singular bowl).
            if subj_head in {"they", "them"}:
                return 0.7 if q.get("nested_plural") else 0.0
            if subj_head in {"he", "him", "she"}:
                return 0.7 if not q.get("nested_plural") else 0.0
            # Explicitly first/second person or a different named subject is
            # not the nested sub-entity the question asks about.
            if subj_head in {"i", "we", "you"}:
                return 0.0
            if not subj_head:
                # No subject attribution to bind the nested possessor; do not
                # let speaker identity alone impersonate the nested entity.
                return 0.0
            if stem(subj_head) != stem(tail):
                return 0.15
            if s_owner == q_base or s_owner == q["owner"]:
                return 0.5
            if q_base and s_base == q_base and "::" not in (s_owner or ""):
                return 0.4
            return 0.0
        if q["owner"]:
            if s_owner == q["owner"]:
                return 1.0
            # A nested sub-entity (my kids) still belongs to the speaker's
            # event history when the question asks about the speaker.
            if q_base and s_base == q_base:
                return 0.85
            return 0.0
        return 0.5

    @staticmethod
    def _first_person_subject(s: dict, q: dict) -> bool:
        sh = s.get("subj_head", "")
        if sh in {"i", "we"}:
            return True
        if sh and q.get("owner"):
            qb = q["owner"].split("::", 1)[0]
            return stem(sh) == stem(qb)
        return False

    def _source_conflict(self, s: dict, q: dict, records: Sequence[dict]) -> float:
        """Johnson et al. (1993) source monitoring: speaker attribution consistency."""
        if not q["owner"]:
            return 0.0
        if s["speaker"] == q["owner"] or s["owner"] == q["owner"]:
            return 0.0
        # Another speaker's turn is admissible only if it explicitly addressed
        # the question's owner (e.g. "What did Melanie say about ...?").
        src = records[s["source"]].get("text", "").lower()
        if q["owner"].split("::", 1)[0] in src:
            return 0.0
        return 1.0

    def _distill_value(self, span: str, question: str) -> str:
        from ravana.chat.qud_resolver import distill_answer_core
        s = re.sub(r"^(?:it|they|that|those|these|i|we)\s+(?:is|are|was|were)\s+", "", span, flags=re.I)
        return distill_answer_core(s, question) or s

    @staticmethod
    def _qud_match(q: dict, p: dict, excluded: set):
        """Encoding-specific cue match against a stored question.

        Stored question turns are often mixed turns that carry prior context,
        so Jaccard alone penalizes a correct short query.  Coverage (recall of
        the query's content stems in the stored question) is the associative
        strength of the cue; cosine guards against accidental stem overlap.
        """
        q_stems = {s for s in q["stems"] if s not in excluded}
        p_stems = p["q_stems"] - excluded
        overlap = q_stems & p_stems
        if not overlap:
            return None
        # The cue must touch the interrogative clause, not only a declarative
        # context sentence in a mixed turn (rhetorical "How's it going?"
        # opening followed by unrelated narrative).
        clause_stems = p.get("q_clause_stems", p_stems) - excluded
        if not (q_stems & clause_stems):
            return None
        cov = len(overlap) / max(len(q_stems), 1)
        if cov < 0.60:
            return None
        cos = _cos(q["q_vec"], p["q_vec"])
        if cos < 0.68:
            return None
        jac = len(overlap) / max(len(q_stems | p_stems), 1)
        return cov, jac, cos

    def qud_candidates(self, question: str, owner: str, speakers: set,
                       records: Sequence[dict], excluded: Optional[set] = None
                       ) -> List[Tuple[float, dict]]:
        """QUD pattern completion: cue on stored interrogatives, return their replies."""
        if not _enabled("RAVANA_DIALOGUE_SLOTS_QUD"):
            return []
        self.build(records, speakers)
        q = self._parse_question(question, owner, speakers)
        excluded = excluded or set()
        out: List[Tuple[float, dict]] = []
        for p in self.qud:
            m = self._qud_match(q, p, excluded)
            if m is None:
                continue
            cov, jac, cos = m
            if q["owner"] and p["owner"] and p["owner"] != q["owner"] and q["owner"] not in p["a_text"].lower():
                continue
            decay = 0.7 ** (p["gap"] - 1)
            out.append((2.6 * cov + 2.0 * cos + 0.4 * decay, p))
        out.sort(key=lambda x: -x[0])
        return out

    def set_values(self, question: str, owner: str, speakers: set,
                   records: Sequence[dict], excluded: Optional[set] = None,
                   limit: int = 8) -> List[str]:
        """Aggregate typed argument values across *all* episodes of a speaker.

        Implements Zwaan et al. (1995) event-indexed relational slots with
        Gleitman (1990) distributional frame categories.  Unlike single-best
        retrieval, every observed frame instance is a candidate; membership is
        decided by learned frame/type/role agreement and emitted in encoding
        order so multi-session sets (instruments, activities, pets) accumulate.
        """
        if not _enabled("RAVANA_DIALOGUE_SLOTS_SET", "0"):
            return []
        self.build(records, speakers)
        q = self._parse_question(question, owner, speakers)
        excluded = excluded or set()
        q_stems = {s for s in q["stems"] if s not in excluded}
        if not q_stems and not q["wh_nouns"] and not q["nested"]:
            return []
        tau = self.type_threshold
        max_cnt = max((max(c.values(), default=1) for c in self.frame_values.values()), default=1)
        wh_cat_stems = {stem(w) for w in q["wh_nouns"]}
        nested_stem = stem(q["nested"].split("::")[-1]) if q.get("nested") else ""
        topic_stems = set(q.get("topic_stems") or []) - excluded
        topic_set = bool(q.get("wh_plural") and topic_stems)
        broad_category = (bool(q["wh_nouns"]) and not topic_stems
                          and not q.get("nested"))
        cue_q_stems = q_stems - wh_cat_stems
        rows: List[Tuple[float, dict, dict]] = []
        for s in self.slots:
            if s["head"] in excluded or (s["head"] and stem(s["head"]) in excluded):
                continue
            # An instance answer must instantiate the wh-category, not echo
            # the category label itself ("events" is not an event answer) or
            # the nested possessor ("kids" is not an answer to what they like).
            if wh_cat_stems and stem(s["head"]) in wh_cat_stems:
                continue
            if nested_stem and stem(s["head"]) == nested_stem:
                continue
            if q["owner"] and self._source_conflict(s, q, records) > 0.5:
                continue
            src_stems = self._content_stems(s["text"], speakers)
            val_stems = self._content_stems(s["value"], speakers)
            if s.get("head"):
                val_stems.add(stem(s["head"]))
            # Restrictor cue binding: modifiers of the wh noun ("transgender
            # specific events") must attach inside the candidate argument
            # phrase, not merely somewhere in the source turn.
            topic_hit = bool(topic_stems & val_stems)
            frame_sc = self._frame_agreement(s["frame"], q)
            if topic_set and not topic_hit:
                continue
            typ_sc = self._type_agreement(
                s["head"], s.get("val_vecs") or s.get("val_vec"), q,
                s.get("value", ""), bool(s.get("eventive")))
            role_sc = self._role_match(s["owner"], q, s.get("subj_head", ""))
            if q["nested"] and role_sc < 0.5:
                continue
            if (broad_category and frame_sc < 0.45 and not topic_hit
                    and not self._first_person_subject(s, q)):
                continue
            case_sc = self._case_agreement(s["frame"], q)
            if q.get("wh_role") == "locative" and case_sc < 0.5:
                continue
            if q.get("wh_role") == "object" and case_sc < 0.25:
                continue
            cue_sc = self._jaccard(cue_q_stems, src_stems - excluded)
            cnt = self.frame_values[s["frame"]].get(s["head"], 1)
            prior_sc = math.log1p(cnt) / math.log1p(max_cnt) if max_cnt > 1 else 0.0
            eventive = bool(s.get("eventive"))
            typ_gate = tau * 0.82 if eventive else tau
            # Licensing requires the learned predicate frame, the distributional
            # answer-type prior, or a specific encoded cue overlap.
            if (frame_sc < 0.45 and typ_sc < typ_gate and cue_sc < 0.15
                    and not topic_hit
                    and not (broad_category and typ_sc >= 0.75
                             and role_sc >= 0.85
                             and self._first_person_subject(s, q))):
                continue
            rows.append((frame_sc, s, {
                "typ_sc": typ_sc, "role_sc": role_sc, "cue_sc": cue_sc,
                "prior_sc": prior_sc, "case_sc": case_sc,
                "eventive": eventive, "frame_sc": frame_sc,
                "topic_hit": topic_hit,
            }))

        # Within an exactly-matched predicate frame, the answer type is
        # relative to that frame's best-typed value ("play violin/clarinet",
        # not "play games/songs"): frame-internal type coherence.
        frame_exact: Dict[str, bool] = {}
        for frame_sc, s, meta in rows:
            verb = s["frame"].split(":", 1)[0]
            frame_exact[s["frame"]] = bool(
                verb in q["preds"] or any(stem(p) == stem(verb) for p in q["preds"])
            )
        frame_type_max: Dict[str, float] = {}
        if q.get("wh_nouns"):
            for frame_sc, s, meta in rows:
                if frame_exact.get(s["frame"]) and frame_sc >= 0.45:
                    frame_type_max[s["frame"]] = max(
                        frame_type_max.get(s["frame"], 0.0), meta["typ_sc"])
        scored: List[Tuple[float, dict]] = []
        for frame_sc, s, meta in rows:
            if (q.get("wh_nouns") and frame_exact.get(s["frame"])
                    and frame_sc >= 0.45):
                fmax = frame_type_max.get(s["frame"], 0.0)
                floor_f = max(tau, 0.55 * fmax)
                if meta["typ_sc"] < floor_f and not meta["eventive"]:
                    continue
            sc = (1.3 * frame_sc + 1.2 * meta["typ_sc"] + 0.7 * meta["role_sc"]
                  + 1.5 * meta["cue_sc"] + 0.3 * meta["prior_sc"]
                  + 0.7 * meta["case_sc"])
            scored.append((sc, s))
        if not scored:
            return []
        scored.sort(key=lambda x: -x[0])
        top_sc = scored[0][0]
        if topic_set:
            chosen = [s for sc, s in scored if sc >= max(1.5, 0.5 * top_sc)]
        else:
            chosen = [s for sc, s in scored if sc >= max(2.0, 0.82 * top_sc)]
        uniq: List[dict] = []
        seen = set()
        for s in chosen:
            k = stem(s["head"])
            if k in seen:
                continue
            seen.add(k)
            uniq.append(s)
        uniq.sort(key=lambda s: s["source"])
        return [v for v in (self._distill_value(s["value"], question) for s in uniq) if v]

    @staticmethod
    def _supported_answer_question(q: dict) -> bool:
        """Only answer argument-seeking questions whose answer type is bound.

        Temporal/manner/reason wh-questions need event/propositional reasoning;
        open polar or bare-what questions need the full comprehension pipeline.
        """
        role = q.get("wh_role")
        if role in {"temporal", "manner", "reason"}:
            return False
        if q.get("wh_nouns"):
            return True
        if role == "locative":
            return True
        return bool(q.get("nested"))

    def answer(self, question: str, owner: str, speakers: set, records: Sequence[dict],
               excluded: Optional[set] = None) -> Optional[Tuple[str, dict]]:
        """Return ``(reply, evidence)`` or ``None`` when no reliable slot fires."""
        if not _enabled("RAVANA_DIALOGUE_SLOTS"):
            return None
        self.build(records, speakers)
        q = self._parse_question(question, owner, speakers)
        if not self._supported_answer_question(q):
            return None
        excluded = excluded or set()
        q_stems = {s for s in q["stems"] if s not in excluded}
        if len(q_stems) < 1 and not q["wh_nouns"] and not q["nested"]:
            return None
        type_gate = _enabled("RAVANA_DIALOGUE_SLOTS_TYPE_GATE")
        qud_on = _enabled("RAVANA_DIALOGUE_SLOTS_QUD")

        # 1. QUD pattern completion: cue on the stored question, return its reply.
        qud_scores: List[Tuple[float, dict]] = []
        if qud_on:
            for p in self.qud:
                m = self._qud_match(q, p, excluded)
                if m is None:
                    continue
                cov, jac, cos = m
                if q["owner"] and p["owner"] and p["owner"] != q["owner"] and q["owner"] not in p["a_text"].lower():
                    continue
                decay = 0.7 ** (p["gap"] - 1)
                sc = 2.6 * cov + 2.0 * cos + 0.4 * decay
                qud_scores.append((sc, p))
            qud_scores.sort(key=lambda x: -x[0])

        # 2. Relational slots scored by frame + distributional type + role + cue.
        wh_cat_stems = {stem(w) for w in q["wh_nouns"]}
        nested_stem = stem(q["nested"].split("::")[-1]) if q.get("nested") else ""
        topic_stems = set(q.get("topic_stems") or []) - excluded
        topic_set = bool(q.get("wh_plural") and topic_stems)
        broad_category = (bool(q["wh_nouns"]) and not topic_stems
                          and not q.get("nested"))
        cue_q_stems = q_stems - wh_cat_stems
        slot_scores: List[Tuple[float, dict]] = []
        slot_topic_hits: Dict[int, bool] = {}
        for s in self.slots:
            if s["head"] in excluded or (s["head"] and stem(s["head"]) in excluded):
                continue
            if wh_cat_stems and stem(s["head"]) in wh_cat_stems:
                continue
            if nested_stem and stem(s["head"]) == nested_stem:
                continue
            if q["owner"] and self._source_conflict(s, q, records) > 0.5:
                continue
            src_stems = self._content_stems(s["text"], speakers)
            val_stems = self._content_stems(s["value"], speakers)
            if s.get("head"):
                val_stems.add(stem(s["head"]))
            # Restrictor cue binding: modifiers of the wh noun must attach
            # inside the candidate argument phrase, not merely co-occur in
            # the source turn.
            topic_hit = bool(topic_stems & val_stems)
            cue_jac = self._jaccard(cue_q_stems, src_stems - excluded)
            frame_sc = self._frame_agreement(s["frame"], q)
            if topic_set and not topic_hit:
                continue
            # Selectional restriction: an event/activity wh-category cannot
            # be filled by an agent/person nominal (e.g. "teen" answering
            # "what events"), regardless of which retrieval branch proposes
            # the slot.
            if (any(_wordnet_eventive_category(w) for w in q["wh_nouns"])
                    and _wordnet_person(s["head"])):
                continue
            if topic_set and q.get("preds") and frame_sc < 0.45:
                # Restrictor-matched candidates still have to satisfy the
                # question's lexical-semantic argument role: a candidate
                # predicate frame must be semantically compatible with the
                # question predicate (WordNet verb sim, e.g. attend ~ go /
                # be, not talk-about / mentor).
                verb_root = s["frame"].split(":", 1)[0]
                best_sim = max(
                    (_verb_similarity(stem(p), verb_root) for p in q["preds"]),
                    default=0.0)
                if best_sim < 0.32:
                    continue
                # With a mismatched predicate frame, distributional cosine
                # alone is not enough to license a restrictor-bound answer
                # type ("live music" vs. "bands" cosine .77, but music is not
                # a band; "important part" vs. "symbol" cosine .51).  Require
                # ontological subsumption or eventive-category compatibility.
                evcat = any(_wordnet_eventive_category(w) for w in q["wh_nouns"])
                grounded = (
                    any(_wordnet_taxonomic(w, s["head"]) > 0 for w in q["wh_nouns"])
                    or (bool(s.get("eventive")) and evcat)
                )
                if not grounded:
                    continue
            typ_sc = self._type_agreement(
                s["head"], s.get("val_vecs") or s.get("val_vec"), q,
                s.get("value", ""), bool(s.get("eventive")))
            role_sc = self._role_match(s["owner"], q, s.get("subj_head", ""))
            if q["nested"] and role_sc < 0.5:
                continue
            if (broad_category and frame_sc < 0.45 and not topic_hit
                    and not self._first_person_subject(s, q)):
                continue
            case_sc = self._case_agreement(s["frame"], q)
            if q.get("wh_role") == "locative" and case_sc < 0.5:
                continue
            if q.get("wh_role") == "object" and case_sc < 0.25:
                continue
            head_anchor = 1.0 if s["head"] in q_stems or stem(s["head"]) in q_stems else 0.0
            eventive = bool(s.get("eventive"))
            sc = (1.7 * cue_jac + 1.3 * frame_sc
                  + 1.2 * typ_sc + 0.8 * role_sc + 0.9 * head_anchor
                  + 0.5 * case_sc)
            # A relational slot must be licensed by the predicate frame, a
            # distributional answer type, a topic cue match, nested binding,
            # or an explicit-subject category enumeration.
            nested_licensed = False
            if q.get("nested") and role_sc >= 0.5:
                # Nested binding identifies the possessor of the answer, not
                # an argument-frame match.  The candidate must still satisfy
                # the question's predicate frame (or lexical-verb compatibility)
                # and any restrictor phrase must bind inside the value phrase.
                topic_ok = (not topic_stems) or topic_hit
                predicate_ok = (not q.get("preds")) or frame_sc >= 0.45
                if not predicate_ok and q.get("preds"):
                    verb_root = s["frame"].split(":", 1)[0]
                    predicate_ok = max(
                        (_verb_similarity(stem(p), verb_root) for p in q["preds"]),
                        default=0.0) >= 0.32
                nested_licensed = topic_ok and predicate_ok
            if (frame_sc < 0.5 and cue_jac < 0.25 and typ_sc < 0.45
                    and not topic_hit
                    and not nested_licensed
                    and not (broad_category and typ_sc >= 0.75 and role_sc >= 0.85
                             and self._first_person_subject(s, q))):
                continue
            if type_gate and q["wh_nouns"] and typ_sc < 0.28 and not head_anchor:
                continue
            slot_scores.append((sc, s))
            slot_topic_hits[id(s)] = topic_hit
        slot_scores.sort(key=lambda x: -x[0])

        # QUD replies outrank flat slots when the question cues a stored
        # adjacency pair; otherwise aggregate typed argument values.
        if qud_scores and qud_scores[0][0] >= 1.6:
            top_sc, top_p = qud_scores[0]
            # Prefer the distilled argument span of the reply turn when a slot
            # in that exact turn agrees with the question's answer type.
            reply_slots = [s for s in self.slots if s["source"] == top_p["a_idx"]]
            if reply_slots:
                wnet_eventive = any(_wordnet_eventive_category(w) for w in q["wh_nouns"])

                def _reply_score(s: dict):
                    ty = self._type_agreement(
                        s["head"], s.get("val_vecs") or s.get("val_vec"), q,
                        s.get("value", ""), bool(s.get("eventive")))
                    fr = self._frame_agreement(s["frame"], q)
                    adj = ty
                    if s.get("eventive") and q["wh_nouns"] and not wnet_eventive:
                        adj -= 0.25
                    return (1 if fr >= 0.45 else 0, adj, ty)

                reply_slots.sort(key=_reply_score, reverse=True)
                best = reply_slots[0]
                best_typ = self._type_agreement(
                    best["head"], best.get("val_vecs") or best.get("val_vec"), q,
                    best.get("value", ""), bool(best.get("eventive")))
                best_adj = best_typ
                if best.get("eventive") and q["wh_nouns"] and not wnet_eventive:
                    best_adj -= 0.25
                # Distributional cos alone is not evidence that a reply slot
                # fills the wh-argument ("new shoes" ~ "names" cosine .59 is
                # spurious).  Require either an agreeing predicate frame or a
                # strong ontological/lexical type match.
                best_fr = self._frame_agreement(best["frame"], q)
                min_reply_ty = max(self.type_threshold, 0.60)
                if not best_adj >= min_reply_ty and not (
                        best_fr >= 0.45 and best_adj >= max(self.type_threshold, 0.48)):
                    # A reply turn exists for the QUD but none of its argument
                    # slots satisfies the question's selectional restriction;
                    # abstain rather than guess from a flat reply.
                    return None
                if not (best_fr >= 0.45 or best_typ >= 0.75):
                    return None
                if True:
                    vals = [self._distill_value(best["value"], question)]
                    frame = best["frame"]
                    verb = frame.split(":", 1)[0]
                    frame_exact = bool(
                        verb in q["preds"] or any(stem(p) == stem(verb) for p in q["preds"]))
                    if q["wh_nouns"] and not q["nested"] and frame_exact and best_typ > 0:
                        tau = self.type_threshold
                        cand = [
                            s for s in self.slots
                            if s["frame"] == frame
                            and s["head"] not in excluded
                            and (not q["owner"] or self._source_conflict(s, q, records) <= 0.5)
                            and self._role_match(s["owner"], q, s.get("subj_head", "")) > 0.0
                            and self._type_agreement(
                                s["head"], s.get("val_vecs") or s.get("val_vec"), q,
                                s.get("value", ""), bool(s.get("eventive")))
                            >= max(tau, 0.55 * best_typ)
                        ]
                        cand.sort(key=lambda s: s["source"])
                        seen = set()
                        agg = []
                        for s in cand:
                            k = stem(s["head"])
                            if k in seen:
                                continue
                            seen.add(k)
                            agg.append(s)
                        if len(agg) > 1:
                            vals = [self._distill_value(s["value"], question) for s in agg]
                            vals = [v for v in vals if v]
                    if len(vals) == 1:
                        val = vals[0]
                    elif len(vals) == 2:
                        val = f"{vals[0]} and {vals[1]}"
                    elif vals:
                        val = ", ".join(vals[:-1]) + f", and {vals[-1]}"
                    else:
                        val = ""
                    if val:
                        return val, {"branch": "qud_slot", "score": round(top_sc, 3),
                                     "q_source": top_p["q_idx"], "a_source": top_p["a_idx"],
                                     "frame": best["frame"], "n_slots": len(vals)}
            val = self._distill_value(top_p["a_text"], question)
            return val, {"branch": "qud_reply", "score": round(top_sc, 3),
                         "q_source": top_p["q_idx"], "a_source": top_p["a_idx"]}

        if not slot_scores:
            return None
        # Singular definite questions ask for one referent; slot-index
        # aggregation is licensed only for grammatically/semantically plural
        # sets, existential-perfect experience questions ("Where has X camped?"),
        # or nested possessed sets ("kids" -> dinosaurs, nature).  Singular
        # event reference falls back to the full retrieval pipeline instead
        # of emitting a flat slot noun.
        set_query = bool(
            q.get("wh_plural") or q.get("nested_plural")
            or (q.get("wh_role") == "locative" and q.get("perfect")))
        if not set_query:
            return None
        best_sc, best_s = slot_scores[0]
        if q.get("nested") and not q["wh_nouns"]:
            floor = 1.5
        elif topic_set:
            floor = 1.5
        else:
            floor = 2.2 if q["owner"] else 2.6
        if best_sc < floor:
            return None
        best_frame_sc = self._frame_agreement(best_s["frame"], q)
        # Relational binding: arguments of the *same* predicate fill one answer
        # set.  Locative prepositions of one verb (camp at beach / camp in
        # forest / camp in mountains) share the same event predicate.  Plural
        # category sets with a topic cue aggregate topic-matching instances
        # across predicates; broad category sets aggregate explicit-subject
        # activity instances across predicates when no predicate matches.
        rho = 0.82
        best_verb = best_s["frame"].split(":", 1)[0]
        def same_binding(s: dict) -> bool:
            if s["frame"] == best_s["frame"]:
                return True
            if (q.get("wh_plural") and best_frame_sc < 0.45
                    and (topic_set or broad_category)):
                if topic_set:
                    return bool(slot_topic_hits.get(id(s)))
                return self._first_person_subject(s, q)
            return (q.get("wh_role") == "locative"
                    and s["frame"].split(":", 1)[0] == best_verb
                    and self._case_agreement(s["frame"], q) >= 0.5)
        threshold = max(floor, 0.5 * best_sc) if topic_set else max(floor, rho * best_sc)
        chosen = [s for sc, s in slot_scores
                  if same_binding(s) and sc >= threshold]
        # Disallow overlapping spans and require distinct value heads.
        uniq: List[dict] = []
        seen = set()
        for s in chosen:
            k = stem(s["head"])
            if k in seen:
                continue
            seen.add(k)
            uniq.append(s)
        uniq.sort(key=lambda s: s["source"])  # encoding / discourse order
        vals = [self._distill_value(s["value"], question) for s in uniq]
        vals = [v for v in vals if v]
        if not vals:
            return None
        if len(vals) == 1:
            reply = vals[0]
        elif len(vals) == 2:
            reply = f"{vals[0]} and {vals[1]}"
        else:
            reply = ", ".join(vals[:-1]) + f", and {vals[-1]}"
        return reply, {
            "branch": "relational_slot" if len(vals) > 1 else "relational_single",
            "score": round(best_sc, 3), "n_slots": len(vals),
            "frames": [s["frame"] for s in uniq],
            "sources": [s["source"] for s in uniq],
        }
