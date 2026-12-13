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
        emitted = set()

        # Slot 0: identity from the hypernym edge.
        for e in rows:
            if e.get("relation") != "is_a":
                continue
            head = (e.get("target") or "").strip().lower()
            if not head or head == s or len(head.split()) > 3:
                continue
            if len(head) <= 2 and head.isalpha():
                continue
            # Error analysis of 77 fetched-source answers (P69): the failing identities were
            # circular ("Motion is an object motion"), verb-formed ("Centuries are ongoing",
            # "Reefs are ...ed") or over-long spans. Each rule below removes a category that
            # was observed, not one that was imagined.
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
            e, t = by_type[rel][0]
            # satisficing stop (see module docstring)
            if (rel != asked and emitted
                    and ("made_of" in emitted or "used_for" in emitted)):
                break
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
            if len(sents) >= 4:
                break
        if len(sents) < 2:
            return None          # a bare identity is not an answer
        return " ".join(sents).strip()

    def available(self, subject: str) -> bool:
        return bool(self.by_subject.get((subject or "").strip().lower()))
