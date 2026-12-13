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
    words = t.split()
    if len(words) > MAX_TARGET_WORDS:
        words = words[:MAX_TARGET_WORDS]
        t = " ".join(words)
    if t.split()[-1].lower() in _BAD_TAIL:
        return None
    if len(t) < 3:
        return None
    return t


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
        head = re.split(r"\b(?:that|which|who|with|used|found|made|of)\b", m.group(1))[0]
        h = _clean(head)
        if h:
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
    (" uses ", "used_for"), (" use ", "used_for"),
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
    if first_low in _SUBJECT_STOP or first_low in _QUESTION_START:
        return []

    pm = pos_map or {}
    # Find the main predicate verb in slots 1..4 (after a 1-4 word subject NP).
    limit = min(len(tokens) - 1, 5)
    for idx in range(1, limit):
        w_low = tokens[idx].lower()
        if not re.match(r"^[a-z]{2,}$", w_low):
            continue
        if w_low in _ADVERB_SKIP or w_low in _NON_VERB_STOP:
            continue
        pos = (pm.get(w_low) or "").lower()
        is_verb = False
        if pos == "verb":
            is_verb = True
        elif pos in ("adj", "adv", "prep", "det", "pron", "conj"):
            is_verb = False
        elif w_low.endswith(("ed", "ize", "ise", "ify", "ates", "ated")):
            is_verb = True
        elif idx == 1 and (not pos or (idx + 1 < len(tokens) and tokens[idx + 1].lower() in _SVO_PREPS)):
            # Positional SVO slot (NP1 + V + NP2/PP) when lexicon lacks a verb tag
            # or when followed immediately by a verb-particle/preposition ("sleep with").
            is_verb = True
        if not is_verb:
            continue

        subj_words = [
            w.lower() for w in tokens[:idx]
            if w.lower() not in _SUBJECT_STOP and w.lower() not in _ADVERB_SKIP
        ]
        if not subj_words:
            continue
        subj = " ".join(subj_words[-2:])
        if len(subj) < 3 or subj in ("there", "here"):
            continue

        rel = w_low
        tgt_start = idx + 1
        if tgt_start + 1 < len(tokens) and tokens[tgt_start].lower() in _SVO_PREPS:
            rel = f"{w_low}_{tokens[tgt_start].lower()}"
            tgt_start += 1
        target = _clean(" ".join(tokens[tgt_start:]))
        if not target:
            continue
        return [(subj, rel, target)]
    return []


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
        out.extend(_extract_svo_construction(t, pos_map=pos_map))
    return out


class LearnedProps:
    """Append-only store of runtime propositions, deduped by (subject, rel, target)."""

    def __init__(self, root: str = "") -> None:
        if not root:
            here = os.path.dirname(os.path.abspath(__file__))
            root = here
            for _ in range(8):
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
                        continue
                    self._keys.add(key)
        except OSError:
            pass

    def add(self, subject: str, definition: str) -> int:
        """Harvest one definition. Returns how many NEW propositions were stored."""
        s = (subject or "").strip().lower()
        if not s or not definition:
            return 0
        rows = []
        for rel, target in extract(s, definition):
            key = (s, rel, target.lower())
            if key in self._keys:
                continue
            self._keys.add(key)
            rows.append({"subject": s, "relation": rel, "target": target,
                         "evidence": definition[:100], "source": "runtime"})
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
            self._keys.add(key)
            rows.append({"subject": subj, "relation": rel, "target": target,
                         "evidence": text[:120], "source": source})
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
        """Distinct live targets for (subject, relation)."""
        out = []
        for s, r, t in self._keys:
            if s == subject and r == relation and t not in out:
                out.append(t)
        return out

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
                target: Optional[str] = None, reason: str = "") -> int:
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
        victims = [(ss, rr, tt) for ss, rr, tt in list(self._keys)
                   if ss == s
                   and (relation is None or rr == relation)
                   and (want is None or _norm(tt) == want)]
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
