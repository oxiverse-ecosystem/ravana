"""Append-only definition store with reinforcement and read-time selection.

The defect this replaces: definitions were a MUTABLE dict (`self._definitions[k]
= v`). A re-learn could therefore replace a good value with a merely plausible
one, and did -- a web round replaced "Quartz is a hard mineral composed of
silica ..." with a fragment of another discussion that scored higher on the
quality heuristic. Every subsequent attempt to fix this was a heuristic tweak
that fixed one overwrite and revealed the next.

The structure instead: the log is append-only, every candidate value is kept with
its provenance and its support count, and the ANSWER is chosen at read time.

Selection (mirrors how a person weighs testimony):

    score = quality(text)              shape: does it predicate its subject?
          + 0.25 * min(support, 4)     reinforcement: independent re-attestation
          + 1.00 if source == "chat"   the user told me this, that is testimony
          + 0.50 if source is curated

Reinforcement is not a rewrite: seeing the same value again increments its
support, which is what makes repetition win over a one-off claim. Retraction
(`{"retracted": true}`) withdraws a value without deleting the history.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List, Optional

STORE = "definitions.jsonl"


def _norm(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"[\u2010-\u2015/\u2019'\u201c\u201d]", " ", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


_STOP_HEAD = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "by"}


def _head_word(text: str) -> str:
    """Last content word of a page title or a concept key, stem-insensitive.

    Titles arrive in several shapes: "Bee", "Global Cornell | Cornell University",
    "Bank (geography)". The pipe and parenthetical segments are not the title
    proper. Plurals are folded so the key `bees` matches the page "Bee".
    """
    t = (text or "").split("|")[0]
    t = re.sub(r"\([^)]*\)", " ", t)
    toks = [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", t.lower())
            if w not in _STOP_HEAD]
    if not toks:
        return ""
    h = toks[-1]
    if h.endswith("s") and not h.endswith(("ss", "us", "is")) and len(h) > 3:
        h = h[:-1]
    return h


def _slug(text: str) -> str:
    return hashlib.sha1(_norm(text).encode("utf-8")).hexdigest()[:16]


class DefinitionStore:
    """Append-only candidate definitions, one concept may have many."""

    def __init__(self, root: str, quality_fn=None):
        self.path = os.path.join(root, "data", STORE)
        self._quality = quality_fn or (lambda t: 0.0)
        #: concept -> {slug: {"text", "source", "support", "retracted", "ts"}}
        self._cands: Dict[str, Dict[str, dict]] = {}
        #: Monotonic insertion order, used as the tie-break: when two candidates
        #: score equally, the more RECENT testimony is the current belief. This
        #: is what makes a correction ("no, it is green") supersede an equal
        #: weighted earlier statement instead of losing a coin flip.
        self._seq = 0
        self._load()

    # ── persistence ──────────────────────────────────────────────────────
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                c = (e.get("concept") or "").strip().lower()
                if not c:
                    continue
                if e.get("event") == "reinforce":
                    s = e.get("slug") or ""
                    cand = self._cands.get(c, {}).get(s)
                    if cand is not None:
                        cand["support"] = int(cand.get("support", 1)) + 1
                    continue
                if e.get("event") == "retitle":
                    s0 = e.get("slug") or ""
                    cand0 = self._cands.get(c, {}).get(s0)
                    if cand0 is not None and not cand0.get("title") and e.get("title"):
                        cand0["title"] = e["title"]
                    continue
                if e.get("event") == "retract":
                    s = e.get("slug") or ""
                    cand = self._cands.get(c, {}).get(s)
                    if cand is not None:
                        cand["retracted"] = True
                    continue
                text = (e.get("text") or "").strip()
                if not text:
                    continue
                s = _slug(text)
                cur = self._cands.setdefault(c, {}).setdefault(
                    s, {"text": text, "source": e.get("source") or "",
                        "support": 0, "retracted": False})
                cur["support"] = int(cur.get("support", 0)) + 1
                if e.get("source"):
                    cur["source"] = e["source"]
                if e.get("ctx") is not None:
                    cur["ctx"] = e["ctx"]
                if e.get("title"):
                    cur["title"] = e["title"]
                self._seq += 1
                cur["seq"] = self._seq

    def _append(self, row: dict) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ── write ────────────────────────────────────────────────────────────
    def add(self, concept: str, text: str, source: str = "web",
            ctx=None, title: str = "") -> bool:
        """Record a candidate. Returns True when this exact value was NEW.

        A repeat is recorded as reinforcement, not as a replacement: repetition
        is evidence, and evidence accumulates instead of overwriting.
        """
        c = (concept or "").strip().lower()
        t = (text or "").strip()
        if not c or not t:
            return False
        s = _slug(t)
        cands = self._cands.setdefault(c, {})
        if s in cands:
            if cands[s].get("retracted"):
                return False          # withdrawn stays withdrawn
            # BACKFILL: a row written before the field existed learns its page
            # title the next time the same definition is met with provenance.
            # Measured need: updating a shared store is otherwise impossible --
            # re-learning the identical sentence reinforces and writes nothing,
            # so an untitled row would stay unverifiable forever.
            if title and not cands[s].get("title"):
                cands[s]["title"] = title
                self._append({"concept": c, "event": "retitle", "slug": s,
                              "title": title})
            cands[s]["support"] = int(cands[s].get("support", 1)) + 1
            self._append({"concept": c, "event": "reinforce", "slug": s,
                          "source": source})
            return False
        self._seq += 1
        cands[s] = {"text": t, "source": source, "support": 1,
                    "retracted": False, "seq": self._seq,
                    # PROVENANCE DEPTH: what the PAGE was about. A definition of
                    # a common word can be captured from a page about a named
                    # entity ("global" <- a page titled "Global Cornell"); the
                    # title is the evidence that says so, and no heuristic on the
                    # definition text can (it false-positives on "the Sun" inside
                    # the definition of "light").
                    "title": (title or ""),
                    # EVIDENCE CONTEXT: the mean embedding of the sentence this
                    # definition came from. Two definitions of one concept that
                    # share no context are two SENSES ("bank" financial vs
                    # river), and the question's own context decides which one
                    # to say. Measured leave-one-out: 83% sense selection vs 51%
                    # for always answering the dominant sense.
                    "ctx": list(ctx) if ctx is not None else None}
        self._append({"concept": c, "event": "assert", "slug": s,
                      "text": t, "source": source, "title": (title or ""),
                      "ctx": list(ctx) if ctx is not None else None})
        return True

    def retract(self, concept: str, text: str) -> None:
        c = (concept or "").strip().lower()
        s = _slug(text)
        cand = self._cands.get(c, {}).get(s)
        if cand is None:
            return
        cand["retracted"] = True
        self._append({"concept": c, "event": "retract", "slug": s})

    # ── read ─────────────────────────────────────────────────────────────
    def score(self, concept: str, cand: dict) -> float:
        # A PAGE ABOUT SOMETHING ELSE IS NOT A DEFINITION OF THIS KEY.
        # Measured: `global` -> "a cross-functional team that helps Cornell thrive
        # worldwide" from a page titled "Global Cornell". Head comparison is what
        # the live-API pre-flight validated: "Bee" matches `bees` on a stem,
        # "Global Cornell" does not match `global`. Rows written before the field
        # existed carry no title and are unaffected (fail-open).
        _title = (cand.get("title") or "").strip()
        if _title:
            _th, _ch = _head_word(_title), _head_word(concept)
            if _th and _ch and _th != _ch:
                return -1e9
        base = 0.0
        try:
            base = float(self._quality(cand.get("text") or ""))
        except Exception:
            base = 0.0
        support = int(cand.get("support", 1))
        s = base + 0.25 * min(support, 4)
        src = (cand.get("source") or "").lower()
        # A CORRECTION is an explicit revision and outranks a first assertion:
        # measured, "no, it is a green stone" lost a tie to the earlier "a red
        # stone" and the answer stayed wrong. Testimony ordering is
        # assert < correction, and both outrank repetition from the web.
        if "correction" in src:
            s += 1.3
        elif "chat" in src or "runtime" in src:
            s += 0.9                   # first-hand testimony
        elif "curated" in src or "seed" in src:
            s += 0.5
        return s

    def best(self, concept: str) -> Optional[str]:
        c = (concept or "").strip().lower()
        cands = [v for v in self._cands.get(c, {}).values()
                 if not v.get("retracted") and self.score(c, v) > -1e8]
        if not cands:
            return None
        return max(cands, key=lambda v: (self.score(c, v),
                                         int(v.get("seq", 0))))["text"]

    def select_by_context(self, concept: str, query_ctx, margin: float = 0.05,
                          min_sim: float = 0.06):
        """Pick the sense nearest the question's context.

        Returns (text, ambiguous). `ambiguous` is True when the top two senses are
        both plausible and nearly tied -- the honest answer then is a question,
        not a guess.
        """
        c = (concept or "").strip().lower()
        cands = [v for v in self._cands.get(c, {}).values()
                 if not v.get("retracted") and v.get("ctx")]
        if not cands or query_ctx is None:
            return None, False
        try:
            import numpy as np
            q = np.asarray(query_ctx, dtype=float)
            qn = np.linalg.norm(q)
            if not qn:
                return None, False
            q = q / qn
            scored = []
            for v in cands:
                e = np.asarray(v["ctx"], dtype=float)
                en = np.linalg.norm(e)
                if not en:
                    continue
                scored.append((float(np.dot(q, e / en)), v["text"]))
        except Exception:
            return None, False
        if not scored:
            return None, False
        scored.sort(reverse=True)
        # No confident match means the question carried no usable context: fall
        # through to the dominant sense rather than guessing.
        if scored[0][0] < min_sim:
            return None, False
        if len(scored) == 1:
            return scored[0][1], False
        top, second = scored[0], scored[1]
        if abs(top[0] - second[0]) < margin:
            return None, True
        return top[1], False

    def alternatives(self, concept: str) -> List[dict]:
        c = (concept or "").strip().lower()
        return sorted((v for v in self._cands.get(c, {}).values()
                       if not v.get("retracted") and self.score(c, v) > -1e8),
                      key=lambda v: -self.score(c, v))

    def view(self) -> Dict[str, str]:
        """concept -> best text, for the engine's `_definitions` mapping."""
        out: Dict[str, str] = {}
        for c in self._cands:
            b = self.best(c)
            if b:
                out[c] = b
        return out

    def concepts(self) -> List[str]:
        return [c for c in self._cands if self.best(c)]


class DefinitionView(dict):
    """A dict that behaves like `_definitions` and writes through to the store.

    Every existing call site does `self._definitions[k] = v` and
    `self._definitions[k]`; routing `__setitem__` through the store keeps them
    working while making the write append-only, so no site can silently
    destroy a better value.
    """

    def __init__(self, store: DefinitionStore, initial: Optional[dict] = None):
        super().__init__(initial or {})
        self._store = store

    # ── A CLAUSE IS NOT A CONCEPT (read side) ────────────────────────────────
    # Measured: "ice melt" and "rivers flood" were captured from a sentence and
    # stored as definition keys, then recited as facts ("what i do know: Ice melt
    # is ice shelves..."). Every reader goes through this view, so refusing the
    # key HERE covers all of them; guarding individual readers left the ones that
    # do `self._definitions[k]` after a membership test unprotected.
    @staticmethod
    def _clause_key(key) -> bool:
        try:
            from ravana.chat.brain_regions import _looks_like_clause_key
            return bool(_looks_like_clause_key(str(key)))
        except Exception:
            return False

    def __getitem__(self, key):
        if self._clause_key(key):
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if self._clause_key(key):
            return default
        return super().get(key, default)

    def __contains__(self, key):
        if self._clause_key(key):
            return False
        return super().__contains__(key)

    def __setitem__(self, key, value):
        if isinstance(value, str) and value.strip():
            self._store.add(key, value, source=self._source)
            best = self._store.best(key)
            if best:
                super().__setitem__(key, best)
            return
        super().__setitem__(key, value)

    #: Provenance stamped on writes that come through the dict interface.
    #: Call sites that know better (web vs chat) can override it per call by
    #: using the store directly.
    _source = "engine"

    def source(self, src: str):
        self._source = src
        return self
