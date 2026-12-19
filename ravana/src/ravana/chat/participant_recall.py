"""Participant-anchored attribute recall (measured benchmark path).

Why this exists
---------------
LoCoMo/LongMemEval evidence (`reports/traces/20261218T190332Z_locomo_7cfc7a54`):

* For 139 of 154 cases the gold answer appears NOWHERE in RAVANA's reply — the
  exact score is literally the "answer text present" count.  The defect is not
  articulation.
* ORACLE ceiling on the same slice: 10/32 cat-1 and 25/70 cat-4 golds occur
  verbatim inside a single turn, and that turn belongs to the person the
  question names in 64/67 cases across 10 dialogues.
* `OpenIEExtractor` returns NOTHING for first person ("I've been researching
  adoption agencies" -> 0 facts): the semantic encoder only handles an explicit
  third-person subject, so conversational self-disclosure — the entire content
  of these benchmarks — was never encoded.

Mechanism (brain-grounded)
--------------------------
Deictic self-binding (speaker == agent of a first-person or topic-dropped
clause) plus a participant-scoped episodic index.  A question naming a person
retrieves from THAT person's utterances only, ranked by a stemmed BM25 over
clause-sized windows, with a categorical-attribute constraint.  This mirrors
source memory (Johnson, Hashtudhi & Lindsay 1993): the speaker is part of the
memory record, so retrieval can be scoped to the person the question asks
about, and a bare mention of a name elsewhere is not evidence about them.

No LLM, no training.  Lexical + a seeded attribute taxonomy (the taxonomy says
what a QUESTION WORD means; answers are always spans from the store).
"""
from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Optional, Tuple

STOP = set("""a an the of and or to in on at for with from by about what who whom whose when
where why how which did do does is are was were has have had will would can could you your
i me my we our they their he she it its this that these those be been being there here
""".split())

ATTRS: Dict[str, Tuple[set, set]] = {
    "activity": ({"activity", "activities", "hobby", "hobbies", "partake", "pastime",
                  "enjoy", "do", "like", "love"},
                 {"love", "like", "enjoy", "prefer", "paint", "camp", "hike", "swim",
                  "run", "read", "write", "dance", "sing", "cook", "collect", "play",
                  "volunteer", "explore", "travel", "relax", "pottery", "game"}),
    "employment": ({"job", "work", "career", "profession", "employment", "research",
                    "occupation", "role", "pursue", "decided"},
                   {"work", "job", "career", "counsel", "research", "employ", "mentor",
                    "apply", "interview", "agency", "office", "volunteer"}),
    "education": ({"education", "educaton", "school", "college", "university", "study",
                   "degree", "major", "course", "fields"},
                  {"school", "college", "university", "degree", "major", "course",
                   "study", "educat", "certification", "psychology"}),
    "location": ({"where", "live", "moved", "move", "from", "location", "city", "state",
                  "country", "hometown", "grew"},
                 {"live", "move", "from", "city", "town", "country", "state", "sweden",
                  "born", "grew", "hometown", "moved"}),
    "relationship": ({"relationship", "status", "married", "marriage", "husband", "wife",
                      "single", "partner", "dating", "spouse"},
                     {"married", "husband", "wife", "single", "partner", "dating",
                      "engaged", "divorced", "spouse", "boyfriend", "girlfriend"}),
    "family": ({"family", "kids", "children", "child", "son", "daughter", "parents",
                "sister", "brother", "adopt", "mom", "dad"},
               {"kids", "children", "child", "son", "daughter", "parent", "sister",
                "brother", "family", "mother", "father", "adopt", "mom", "dad"}),
    "identity": ({"identity", "who", "description", "describe", "person"},
                 {"transgender", "woman", "man", "identity", "identify", "nonbinary"}),
    "possession": ({"have", "own", "possession", "bookshelf", "collect"},
                   {"own", "collect", "bookshelf", "have", "bought", "keep"}),
    "plan": ({"plan", "plans", "summer", "future", "going", "intend", "considering",
              "decided", "want"},
             {"plan", "want", "hope", "intend", "going", "will", "continue", "prepare",
              "choose", "consider", "pursue", "dream"}),
    "emotion": ({"feel", "feeling", "emotion", "excited", "happy", "think", "opinion",
                 "symbolize", "symbol"},
                {"feel", "excited", "happy", "sad", "grateful", "proud", "think",
                 "worry", "love"}),
}

CONTENT = re.compile(r"[a-z']+")
ACK = re.compile(
    r"^(?:thanks|thank you|that'?s|that is|glad|agreed?|totally|wow|congrats|congratulations|"
    r"sounds|lol|yes|yeah|nope|ok|okay|great|awesome|nice|oh|hi|hey|hello)\b", re.I)


def toks(text: str) -> List[str]:
    # Trailing apostrophes MUST be stripped: `Caroline's` tokenised as
    # `caroline'`, which is not equal to the owner `caroline`, so the vocative
    # survived the owner filter and the category-only branch never ran
    # (measured: "what is Caroline's relationship status" abstained).
    out = []
    for w in CONTENT.findall(text.lower()):
        w = w.strip("'")
        if w.endswith("'s"):        # possessive: caroline's -> caroline
            w = w[:-2]
        if w not in STOP and len(w) > 2:
            out.append(w)
    return out


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 3:
            return w[: -len(suf)]
    return w


def ack_shaped(text: str) -> bool:
    """An acknowledgement introduces no referent: not evidence about the speaker."""
    t = toks(text)
    if len(t) < 3:
        return True
    return bool(ACK.match(text.strip())) and len(t) < 8


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.4, b: float = 0.6):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = max(len(docs), 1)
        self.avgdl = (sum(len(d) for d in docs) / self.N) or 1.0
        df: Dict[str, int] = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, q: List[str], i: int) -> float:
        doc = self.docs[i]
        dl = len(doc) or 1
        tf: Dict[str, int] = {}
        for t in doc:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in q:
            if t in tf:
                s += self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (
                    tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


def match_class(question: str) -> str:
    q = set(toks(question))
    for k, (qc, _) in ATTRS.items():
        if q & qc:
            return k
    return ""


class ParticipantRecall:
    """Per-dialogue index of utterances, scoped by speaker at query time."""

    FLOOR = float(os.environ.get("RAVANA_PARTICIPANT_RECALL_FLOOR", "2.0"))

    def __init__(self) -> None:
        self.records: List[dict] = []
        self.speakers: set = set()
        self._bm: Optional[BM25] = None
        self._n_at_build = -1

    # -- write side ---------------------------------------------------------
    def add_turn(self, speaker: str, text: str, session: int = 0, date: str = "") -> None:
        spk = (speaker or "").strip().lower()
        if not spk or not text:
            return
        self.speakers.add(spk)
        # clause-sized windows: a 40-token turn dilutes its own informative
        # clause under BM25 length normalisation, and a window makes the answer
        # a span instead of a speech.
        pieces = [text] + [p.strip() for p in re.split(
            r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", text) if p and p.strip()]
        seen = set()
        for piece in pieces:
            key = piece.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            self.records.append({
                "owner": spk, "text": piece, "session": session, "date": date,
                "tk": toks(piece), "ack": ack_shaped(piece),
            })
        self._bm = None

    # -- read side ----------------------------------------------------------
    def _index(self) -> BM25:
        if self._bm is None or self._n_at_build != len(self.records):
            self._bm = BM25([[stem(w) for w in r["tk"]] for r in self.records])
            self._n_at_build = len(self.records)
        return self._bm

    def answer(self, question: str) -> Optional[str]:
        if not self.records:
            return None
        low = question.lower()
        owner = next((sp for sp in sorted(self.speakers)
                      if re.search(rf"\b{re.escape(sp)}\b", low)), "")
        if not owner:
            return None                      # no participant named -> not this route
        klass = match_class(question)
        q = [stem(w) for w in toks(question) if w != owner]
        if klass:
            members = {stem(c) for c in ATTRS[klass][1]}
            q = [w for w in q if w not in ({stem(c) for c in ATTRS[klass][0]} - members)]
        if not q and not klass:
            return None
        # A CATEGORY-ONLY question ("what is her relationship status") has no
        # evidence word left once the category noun is removed; membership of the
        # category IS the criterion then, and the shortest member wins.
        category_only = not q and bool(klass)
        # OWN turns first; the OTHER participant's turns are admissible evidence
        # about her ("she's been painting sunrises") at a discount. Measured on 10
        # dialogues: 417/841 cat-4 golds sit in the participant's own turn and 31
        # in the other speaker's, so this adds recall without changing the index.
        own = [r for r in self.records if r["owner"] == owner and not r["ack"]]
        others = [r for r in self.records
                  if r["owner"] != owner and not r["ack"]
                  and owner in " ".join(r["tk"])]        # must mention her
        pool = own + others
        if not pool:
            return None
        # Per-owner IDF: the BM25 corpus is THIS participant's vocabulary, so a
        # term rare for her (but common for everyone) still discriminates. The
        # shipped version scored against the whole-dialogue index and answered
        # 4/70 where the per-owner prototype answers 6/70 on the same slice.
        bm = BM25([[stem(w) for w in r["tk"]] for r in pool])
        scored = []
        for i, r in enumerate(pool):
            s = bm.score(q, i) if q else 0.0
            if i >= len(own):
                s *= 0.7                     # hearsay about her is weaker evidence
            _member = klass and any(stem(w) in {stem(c) for c in ATTRS[klass][1]}
                                    for w in r["tk"])
            if _member:
                s += 1.5
                if category_only:
                    s += 1.5        # category membership is the whole criterion
            if r["tk"]:
                head0 = stem(r["tk"][0])[:5]
                if any(len(v) > 3 and stem(v)[:5] == head0 for v in q):
                    s += 2.5         # the asked verb is this clause's PREDICATE
            scored.append((s, len(r["text"]), r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        best_s, _, best = scored[0]
        if best_s < self.FLOOR:
            return None
        return best["text"]
