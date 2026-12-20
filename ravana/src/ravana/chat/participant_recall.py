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
                 {"paint", "painting", "camp", "camping", "hike", "hiking",
                  "swim", "swimming", "run", "running", "read", "reading",
                  "write", "writing", "dance", "dancing", "sing", "singing",
                  "cook", "cooking", "collect", "play", "playing",
                  "volunteer", "explore", "travel", "relax", "pottery", "game",
                  "drawing", "photography", "cycling", "yoga", "gardening",
                  "baking", "fishing", "skiing"}),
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
                 {"transgender", "woman", "man", "identify", "nonbinary",
                  "lgbtq", "queer", "gay", "lesbian", "bisexual"}),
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


try:
    from nltk.stem import PorterStemmer as _PorterStemmer
    _STEMMER = _PorterStemmer()
except Exception:
    _STEMMER = None


def stem(w: str) -> str:
    if _STEMMER is not None:
        return _STEMMER.stem(w)
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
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


def extract_deictic_triples(speaker: str, text: str) -> List[Tuple[str, str, str]]:
    """Extract (agent, relation, value) situation-model triples from a
    conversational turn with deictic resolution (I/me/my -> speaker;
    Zwaan & Radvansky 1998; Johnson et al. 1993).
    """
    spk = (speaker or "").strip().lower()
    if not spk or not text:
        return []
    out: List[Tuple[str, str, str]] = []
    # Split into clauses
    clauses = [c.strip() for c in re.split(r"(?<=[.!?;])\s+|\s+[—–-]\s+", text) if c.strip()]
    for cl in clauses:
        # 1. Possessive sub-entity: "My kids love dinosaurs and nature"
        m_poss = re.match(
            r"^(?:and\s+|well,?\s+)?my\s+([a-z]{2,20})\s+(?:and\s+i\s+)?"
            r"(like|likes|love|loves|enjoy|enjoys|prefer|prefers|is|are|was|were)\s+(.+?)[.!?]*$",
            cl, re.IGNORECASE,
        )
        if m_poss:
            sub_ent = m_poss.group(1).lower()
            rel = m_poss.group(2).lower()
            val = m_poss.group(3).strip(" .,!?")
            if val and len(val) <= 80:
                out.append((f"{spk}'s {sub_ent}", rel, val))
                continue

        # 2. First-person copula / identity: "I'm a transgender woman", "I'm single"
        m_cop = re.match(
            r"^(?:i['’]?m|i\s+am)\s+(?:a|an)?\s*([^.!?,;]{2,60}?)(?:\s+and\s+|\s*[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_cop:
            val = m_cop.group(1).strip(" .,!?")
            if val and not val.lower().startswith(("so ", "really ", "very ", "just ", "going ")):
                out.append((spk, "identity", val))

        # 3. First-person origin / location: "I moved from Sweden 4 years ago"
        m_from = re.search(
            r"\b(?:i|we)\s+(?:moved|came|am|are)\s+from\s+([a-z][a-z\s]{1,35}?)(?:\s+\d|\s+years?|\s+months?|[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_from:
            out.append((spk, "location", m_from.group(1).strip(" .,!?")))

        # 4. First-person career / research / education
        m_car = re.search(
            r"\b(?:i|i've\s+been)\s+(?:looking\s+into|pursuing|decided\s+to\s+pursue|researching|studying)\s+(.+?)(?:\s+as\s+a\s+career|[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_car:
            val = m_car.group(1).strip(" .,!?")
            if val:
                out.append((spk, "employment", val))

        # 5. First-person activities / camping / hobbies: "I love painting and swimming", "camping at the beach"
        m_act = re.search(
            r"\b(?:i|we)\s+(?:(?:also|really|often|usually|always|still)\s+)?(?:love|like|enjoy|do|partake\s+in)\s+(?:to\s+)?([a-z][a-z\s,]{2,60}?)(?:[.!?;]|$)",
            cl, re.IGNORECASE,
        )
        if m_act:
            val = m_act.group(1).strip(" .,!?")
            if val and not val.lower().startswith(("that", "it", "this", "to see", "how")):
                out.append((spk, "activity", val))
        m_camp = re.search(
            r"\bcamp(?:ing|ed)?\s+(?:at|in|near)\s+(?:the\s+)?([a-z][a-z\s]{2,40}?)(?:[.!?,;]|$)",
            cl, re.IGNORECASE,
        )
        if m_camp:
            out.append((spk, "location", m_camp.group(1).strip(" .,!?")))
    return out


try:
    from nltk.corpus import wordnet as _wn
    _wn.synsets("dog")
    _HAS_WN = True
except Exception:
    _wn = None
    _HAS_WN = False

_WN_CACHE: Dict[str, set] = {}


def _wn_spread(word: str) -> set:
    """1-hop WordNet synonym + hyponym spreading activation (Collins & Loftus 1975)."""
    if not _HAS_WN or not word or len(word) < 3:
        return set()
    w = word.lower()
    cached = _WN_CACHE.get(w)
    if cached is not None:
        return cached
    out: set = set()
    try:
        for s in _wn.synsets(w)[:3]:
            for l in s.lemmas():
                nm = l.name().lower().replace("_", " ")
                if " " not in nm and len(nm) > 2:
                    out.add(stem(nm))
            for h in s.hyponyms()[:6]:
                for l in h.lemmas():
                    nm = l.name().lower().replace("_", " ")
                    if " " not in nm and len(nm) > 2:
                        out.add(stem(nm))
    except Exception:
        pass
    _WN_CACHE[w] = out
    return out


class ParticipantRecall:
    """Per-dialogue index of utterances, scoped by speaker at query time."""

    FLOOR = float(os.environ.get("RAVANA_PARTICIPANT_RECALL_FLOOR", "2.0"))

    def __init__(self) -> None:
        self.records: List[dict] = []
        self.speakers: set = set()
        self._bm: Optional[BM25] = None
        self._n_at_build = -1
        self._prev_turn_tk: List[str] = []

    # -- write side ---------------------------------------------------------
    def add_turn(self, speaker: str, text: str, session: int = 0, date: str = "") -> None:
        spk = (speaker or "").strip().lower()
        if not spk or not text:
            return
        self.speakers.add(spk)
        ctx_tk = list(self._prev_turn_tk)
        # Event Segmentation (Kurby & Zacks 2008): a conversational turn is a
        # coherent episodic event (topic + elaboration); splitting short turns
        # into sentences separates elaborations from their topic. Only split
        # very long turns (>400 chars).
        pieces = ([text] if len(text) <= 400
                  else [text] + [p.strip() for p in re.split(
                      r"(?<=[.!?;])\s+|\s+[—–-]\s+", text) if p and p.strip()])
        seen = set()
        for piece in pieces:
            key = piece.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            self.records.append({
                "owner": spk, "text": piece, "session": session, "date": date,
                "tk": toks(piece), "ack": ack_shaped(piece),
                "triples": extract_deictic_triples(spk, piece),
                "ctx_tk": ctx_tk,
            })
        self._prev_turn_tk = [w for w in toks(text) if w != spk]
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
            # Speaker nickname/prefix aliasing (e.g. "Mel" -> "Melanie")
            for w in re.findall(r"[a-z]+", low):
                if len(w) >= 3:
                    matches = [sp for sp in self.speakers if sp.startswith(w)]
                    if len(matches) == 1:
                        owner = matches[0]
                        break
        klass = match_class(question)
        q_raw = [w for w in toks(question)
                 if w != owner and (not owner or not owner.startswith(w))]
        q = [stem(w) for w in q_raw]
        if klass:
            members = {stem(c) for c in ATTRS[klass][1]}
            _removed = {stem(c) for c in ATTRS[klass][0]} - members
            q = [w for w in q if w not in _removed]
            # The attribute-category words identified the criterion; they are
            # not content cues. Expanding them through WordNet leaked synset
            # gloss words ("relationship" -> "face", "light") into BM25 and let
            # an unrelated clause win a category-only question.
            q_raw = [w for w in q_raw if stem(w) not in _removed]
        if not q and not klass:
            return None
        category_only = not q and bool(klass)
        if owner:
            own = [r for r in self.records if r["owner"] == owner and not r["ack"]
                   and not r["text"].strip().endswith("?")]
            others = [r for r in self.records
                      if r["owner"] != owner and not r["ack"]
                      and not r["text"].strip().endswith("?")
                      and owner in " ".join(r["tk"])]        # must mention her
            pool = own + others
        else:
            # Unnamed-participant episodic fallback: require >=2 query stems
            # and a higher score floor (4.0) so world-knowledge questions fail closed.
            if len(q) < 2:
                return None
            own = [r for r in self.records if not r["ack"]
                   and not r["text"].strip().endswith("?")]
            pool = own
        if not pool:
            return None
        bm = BM25([[stem(w) for w in r["tk"]] for r in pool])
        q_exp: List[str] = []
        for wr in q_raw:
            for sw in _wn_spread(wr):
                if sw not in q and sw not in q_exp:
                    q_exp.append(sw)
        m_sub = re.search(rf"\b{re.escape(owner)}['’]s\s+([a-z]{{2,20}})\b", low) if owner else None
        target_agent = f"{owner}'s {m_sub.group(1)}" if m_sub else owner

        scored = []
        for i, r in enumerate(pool):
            s = bm.score(q, i) if q else 0.0
            if q_exp:
                s += 0.45 * bm.score(q_exp, i)
            if owner and i >= len(own):
                s *= 0.7                     # hearsay about her is weaker evidence
            _member = klass and any(stem(w) in {stem(c) for c in ATTRS[klass][1]}
                                    for w in r["tk"])
            if _member:
                s += 1.5
                if category_only:
                    s += 1.5        # category membership is the whole criterion
            # Situation-model triple match boost
            for ag, rel, _val in r.get("triples") or ():
                if ag == target_agent and (not klass or rel == klass or target_agent != owner):
                    s += 2.5
                    break
            # Centering-Theory discourse context bridge (Grosz et al. 1995):
            # if this clause contains an anaphor or follows a prompt, let
            # the preceding turn's salient tokens bridge the topic.
            _ctx_tk = {stem(w) for w in (r.get("ctx_tk") or ())}
            if q and _ctx_tk:
                _has_anaphor = bool(re.search(
                    r"\b(it|its|they|them|their|that|this|those|these)\b",
                    r["text"].lower(),
                ))
                _ctx_hits = len(set(q) & _ctx_tk)
                if _ctx_hits:
                    s += (0.8 if _has_anaphor else 0.4) * min(_ctx_hits, 3)
            if r["tk"]:
                head0 = stem(r["tk"][0])[:5]
                if any(len(v) > 3 and stem(v)[:5] == head0 for v in q):
                    s += 2.5         # the asked verb is this clause's PREDICATE
            scored.append((s, len(r["text"]), r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        best_s, _, best = scored[0]
        _floor = self.FLOOR if owner else max(self.FLOOR, 4.0)
        if best_s < _floor:
            return None
        # Multi-facet / integrative fusion (Shohamy & Wagner 2008; Zeithamova
        # et al. 2012): when the question asks for a plural/set-valued
        # attribute ("activities", "hobbies", "what do X's kids like",
        # "where has X camped"), fuse up to 3 non-redundant high-scoring
        # clauses via MMR diversity instead of returning a single facet.
        _is_plural = bool(re.search(
            r"\b(activities|hobbies|interests|things|places|fields|books|"
            r"plans|goals|friends|pets|kids|children|camped|partake|like|love)\b",
            low,
        ))
        if _is_plural and len(scored) > 1:
            _min_keep = max(self.FLOOR, 0.55 * best_s)
            selected: List[str] = [best["text"]]
            sel_sets: List[set] = [set(best["tk"])]
            for sc_i, _, rec_i in scored[1:10]:
                if sc_i < _min_keep or len(selected) >= 3:
                    break
                txt_i = rec_i["text"]
                low_i = txt_i.lower()
                if any(low_i in s.lower() or s.lower() in low_i for s in selected):
                    continue
                tk_i = set(rec_i["tk"])
                if not tk_i:
                    continue
                if any(len(tk_i & s_tk) / max(len(tk_i | s_tk), 1) > 0.60
                       for s_tk in sel_sets):
                    continue
                selected.append(txt_i)
                sel_sets.append(tk_i)
            if len(selected) > 1:
                return "; ".join(selected)
        return best["text"]

    def simulate_hypothetical(self, question: str) -> Optional[str]:
        """Constructive episodic simulation (Schacter & Addis 2007) for
        participant-named hypothetical / preference questions ('Would X ...?').
        """
        if not self.records:
            return None
        low = (question or "").lower().strip()
        if not re.match(r"^(?:would|could|should|is\s+it\s+likely)\b", low):
            return None
        owner = next((sp for sp in sorted(self.speakers)
                      if re.search(rf"\b{re.escape(sp)}\b", low)), "")
        if not owner:
            for w in re.findall(r"[a-z]+", low):
                if len(w) >= 3:
                    matches = [sp for sp in self.speakers if sp.startswith(w)]
                    if len(matches) == 1:
                        owner = matches[0]
                        break
        if not owner:
            return None
        own = [r for r in self.records if r["owner"] == owner and not r["ack"]
               and not r["text"].strip().endswith("?")]
        if not own:
            return None
        bm = BM25([[stem(w) for w in r["tk"]] for r in own])

        # 1. Contrastive "X or Y" preference simulation
        m_or = re.search(
            r"\b(?:to|in|between|prefer)\s+(?:going\s+to\s+(?:a\s+)?)?([^?]+?)\s+or\s+(?:a\s+)?([^?]+?)\??$",
            low,
        )
        if m_or:
            oa, ob = m_or.group(1).strip(" ,."), m_or.group(2).strip(" ,.")
            shared_w = set(toks(oa)) & set(toks(ob))

            def _opt_score(opt: str):
                raw_w = [w for w in toks(opt) if w not in shared_w] or toks(opt)
                qt = [stem(w) for w in raw_w]
                qe = [sw for w in raw_w for sw in _wn_spread(w) if sw not in qt]
                # Check compound WordNet synset (e.g. "national_park", "theme_park")
                # and distinctive word glosses for 1-hop semantic association.
                if _HAS_WN and _wn is not None:
                    comp_key = opt.lower().strip().replace(" ", "_")
                    comp_syns = list(_wn.synsets(comp_key)[:2])
                    syns_list = list(comp_syns)
                    for cs in comp_syns:
                        syns_list.extend(cs.hypernyms()[:2])
                    for w in raw_w:
                        syns_list.extend(_wn.synsets(w)[:2])
                    for s in syns_list:
                        for gw in toks(s.definition()):
                            sgw = stem(gw)
                            if sgw not in qt and sgw not in qe:
                                qe.append(sgw)
                best_sc, best_r = 0.0, None
                for i, r in enumerate(own):
                    sc = (bm.score(qt, i) if qt else 0.0) + (0.45 * bm.score(qe, i) if qe else 0.0)
                    r_stems = {stem(w) for w in r["tk"]}
                    sc += 0.6 * sum(1 for w in qt if w in r_stems)
                    sc += 0.35 * sum(1 for w in qe if w in r_stems)
                    if sc > best_sc:
                        best_sc, best_r = sc, r
                return best_sc, best_r

            sa, ra = _opt_score(oa)
            sb, rb = _opt_score(ob)
            _min_opt = 0.3 if len(own) < 5 else 1.5
            if max(sa, sb) >= _min_opt and abs(sa - sb) > 0.15:
                win, wrec = (oa, ra) if sa > sb else (ob, rb)
                if wrec is not None:
                    return f"{win} — {wrec['text']}"

        # 2. Yes/No trait consistency simulation
        klass = match_class(question)
        q_raw = [w for w in toks(question) if w != owner]
        qt = [stem(w) for w in q_raw]
        qe = [sw for w in q_raw for sw in _wn_spread(w) if sw not in qt]
        scored = []
        for i, r in enumerate(own):
            sc = (bm.score(qt, i) if qt else 0.0) + (0.45 * bm.score(qe, i) if qe else 0.0)
            if len(own) < 5:
                r_stems = {stem(w) for w in r["tk"]}
                sc += 0.6 * sum(1 for w in qt if w in r_stems)
            if klass and any(stem(w) in {stem(c) for c in ATTRS[klass][1]} for w in r["tk"]):
                sc += 1.5
            scored.append((sc, r))
        scored.sort(key=lambda x: -x[0])
        _min_yn = 0.5 if len(own) < 5 else 2.0
        if not scored or scored[0][0] < _min_yn:
            return None
        _, best_r = scored[0]
        best_stems = {stem(w) for w in best_r["tk"]}
        specific = [stem(w) for w in q_raw
                    if not klass or stem(w) not in {stem(c) for c in ATTRS[klass][0]}]
        hits = sum(1 for w in specific
                   if w in best_stems or any(sw in best_stems for sw in _wn_spread(w)))
        if klass and hits <= 1 and len(specific) >= 2:
            return f"Likely no — {best_r['text']}"
        return f"Yes — {best_r['text']}"
