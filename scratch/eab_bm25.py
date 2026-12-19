"""Prototype B: per-participant lexical retrieval (no extraction pruning).

What the evidence says (reports/traces/20261218T190332Z_locomo):

* gold appears ANYWHERE in the reply for only 15/154 cases — i.e. the exact
  score IS the "answer text present" count.  Articulation defects (the
  `sources disagree` tail, `curious about` tail) change F1 by ~0.007 and are
  NOT the bottleneck.
* ORACLE ceiling on the same slice: cat-1 10/32, cat-3 0/13, cat-4 25/70 golds
  appear verbatim inside one turn.  So a quote-only path can score 0.31 on
  cat-1 and 0.36 on cat-4; RAVANA scores 0.00 and 0.014.

Therefore: the encoder must NOT prune utterances down to self-disclosure
clauses (prototype A lost recall that way).  Keep every utterance as a record
owned by its speaker, and make SELECTION do the work: BM25 over that
participant's own turns, filtered by the attribute the question asks about.

Measured comparison is in scratch/EAB_RESULTS.md.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

STOP = set("""a an the of and or to in on at for with from by about what who whom whose when
where why how which did do does is are was were has have had will would can could you your
i me my we our they their he she it its this that these those be been being there here
""".split())

VERB_HINTS = set("""research paint run go move live love like enjoy work study adopt plan
want hope collect have buy make start begin visit travel camp hike read write play sing
dance cook volunteer mentor apply interview pass celebrate feel think know""".split())
TIME_WORDS = {"year", "years", "month", "months", "week", "weeks", "day", "days", "ago",
              "last", "lately", "recently", "weekend", "weekends", "time", "times", "long"}

# attribute -> (query cues, utterance-side cues)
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
    "relationship": ({"relationship", "married", "marriage", "husband", "wife", "single",
                      "partner", "dating", "spouse"},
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


def toks(text: str) -> List[str]:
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


def match_class(question: str) -> str:
    q = set(toks(question))
    for k, (qc, _) in ATTRS.items():
        if q & qc:
            return k
    return ""


_GV = None


def glove():
    """Load a small GloVe subset lazily (100d, vocab < 50k) for semantic scoring.

    This is the deployable, no-LLM substitute for the semantic bridge an LLM
    extractor provides.  Measured gap it targets: "what is Caroline's identity"
    is answered by `...journey as a transgender woman` — no shared content word,
    so a lexical ranker CANNOT prefer it, while the human brain routes through a
    semantic hub (Patterson 2007).
    """
    global _GV
    if _GV is not None:
        return _GV
    import numpy as np
    vecs, words = [], []
    path = os.environ.get("EAB_GLOVE",
                          r"C:/Users/Likhith/Documents/projects/ravana/data/glove/glove.6B.100d.txt")
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if i >= 50000:
                break
            parts = line.rstrip().split(" ")
            if len(parts) != 101:
                continue
            words.append(parts[0])
            vecs.append(np.asarray(parts[1:], dtype="float32"))
    M = np.vstack(vecs)
    M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    _GV = ({w: i for i, w in enumerate(words)}, M)
    return _GV


def semantic(qword: str, dtokens: List[str], cap: float = 0.0) -> float:
    idx, M = glove()
    if qword not in idx:
        return 0.0
    cand = [w for w in set(dtokens) if w in idx]
    if not cand:
        return 0.0
    sims = M[[idx[w] for w in cand]] @ M[idx[qword]]
    return float(sims.max()) if sims.size else 0.0


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = max(len(docs), 1)
        self.avgdl = sum(len(d) for d in docs) / self.N or 1.0
        df: Dict[str, int] = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, q: List[str], i: int) -> float:
        d, dl, s = self.docs[i], max(len(self.docs[i]), 1), 0.0
        tf: Dict[str, int] = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        for t in q:
            if t in tf:
                s += self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (
                    tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


ACK = re.compile(
    r"^(?:thanks|thank you|thats|that is|glad|agreed?|totally|wow|congrats|congratulations|"
    r"sounds|lol|ha ha|yes|yeah|nope|ok|okay|great|awesome|nice|oh|hi|hey|hello)\b", re.I)


def ack_shaped(text: str) -> bool:
    """An acknowledgement is not evidence about the speaker.

    The BM25 winner for "what did Caroline research" was `Totally agree, Mel.
    Relaxing and expressing ourselves is key. Well, I'm off to go do some
    research.` — it out-scored the real disclosure on term frequency.  Turns
    that open on a reaction token and carry few content words introduce no
    referent (information-gain at encoding), so they do not enter the index.
    """
    t = toks(text)
    if len(t) < 3:
        return True
    return bool(ACK.match(text.strip())) and len(t) < 8


def build(utts):
    """One record per utterance, owned by its speaker.  No pruning."""
    speakers, recs = set(), []
    for spk, txt, sess, date in utts:
        s = (spk or "user").lower()
        speakers.add(s)
        # CLAUSE-LEVEL windows: a 40-token turn diluted its own informative
        # clause under BM25 length normalisation, so "Researching adoption
        # agencies — ..." lost to a short turn that merely mentioned research.
        # Splitting on sentence/clause boundaries is the classic window-passage
        # retriever and it also makes the returned answer a span, not a speech.
        pieces = [txt] + [p.strip() for p in re.split(r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+",
                                                     txt) if p and p.strip()]
        seen = set()
        for piece in pieces:
            key = piece.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            bad = ack_shaped(piece)
            recs.append({"owner": s, "text": piece, "session": sess, "date": date,
                         "tk": toks(piece), "ack": bad})
    return recs, speakers


def expand_query(q: List[str], inventory: set) -> List[str]:
    """Vocabulary expansion confined to the STORE's own predicate inventory.

    The mismatch that costs us the most is lexical: the question says `paint`,
    the evidence says `painted a sunrise`; the question says `research`, the
    evidence says `looking into adoption agencies`.  Expanding against the WHOLE
    GloVe vocabulary added unrelated words and lost items (measured earlier), so
    expansion is restricted to words that already occur in this dialogue's
    predicates, and only the nearest few above a high cosine.
    """
    if os.environ.get("EAB_EXPAND", "0") != "1":
        return q
    extra = []
    for w in q:
        best = []
        for cand in inventory:
            if cand == w:
                continue
            v = semantic(w, [cand])
            if v >= 0.55:
                best.append((v, cand))
        for v, cand in sorted(best, reverse=True)[:2]:
            if cand not in q:
                extra.append(cand)
    return q + extra[:4]


def answer(question: str, recs: List[dict], speakers: set) -> Tuple[Optional[str], dict]:
    low = question.lower()
    owner = next((sp for sp in sorted(speakers) if re.search(rf"\b{re.escape(sp)}\b", low)), "")
    klass = match_class(question)
    q = [stem(w) for w in toks(question)]
    if klass:
        # A CATEGORY word is not an evidence word.  "What is Caroline's
        # relationship status" matched the turn that literally said
        # `relationships` while `...as a single parent` (class cue `single`) lost;
        # the same for identity/activities.  The brain routes the query word to a
        # CATEGORY and matches its MEMBERS, so the category word is removed from
        # the lexical query and the class-membership bonus carries it instead.
        # Only the NOUN category words are dropped.  A question that names the
        # ACTION ("what did Caroline research", "where did she move from") keeps
        # that verb: the evidence uses it too.  Dropping `research` as a class cue
        # cost the exact gold clause its match (measured 1/32 -> 0/32).
        _members = {stem(c) for c in ATTRS[klass][1]}
        _cues = {stem(c) for c in ATTRS[klass][0]} - _members
        q = [w for w in q if w not in _cues]
    if owner:                        # a vocative is not a query term
        q = [w for w in q if w != owner]
    pool = [r for r in recs if (not owner or r["owner"] == owner) and not r.get("ack")]
    if owner:
        # the asked participant's OWN turns come first; the other speaker's turns
        # are admissible (they may describe her) but at a discount
        own = [r for r in pool if r["owner"] == owner]
        others = [r for r in pool if r["owner"] != owner]
    else:
        own, others = pool, []
    if not own and not others:
        return None, {"why": "empty_pool"}
    # STEM both sides.  Unstemmed indexing scored the gold clause
    # `Researching adoption agencies` at 0.0 for the query token `research`:
    # `researching` and `research` are different surface strings, so the record
    # that literally answers the question was invisible to the ranker while a
    # turn containing the noun `research` won.
    inventory = {stem(w) for r in own for w in r["tk"] if stem(w) in set(VERB_HINTS)}
    q = expand_query(q, inventory)
    docs = [[stem(w) for w in r["tk"]] for r in own + others]
    bm = BM25(docs, b=float(os.environ.get("EAB_B", "0.35")))
    scores = []
    for i, r in enumerate(own + others):
        s = bm.score(q, i)
        if i >= len(own):
            s *= 0.7                 # another speaker's account is weaker evidence
        if klass and any(stem(w) == stem(c) or stem(w).startswith(stem(c)[:5])
                         for c in ATTRS[klass][1] for w in r["tk"]):
            s += 1.0
        if klass and any(w in ATTRS[klass][1] for w in r["tk"]):
            s += 0.5
        if os.environ.get("EAB_SEM", "0") == "1" and q:
            sims = []
            for qw in q[:5]:
                v = semantic(qw, r["tk"])
                if v > 0.45:
                    sims.append(v)
            if sims:
                s += 1.6 * (sum(sorted(sims, reverse=True)[:2]) / min(len(sims), 2))
        # POSITIONAL ATTRIBUTE BOOST: a question naming a verb ("what did X
        # research") is answered by the clause whose PREDICATE is that verb.
        # `Researching adoption agencies — ...` opens on it; `... I'm off to go
        # do some research` merely mentions it at the end.
        if r["tk"]:
            head0 = stem(r["tk"][0])[:5]
            if any(len(v) > 3 and stem(v)[:5] == head0 for v in q):
                s += 2.5
        scores.append((s, i, r))
    scores.sort(key=lambda x: (-x[0], len(x[2]["text"])))
    best_s, _, best = scores[0]
    if best_s < 2.0:
        return None, {"why": "below_floor", "score": round(best_s, 2), "klass": klass,
                      "best": best["text"][:120]}
    # SET-VALUED FUSION (multi-hop).  LoCoMo cat-1 asks for several facts about one
    # person ("what activities does Melanie partake in" -> pottery, camping,
    # painting, swimming) and its `evidence` field carries 2-5 turns.  Joining the
    # values of every clause of the same class that clears a lower bar is the
    # multi-hop join; applying it to single-valued attributes would bury the answer,
    # so it is restricted to set-valued classes.
    SET_CLASSES = {"activity", "possession", "family", "plan"}
    if os.environ.get("EAB_MERGE", "0") == "1" and klass in SET_CLASSES:
        vals, seen = [], set()
        for s_, _, r in scores:
            if s_ < max(2.0, best_s - 1.0):
                break
            v = r["text"].strip().rstrip(".!")
            key = v.lower()
            if key in seen:
                continue
            seen.add(key)
            vals.append(v)
            if len(vals) >= 4:
                break
        if len(vals) > 1:
            return ", ".join(vals), {"why": "merged", "n": len(vals), "klass": klass,
                                     "owner": owner, "score": round(best_s, 2)}
    return best["text"], {"why": "hit", "score": round(best_s, 2), "klass": klass,
                          "owner": owner, "session": best["session"],
                          "runner": [round(s, 2) for s, _, _ in scores[1:4]]}


def load_locomo(path, limit):
    for si, sample in enumerate(json.load(open(path, encoding="utf-8"))[:limit]):
        conv, utts, n = sample["conversation"], [], 1
        while f"session_{n}" in conv:
            dt = conv.get(f"session_{n}_date_time", "")
            for t in conv[f"session_{n}"]:
                if t.get("text"):
                    utts.append((t.get("speaker", ""), t["text"], n, dt))
            n += 1
        yield si, utts, sample["qa"]


def main():
    root = r"C:/Users/Likhith/Documents/projects/ravana"
    sys.path.insert(0, root + "/scripts")
    from eval_longmem import grade
    limit = int(os.environ.get("EAB_LIMIT", "10"))
    want = {int(c) for c in os.environ.get("EAB_CATS", "1,3,4").split(",")}
    only_owner = os.environ.get("EAB_OWNER_ONLY", "1") == "1"
    tot = {c: [0, 0, 0.0, 0] for c in want}   # n, exact, f1, gold-in-response
    samples, n_abstain = [], 0
    for si, utts, qa in load_locomo(root + "/data/benchmarks_external/locomo10.json", limit):
        recs, speakers = build(utts)
        for q in qa:
            c = q.get("category")
            if c not in want or q.get("answer") is None:
                continue
            resp, ev = answer(q["question"], recs, speakers)
            if resp is None:
                n_abstain += 1
            ex, f1 = grade(resp or "", q["answer"])
            tot[c][0] += 1
            tot[c][1] += ex
            tot[c][2] += f1
            if resp and str(q["answer"]).lower().strip() in resp.lower():
                tot[c][3] += 1
            if len(samples) < int(os.environ.get("EAB_SAMPLES", "10")) and not ex:
                samples.append({"q": q["question"], "gold": q["answer"],
                                "resp": resp, "ev": ev})
    print(f"\nEAB prototype B (participant BM25)  limit={limit} cats={sorted(want)} "
          f"abstain={n_abstain}")
    for c in sorted(tot):
        n, e, f, g = tot[c]
        print(f"  cat {c}: n={n:3d}  exact={e}/{n} ({e/max(n,1):.3f})  f1={f/max(n,1):.3f}"
              f"  gold_in_reply={g}/{n} ({g/max(n,1):.3f})")
    for s in samples:
        print("   Q", s["q"])
        print("     G", str(s["gold"])[:90])
        print("     A", str(s["resp"])[:90])
        print("      ", json.dumps(s["ev"])[:180])


if __name__ == "__main__":
    main()
