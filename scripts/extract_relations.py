"""Extract typed relations from DEFINITIONS via predicate/construction patterns.

Design basis, not guesswork:

* Vector-direction typing is FALSIFIED here — `_infer_relation_type` scored
  59.4% overall and **0/13** on causal/temporal/analogical/contrastive, and the
  75.5% figure was circular (docs/TYPING_ACCURACY_IS_CIRCULAR.md).
* Humans read a relation off the PREDICATE, not off similarity geometry: a
  "boat is a watercraft" asserts is_a because of the copula + predicate nominal;
  "obsidian forms when lava cools" asserts cause because of "forms when". This is
  the usage-based construction view (Goldberg 1995/2003; Tomasello 2003) and the
  syntax-semantics interface: relational meaning is carried by the verb and its
  prepositions, not by the noun pair's embedding distance.

So this module is a CONSTRUCTION TABLE: each pattern is a predicate frame with a
relation label and an object-slot extractor. There is no vector arithmetic.

Gates on every candidate:
  * no negation scope ("not", "cannot", "never") anywhere in the clause;
  * target must be a single content head noun (>=3 chars, not a stopword);
  * target != subject;
  * definition must not be a pointer page.

Output JSONL: {"subject","relation","target","evidence"}
"""
import argparse
import json
import os
import re
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
CORPUS = PROJ + "/data/corpora/grounded_descriptions.txt"
OUT = PROJ + "/data/edges_extracted.jsonl"

STOP = set("""a an the this that these those it its they them their he she his her
we our you your i my me is are was were be been being of to for with from at by
as on in and but or not no nor very more most such any some all each every which
who whom what when where why how than then also into over after before between
through during because while about however often usually sometimes generally
typically mainly mostly primarily largely many other such several various multiple numerous some most few both either neither""".split())

# (relation, compiled pattern). The capture group is the OBJECT PHRASE.
PATTERNS = [
    ("is_a", re.compile(
        r"\b(?:is|are|was|were)\s+(?:a|an)\s+(?:type|kind|form|class|sort|variety|"
        r"example|species|breed|family|member)?\s*(?:of\s+)?([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("is_a", re.compile(
        r"\b(?:is|are|was|were)\s+(?:a|an|the)\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})\s+"
        r"(?:that|which|used|found|made|known|characterized|consisting|with|of|in|on|from|for|by|to)\b")),
    ("part_of", re.compile(r"\b(?:part|component|section|portion|member|piece)\s+of\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("made_of", re.compile(r"\b(?:made|composed|formed|constructed|built)\s+(?:of|from)\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("made_of", re.compile(r"\bconsists?\s+(?:of|mainly of|primarily of|largely of)\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("located_in", re.compile(r"\b(?:located|found|situated|native|endemic|occurs|found only|is endemic)\s+(?:in|to)\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("causes", re.compile(r"\b(?:causes?|caused|leads?\s+to|results?\s+in|produces?|triggers?|gives?\s+rise\s+to)\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("causes", re.compile(r"\b(?:forms?|develops?|arises?)\s+when\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("used_for", re.compile(r"\bused\s+(?:for|to|as)\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
    ("has_part", re.compile(r"\b(?:contains?|includes?|comprises?|features?)\s+([a-z][a-z\-]{2,}(?:[\s,]+[a-z][a-z\-]{2,}){0,5})")),
]

KNOWN = set()
NEG = re.compile(r"\b(not|never|cannot|can't|nor|without|no longer)\b")


NP_BOUNDARY = set("""that which who whom whose when where while if because
although though unless until since after before during without within
along among across through toward towards around against between beyond
near onto into upon via per than as like including such whose""".split())

MOD_BOUNDARY = set("""is are was were be been being has have had do does did
will would can could may might shall should must""".split())


def np_head(phrase, known):
    """Return the head of the predicate nominal.

    Measured need: capturing a fixed N words produced truncations
    ("is a major theological | movement" -> "major theological",
    "is a state along the western | coast" -> "state along",
    "is a superhero who appears" -> "superhero appears"). The head of a noun
    phrase is its LAST content noun, and the phrase ENDS at the first
    preposition/relativizer/comma. Compound heads ("united kingdom",
    "intellectual property") are recovered only when the two-word form is a
    known concept, so we do not invent multiword targets.
    """
    words = []
    for w in re.split(r"[\s;:]+", phrase.strip()):  # commas stay: they separate MODIFIERS inside one nominal ("a hard, brittle crystalline solid")
        w = w.strip("'.\"(),")
        if not w:
            continue
        if w in NP_BOUNDARY or w in MOD_BOUNDARY:
            break
        words.append(w)
    words = [w for w in words if w not in STOP]
    if not words:
        return None
    # Head = last NOUN, not last token. Without this, nominal modifiers won the
    # slot: "is a culturally and often legally recognised union" -> "culturally",
    # "is a hard, brittle crystalline solid" -> "hard". WordNet gives the noun
    # test cheaply and offline.
    head = words[-1]
    try:
        from functools import lru_cache
        from nltk.corpus import wordnet as _wn

        @lru_cache(maxsize=20000)
        def _is_noun(w):
            try:
                return bool(_wn.synsets(w, pos='n'))
            except Exception:
                return False

        for _w in reversed(words):
            if _is_noun(_w):
                head = _w
                break
    except Exception:
        pass
    if len(head) < 3:
        # allow a too-short head only when it is a known concept
        return head if head in known else None
    if len(words) >= 2:
        pair = words[-2] + " " + head
        if pair in known:
            return pair
    if len(words) >= 3:
        triple = " ".join(words[-3:])
        if triple in known:
            return triple
    return head


def extract(subject, definition, known, max_sents=2):
    out = []
    text = definition.lower()
    if any(m in text for m in ("may refer to", "topics referred to by the same")):
        return out
    # first 2 sentences carry the definitional claims
    sents = re.split(r"(?<=[.!?])\s+", text)[:max_sents]
    for sent in sents:
        if NEG.search(sent):
            continue
        for rel, pat in PATTERNS:
            m = pat.search(sent)
            if not m:
                continue
            tgt = np_head(m.group(1), known)
            if not tgt or tgt == subject:
                continue
            out.append({"subject": subject, "relation": rel, "target": tgt,
                        "evidence": sent.strip()[:160]})
            break  # first matching pattern per sentence wins
    return out


def load_corpus(path=CORPUS):
    seen, rows = set(), []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if "\t" not in line:
                continue
            k, v = line.split("\t", 1)
            k = k.strip().lower()
            if not k or k in seen or len(v) < 40:
                continue
            seen.add(k)
            rows.append((k, " ".join(v.split())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0,
                    help="print N random edges for precision labelling")
    args = ap.parse_args()

    rows = load_corpus()
    global KNOWN
    KNOWN = {k for k, _ in rows} | set(getattr(sys.modules.get("__main__"), "_EXTRA", []))
    if args.limit:
        rows = rows[:args.limit]
    edges, by_rel = [], {}
    for subj, defn in rows:
        for e in extract(subj, defn, KNOWN):
            edges.append(e)
            by_rel[e["relation"]] = by_rel.get(e["relation"], 0) + 1

    print(json.dumps({"definitions": len(rows), "edges": len(edges),
                      "by_relation": by_rel,
                      "subjects_with_edge": len({e["subject"] for e in edges})}))

    if args.sample:
        import random as _r
        _r.Random(0).shuffle(edges)
        for e in edges[:args.sample]:
            print("  %-14s %-10s %-18s | %s" % (e["subject"], e["relation"],
                                                e["target"], e["evidence"][:90]))
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            for e in edges:
                fh.write(json.dumps(e) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
