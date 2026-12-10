"""Parse stored definitions into clean (subject, relation, noun_phrase) props.

Why this exists: compose_answer.py measured C1=0 and recitation 0.05 but only 7.3
mean words, because the dependency extractor's rows cover few subjects and its
spans clip mid-list. What the composer needs is one clean NP per relation per
subject, read off the definition itself. spaCy is an OFFLINE build tool here, not
a runtime dependency.
"""
import json, re, sys
import spacy

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
nlp = spacy.load("en_core_web_sm")

REL_BY_VERB = {
    "cause": "causes", "produce": "causes", "lead": "causes", "create": "causes",
    "contain": "has_part", "include": "has_part", "comprise": "has_part",
    "use": "used_for", "serve": "used_for",
}
REL_BY_PREP = {"in": "located_in", "on": "located_in", "at": "located_in"}


def clean_np(tok, max_words=6):
    words = []
    for t in tok.subtree:
        if t.pos_ in ("VERB", "AUX", "PUNCT", "SCONJ", "DET"):
            continue
        if t.dep_ in ("det", "prep", "relcl", "mark"):
            continue
        words.append(t.text)
    out = " ".join(words).strip().rstrip(",;:")
    if not out:
        return None
    parts = out.split()
    if len(parts) > max_words:
        out = " ".join(parts[:max_words])
    if out.split()[-1].lower() in ("the", "a", "an", "of", "to", "and", "or", "by",
                                   "with", "in", "on", "for", "that", "which"):
        return None
    # junk guards
    if out.lower() in ("it", "they", "this", "that", "one", "thing"):
        return None
    return out


def extract(subj, defn):
    out = []
    doc = nlp(defn[:400])
    for sent in doc.sents:
        root = sent.root
        # identity: "X is a/an N ..."
        if root.lemma_ in ("be",):
            for c in root.children:
                if c.dep_ in ("attr", "acomp", "oprd") and c.pos_ in ("NOUN", "PROPN"):
                    # Category only: head + adjectives. Taking the whole subtree
                    # produced "Water is an an inorganic compound with the
                    # chemical." (determiner + PP tail).
                    head = c
                    while head.pos_ not in ("NOUN", "PROPN") and list(head.children):
                        nxt = [x for x in head.children if x.dep_ in ("compound", "amod")]
                        if not nxt:
                            break
                        head = nxt[-1]
                    amods = [x.text for x in c.children if x.dep_ == "amod"]
                    np_ = (" ".join(amods + [head.text])).strip()
                    if np_:
                        out.append(("is_a", np_))
                    break
        for t in sent:
            lem = t.lemma_.lower()
            if lem in REL_BY_VERB and t.pos_ == "VERB":
                rel = REL_BY_VERB[lem]
                for c in t.children:
                    if c.dep_ in ("dobj", "attr", "oprd", "pobj", "prep"):
                        tgt = c if c.dep_ != "prep" else None
                        if tgt is None:
                            for cc in c.children:
                                if cc.dep_ == "pobj":
                                    tgt = cc
                        if tgt is not None:
                            np_ = clean_np(tgt)
                            if np_:
                                out.append((rel, np_))
                            break
            if lem == "make" and t.pos_ == "VERB":
                for c in t.children:
                    if c.dep_ == "prep" and c.text.lower() in ("of", "from"):
                        for cc in c.children:
                            if cc.dep_ == "pobj":
                                np_ = clean_np(cc)
                                if np_:
                                    out.append(("made_of", np_))
    # dedupe, keep order
    seen, rows = set(), []
    for rel, np_ in out:
        k = (rel, np_.lower())
        if k in seen or np_.lower() == subj.lower():
            continue
        seen.add(k)
        rows.append((rel, np_))
    return rows


def main():
    src = PROJ + "/data/corpora/grounded_descriptions.txt"
    dst = PROJ + "/data/props.jsonl"
    n_defs = n_rows = 0
    by = {}
    with open(dst, "w", encoding="utf-8") as fh:
        for line in open(src, encoding="utf-8", errors="ignore"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            subj, defn = parts[0].strip().lower(), parts[1].strip()
            n_defs += 1
            for rel, np_ in extract(subj, defn):
                fh.write(json.dumps({"subject": subj, "relation": rel,
                                     "target": np_, "evidence": defn[:100]}) + "\n")
                by[rel] = by.get(rel, 0) + 1
                n_rows += 1
    print(json.dumps({"definitions": n_defs, "props": n_rows, "by_relation": by,
                      "subjects_with_props": len({json.loads(l)["subject"] for l in open(dst, encoding="utf-8")})}, indent=1))


if __name__ == "__main__":
    main()
