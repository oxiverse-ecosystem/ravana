"""Parse stored definitions into clean (subject, relation, noun_phrase) props.

Why this exists: compose_answer.py measured C1=0 and recitation 0.05 but only 7.3
mean words, because the dependency extractor's rows cover few subjects and its
spans clip mid-list. What the composer needs is one clean NP per relation per
subject, read off the definition itself. spaCy is an OFFLINE build tool here, not
a runtime dependency.
"""
import json, os, re, sys
import spacy

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
nlp = spacy.load("en_core_web_sm")

REL_BY_VERB = {
    "cause": "causes", "produce": "causes", "lead": "causes", "create": "causes",
    "contain": "has_part", "include": "has_part", "comprise": "has_part",
    "use": "used_for", "serve": "used_for",
    # Predicates inside relative clauses. "Gravity is the force BY WHICH a planet
    # draws objects ... ; it gives weight" only yields a proposition if these
    # verbs are recognised — measured: without them gravity/light/moon/cat/sun
    # had a single proposition each and therefore always recited.
    "give": "used_for", "provide": "used_for", "supply": "used_for",
    "emit": "causes", "release": "causes", "absorb": "causes",
    "attract": "causes", "pull": "causes", "draw": "causes",
    "heat": "causes", "cool": "causes", "protect": "used_for",
    "store": "used_for", "carry": "used_for", "support": "used_for",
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

def subject_of(sent):
    """Root subject head of a sentence, or None."""
    for t in sent:
        if t.dep_ in ("nsubj", "nsubjpass") and t.pos_ in ("NOUN", "PROPN"):
            return t.text.lower()
    return None


def main():
    dst = PROJ + "/data/props.jsonl"
    sources = [
        ("data/corpora/grounded_descriptions.txt", "keyed"),
        ("data/corpora/gutenberg_descriptions.txt", "keyed"),
        ("data/corpora/teen_seeds_clean.txt", "text"),
    ]
    # Pass 1: known subjects from the keyed corpora.
    # Pass 2: free text may only ADD relations to subjects already known —
    # otherwise 14k sentences invent a subject vocabulary the composer was never
    # meant to carry, and the graph fills with one-off heads.
    known, keyed_rows = set(), []
    for rel_path, mode in sources:
        path = os.path.join(PROJ, rel_path)
        if mode != "keyed" or not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="ignore"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            subj, text = parts[0].strip().lower(), parts[1].strip()
            if not subj or not text:
                continue
            known.add(subj)
            keyed_rows.append((subj, text))

    n_defs = n_rows = 0
    by = {}
    seen = set()

    def emit(fh, subj, text):
        nonlocal n_rows
        for rel, np_ in extract(subj, text):
            key = (subj, rel, np_.lower())
            if key in seen:
                continue
            seen.add(key)
            fh.write(json.dumps({"subject": subj, "relation": rel,
                                 "target": np_, "evidence": text[:100]}) + "\n")
            by[rel] = by.get(rel, 0) + 1
            n_rows += 1

    with open(dst, "w", encoding="utf-8") as fh:
        for subj, text in keyed_rows:
            n_defs += 1
            emit(fh, subj, text)

        for rel_path, mode in sources:
            path = os.path.join(PROJ, rel_path)
            if mode != "text" or not os.path.exists(path):
                continue
            for line in open(path, encoding="utf-8", errors="ignore"):
                sent_text = line.strip()
                if not sent_text or len(sent_text) > 300:
                    continue
                doc = nlp(sent_text)
                for sent in doc.sents:
                    subj = subject_of(sent)
                    if subj and subj in known:
                        n_defs += 1
                        emit(fh, subj, sent.text)

    print(json.dumps({"definitions": n_defs, "props": n_rows, "by_relation": by,
                      "subjects_with_props": len({json.loads(l)["subject"]
                                                  for l in open(dst, encoding="utf-8")})},
                     indent=1))


if __name__ == "__main__":
    main()
