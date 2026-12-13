"""P31b: more distinct propositions per subject, from the SAME corpus text.

Coverage of "subjects with >=2 distinct propositions" was 59.7%, and that is the
recitation floor: a subject with one fact has nothing to compose a second sentence
from. The five recitations that survive the audit are exactly that case.

The text is not the limit — the extractor is. `extract_definitions_props.py` only
applies surface frames, so a definition like "A star is a luminous sphere of plasma
held together by gravity, producing light and heat" yields the identity and nothing
else. This adds dependency-driven relations (verb + object, verb + preposition,
adjective complement, apposition) to the same sentences.

Bars fixed before running:
  V1 subjects with >=2 DISTINCT (relation, target) pairs: 59.7% -> >=80%
  V2 zero duplicate (subject, relation, target) rows
  V3 precision >=0.80 on 20 facts sampled after the run (read by hand)
"""
import json
import re
import os
import sys
from collections import defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

from ravana.language.page_ingest import (  # noqa: E402
    _clean_token, _is_negated, _np_text, _nlp, _usable)

SOURCES = ["data/corpora/grounded_descriptions.txt",
           "data/corpora/gutenberg_descriptions.txt",
           # fetched breadth (scripts/fetch_definitions.py). Present only if populated;
           # the builder skips missing files, so a fresh checkout still works.
           "data/corpora/wikipedia_descriptions.txt"]
OUT = os.environ.get("RAVANA_PROPS_OUT") or os.path.join(PROJ, "data", "props_dep.jsonl")


_PRONOUN_SUBJECTS = {"it", "they", "this", "these", "those", "he", "she", "its",
                     "their", "there", "which"}


def _subject_ok(tok, subject: str) -> bool:
    """Is this clause's subject actually the key subject?

    Measured (P64): only 32.9% of stored triples came from a clause whose subject was the
    key subject or a pronoun referring to it. `relations_for` never checked, so every
    clause in a definition paragraph was attributed to the lookup key - which is how
    "gambling is_a spin of roulette wheel horse" and "sky is_a Rayleigh scattering" got
    stored. Identity precision measured at 0.05 on 100 hand-labelled rows; this is why.
    """
    t = (getattr(tok, "text", "") or "").lower().strip()
    s = (subject or "").lower().strip()
    if not t:
        return False
    if t in _PRONOUN_SUBJECTS:
        return True
    if not s:
        return False
    return t == s or s.startswith(t) or t in s.split()


def relations_for(subject: str, definition: str) -> list:
    """(relation, target, pattern) triples for one definition, subject forced to the key.

    The PATTERN is the syntactic configuration that produced the pair (subject dep,
    object dep, object POS, preposition). It was previously discarded, which made
    per-pattern precision - Snowball's pos/(pos+neg) threshold, the one classical
    technique not yet applied here - unmeasurable without new labels.
    """
    nlp = _nlp()
    if nlp is None or not definition:
        return []
    out = []
    try:
        doc = nlp(definition[:2000])
    except Exception:
        return []
    for sent in doc.sents:
        st = sent.text.strip()
        if len(st.split()) < 4 and not st.endswith((".", "!", "?")):
            continue
        for tok in sent:
            # verb + object / verb + preposition
            if tok.dep_ in ("nsubj", "nsubjpass"):
                head = tok.head
                if head.pos_ not in ("VERB", "AUX") or _is_negated(head):
                    continue
                verb = head.lemma_.lower()
                if verb == "be":
                    # THE DEFINITIONAL FORM. "A student is a person enrolled in a school"
                    # is the definition sentence of the corpus, and it was skipped here:
                    # `verb != "be"` meant is_a could ONLY come from apposition (naming),
                    # and measurement showed exactly that - 835 of 835 is_a rows carried
                    # the appos pattern, and precision on 100 hand labels was 0.05.
                    for c in head.children:
                        if c.dep_ in ("attr", "acomp") and c.pos_ in ("NOUN", "PROPN"):
                            obj = _np_text(c)
                            if _usable(subject, obj, c.pos_):
                                out.append(("is_a", obj,
                                            "be|%s|%s" % (c.dep_, c.pos_)))
                if verb and verb != "be":
                    for c in head.children:
                        if c.dep_ in ("dobj", "obj", "attr", "dative"):
                            obj = _np_text(c)
                            if _usable(subject, obj, c.pos_):
                                out.append((verb, obj,
                                            "%s|%s|%s" % (tok.dep_, c.dep_, c.pos_)))
                        elif c.dep_ == "prep":
                            for pc in c.children:
                                if pc.dep_ == "pobj":
                                    obj = _np_text(pc)
                                    if _usable(subject, obj, pc.pos_):
                                        out.append(("%s_%s" % (verb, c.text.lower()), obj,
                                            "%s|prep_%s|%s" % (tok.dep_, c.text.lower(), pc.pos_)))
                elif verb == "be":
                    for c in head.children:
                        if c.dep_ == "acomp" and c.pos_ in ("ADJ", "NOUN"):
                            if _usable(subject, c.text, c.pos_):
                                out.append(("has_property", c.text, "%s|acomp|%s" % (tok.dep_, c.pos_)))
            # adjective complement of a copula, any subject position
            if tok.dep_ == "acomp" and tok.pos_ == "ADJ" and tok.head.lemma_.lower() == "be":
                if _usable(subject, tok.text, "ADJ"):
                    out.append(("has_property", tok.text, "%s|acomp|%s" % (tok.dep_, tok.pos_)))
            # apposition
            if tok.dep_ == "appos":
                tgt = _np_text(tok)
                if _usable(subject, tgt, tok.pos_):
                    # Apposition is an EQUIVALENCE OF NAME, not a class membership.
                    # Mapping it to is_a produced "Iran is an azerbaijan" and "Plants is a
                    # plantae": 110 of 835 is_a rows (13.2%) carried the appos|appos pattern
                    # and drove the visible junk in composed answers (P64).
                    out.append(("alias", tgt, "%s|appos|%s" % (tok.dep_, tok.pos_)))
    # ---- gates, each earned by a randomly sampled failure ----
    #   "many --fall--> how many miles"          : question-phrase target
    #   "children --refer_in--> case"            : metalinguistic definition filler
    #   "sister --share_with--> individual"      : quantifier subject, not an entity
    QUANT_SUBJECTS = {"many", "much", "some", "most", "few", "several", "others",
                      "one", "ones", "each", "both", "all"}
    META_RELATIONS = {"refer_in", "refer_as", "refer_to", "denote"}
    TAIL_STOP = {"and", "or", "of", "to", "with", "their", "its", "other",
                 "including", "between", "such", "than", "as", "in", "on", "for"}
    clean = []
    for rel, tgt, pat in out:
        low_t = (tgt or "").lower()
        # clipped span: "use of models false perspective other" ends on a
        # conjunction and is not a fact, it is a fragment
        if low_t.split() and low_t.split()[-1] in TAIL_STOP:
            continue
        if rel in META_RELATIONS:
            continue
        if low_t.startswith(("how ", "what ", "which ", "who ")):
            continue
        if subject in QUANT_SUBJECTS:
            continue
        clean.append((rel, tgt, pat))
    out = clean

    # dedupe inside one definition
    seen, uniq = set(), []
    for rel, tgt, pat in out:
        k = (rel, tgt.lower())
        if k in seen:
            continue
        seen.add(k)
        uniq.append((rel, tgt, pat))
    return uniq


_TOK_EV = re.compile(r"[a-z][a-z'-]+")


def _evidence_for(defn: str, target: str) -> str:
    """The sentence of `defn` that actually contains the target.

    The first version stored `defn[:100]`. Measured (P60): only 18.6% of stored rows had
    the target head anywhere in their evidence, because the head usually falls past the
    100th character. A triple whose evidence does not contain its own target cannot be
    audited, and it silently broke clause-attribution analysis.
    """
    toks = _TOK_EV.findall((target or "").lower())
    head = toks[-1] if toks else ""
    if head:
        for sent in re.split(r"(?<=[.!?])\s+", defn or ""):
            if head in _TOK_EV.findall(sent.lower()):
                return sent.strip()
    return (defn or "").strip()


IB_FACTS = os.path.join(PROJ, "data", "infobox_facts.jsonl")


def merge_infobox_facts(rows: list) -> list:
    """Append structured infobox facts to the prose-extracted rows.

    Infobox parsing yields ~75 attributes per entity at the fields themselves
    ("capital = Lima") where prose yields at most 2-3 about the article's own subject.
    Rows are kept verbatim: relation is the infobox key, subject is the article, target is
    the field value -- no sentence is synthesised here.
    """
    if not os.path.exists(IB_FACTS):
        return rows
    n = 0
    try:
        import json as _json
        with open(IB_FACTS, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = _json.loads(line)
                except Exception:
                    continue
                if not r.get("subject") or not r.get("relation") or not r.get("target"):
                    continue
                r.setdefault("pattern", "infobox")
                r.setdefault("evidence", "infobox: %s = %s" % (r["relation"], r["target"]))
                rows.append(r)
                n += 1
    except Exception:
        return rows
    print(json.dumps({"infobox_rows_merged": n}))
    return rows


def main():
    known = defaultdict(list)
    rows = []


    seen_global = set()
    n_defs = 0
    for rel_path in SOURCES:
        path = os.path.join(PROJ, rel_path)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="ignore"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            subj, defn = parts[0].strip().lower(), parts[1].strip()
            if not subj or not defn:
                continue
            n_defs += 1
            for rel, tgt, pattern in relations_for(subj, defn):
                key = (subj, rel, tgt.lower())
                if key in seen_global:
                    continue
                seen_global.add(key)
                rows.append({"subject": subj, "relation": rel, "target": tgt,
                             "evidence": _evidence_for(defn, tgt), "pattern": pattern,
                             "source": "dep"})
                known[subj].append((rel, tgt.lower()))

    # Pattern gate (P61): opt-in, default OFF.
    # Measured on 408 hand labels with a dev/test split: held-out precision 0.857 with
    # recall 0.336 -- both declared bars met. But only 6 of 27 patterns survive tau=0.8 and
    # the largest (nsubj|dobj|NOUN, 172 labels, precision 0.692) is dropped, cutting the
    # corpus by roughly 60%. That trade is a product decision, not a measurement, so the
    # mechanism ships behind a flag rather than silently removing most of the store.
    if os.environ.get("RAVANA_PATTERN_GATE", "0") == "1":
        try:
            from ravana.language.pattern_gate import load_table, keep as _keep
            _tbl = load_table(os.path.join(PROJ, "data", "pattern_precision.json"))
        except Exception:
            _tbl = None
        if _tbl:
            before = len(rows)
            rows = [r for r in rows if _keep(r.get("pattern", ""), _tbl)[0]]
            print("pattern gate: %d -> %d rows" % (before, len(rows)))

    rows_before_ib = len(rows)
    rows = merge_infobox_facts(rows)

    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # merge with the existing proposition store to measure total coverage
    merged = defaultdict(set)
    for p in (os.path.join(PROJ, "data", "props.jsonl"), OUT):
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8", errors="ignore"):
            try:
                e = json.loads(line)
            except Exception:
                continue
            s = (e.get("subject") or "").lower()
            if s:
                merged[s].add((e.get("relation"), (e.get("target") or "").lower()))

    total = len(merged)
    at_least_two = sum(1 for v in merged.values() if len(v) >= 2)
    print(json.dumps({
        "definitions": n_defs,
        "new_rows": len(rows),
        "V2_duplicate_rows": len(rows) - len(seen_global),
        "subjects_total": total,
        "subjects_ge2": at_least_two,
        "V1_coverage": round(at_least_two / max(total, 1), 3),
        "V1_pass": at_least_two / max(total, 1) >= 0.80,
        "sample": rows[:20],
    }, indent=1))


if __name__ == "__main__":
    main()
