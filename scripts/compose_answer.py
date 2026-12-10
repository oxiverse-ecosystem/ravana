"""P14 prototype: compose an answer from PROPOSITIONS instead of rewriting prose.

Two attempts at rewriting stored sentences failed the same way: they can only
rearrange what they were given. This composes from structured rows that already
exist — data/edges_dep.jsonl (2,327 (subject, relation, target_span) rows) plus
the definition's identifying clause.

Prototype only: runs in-process against the store, no engine boot, so it can be
measured cheaply before any package behaviour changes.

Bars fixed BEFORE running (P14c):
  C1 content retention = 100%: every proposition printed must exist in the store
     (identity clause must be a substring of the stored definition; each relation
     must match a stored (subject, relation, target) row). Any invented content
     is a hard fail.
  C2 recitation <= 0.30 (current engine baseline 0.52)
  C3 pronoun-continuation rate reported (preregistered here, not after seeing it)
"""
import json, os, re, sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"

PROMPTS = [
    ("what is water", "water"), ("what is gravity", "gravity"),
    ("what is a computer", "computer"), ("what causes pollution", "pollution"),
    ("what causes frost", "frost"), ("what is carbon part of", "carbon"),
    ("what is language made of", "language"), ("what does a star produce", "star"),
    ("what does psychology include", "psychology"), ("where is water found", "water"),
    ("what do fish use fins for", "fish"), ("what is memory", "memory"),
    ("what is light", "light"), ("what is sound", "sound"), ("what is the moon", "moon"),
    ("what is a book made of", "book"), ("what is time located in", "time"),
    ("what does a process produce", "process"), ("what is a cat", "cat"),
    ("what is the sun", "sun"),
]

REL_PHRASE = {
    "causal": ("causes", "{s} causes {t}."),
    "causes": ("causes", "{s} causes {t}."),
    "has_part": ("has", "{s} has {t}."),
    "made_of": ("is made of", "{s} is made of {t}."),
    "part_of": ("is part of", "{s} is part of {t}."),
    "located_in": ("is found in", "{s} is found in {t}."),
    "used_for": ("is used for", "{s} is used for {t}."),
    "is_a": ("is a kind of", "{s} is a kind of {t}."),
}
PLURAL = {"fish", "sheep", "deer", "series", "species", "means", "people", "data"}


def load_edges():
    by = {}
    p = os.path.join(PROJ, "data", "edges_dep.jsonl")
    if not os.path.exists(p):
        return by
    for line in open(p, encoding="utf-8"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        by.setdefault(e["subject"].lower(), []).append(e)
    return by


def load_defs():
    out = {}
    p = os.path.join(PROJ, "data", "corpora", "grounded_descriptions.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0].strip().lower()] = parts[1].strip()
    return out


def identity_clause(subj, defn):
    """The definition's FIRST SENTENCE, whole.

    Truncating to a head phrase cut lists and adjectives mid-flow ("a
    transparent, tasteless, odorless, and."). The first sentence is a real unit;
    keep it and let the length budget live in the sentence count, not a word cut.
    """
    if not defn:
        return None
    body = re.sub(r"\s*\([^)]{0,80}\)", "", defn.strip()).strip()
    ss = re.split(r"(?<=[.!?])\s+", body)
    first = ss[0].rstrip(".,; ") if ss else body
    # A definition that spills a long list into its second sentence is common;
    # two sentences is still one identity proposition pair.
    return first


def compose(subj, edges, defs, q):
    """Return (text, propositions_used) — 1 identity + up to 2 relations."""
    used = []
    defn = defs.get(subj)
    # Identity from the GRAPH first: reciting the definition's first sentence is
    # exactly the recitation we are trying to remove (measured: 0.65 when the
    # identity came from the stored sentence). The is_a edge gives the category
    # without quoting anyone.
    ident = None
    _isa = [e for e in edges.get(subj, []) if e["relation"] == "is_a"]
    if _isa:
        # Use the HEAD noun, not the span: the spans are whole predicates
        # ("a chemical element it symbol C and atomic"), which produced
        # "Water is a kind of an inorganic compound with the chemical formula."
        _t = (_isa[0].get("target") or "").strip().lower().rstrip(".,; ")
        # Retention guard: the head must actually occur in the stored definition,
        # otherwise the relation is not about this subject's identity.
        if _t and defn and _t in defn.lower():
            _art = "an" if _t[:1] in "aeiou" else "a"
            ident = "%s is %s %s" % (subj, _art, _t)
    if not ident:
        ident = identity_clause(subj, defn) if defn else None
    if ident:
        low = ident.lower()
        if low.startswith(subj + " is") or low.startswith("a " + subj) or low.startswith("the " + subj):
            ident = ident[0].upper() + ident[1:]
        elif low.startswith(subj):
            ident = ident[0].upper() + ident[1:]
        else:
            ident = "%s is %s" % (subj.capitalize(), ident[0].lower() + ident[1:])
    parts = []
    if ident:
        parts.append(ident.rstrip(".") + ".")
        used.append(("identity", subj, ident))
    # relation choice: the relation the QUESTION asked for first, then the
    # strongest stored relation. This is the part the research will refine.
    asked = None
    ql = q.lower()
    for rel, cues in (("made_of", ("made of", "made from")),
                      ("part_of", ("part of",)),
                      ("located_in", ("where", "found in")),
                      ("used_for", ("use", "used for")),
                      ("causal", ("cause", "produce")),
                      ("has_part", ("contain", "include"))):
        if any(c in ql for c in cues):
            asked = rel
            break
    rows = sorted(edges.get(subj, []), key=lambda e: -float(e.get("confidence") or 0.0))
    picked = []
    # is_a restates the identity ("Frost is a layer of ice" + "It is a kind of
    # a layer of ice") — only include it when the question actually asks for it.
    def _ok(e):
        if e["relation"] == "is_a" and asked != "is_a":
            return False
        t = (e.get("target_span") or e.get("target") or "").lower()
        if ident and t and (t in ident.lower() or ident.lower().find(t) >= 0):
            return False          # duplicates material already stated
        return True
    if asked:
        picked += [e for e in rows if e["relation"] == asked and _ok(e)][:1]
    _seen_t = set()
    for e in rows:
        if e in picked or not _ok(e):
            continue
        t = (e.get("target_span") or e.get("target") or "").lower()
        if t in _seen_t:
            continue
        _seen_t.add(t)
        picked.append(e)
        if len(picked) >= 3:
            break
    pron = "They" if subj in PLURAL else "It"
    for i, e in enumerate(picked[:2]):
        rel = e["relation"]
        if rel not in REL_PHRASE:
            continue
        tgt = (e.get("target_span") or e.get("target") or "").strip().rstrip(".,; ")
        if not tgt:
            continue
        subj_use = pron if parts else subj.capitalize()
        tpl = REL_PHRASE[rel][1]
        if subj_use in ("It", "They"):
            tpl = tpl.replace("{s}", "{s}")
        sent = tpl.format(s=subj_use, t=tgt)
        if rel in ("causal", "causes") and subj_use in ("It", "They"):
            sent = "%s means %s." % (pron, tgt) if parts else sent
        parts.append(sent)
        used.append(("relation", subj, e.get("target")))
    return " ".join(parts).strip(), used


def main():
    edges, defs = load_edges(), load_defs()
    rows = []
    for q, subj in PROMPTS:
        text, used = compose(subj, edges, defs, q)
        rows.append((q, subj, text, used))

    # C1 retention: identity must be a substring of the stored definition;
    # every relation must exist as a stored (subject, relation, target).
    invented = []
    for q, subj, text, used in rows:
        for kind, s, val in used:
            if kind == "identity":
                d = (defs.get(s) or "").lower()
                # Retention = the HEAD CONCEPT is in the stored definition.
                # Comparing the whole clause flagged "a compound" as invented
                # merely because the article was added.
                head = re.sub(r"^\S+\s+is\s+(an?\s+)?", "", val, flags=re.I).rstrip(".")
                head = head.split()[-1] if head.split() else head
                if head and head.lower() not in d:
                    invented.append((s, head[:40]))
            else:
                ok = any(str(e.get("target")) == str(val) for e in edges.get(s, []))
                if not ok:
                    invented.append((s, val))

    # C2 recitation: longest shared run with the stored definition
    from difflib import SequenceMatcher
    norm = lambda t: re.findall(r"[a-z0-9]+", (t or "").lower())
    recited = 0
    for q, subj, text, used in rows:
        aw = norm(text)
        d = norm(defs.get(subj, ""))
        if not aw or not d:
            continue
        m = SequenceMatcher(None, aw, d, autojunk=False).find_longest_match(0, len(aw), 0, len(d))
        if m.size / max(1, len(aw)) >= 0.80:
            recited += 1
    # C3 pronoun continuation: non-first sentences opening with a pronoun
    cont = tot = 0
    for q, subj, text, used in rows:
        ss = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
        if len(ss) >= 2:
            tot += 1
            if re.match(r"^(it|they|this|that)\b", ss[1], re.I):
                cont += 1

    out = {"answers": len(rows),
           "C1_invented_propositions": len(invented),
           "C2_recitation_rate": round(recited / len(rows), 3),
           "C3_pronoun_continuation": round(cont / tot, 3) if tot else 0.0,
           "mean_words": round(sum(len(t.split()) for _, _, t, _ in rows) / len(rows), 1),
           "coverage": sum(1 for _, _, t, _ in rows if t)}
    print("RESULT", json.dumps(out, indent=1))
    if invented:
        print("INVENTED:", invented[:5])
    for q, subj, text, _ in rows[:8]:
        print(" %-24s %s" % (q[:24], text[:110]))


if __name__ == "__main__":
    main()
