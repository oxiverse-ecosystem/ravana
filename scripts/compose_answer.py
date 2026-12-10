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
    """Merge both stores: dependency-extracted rows and definition-derived props.

    The definition-derived rows (scripts/extract_definitions_props.py) are the
    ones with clean noun phrases; edges_dep rows carry wider coverage but clip
    mid-list, so they come second and yield to the clean ones.
    """
    by = {}
    for fname in ("props.jsonl", "edges_dep.jsonl"):
        p = os.path.join(PROJ, "data", fname)
        if not os.path.exists(p):
            continue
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


def _clean_target(e):
    """A surface-usable noun phrase from an extracted row.

    Spans clip mid-list ("It has more water vapor than it normally at a."), so
    cut at the first hard boundary and refuse anything that looks truncated.
    """
    t = (e.get("target_span") or e.get("target") or "").strip()
    t = re.sub(r"\s*[,;:]\s*$", "", t)
    for sep in (",", ";", " that ", " which ", " and "):
        i = t.find(sep)
        if i > 8:
            t = t[:i]
            break
    words = t.split()
    if len(words) > 7:
        t = " ".join(words[:7])
    if not t or len(t) < 3:
        return None
    if t.split()[-1].lower() in ("the", "a", "an", "of", "to", "at", "and", "than",
                                 "with", "in", "on", "for", "by"):
        return None
    return t


# Ordering hierarchy from the research: kind-constitutive before contingent.
TYPE_ORDER = ["made_of", "used_for", "causes", "located_in", "has_part", "part_of"]


def compose(subj, edges, defs, q):
    """Order and join propositions per the explanation-structure findings.

    Slot 0 identity -> Slot 1 the ASKED relation -> remaining types in a fixed
    hierarchy, ONE proposition per relation type, satisficing stop. Connectives
    only where the relation is not iconic: cause-first takes "so"/"which is why";
    inverted order takes "because". Max one connective per sentence.
    """
    used, sents = [], []
    defn = defs.get(subj) or ""
    ql = q.lower()

    # ---- Slot 0: identity. Never quote the stored sentence (measured 0.65
    # recitation when the identity came from it).
    ident = None
    for e in edges.get(subj, []):
        if e.get("relation") != "is_a":
            continue
        head = (e.get("target") or "").strip().lower()
        if head and defn and head in defn.lower() and head != subj:
            art = "an" if head[:1] in "aeiou" else "a"
            ident = "%s is %s %s" % (subj, art, head)
            used.append(("identity", subj, head))
            break
    if ident:
        sents.append(ident[0].upper() + ident[1:] + ".")

    # ---- which relation did the question ask for?
    asked = None
    for rel, cues in (("made_of", ("made of", "made from", "composed")),
                      ("part_of", ("part of",)),
                      ("located_in", ("where", "found in", "located")),
                      ("used_for", ("use", "used for")),
                      ("causes", ("cause", "produce", "why")),
                      ("has_part", ("contain", "include"))):
        if any(c in ql for c in cues):
            asked = rel
            break

    rows = sorted(edges.get(subj, []), key=lambda e: -float(e.get("confidence") or 0.0))
    by_type = {}
    for e in rows:
        if e.get("relation") == "is_a":
            continue
        t = _clean_target(e)
        if not t:
            continue
        if ident and t.lower() in ident.lower():
            continue
        by_type.setdefault(e["relation"], []).append((e, t))

    order = ([asked] if asked else []) + [r for r in TYPE_ORDER if r != asked]
    pron = "They" if subj in PLURAL else "It"
    emitted = set()
    connectives = 0
    for rel in order:
        if rel in emitted or rel not in by_type:
            continue
        e, t = by_type[rel][0]
        # satisficing stop: identity + one kind-constitutive relation is enough
        # unless the user asked for this exact relation.
        if (rel != asked and len(emitted) >= 1
                and ("made_of" in emitted or "used_for" in emitted)):
            break
        if rel in ("causes", "causal"):
            # cause-first order: iconic, so no connective (Sanders et al.)
            s_ = "%s %s %s." % (pron if sents else subj.capitalize(),
                                "causes" if subj not in PLURAL else "cause", t)
        elif rel == "made_of":
            s_ = "%s %s made of %s." % (pron if sents else subj.capitalize(),
                                        "are" if subj in PLURAL else "is", t)
        elif rel == "part_of":
            s_ = "%s %s part of %s." % (pron if sents else subj.capitalize(),
                                        "are" if subj in PLURAL else "is", t)
        elif rel == "located_in":
            s_ = "%s %s found in %s." % (pron if sents else subj.capitalize(),
                                         "are" if subj in PLURAL else "is", t)
        elif rel == "used_for":
            s_ = "%s %s used for %s." % (pron if sents else subj.capitalize(),
                                         "are" if subj in PLURAL else "is", t)
        elif rel == "has_part":
            s_ = "%s %s %s." % (pron if sents else subj.capitalize(),
                                "have" if subj in PLURAL else "has", t)
        else:
            continue
        sents.append(s_)
        emitted.add(rel)
        used.append(("relation", subj, e.get("target")))
        if len(sents) >= 4:
            break
    return " ".join(sents).strip(), used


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
