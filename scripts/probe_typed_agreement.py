"""P31h: multi-source TYPED agreement — the last hypothesis for web-fact precision.

Exact-string agreement measured 0 pairs (P31c/H3): one source says "inorganic
compound", another says "liquid". But both agree on the HEAD NOUN and the relation
family when they describe the same fact ("material/substance"). So agreement is
computed on (relation family, target head noun), not on the string.

Three independent sources per subject:
  1. the local corpus definition (grounded_descriptions.txt)
  2. en.wikipedia summary
  3. simple.wikipedia summary

Bars:
  F1 >= 6 subjects produce at least one agreed triple (otherwise useless)
  F2 precision >= 0.80 on the agreed triples, scored by hand below
"""
import json
import re
import sys
import urllib.parse
import urllib.request

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")
sys.path.insert(0, PROJ + "/scripts")
from extract_props_dep import relations_for  # noqa: E402

# relation families collapse surface variants onto one meaning
FAMILY = {
    "border_to": "bordered_by", "border": "bordered_by",
    "share_to": "bordered_by", "share": "bordered_by",
    "consist_of": "made_of", "contain": "made_of", "include": "made_of",
    "use": "used_for", "use_for": "used_for", "use_in": "used_for",
    "is_a": "kind_of", "define_as": "kind_of", "know_as": "kind_of",
    "have": "has", "give": "has", "provide": "has",
    "derive_from": "origin", "make": "causes", "involve": "causes",
}
HEAD_STOP = {"of", "the", "a", "an", "their", "its", "and", "or", "to", "in"}


def head_noun(target):
    toks = re.findall(r"[a-z][a-z'-]+", (target or "").lower())
    toks = [t for t in toks if t not in HEAD_STOP]
    return toks[-1] if toks else ""


def typed(rels):
    out = set()
    for rel, tgt in rels:
        fam = FAMILY.get(rel)
        head = head_noun(tgt)
        if fam and head:
            out.add((fam, head))
    return out


def wiki(title, lang):
    url = ("https://%s.wikipedia.org/api/rest_v1/page/summary/%s"
           % (lang, urllib.parse.quote(title)))
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8")).get("extract") or ""
    except Exception:
        return ""


corpus = {}
try:
    for line in open(PROJ + "/data/corpora/grounded_descriptions.txt",
                     encoding="utf-8", errors="ignore"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            corpus[p[0].strip().lower()] = p[1].strip()
except OSError:
    pass

SUBJECTS = ["water", "gravity", "star", "volcano", "antibiotic", "rain",
            "moon", "gold", "insulin", "democracy", "coffee", "muscle"]

subjects_with = 0
all_agreed = []
for s in SUBJECTS:
    srcs = []
    if s in corpus:
        srcs.append(typed(relations_for(s, corpus[s])))
    e = wiki(s, "en")
    if e:
        srcs.append(typed(relations_for(s, e)))
    sp = wiki(s, "simple")
    if sp:
        srcs.append(typed(relations_for(s, sp)))
    if len(srcs) < 2:
        print("=== %-11s skipped (only %d sources)" % (s, len(srcs)))
        continue
    counts = {}
    for st in srcs:
        for k in st:
            counts[k] = counts.get(k, 0) + 1
    agreed = sorted(k for k, n in counts.items() if n >= 2)
    if agreed:
        subjects_with += 1
    all_agreed.extend((s, f, h) for f, h in agreed)
    print("=== %-11s sources=%d agreed=%d" % (s, len(srcs), len(agreed)))
    for f, h in agreed:
        print("      %-12s %s" % (f, h))

print(json.dumps({"F1_subjects_with_agreement": subjects_with,
                  "F1_pass": subjects_with >= 6,
                  "F1_subjects_tried": len(SUBJECTS),
                  "agreed_total": len(all_agreed)}, indent=1))
