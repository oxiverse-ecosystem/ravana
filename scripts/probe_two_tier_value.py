"""Does the two-tier path make ANSWERS more accurate, or just the store bigger?

Bar design (fixed before running, so the rubric cannot drift to fit the output):

  For each subject the ground truth is two term-groups taken from the source pages.
  An answer counts as CORRECT only if it contains >=1 term from group A **and** >=1
  from group B. One group alone can be matched by a generic sentence, so requiring
  both is the cheap defence against scoring filler as knowledge.

  V1 durability at scale: arm B promotes >=1 fact for >=5 of the subjects.
  V2 accuracy: arm B correct on >=2 MORE subjects than arm A (paired, same pages),
     or >=50% absolute.
  V3 honesty: arm B produces zero pure-deflection answers (hedge strings), because a
     system that says "i'm still forming a view" has not learned the page.

Arm A is the shipped default (page_ingest, one pass). Arm B is RAVANA_TWO_TIER=1 with
each page seen twice, which is what the design requires for durability.
"""
import contextlib
import io as _io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

SUBJECTS = [
    ("gold", [["metal"], ["element", "ductile", "malleable", "Au"]]),
    ("photosynthesis", [["plant"], ["light", "energy"]]),
    ("volcano", [["rupture", "opening", "vent"], ["crust", "lava", "magma"]]),
    ("insulin", [["hormone"], ["pancreas", "glucose", "blood sugar"]]),
    ("democracy", [["government", "governance", "rule"], ["people", "citizens"]]),
    ("antibiotic", [["bacteria", "bacterial", "microbe", "microorganism"],
                    ["kill", "inhibit", "treat", "infection"]]),
]

HEDGES = ["still forming", "not sure", "i don't know", "i do not know",
          "no idea", "can't say", "cannot say", "not enough information",
          "tell me more", "what do you think"]


def page_text(title, lang="en"):
    url = ("https://%s.wikipedia.org/api/rest_v1/page/summary/%s"
           % (lang, urllib.parse.quote(title)))
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-eval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8"))
        return (d.get("extract") or "").strip()
    except Exception:
        return ""


def ask(eng, q):
    with contextlib.redirect_stdout(_io.StringIO()):
        return (eng.process_turn(q) or "").strip()


def correct(ans, groups):
    low = ans.lower()
    a = any(t.lower() in low for t in groups[0])
    b = any(t.lower() in low for t in groups[1])
    return a and b, a, b


def main():
    from ravana.chat.engine import CognitiveChatEngine

    pages = {}
    for name, groups in SUBJECTS:
        t = page_text(name)
        if len(t.split()) < 25:
            t = page_text(name, "simple")
        if len(t.split()) >= 25:
            pages[name] = t
    print("pages fetched:", len(pages), "of", len(SUBJECTS))

    # ---------- arm A: shipped default, one pass ----------
    os.environ["RAVANA_TWO_TIER"] = "0"
    os.environ["RAVANA_COMPOSE_ANSWERS"] = "1"
    with contextlib.redirect_stdout(_io.StringIO()):
        a_eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                    user_suffix="val_a_" + uuid.uuid4().hex[:6])
    from ravana.language.page_ingest import extract_triples
    a_rows = {}
    a_store = a_eng._learned_props if getattr(a_eng, "_learned_props", None) else None
    if a_store is None:
        from ravana.language.learned_props import LearnedProps
        a_store = LearnedProps()
        a_eng._learned_props = a_store
    for name, t in pages.items():
        # arm A = the shipped extractor on the SAME text: no second network round-trip,
        # so the only difference between arms is the pipeline, not the page content
        url = "https://en.wikipedia.org/wiki/" + name
        n_added = 0
        for trip in extract_triples(t):
            if a_store.add_row(trip["subject"], trip["relation"], trip["target"],
                               url, None):
                n_added += 1
        a_rows[name] = ask(a_eng, "what is %s" % name)

    # ---------- arm B: two-tier, each page twice ----------
    os.environ["RAVANA_TWO_TIER"] = "1"
    with contextlib.redirect_stdout(_io.StringIO()):
        b_eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                    user_suffix="val_b_" + uuid.uuid4().hex[:6])
    b_rows = {}
    promoted = {}
    for name, t in pages.items():
        url = "https://en.wikipedia.org/wiki/" + name
        b_eng._learn_text_two_tier(url, t)          # first exposure: routes only
        b_eng._learn_text_two_tier(url, t)          # recurrence: promotes
        promoted[name] = len([f for f in b_eng._two_tier.memory.semantic.values()
                              if f.subject.lower().startswith(name[:5])])
        b_rows[name] = ask(b_eng, "what is %s" % name)

    rows = []
    a_ok = b_ok = 0
    hedges_b = 0
    for name, groups in SUBJECTS:
        if name not in pages:
            continue
        ra, rb = a_rows.get(name, ""), b_rows.get(name, "")
        ca, a1, a2 = correct(ra, groups)
        cb, b1, b2 = correct(rb, groups)
        a_ok += ca
        b_ok += cb
        if any(h in rb.lower() for h in HEDGES):
            hedges_b += 1
        rows.append({"subject": name, "A_correct": ca, "B_correct": cb,
                     "B_promoted_facts": promoted.get(name, 0),
                     "A_answer": ra[:160], "B_answer": rb[:160]})

    n = len(rows)
    print(json.dumps({
        "subjects_scored": n,
        "V1_promoted_subjects": sum(1 for r in rows if r["B_promoted_facts"] > 0),
        "V1_pass": sum(1 for r in rows if r["B_promoted_facts"] > 0) >= 5,
        "accuracy_A": "%d/%d" % (a_ok, n), "accuracy_B": "%d/%d" % (b_ok, n),
        "V2_pass": (b_ok - a_ok >= 2) or (b_ok / max(n, 1) >= 0.5),
        "V3_deflections_B": hedges_b, "V3_pass": hedges_b == 0,
        "store_growth_armB": len(b_eng._two_tier.memory.semantic),
    }, indent=1))
    print("--- per subject ---")
    for r in rows:
        print("%-15s A=%-5s B=%-5s promoted=%-3d" %
              (r["subject"], r["A_correct"], r["B_correct"], r["B_promoted_facts"]))
        print("    A: %s" % r["A_answer"].replace("\n", " "))
        print("    B: %s" % r["B_answer"].replace("\n", " "))


if __name__ == "__main__":
    main()
