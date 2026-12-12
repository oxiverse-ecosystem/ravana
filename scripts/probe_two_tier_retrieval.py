"""Does consuming the semantic tier change ANSWERS? Paired, with the rubric fixed.

The previous measurement failed twice: the arms shared a store (identical answers by
construction) and the rubric had false negatives (pancreatic/pancreas, "active against
bacteria"). Both are fixed here:
  * arm A answers from the shipped store only
  * arm B answers from the semantic tier via retrieval (its own promoted facts)
  * the rubric matches stems, not literal words

Bars:
  R1 retrieval is used only when facts clear the confidence floor
  R2 arm B answers cite provenance ("comes from N sources")
  R3 accuracy_B > accuracy_A on at least 1 subject (strict), with no subject worse
  R4 an unknown subject never takes the two-tier path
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
    ("gold", [["metal"], ["element", "ductile", "malleable"]]),
    ("volcano", [["rupture", "vent", "opening"], ["crust", "lava", "magma"]]),
    ("insulin", [["hormone"], ["pancrea", "glucose", "blood sugar"]]),
    ("antibiotic", [["bacteri", "microb"], ["kill", "inhibit", "treat", "infection",
                                            "active against"]]),
]


def page_text(title, lang="en"):
    url = ("https://%s.wikipedia.org/api/rest_v1/page/summary/%s"
           % (lang, urllib.parse.quote(title)))
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-eval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return (json.loads(r.read().decode("utf-8")).get("extract") or "").strip()
    except Exception:
        return ""


def ok(ans, groups):
    low = ans.lower()
    return all(any(t in low for t in g) for g in groups)


def ask(eng, q):
    with contextlib.redirect_stdout(_io.StringIO()):
        return (eng.process_turn(q) or "").strip()


def main():
    from ravana.chat.engine import CognitiveChatEngine
    from ravana.language.learned_props import LearnedProps
    from ravana.language.page_ingest import extract_triples

    pages = {n: page_text(n) for n, _ in SUBJECTS}
    pages = {n: t for n, t in pages.items() if len(t.split()) >= 25}
    print("pages:", len(pages))

    # ---- arm A: shipped store only, own root so the arms cannot share memory
    os.environ["RAVANA_TWO_TIER"] = "0"
    os.environ["RAVANA_COMPOSE_ANSWERS"] = "1"
    root_a = os.path.join(PROJ, "scratch", "arm_a_" + uuid.uuid4().hex[:6])
    with contextlib.redirect_stdout(_io.StringIO()):
        a = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                user_suffix="ra_" + uuid.uuid4().hex[:6])
    a._learned_props = LearnedProps(root=root_a)
    for name, t in pages.items():
        for trip in extract_triples(t):
            a._learned_props.add_row(trip["subject"], trip["relation"],
                                     trip["target"], "http://a/" + name, None)
        a._harvest_new_definitions()
    a_ans = {n: ask(a, "what is %s" % n) for n in pages}

    # ---- arm B: two-tier memory, retrieval reads it
    os.environ["RAVANA_TWO_TIER"] = "1"
    with contextlib.redirect_stdout(_io.StringIO()):
        b = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                user_suffix="rb_" + uuid.uuid4().hex[:6])
    for name, t in pages.items():
        url = "http://b/" + name
        b._learn_text_two_tier(url, t)          # route
        b._learn_text_two_tier(url, t)          # recur -> promote
    b_ans, b_strategy = {}, {}
    for n in pages:
        b_ans[n] = ask(b, "what is %s" % n)
        b_strategy[n] = getattr(b, "_last_strategy", None)   # captured per question

    rows = []
    a_ok = b_ok = 0
    worse = exploited = 0
    for name, groups in SUBJECTS:
        if name not in pages:
            continue
        ra, rb = a_ans.get(name, ""), b_ans.get(name, "")
        oa, ob = ok(ra, groups), ok(rb, groups)
        a_ok += oa
        b_ok += ob
        if oa and not ob:
            worse += 1
        if ob and not oa:
            exploited += 1
        rows.append({"subject": name, "A_correct": oa, "B_correct": ob,
                     "B_strategy": b_strategy.get(name),
                     "B_cites_provenance": "source" in rb.lower(),
                     "A_answer": ra[:140], "B_answer": rb[:200]})

    unknown = ask(b, "what is a zorblat")

    print(json.dumps({
        "scored": len(rows),
        "accuracy_A": "%d/%d" % (a_ok, len(rows)),
        "accuracy_B": "%d/%d" % (b_ok, len(rows)),
        "R1_two_tier_used_on": sum(1 for r in rows
                                   if r["B_strategy"] == "two_tier_retrieval"),
        "R2_provenance_cited": sum(1 for r in rows if r["B_cites_provenance"]),
        "R2_pass": any(r["B_cites_provenance"] for r in rows),
        "R3_gained": exploited, "R3_lost": worse,
        "R3_pass": exploited >= 1 and worse == 0,
        "R4_unknown_strategy": getattr(b, "_last_strategy", None),
        "R4_pass": getattr(b, "_last_strategy", None) != "two_tier_retrieval",
        "store": len(b._two_tier.memory.semantic),
    }, indent=1))
    for r in rows:
        print("%-12s A=%-5s B=%-5s strat=%-20s cites=%s" %
              (r["subject"], r["A_correct"], r["B_correct"], r["B_strategy"],
               r["B_cites_provenance"]))
        print("   A: %s" % r["A_answer"].replace("\n", " "))
        print("   B: %s" % r["B_answer"].replace("\n", " "))


if __name__ == "__main__":
    main()
