"""Multi-source ingest: does class-membership corroboration improve answers?

Preregistered bars (fixed before running):
  C1 >=3 of 6 subjects record a corroborated fact; each match must log the
     equivalence rule and the fact pair that caused it (baseline: 1/6).
  C2 retrieval fires on >=2 subjects (baseline: 0).
  C3 on the paired items, B is no worse than A on every subject and has >=1
     strict gain.
  C4 aggregate B accuracy is >=5/6, the previously measured B baseline.
  The old S1-S4 bars are superseded; no threshold or rubric is changed by this
  slice. Report failures as failures. Keyword scores remain provisional because
  the volcano rubric can credit terms inside a disagreement clause.
"""
import contextlib
import io as _io
import json
import os
import sys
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
    ("democracy", [["government", "governance", "rule"], ["people", "citizens"]]),
    ("photosynthesis", [["plant"], ["light", "energy"]]),
]


def ok(ans, groups):
    low = ans.lower()
    return all(any(t in low for t in g) for g in groups)


def ask(eng, q):
    with contextlib.redirect_stdout(_io.StringIO()):
        return (eng.process_turn(q) or "").strip()


def main():
    from ravana.chat.engine import CognitiveChatEngine
    from ravana.language.learned_props import LearnedProps
    from ravana.language.multi_source import gather
    from ravana.language.page_ingest import extract_triples
    from ravana.language.clause_propositions import status

    extraction_status = status()
    print("clause extractor:", extraction_status)
    if not extraction_status["available"]:
        print("measurement blocked: clause extractor unavailable")
        return

    gathered = {name: gather(name) for name, _ in SUBJECTS}
    gathered = {k: v for k, v in gathered.items() if v}
    print("subjects with >=1 source:", len(gathered),
          {k: len(v) for k, v in gathered.items()})

    # ---------- arm A: shipped path reads every source too (fair comparison) --------
    os.environ["RAVANA_TWO_TIER"] = "0"
    os.environ["RAVANA_COMPOSE_ANSWERS"] = "1"
    with contextlib.redirect_stdout(_io.StringIO()):
        a = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                user_suffix="msa_" + uuid.uuid4().hex[:6])
    a._learned_props = LearnedProps(root=os.path.join(PROJ, "scratch",
                                                      "msa_" + uuid.uuid4().hex[:6]))
    for name, srcs in gathered.items():
        for sid, text in srcs:
            for trip in extract_triples(text):
                a._learned_props.add_row(trip["subject"], trip["relation"],
                                         trip["target"], sid, None)
    a._harvest_new_definitions()
    a_ans = {n: ask(a, "what is %s" % n) for n in gathered}

    # ---------- arm B: multi-source through the two-tier pipeline -------------------
    os.environ["RAVANA_TWO_TIER"] = "1"
    with contextlib.redirect_stdout(_io.StringIO()):
        b = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                user_suffix="msb_" + uuid.uuid4().hex[:6])
    b_strategy, b_ans = {}, {}
    corroborated = 0
    for name, srcs in gathered.items():
        for sid, text in srcs:
            b._learn_text_two_tier(sid + "/" + name, text)
        # one cycle after all sources for this subject
        stats = b._two_tier.consolidate(1)
        fac = [f for f in b._two_tier.memory.semantic.values()
               if f.subject.lower() in (name, "the " + name)]
        if any(f.features.get("cross_source", 0) > 0 for f in fac):
            corroborated += 1
        b_ans[name] = ask(b, "what is %s" % name)
        b_strategy[name] = getattr(b, "_last_strategy", None)

    rows, a_ok, b_ok, gained, lost = [], 0, 0, 0, 0
    for name, groups in SUBJECTS:
        if name not in gathered:
            continue
        ra, rb = a_ans.get(name, ""), b_ans.get(name, "")
        oa, ob = ok(ra, groups), ok(rb, groups)
        a_ok += oa
        b_ok += ob
        gained += (ob and not oa)
        lost += (oa and not ob)
        rows.append({"subject": name, "A": oa, "B": ob,
                     "strategy": b_strategy.get(name),
                     "durable": sum(1 for f in b._two_tier.memory.semantic.values()
                                    if f.subject.lower().startswith(name[:5])),
                     "A_answer": ra[:150], "B_answer": rb[:190]})

    n = len(rows)
    print(json.dumps({
        "subjects": n,
        "C1_corroborated_subjects": corroborated,
        "C1_pass": corroborated >= 3 and n == 6,
        "C2_retrieval_fired": sum(1 for r in rows
                                  if r["strategy"] == "two_tier_retrieval"),
        "C2_pass": sum(1 for r in rows if r["strategy"] == "two_tier_retrieval") >= 2,
        "accuracy_A": "%d/%d" % (a_ok, n), "accuracy_B": "%d/%d" % (b_ok, n),
        "C3_gained": gained, "C3_lost": lost,
        "C3_pass": n == 6 and gained >= 1 and lost == 0,
        "C4_pass": n == 6 and b_ok >= 5,
        "durable_total": len(b._two_tier.memory.semantic),
        "equivalence_matches": b._two_tier.equivalence_log,
    }, indent=1))
    for r in rows:
        print("%-15s A=%-5s B=%-5s strat=%-20s durable=%d"
              % (r["subject"], r["A"], r["B"], r["strategy"], r["durable"]))
        print("   A:", r["A_answer"].replace("\n", " "))
        print("   B:", r["B_answer"].replace("\n", " "))


if __name__ == "__main__":
    main()
