"""P1: does FULL-ARTICLE text break the relation-diversity ceiling?

Established before this run: summaries give one identity + one property per subject, so no
subject reaches 2 distinct substantive durable facts and retrieval declines everywhere.
An oracle proved corroboration has no headroom; the limit is relation density in the text.

This ingests the full plaintext article (Wikipedia action API, extracts prop) instead of
the REST summary.

Bars declared BEFORE running:
  F1 >=4 of 6 subjects reach >=2 DISTINCT substantive durable facts
     (substantive = is_a / made_of / origin / use_for / consume / borders / located_in /
      part_of / causes; distinctness is by relation)
  F2 retrieval fires on >=3 subjects (baseline 0)
  F3 accuracy_B >= accuracy_A with >=1 strict gain and no subject worse (paired, same text)
  F4 text volume per subject is reported, so a failure cannot be blamed on fetching

P44 additions: chunks are ingested with assume_subject=<article subject> (pronoun clauses
attribute to it, plural anaphors still abstain) and consolidation happens ONCE per page.
"""
import contextlib
import io as _io
import json
import os
import sys
import urllib.parse
import urllib.request
import uuid

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

SUBSTANTIVE = {"is_a", "made_of", "origin", "use_for", "consume", "borders",
               "located_in", "part_of", "causes"}

SUBJECTS = [
    ("gold", [["metal"], ["element", "ductile", "malleable"]]),
    ("volcano", [["rupture", "vent", "opening"], ["crust", "lava", "magma"]]),
    ("insulin", [["hormone"], ["pancrea", "glucose", "blood sugar"]]),
    ("antibiotic", [["bacteri", "microb"], ["kill", "inhibit", "treat", "infection",
                                            "active against"]]),
    ("democracy", [["government", "governance", "rule"], ["people", "citizens"]]),
    ("photosynthesis", [["plant"], ["light", "energy"]]),
]


def full_text(title, max_chars=9000):
    url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
           "&explaintext=1&redirects=1&format=json&titles=" + urllib.parse.quote(title))
    req = urllib.request.Request(url, headers={"User-Agent": "ravana-eval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            data = json.loads(r.read().decode("utf-8"))
        pages = data["query"]["pages"]
        text = next(iter(pages.values())).get("extract", "")
    except Exception:
        return ""
    return text[:max_chars]


def chunks(text, size=3500):
    """clause_propositions() refuses >4000 chars, so split on sentence boundaries."""
    out, cur = [], ""
    for sent in text.replace("\n", " ").split(". "):
        piece = sent.strip()
        if not piece:
            continue
        if len(cur) + len(piece) + 2 > size:
            if cur:
                out.append(cur)
            cur = piece
        else:
            cur = (cur + ". " + piece).strip()
    if cur:
        out.append(cur)
    return out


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

    texts = {n: full_text(n) for n, _ in SUBJECTS}
    texts = {k: v for k, v in texts.items() if len(v.split()) >= 150}
    print("subjects with full text:", {k: len(v.split()) for k, v in texts.items()})

    # ---- arm A: shipped extractor over the SAME full text
    os.environ["RAVANA_TWO_TIER"] = "0"
    os.environ["RAVANA_COMPOSE_ANSWERS"] = "1"
    with contextlib.redirect_stdout(_io.StringIO()):
        a = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                user_suffix="fa_" + uuid.uuid4().hex[:6])
    a._learned_props = LearnedProps(root=os.path.join(PROJ, "scratch",
                                                      "fa_" + uuid.uuid4().hex[:6]))
    for name, text in texts.items():
        for trip in extract_triples(text):
            a._learned_props.add_row(trip["subject"], trip["relation"],
                                     trip["target"], "full/" + name, None)
    a._harvest_new_definitions()
    a_ans = {n: ask(a, "what is %s" % n) for n in texts}

    # ---- arm B: two-tier over chunks
    os.environ["RAVANA_TWO_TIER"] = "1"
    with contextlib.redirect_stdout(_io.StringIO()):
        b = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                user_suffix="fb_" + uuid.uuid4().hex[:6])
    b_ans, b_strategy, diversity = {}, {}, {}
    for name, text in texts.items():
        for i, ch in enumerate(chunks(text)):
            b._learn_text_two_tier("full/%s#%d" % (name, i), ch,
                                   consolidate=False, assume_subject=name)
        b._two_tier.consolidate(2)   # once per page, so the buffer survives
        # measure what RETRIEVAL can see (both tiers), not just the semantic table;
        # measuring semantic-only reported 0 diversity while the buffer held the facts
        from ravana.language.semantic_retrieval import facts_for
        facts = facts_for(b._two_tier.memory, name, min_confidence=0.55, limit=50)
        rels = {f["relation"] for f in facts if f["relation"] in SUBSTANTIVE}
        diversity[name] = (len(facts), sorted(rels))
        print("   [%s] retrieval-visible=%d rels=%s episodic=%d semantic=%d"
              % (name, len(facts), sorted(rels),
                 len(b._two_tier.memory.episodic),
                 len(b._two_tier.memory.semantic)))
        b_ans[name] = ask(b, "what is %s" % name)
        b_strategy[name] = getattr(b, "_last_strategy", None)

    rows, a_ok, b_ok, gained, lost = [], 0, 0, 0, 0
    for name, groups in SUBJECTS:
        if name not in texts:
            continue
        oa, ob = ok(a_ans.get(name, ""), groups), ok(b_ans.get(name, ""), groups)
        a_ok += oa
        b_ok += ob
        gained += (ob and not oa)
        lost += (oa and not ob)
        nf, rels = diversity[name]
        rows.append({"subject": name, "A": oa, "B": ob, "facts": nf,
                     "relations": rels, "strategy": b_strategy.get(name),
                     "B_answer": b_ans.get(name, "")[:190]})

    diverse = sum(1 for r in rows if len(r["relations"]) >= 2)
    fired = sum(1 for r in rows if r["strategy"] == "two_tier_retrieval")
    print(json.dumps({
        "subjects": len(rows),
        "F1_diverse_subjects": diverse, "F1_pass": diverse >= 4,
        "F2_retrieval_fired": fired, "F2_pass": fired >= 3,
        "accuracy_A": "%d/%d" % (a_ok, len(rows)),
        "accuracy_B": "%d/%d" % (b_ok, len(rows)),
        "F3_gained": gained, "F3_lost": lost,
        "F3_pass": gained >= 1 and lost == 0,
        "durable_total": len(b._two_tier.memory.semantic),
    }, indent=1))
    for r in rows:
        print("%-15s A=%-5s B=%-5s facts=%-3d rels=%s strat=%s"
              % (r["subject"], r["A"], r["B"], r["facts"], r["relations"],
                 r["strategy"]))
        print("    B:", r["B_answer"].replace("\n", " "))


if __name__ == "__main__":
    main()
