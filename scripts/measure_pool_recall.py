"""Gate check: does PREDICATE-PHRASE extraction lift pool recall past 60%? (It does not: 37%.)

The measured blocker (§12): only 18 of 57 gold items (32%) are extractable from the owner's turns when
candidates are runs of noun-class tokens. Golds are frequently predicates — "took up painting", "went
camping with family" — so the noun-run extractor never sees them.

This probe adds a second candidate source and measures pool recall only (no ranking, no engine run):
  * clauses are the unit (the engine already splits on `.;!?,`)
  * a verb is any token in the conversation's induced first-person inventory
  * the patient is the span after the verb, up to the clause end, keeping up to 4 content words

Gate: pool recall >= 60% of 57. If it does not clear, the honest record is that extraction at this corpus
scale cannot reach even half the golds, and generation (not extraction) is the only remaining route.
"""
import json
import os
import pickle
import re
import sys

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (ROOT + "/ravana/src", ROOT, ROOT + "/scripts"):
    sys.path.insert(0, p)
os.environ.setdefault("RAVANA_OFFLINE", "1")
os.environ.setdefault("RAVANA_SILENT", "1")

from ravana.chat.noun_class import learn_noun_class, value_phrases  # noqa: E402

FUNC = set("""a an the this that these those my our his her their some any much many very really so too just
also still even only all both each every not no yes and or but if then than what which who whom when where
why how do does did have has had is are was were am be been being will would could should can may might must
i we you he she it they them its there here with about of to in on at for from by as made got make like
better best good bad big small huge nice great fun able sure glad happy sad tired busy free ready done gone
out up off back away""".split())


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def induced_verbs(texts, min_uses=2):
    counts = {}
    for t in texts:
        for m in re.finditer(
                r"\b(?:i|i'?ve|i'?d|i'?m|we|we'?ve|we'?d)\s+(?:\w+ly\s+)?([a-z][a-z'-]{2,})", t, re.I):
            w = m.group(1).lower()
            if w not in FUNC:
                counts[w] = counts.get(w, 0) + 1
    return {w for w, c in counts.items() if c >= min_uses}


def predicate_phrases(text: str, verbs: set, max_words: int = 4):
    out = []
    for clause in re.split(r"[.;!?,]", text or ""):
        low = clause.lower()
        for vm in re.finditer(r"\b([a-z][a-z'-]{3,})\b", low):
            if vm.group(1) not in verbs:
                continue
            tail = low[vm.end():]
            words = [w for w in re.findall(r"[a-z][a-z'-]*", tail) if w not in FUNC and len(w) > 2]
            if words:
                out.append(" ".join(words[:max_words]))
            break  # first verb in the clause carries its predicate
    return out


def gold_items(g):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def main() -> int:
    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    texts = [r.get("text") or "" for r in recs]
    nouns = learn_noun_class(texts, 1)
    verbs = induced_verbs(texts, 2)
    print(f"learned: nouns={len(nouns)} verbs={len(verbs)}")

    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}

    totals = {"nouns": 0, "preds": 0, "both": 0}
    items_total = 0
    per_q = []
    for r in base.values():
        items = gold_items(r["gold"])
        if not items:
            continue
        q = r["question"]
        owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
        if not owner:
            continue
        mine = [t for t, rec in zip(texts, recs) if rec.get("owner") == owner]
        n_pool = set()
        p_pool = set()
        for t in mine:
            n_pool.update(value_phrases(t, nouns))
            p_pool.update(predicate_phrases(t, verbs))
        g = [norm(i) for i in items]
        ok_n = sum(1 for i in g if any(i in norm(v) for v in n_pool))
        ok_p = sum(1 for i in g if any(i in norm(v) for v in p_pool))
        ok_b = sum(1 for i in g if any(i in norm(v) for v in (n_pool | p_pool)))
        totals["nouns"] += ok_n
        totals["preds"] += ok_p
        totals["both"] += ok_b
        items_total += len(items)
        per_q.append((ok_b, len(items), q[:44]))

    n = max(items_total, 1)
    print(f"pool recall | noun runs only       : {totals['nouns']}/{items_total} "
          f"({100 * totals['nouns'] / n:.0f}%)")
    print(f"pool recall | predicates only      : {totals['preds']}/{items_total} "
          f"({100 * totals['preds'] / n:.0f}%)")
    print(f"pool recall | noun runs + predicates: {totals['both']}/{items_total} "
          f"({100 * totals['both'] / n:.0f}%)   gate 60%")
    for k, m, q in per_q:
        print(f"   {k}/{m}  {q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
