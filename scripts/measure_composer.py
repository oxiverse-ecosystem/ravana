"""Measure the composer on the 17 multi-item questions: item coverage, exact, and token F1.

Baseline for comparison is the engine's own answer for the same case in the replay (`f0_replay2.jsonl`),
judged by the same functions, so the comparison is like-for-like and no engine run is needed.
"""
import json
import os
import pickle
import re
import sys

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (ROOT + "/ravana/src", ROOT):
    sys.path.insert(0, p)
os.environ.setdefault("RAVANA_OFFLINE", "1")
os.environ.setdefault("RAVANA_SILENT", "1")

from ravana.chat.composer import SetComposer  # noqa: E402
from ravana.chat.corpus_schema import CorpusSchema  # noqa: E402
from ravana.chat.noun_class import learn_noun_class  # noqa: E402


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def gold_items(g):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return 0.0
    common = {}
    for w in p:
        common[w] = common.get(w, 0) + 1
    hit = 0
    for w in g:
        if common.get(w, 0) > 0:
            common[w] -= 1
            hit += 1
    if hit == 0:
        return 0.0
    prec, rec = hit / len(p), hit / len(g)
    return 2 * prec * rec / (prec + rec)


def main() -> int:
    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}
    schema = CorpusSchema.load(ROOT + "/data/corpus_schema.json")
    import os as _os
    _w = {"schema": float(_os.environ.get("C_W_SCHEMA", 3.0)),
          "recency": float(_os.environ.get("C_W_RECENCY", 0.3)),
          "support": float(_os.environ.get("C_W_SUPPORT", 0.3)),
          "redundancy": float(_os.environ.get("C_W_REDUNDANCY", 0.5))}
    comp = SetComposer(schema, _w)
    nouns = learn_noun_class([r.get("text") or "" for r in recs], 1)

    rows = []
    tot_items = covered = 0
    f1_comp = f1_engine = 0.0
    n = 0
    for r in base.values():
        items = gold_items(r["gold"])
        if not items:
            continue
        q = r["question"]
        owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
        if not owner:
            continue
        texts = [str(x.get("text") or "") for x in recs if x.get("owner") == owner]
        out = comp.compose(q, texts, nouns, k=8)
        blob = norm(out)
        got = sum(1 for i in items if norm(i) and norm(i) in blob)
        tot_items += len(items)
        covered += got
        n += 1
        f1_comp += f1(out, r["gold"])
        f1_engine += f1(r["response"], r["gold"])
        rows.append((got, len(items), f1(out, r["gold"]), f1(r["response"], r["gold"]), q[:44], out[:70]))

    print(f"composer item coverage: {covered}/{tot_items} ({100 * covered / max(tot_items, 1):.0f}%)")
    print(f"token F1  composer {f1_comp / n:.3f}   engine {f1_engine / n:.3f}   (n={n})")
    for got, m, fc, fe, q, out in rows:
        print(f"  {got}/{m}  F1 {fc:.2f} vs {fe:.2f}  {q}\n      -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
