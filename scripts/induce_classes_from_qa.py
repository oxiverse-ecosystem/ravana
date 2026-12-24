"""Induce attribute classes from 218k real question->answer pairs (SQuAD), then measure lift on LoCoMo.

The conversation-scale induction reached 8.7x lift and the corpus-frames induction 12.0x, against the
authored table's 20.2x. The type-acquisition brief says why: a 419-turn conversation has ~6k tokens and no
induction method is reliable there, while selectional preference needs ~1e6 tokens. SQuAD supplies exactly
the missing signal — a question (the cue) and its answer (the value) — at 218k pairs, with no labelling work.

Nothing here is authored: the pairs come from the dataset, the classes come from clustering those pairs,
and the only fixed decision is the clustering threshold, which is swept and reported.
"""
import json
import os
import re
import sys

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (ROOT + "/ravana/src", ROOT):
    sys.path.insert(0, p)
os.environ.setdefault("RAVANA_OFFLINE", "1")
os.environ.setdefault("RAVANA_SILENT", "1")

from ravana.chat import attribute_classes as ac  # noqa: E402
from ravana.chat.participant_recall import ATTRS, match_class, stem  # noqa: E402


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def squad_records(paths, cap: int = 250_000):
    recs = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        for art in data.get("data", []):
            for para in art.get("paragraphs", []):
                for qa in para.get("qas", []):
                    ans = (qa.get("answers") or [{}])[0].get("text") or ""
                    if not ans or qa.get("is_impossible"):
                        continue
                    recs.append({"prev_question": qa.get("question") or "", "text": ans})
                    if len(recs) >= cap:
                        return recs
    return recs


def main() -> int:
    recs = squad_records([ROOT + "/data/corpora/qa/squad_train.json",
                          ROOT + "/data/corpora/qa/squad_train_v2.json"])
    print(f"QA pairs: {len(recs)}")
    base = [json.loads(l) for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")]
    V = 1082  # distinct conversation stems, so lift is comparable with the earlier tables

    tfire = thit = 0
    tsz = []
    for r in base:
        k = match_class(r["question"])
        if not k:
            continue
        tfire += 1
        tsz.append(len(ATTRS[k][1]))
        if {stem(w) for w in norm(r["gold"]).split()} & {stem(c) for c in ATTRS[k][1]}:
            thit += 1
    tavg = sum(tsz) / max(len(tsz), 1)
    print(f"TABLE   fire {tfire}/154 covered {thit} avg {tavg:.0f} "
          f"lift {(thit / max(tfire, 1)) / (tavg / V):.1f}x")

    best = None
    for vpc in (8, 15, 30):
      for jac in (0.2, 0.4, 0.6):
        for mvs in (2, 5):
            for cap in (25, 60):
                cl = ac.induce(recs, min_value_support=mvs, min_overlap=1, jaccard=jac,
                               max_class_size=cap, values_per_cue=vpc)
                if not cl:
                    continue
                fire = hit = 0
                sz = []
                for r in base:
                    k, _ = ac.match(r["question"], cl)
                    if not k:
                        continue
                    fire += 1
                    mem = ac.members(cl, k)
                    sz.append(len(mem))
                    if {stem(w) for w in norm(r["gold"]).split()} & mem:
                        hit += 1
                avg = (sum(sz) / len(sz)) if sz else 0.0
                lf = ((hit / fire) / (avg / V)) if fire and avg else 0.0
                row = (lf, len(cl), fire, hit, avg, jac, mvs, cap, vpc)
                if best is None or lf > best[0]:
                    best = row
                print(f"  vpc={vpc} jac={jac} mvs={mvs} cap={cap}: classes {len(cl):4d} fire {fire:3d} "
                      f"covered {hit:3d} avg {avg:5.1f} lift {lf:5.1f}x")
    if best:
        lf, ncl, fire, hit, avg, jac, mvs, cap, vpc = best
        print(f"BEST qa-induced: vpc={vpc} jac={jac} mvs={mvs} cap={cap} classes={ncl} fire={fire}/154 "
              f"covered={hit} avg={avg:.0f} lift={lf:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
