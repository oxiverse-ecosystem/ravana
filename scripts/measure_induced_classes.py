"""Do INDUCED attribute classes cover the gold values at least as well as the 224-literal table?

The table (`participant_recall.ATTRS`) is a hardcoded resource; the induced classes
(`attribute_classes.induce`) learn cue->value groupings from the conversation's own question/reply
adjacency. This measures both against the same target: does the class a question matches contain the
gold value? Reported for all 154 questions and for the 78 misses, plus how often each fires at all.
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

from ravana.chat import attribute_classes as ac  # noqa: E402
from ravana.chat.participant_recall import ATTRS, match_class, stem  # noqa: E402


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def main() -> int:
    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    pairs = sum(1 for r in recs if isinstance(r.get("prev_question"), str) and r.get("prev_question"))
    classes = ac.induce(recs)
    print(f"records={len(recs)} with prev_question={pairs} -> induced classes={len(classes)}")
    sizes = sorted((len(v) for _, v in classes.values()), reverse=True)[:10]
    print("  value-set sizes (top 10):", sizes)
    print("  class names:", list(classes)[:12])

    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}

    def score(rows):
        both = tbl_hit = ind_hit = tbl_fire = ind_fire = ind_strong = 0
        for r in rows:
            q, gold = r["question"], norm(r["gold"])
            gs = {stem(w) for w in gold.split()}
            k_tbl = match_class(q)
            k_ind, n_ind = ac.match(q, classes)
            tbl_fire += bool(k_tbl)
            ind_fire += bool(k_ind)
            ind_strong += n_ind >= 2
            if k_tbl:
                mem = {stem(c) for c in ATTRS[k_tbl][1]}
                tbl_hit += bool(gs & mem)
            if k_ind:
                mem = ac.members(classes, k_ind)
                ind_hit += bool(gs & mem)
        return tbl_fire, ind_fire, ind_strong, tbl_hit, ind_hit

    vocab = {stem(w) for r in recs for w in norm(r.get("text") or "").split()}
    V = max(len(vocab), 1)

    def sizes(rows):
        t_sz, i_sz = [], []
        for r in rows:
            kt = match_class(r["question"])
            if kt:
                t_sz.append(len(ATTRS[kt][1]))
            ki, _ = ac.match(r["question"], classes)
            if ki:
                i_sz.append(len(ac.members(classes, ki)))
        return (sum(t_sz) / max(len(t_sz), 1), sum(i_sz) / max(len(i_sz), 1))

    for label, rows in (("all 154", list(base.values())),
                        ("78 misses", [r for r in base.values() if r["exact"] != 1.0])):
        tf, inf, ins, th, ih = score(rows)
        n = len(rows)
        t_avg, i_avg = sizes(rows)
        t_lift = (th / max(tf, 1)) / max(t_avg / V, 1e-9)
        i_lift = (ih / max(inf, 1)) / max(i_avg / V, 1e-9)
        print(f"{label}: fire | table {tf}/{n}  induced {inf}/{n} (strong {ins})")
        print(f"{label}: covered | table {th} (avg class {t_avg:.0f} -> lift {t_lift:.1f}x)"
              f"  induced {ih} (avg class {i_avg:.0f} -> lift {i_lift:.1f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
