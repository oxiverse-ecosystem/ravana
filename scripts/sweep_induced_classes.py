"""Sweep induction tightness and report SELECTIVITY-ADJUSTED coverage, not raw coverage.

Raw coverage rewards a class that contains everything (the first induced run reached 88/154 with classes
of 441 values, a 1.4x lift over chance). The honest comparison is lift: how much better than chance the
matched class covers the gold value, given its size.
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
    base = [json.loads(l) for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")]
    vocab = {stem(w) for r in recs for w in norm(r.get("text") or "").split()}
    V = max(len(vocab), 1)

    def run(rows, classes):
        fire = hit = 0
        sizes = []
        for r in rows:
            k, n = ac.match(r["question"], classes)
            if not k:
                continue
            fire += 1
            mem = ac.members(classes, k)
            sizes.append(len(mem))
            gs = {stem(w) for w in norm(r["gold"]).split()}
            if gs & mem:
                hit += 1
        avg = sum(sizes) / max(len(sizes), 1)
        lift = (hit / max(fire, 1)) / max(avg / V, 1e-9)
        return fire, hit, avg, lift

    # the reference: the hand-written table
    tfire = thit = 0
    tsz = []
    for r in base:
        k = match_class(r["question"])
        if not k:
            continue
        tfire += 1
        tsz.append(len(ATTRS[k][1]))
        gs = {stem(w) for w in norm(r["gold"]).split()}
        if gs & {stem(c) for c in ATTRS[k][1]}:
            thit += 1
    tavg = sum(tsz) / max(len(tsz), 1)
    print(f"TABLE      fire {tfire}/154  covered {thit}  avg class {tavg:.0f}  "
          f"lift {(thit / max(tfire, 1)) / max(tavg / V, 1e-9):.1f}x")

    grid = []
    for jac in (0.5, 0.7, 0.85):
        for mo in (1, 2, 3):
            for mvs in (2, 4, 8):
                for cap in (0, 40, 25):
                    grid.append((jac, mo, mvs, cap))
    best = None
    for jac, mo, mvs, cap in grid:
        classes = ac.induce(recs, min_value_support=mvs, min_overlap=mo,
                            jaccard=jac, max_class_size=cap)
        if not classes:
            continue
        fire, hit, avg, lift = run(base, classes)
        row = (lift, fire, hit, avg, len(classes), jac, mo, mvs, cap)
        if best is None or row[0] > best[0]:
            best = row
        if lift >= 5.0:
            print(f"  jac={jac} overlap>={mo} support>={mvs} cap={cap}: classes {len(classes):3d} "
                  f"fire {fire:3d} covered {hit:3d} avg {avg:5.0f} lift {lift:5.1f}x")
    if best:
        lift, fire, hit, avg, ncl, jac, mo, mvs, cap = best
        print(f"BEST       jac={jac} overlap>={mo} support>={mvs} cap={cap}: classes {ncl} "
              f"fire {fire}/154 covered {hit} avg {avg:.0f} lift {lift:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
