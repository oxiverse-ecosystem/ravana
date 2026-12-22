"""Do induced classes COMPLEMENT the authored table rather than replace it?

PersonaChat adjacency gives classes that are nearly as selective as the table where they fire (17.1x vs
20.3x lift) but they fire on far fewer questions (17 vs 57), because LoCoMo asks `activities` and
`personality traits` while PersonaChat asks `what do you do for fun`. So the useful question is not
"which is better" but "does preferring the induced class when it fires, and falling back to the table,
cover more gold values than the table alone".

Reported: table-only, induced-only, and the union under both a "first that fires" and an "either covers"
rule.
"""
import json
import os
import re
import sys

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (ROOT + "/ravana/src", ROOT, ROOT + "/scripts"):
    sys.path.insert(0, p)
os.environ.setdefault("RAVANA_OFFLINE", "1")
os.environ.setdefault("RAVANA_SILENT", "1")

from ravana.chat import attribute_classes as ac  # noqa: E402
from ravana.chat.participant_recall import ATTRS, match_class, stem  # noqa: E402
from induce_classes_from_dialogue import dialogue_pairs  # noqa: E402


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def main() -> int:
    pairs = dialogue_pairs(ROOT + "/data/corpora/dialogue/personachat.jsonl")
    classes = ac.induce(pairs, min_value_support=2, min_overlap=1, jaccard=0.6,
                        max_class_size=25, values_per_cue=20)
    print(f"pairs={len(pairs)} induced classes={len(classes)}")
    base = [json.loads(l) for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")]
    V = 1082

    rows = []
    for r in base:
        gs = {stem(w) for w in norm(r["gold"]).split()}
        kt = match_class(r["question"])
        t_mem = {stem(c) for c in ATTRS[kt][1]} if kt else set()
        ki, _ = ac.match(r["question"], classes)
        i_mem = ac.members(classes, ki) if ki else set()
        rows.append((bool(kt), bool(t_mem & gs), len(t_mem),
                     bool(ki), bool(i_mem & gs), len(i_mem)))

    def summarise(label, fires, covers, sizes):
        fire = sum(1 for f in fires if f)
        hit = sum(1 for c in covers if c)
        avg = sum(sizes) / max(sum(1 for s in sizes if s), 1) if any(sizes) else 0.0
        lift = (hit / max(fire, 1)) / (avg / V) if avg else 0.0
        print(f"{label:26s} fire {fire:3d}/154  covered {hit:3d}  avg {avg:5.1f}  lift {lift:5.1f}x")

    summarise("table only", [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])
    summarise("induced only", [r[3] for r in rows], [r[4] for r in rows], [r[5] for r in rows])

    # union rule 1: prefer the induced class when it fires, else the table
    f1 = [r[3] or r[0] for r in rows]
    c1 = [(r[4] if r[3] else r[1]) for r in rows]
    s1 = [(r[5] if r[3] else r[2]) for r in rows]
    summarise("prefer induced, else table", f1, c1, s1)

    # union rule 2: covered if EITHER class covers (an upper bound for a fusion rule)
    c2 = [r[1] or r[4] for r in rows]
    s2 = [min(r[2], r[5]) if (r[2] and r[5]) else (r[2] or r[5]) for r in rows]
    summarise("either (fusion upper bound)", [r[0] or r[3] for r in rows], c2, s2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
