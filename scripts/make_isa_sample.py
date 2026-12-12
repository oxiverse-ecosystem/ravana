"""Build a stratified 100-row `is_a` sample for labelling.

Why: H1 could not be tested because only 24 of the 408 existing labels are `is_a` (P63).
Every further gate idea on identity relations hits that wall. This draws a sample balanced
across ATTESTED and UNATTESTED targets so the 2x-lift test has power, and writes it in the
same tab-separated shape the existing label tooling reads.

Output: scratch/isa_sample.txt   (index \t subject \t target \t evidence)
        scratch/isa_sample_meta.json  (attested flag per row, for the analysis)
"""
import json
import os
import random
import re
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

TOK = re.compile(r"[a-z][a-z'-]+")


def attested(target, subjects):
    t = (target or "").lower().strip()
    if not t:
        return False
    if t in subjects:
        return True
    toks = TOK.findall(t)
    return bool(toks) and toks[-1] in subjects


def main(n_per_stratum: int = 50):
    rows = []
    for line in open(PROJ + "/data/props_dep.jsonl", encoding="utf-8", errors="ignore"):
        try:
            rows.append(json.loads(line))
        except Exception:
            continue

    subjects = {(e.get("subject") or "").lower().strip() for e in rows}
    isa = [e for e in rows if e.get("relation") == "is_a" and e.get("evidence")]
    att = [e for e in isa if attested(e["target"], subjects)]
    unatt = [e for e in isa if not attested(e["target"], subjects)]

    random.seed(20261212)
    random.shuffle(att)
    random.shuffle(unatt)

    picked = [("attested", e) for e in att[:n_per_stratum]] + \
             [("unattested", e) for e in unatt[:n_per_stratum]]
    random.shuffle(picked)

    meta = []
    out = open(PROJ + "/scratch/isa_sample.txt", "w", encoding="utf-8")
    for i, (stratum, e) in enumerate(picked):
        ev = " ".join((e.get("evidence") or "").split())[:110]
        out.write("%d\t%s\t%s\t%s\t%s\n" % (i, e["subject"], e["target"], stratum, ev))
        meta.append({"i": i, "stratum": stratum, "subject": e["subject"],
                     "target": e["target"]})
    out.close()
    json.dump(meta, open(PROJ + "/scratch/isa_sample_meta.json", "w"), indent=1)

    print(json.dumps({"isa_rows": len(isa), "attested_pool": len(att),
                      "unattested_pool": len(unatt), "sampled": len(picked),
                      "file": "scratch/isa_sample.txt"}, indent=1))

    for m in meta:
        print("%3d %-16s %-38s %s" % (m["i"], m["subject"][:16], m["target"][:38],
                                      m["stratum"]))


if __name__ == "__main__":
    main()
