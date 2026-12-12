"""Phase 1 of the knowledge recovery plan.

H1: an `is_a` target must be ATTESTED AS A CLASS - it must itself occur as the subject of
some stored relation. `plantae`, `blu`, `bee hummingbird` never do; `element`, `metal` do.

Probe 1a: attested vs unattested `is_a` targets, false-positive lift on a DEV half.
Probe 1b: compose answers for the 60 heaviest subjects with H1 applied.

Bars declared before running:
  P1a  unattested is_a targets must show >= 2x false-positive lift on DEV
       (kill: below 2x, the junk is a span problem -> H2)
  P1b  >= 25 of 60 heaviest subjects compose, and ZERO junk identities
       ("X is a <token that is never a subject>")
  P1c  the mechanism must be label-free: attestation is computed from the store alone
"""
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
sys.path.insert(0, PROJ + "/ravana/src")

TOK = re.compile(r"[a-z][a-z'-]+")


def load_corpus(path=None):
    path = path or (PROJ + "/data/props_dep.jsonl")
    rows = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def load_labels(rows):
    """Join the 408 hand labels onto stored rows, carrying the target."""
    index = defaultdict(list)
    for e in rows:
        index[(e["subject"].lower(), e["relation"])].append(e)
    out = []
    for sample, lab in (("scratch/label_sample.txt", "scratch/labels.json"),
                        ("scratch/label_sample2.txt", "scratch/labels2.json")):
        rr = []
        for line in open(PROJ + "/" + sample, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and sample.endswith("label_sample.txt"):
                rr.append((p[2].strip(), p[1].strip(), p[3].strip()))
            elif len(p) >= 5:
                rr.append((p[3].strip(), p[1].strip(), p[4].strip()))
        labels = json.load(open(PROJ + "/" + lab, encoding="utf-8"))
        for r, y in zip(rr, labels):
            hit = None
            for cand in index.get((r[0].lower(), r[1]), []):
                if cand["target"].lower().startswith(r[2].lower()[:40]):
                    hit = cand
                    break
            if hit:
                out.append({"subject": r[0], "relation": r[1],
                            "target": hit["target"], "label": y})
    return out


def attested_set(rows):
    """Every word-sequence that occurs as a SUBJECT somewhere in the store."""
    subs = set()
    for e in rows:
        s = (e.get("subject") or "").lower().strip()
        if s:
            subs.add(s)
    return subs


def is_attested(target, subs):
    t = (target or "").lower().strip()
    if not t:
        return False
    if t in subs:
        return True
    # the head of a multiword target counts if that head is a known subject
    toks = TOK.findall(t)
    return bool(toks) and toks[-1] in subs


def main():
    rows = load_corpus()
    subs = attested_set(rows)
    labelled = load_labels(rows)

    # ---------------- Probe 1a ------------------------------------------------
    isa = [r for r in labelled if r["relation"] == "is_a"]
    for r in isa:
        r["attested"] = is_attested(r["target"], subs)

    dev = [r for i, r in enumerate(isa) if i % 2 == 0]
    test = [r for i, r in enumerate(isa) if i % 2 == 1]

    def fp(rs):
        return sum(1 for r in rs if not r["label"]) / max(len(rs), 1)

    dev_att = [r for r in dev if r["attested"]]
    dev_unatt = [r for r in dev if not r["attested"]]
    base = fp(dev)
    lift = (fp(dev_unatt) / max(base, 1e-9)) if dev_unatt else None

    # held-out check: does dropping unattested improve precision on TEST?
    test_kept = [r for r in test if r["attested"]]
    test_prec = (sum(r["label"] for r in test_kept) / max(len(test_kept), 1))
    test_recall = (sum(r["label"] for r in test_kept)
                   / max(sum(r["label"] for r in test), 1))

    # ---------------- Probe 1b ------------------------------------------------
    heaviest = [s for s, _ in Counter((e["subject"] or "").lower()
                                      for e in rows).most_common(60)]
    kept_rows = []
    dropped = 0
    for e in rows:
        if e.get("relation") == "is_a" and not is_attested(e.get("target") or "", subs):
            dropped += 1
            continue
        kept_rows.append(e)

    tmp = tempfile.mkdtemp(prefix="h1_")
    os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
    with open(os.path.join(tmp, "data", "props_dep.jsonl"), "w", encoding="utf-8") as fh:
        for e in kept_rows:
            fh.write(json.dumps(e) + "\n")

    os.environ["RAVANA_PROPS_DEP"] = "1"
    from ravana.language.proposition_composer import PropositionComposer
    comp = PropositionComposer(root=tmp)
    answers = {}
    for s in heaviest:
        try:
            a = comp.compose(s, "what is %s" % s)
        except Exception:
            a = None
        if a:
            answers[s] = a

    # a "junk identity" is "X is a Y" where Y is not attested as a subject
    junk = []
    for s, a in answers.items():
        for m in re.finditer(r"\bis an? ([a-z][a-z'\- ]{2,40})\.", a.lower()):
            head = TOK.findall(m.group(1))
            if head and not is_attested(head[-1], subs):
                junk.append((s, a))

    print(json.dumps({
        "P1a": {
            "isa_labelled": len(isa),
            "attested": sum(1 for r in isa if r["attested"]),
            "dev_base_fp": round(base, 3),
            "dev_attested_n": len(dev_att), "dev_attested_fp": round(fp(dev_att), 3) if dev_att else None,
            "dev_unattested_n": len(dev_unatt), "dev_unattested_fp": round(fp(dev_unatt), 3) if dev_unatt else None,
            "dev_lift": round(lift, 2) if lift else None,
            "P1a_pass": bool(lift and lift >= 2.0),
            "TEST_precision_attested_only": round(test_prec, 3),
            "TEST_recall_attested_only": round(test_recall, 3),
        },
        "P1b": {
            "rows_before": len(rows), "rows_after_h1": len(kept_rows), "dropped_is_a": dropped,
            "composed": len(answers), "of": len(heaviest),
            "junk_identities": len(junk),
            "P1b_pass": len(answers) >= 25 and len(junk) == 0,
        },
        "sample_answers": dict(list(answers.items())[:14]),
        "junk_examples": junk[:5],
    }, indent=1))


if __name__ == "__main__":
    main()
