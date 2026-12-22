"""Induce attribute classes from the CORPUS (not the conversation), then measure lift on LoCoMo.

The conversation-scale induction reached 9.1x lift against the authored table's 20.3x, and the research
says why: ~6k tokens is too little. The corpus already holds a cue->value matrix — `corpus_schema.pairs`,
built from 367k sentences of Simple English Wikipedia where frames and their enumerated members co-occur —
so the classes are induced from /that/ matrix, with no new corpus pass.

Clustering: two frames are the same class when they share members more often than chance (Jaccard over
their member sets), with a member-support floor and a class-size cap so a class stays a class rather than
becoming "everything".
"""
import json
import os
import re
import sys
from typing import Dict, Set, Tuple

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (ROOT + "/ravana/src", ROOT):
    sys.path.insert(0, p)
os.environ.setdefault("RAVANA_OFFLINE", "1")
os.environ.setdefault("RAVANA_SILENT", "1")

from ravana.chat import attribute_classes as ac  # noqa: E402
from ravana.chat.corpus_schema import CorpusSchema, _fold  # noqa: E402
from ravana.chat.participant_recall import ATTRS, match_class, stem  # noqa: E402


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def induce_from_corpus(sch: CorpusSchema, min_pairs: int = 5, jaccard: float = 0.5,
                       max_class_size: int = 60, top_frames: int = 1200
                       ) -> Dict[str, Tuple[Set[str], Set[str]]]:
    frames = sorted(sch.pairs.items(), key=lambda kv: -sch.frame_count.get(kv[0], 0))[:top_frames]
    fv = {f: {v for v, c in d.items() if c >= min_pairs} for f, d in frames}
    fv = {f: vs for f, vs in fv.items() if 2 <= len(vs) <= 400}
    names = sorted(fv, key=lambda f: -len(fv[f]))
    # inverted index: only frames that SHARE a member are candidate siblings, otherwise this is O(F^2)
    inv: Dict[str, Set[str]] = {}
    for f, vs in fv.items():
        for v in vs:
            inv.setdefault(v, set()).add(f)
    seen: Set[str] = set()
    out: Dict[str, Tuple[Set[str], Set[str]]] = {}
    for f in names:
        if f in seen:
            continue
        group = [f]
        seen.add(f)
        cand: Set[str] = set()
        for v in fv[f]:
            cand |= inv.get(v, set())
        cand.discard(f)
        for g in sorted(cand):
            if g in seen:
                continue
            inter = len(fv[f] & fv[g])
            uni = len(fv[f] | fv[g]) or 1
            if inter / uni >= jaccard:
                group.append(g)
                seen.add(g)
        vals: Set[str] = set()
        for g in group:
            vals |= fv[g]
        if len(vals) > max_class_size or not vals:
            continue
        out[group[0]] = (set(group), vals)
    return out


def main() -> int:
    sch = CorpusSchema.load(ROOT + "/data/corpus_schema.json")
    print(f"corpus schema: {sch.sentences_seen} sentences, {len(sch.pairs)} frames")
    base = [json.loads(l) for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")]
    vocab = {stem(w) for rec in base for w in norm(rec["gold"]).split()}
    V = max(len(vocab), 1)

    def lift(classes, rows, use_fold=False):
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
        return fire, hit, avg, (hit / max(fire, 1)) / max(avg / V, 1e-9)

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
    print(f"TABLE       fire {tfire}/154 covered {thit} avg {tavg:.0f} "
          f"lift {(thit / max(tfire, 1)) / max(tavg / V, 1e-9):.1f}x")

    best = None
    for jac in (0.3, 0.5, 0.7):
        for mp in (3, 5, 10):
            for cap in (25, 60):
                cl = induce_from_corpus(sch, min_pairs=mp, jaccard=jac, max_class_size=cap)
                if not cl:
                    continue
                fire, hit, avg, lf = lift(cl, base)
                row = (lf, len(cl), fire, hit, avg, jac, mp, cap)
                if best is None or lf > best[0]:
                    best = row
                if lf >= 10:
                    print(f"  jac={jac} min_pairs={mp} cap={cap}: classes {len(cl):4d} "
                          f"fire {fire:3d} covered {hit:3d} avg {avg:5.0f} lift {lf:5.1f}x")
    if best:
        lf, ncl, fire, hit, avg, jac, mp, cap = best
        print(f"BEST corpus-induced: jac={jac} min_pairs={mp} cap={cap} classes={ncl} "
              f"fire={fire}/154 covered={hit} avg={avg:.0f} lift={lf:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
