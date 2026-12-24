"""Induce attribute classes from CONVERSATIONAL question→reply adjacency (PersonaChat).

SQuAD's answers are factoids, so its induced classes described named entities (6.5x lift). What the
attribute-class task needs is dialogue where someone asks and someone answers about themselves, in the
same register as the target questions. PersonaChat supplies it: 1866 of every 3000 lines are utterances,
each tagged with a dialogue id and a speaker, so a question followed by the partner's reply is a cue→value
observation with no labelling.

Nothing is authored: pairs are adjacency in the corpus, classes are clusters of their value sets, and the
thresholds are swept and reported against the same 20.3x bar as every other induction tried.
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


def dialogue_pairs(path: str, max_lines: int = 1_200_000):
    """Question utterance followed by the partner's reply, in the same dialogue."""
    pairs = []
    prev = None
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if i > max_lines:
                break
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("kind") != "utterance":
                continue
            # NOTE: every line in this file is tagged speaker='persona', so speaker cannot be used to
            # tell the turns apart — adjacency inside a dialogue id is the only usable signal
            cur = (r.get("dialogue"), r.get("speaker"), str(r.get("text") or ""))
            if prev is not None and cur[0] == prev[0]:
                if "?" in prev[2] and len(prev[2]) < 200 and len(cur[2]) < 300:
                    pairs.append({"prev_question": prev[2], "text": cur[2]})
            prev = cur
    return pairs


def main() -> int:
    pairs = dialogue_pairs(ROOT + "/data/corpora/dialogue/personachat.jsonl")
    print(f"dialogue Q->A pairs: {len(pairs)}")
    base = [json.loads(l) for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")]
    V = 1082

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
    for vpc in (8, 20, 40):
        for jac in (0.2, 0.4, 0.6):
            for mvs in (2, 5):
                for cap in (25, 60):
                    cl = ac.induce(pairs, min_value_support=mvs, min_overlap=1, jaccard=jac,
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
                    row = (lf, len(cl), fire, hit, avg, vpc, jac, mvs, cap)
                    if best is None or lf > best[0]:
                        best = row
                    if lf >= 10:
                        print(f"  vpc={vpc} jac={jac} mvs={mvs} cap={cap}: classes {len(cl):4d} "
                              f"fire {fire:3d} covered {hit:3d} avg {avg:5.1f} lift {lf:5.1f}x")
    if best:
        lf, ncl, fire, hit, avg, vpc, jac, mvs, cap = best
        print(f"BEST persona-induced: vpc={vpc} jac={jac} mvs={mvs} cap={cap} classes={ncl} "
              f"fire={fire}/154 covered={hit} avg={avg:.0f} lift={lf:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
