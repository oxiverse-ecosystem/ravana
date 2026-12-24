"""Does LEARNED derivational closure lift pool recall from 37% toward the 60% gate?

The measured blocker: 63% of gold items never appear in the extracted candidates, because the transcript
says "went camping" and the gold says "camping trips". Closure means generating the derived forms a
corpus actually uses, without a suffix list: scan the corpus for token pairs that share a prefix and
differ by a short tail (camp -> camping, paint -> painting, swim -> swimming), count the tails, and keep
only those a corpus attests many times. The rule inventory is therefore a frequency table, not a list
someone wrote.

Reported: the induced tail inventory, its top entries, and pool recall with and without closure.
"""
import json
import os
import pickle
import re
import sys
from collections import Counter

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
for p in (ROOT + "/ravana/src", ROOT):
    sys.path.insert(0, p)
os.environ.setdefault("RAVANA_OFFLINE", "1")
os.environ.setdefault("RAVANA_SILENT", "1")

from ravana.chat.noun_class import learn_noun_class, value_phrases  # noqa: E402

TOK = re.compile(r"[a-z]{3,}")


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def gold_items(g):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def learn_tails(paths, max_docs=120_000):
    """Count (tail, stem_final_char) pairs attested when two tokens in one sentence share a prefix."""
    tails = Counter()
    pairs = Counter()
    docs = 0
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                docs += 1
                if docs > max_docs:
                    return tails, pairs
                if path.endswith(".jsonl"):
                    try:
                        line = json.loads(line).get("text") or ""
                    except Exception:
                        continue
                for sent in re.split(r"(?<=[.!?])\s+", line):
                    if len(sent) < 20:
                        continue
                    ts = set(TOK.findall(sent.lower()))
                    if len(ts) < 3:
                        continue
                    for a in ts:
                        for b in ts:
                            if a == b or len(b) <= len(a) or not b.startswith(a):
                                continue
                            tail = b[len(a):]
                            if 1 <= len(tail) <= 4:
                                tails[tail] += 1
                                pairs[(tail, a[-1])] += 1
    return tails, pairs


def main() -> int:
    paths = [ROOT + "/data/corpora/simplewiki.jsonl"]
    tails, pairs = learn_tails(paths, max_docs=60_000)
    print("induced tails (top 15):", tails.most_common(15))
    keep = {t for t, c in tails.items() if c >= 50}
    print(f"tails kept (>=50 attestations): {len(keep)} -> {sorted(keep)}")

    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    nouns = learn_noun_class([r.get("text") or "" for r in recs], 1)
    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}

    def derive(v):
        out = {v}
        words = v.split()
        head = words[-1]
        stems = {head}
        for t in keep:
            if head.endswith(t) and len(head) > len(t) + 2:
                stems.add(head[:-len(t)])
        for st in stems:
            out.add(st)
            for t in keep:
                out.add(st + t)
        if words[:-1]:
            pre = " ".join(words[:-1])
            return {f"{pre} {x}" for x in out} | out
        return out

    tot = base_tot = closed_tot = 0
    for r in base.values():
        items = gold_items(r["gold"])
        if not items:
            continue
        q = r["question"]
        owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
        if not owner:
            continue
        pool = set()
        for rec in recs:
            if rec.get("owner") == owner:
                pool.update(value_phrases(rec.get("text") or "", nouns))
        closed = set(pool)
        for v in pool:
            closed |= derive(v)
        g = [norm(i) for i in items]
        tot += len(items)
        base_tot += sum(1 for i in g if any(i and i in norm(v) for v in pool))
        closed_tot += sum(1 for i in g if any(i and i in norm(v) for v in closed))
    print(f"pool recall | noun runs           : {base_tot}/{tot} ({100 * base_tot / tot:.0f}%)")
    print(f"pool recall | + learned closure    : {closed_tot}/{tot} ({100 * closed_tot / tot:.0f}%)"
          f"   gate 60%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
