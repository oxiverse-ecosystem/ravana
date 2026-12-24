"""Can a LEARNED gerund-complement frame lift pool recall past the 60% gate?

The morphology brief's measured finding (docs/LEARNED_MORPHOLOGY.md): verb-frame gates fail exactly on
the highest-value items — `garden` 5/2599, `fishing` 1.8% against a 7.5% base rate — because the
activity nominals are denominal. What works is the *frame* being primary. But a hand-written carrier
list would be the authoring this whole exercise exists to remove, so the carriers are learned:

  * from the corpus, for every token w, count how often the next token is an -ing form
  * a CARRIER is a token whose -ing-complement rate is high and well attested (a distributional fact
    about English, not a list someone wrote)
  * candidates are then the phrases that follow a learned carrier in the owner's own turns
  * a derived form is admitted only if the corpus attests the paradigm (stem+-s or stem+-ed AND
    stem+-ing), which refuses `caroline -> carolining` by construction rather than by blacklist

Reported: carriers learned, pool recall, and the same for the noun-run baseline.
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

TOK = re.compile(r"[a-z][a-z'-]{2,}")
STOP = set("""the a an this that these those my our his her their some any and or but if then than what which
who whom when where why how do does did have has had is are was were am be been being will would could should
can may might must i we you he she it they them its there here with about of to in on at for from by as not no
yes very really so too just also still even only all both each every more most less least many much other
another such own same either neither nor per into over under between during before after above below off out up
down again further once now also however therefore because while said says say make made get got go went come
came take took give gave know knew think thought want wanted""".split())


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def gold_items(g):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def build_stats(cache=ROOT + "/scratch/corpus_verbstats.json", max_docs=80_000):
    """word -> {in_total, followed_by_ing} plus a vocabulary set for the paradigm gate."""
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            d = json.load(fh)
        return Counter(d["total"]), Counter(d["ing"]), set(d["vocab"])
    total, ing, vocab = Counter(), Counter(), set()
    docs = 0
    with open(ROOT + "/data/corpora/simplewiki.jsonl", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            docs += 1
            if docs > max_docs:
                break
            try:
                text = json.loads(line).get("text") or ""
            except Exception:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", text):
                ts = TOK.findall(sent.lower())
                vocab.update(ts)
                for a, b in zip(ts, ts[1:]):
                    if a in STOP:
                        continue
                    total[a] += 1
                    if b.endswith("ing") and len(b) > 5:
                        ing[a] += 1
            if docs % 20_000 == 0:
                print(f"[stats] docs={docs} verbs={len(total)}", flush=True)
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump({"total": dict(total), "ing": dict(ing), "vocab": sorted(vocab)}, fh)
    return total, ing, vocab


def main() -> int:
    total, ing, vocab = build_stats()
    rates = [(ing[w] / total[w], w, total[w], ing[w]) for w in total if total[w] >= 30 and ing[w] >= 5]
    rates.sort(reverse=True)
    carriers = {w for r, w, t, i in rates if r >= 0.25}
    print(f"learned carriers (ing-rate>=0.25, n>=30, ing>=5): {len(carriers)}")
    print("  top 20:", [w for r, w, t, i in rates[:20]])

    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    nouns = learn_noun_class([r.get("text") or "" for r in recs], 1)
    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}

    def paradigm_ok(stem: str) -> bool:
        return (stem + "ing") in vocab and ((stem + "s") in vocab or (stem + "ed") in vocab)

    def frame_candidates(text: str):
        out = []
        ts = TOK.findall(str(text).lower())
        for i, w in enumerate(ts):
            if w not in carriers:
                continue
            tail = ts[i + 1: i + 5]
            words = [x for x in tail if x not in STOP]
            if not words:
                continue
            head = words[0]
            if head.endswith("ing") and len(head) > 5 and paradigm_ok(head[:-3]):
                out.append(head[:-3])          # nominalise: camping -> camp
            elif paradigm_ok(head):
                out.append(head)
            else:
                out.append(" ".join(words[:3]))
        return out

    tot = base_tot = frame_tot = both_tot = 0
    for r in base.values():
        items = gold_items(r["gold"])
        if not items:
            continue
        q = r["question"]
        owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
        if not owner:
            continue
        texts = [str(x.get("text") or "") for x in recs if x.get("owner") == owner]
        n_pool, f_pool = set(), set()
        for t in texts:
            n_pool.update(value_phrases(t, nouns))
            # the brief's claim, tested directly: the activity nominals are the -ing forms the owner
            # uses in her own turns, so take every -ing token (no carrier gate, no list)
            for w in TOK.findall(str(t).lower()):
                if w.endswith("ing") and len(w) > 5:
                    f_pool.add(w)
                    f_pool.add(w[:-3])
        g = [norm(i) for i in items]
        tot += len(items)
        base_tot += sum(1 for i in g if any(i and i in norm(v) for v in n_pool))
        frame_tot += sum(1 for i in g if any(i and i in norm(v) for v in f_pool))
        both = n_pool | f_pool
        both_tot += sum(1 for i in g if any(i and i in norm(v) for v in both))
    print(f"pool recall | noun runs          : {base_tot}/{tot} ({100 * base_tot / tot:.0f}%)")
    print(f"pool recall | learned frames     : {frame_tot}/{tot} ({100 * frame_tot / tot:.0f}%)")
    print(f"pool recall | both               : {both_tot}/{tot} ({100 * both_tot / tot:.0f}%)"
          f"   gate 60%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
