"""Learn gerund-frame carriers from CONVERSATIONAL text and re-measure pool recall.

The pre-registered next test after `docs/PLAN_COMPOSER.md` §5. Carrier learning from Simple English
Wikipedia failed the way the morphology brief warned it would: definitional prose yields `rudyard`,
`giscard`, `radiometric` as "verbs that take an -ing complement". PersonaChat (267 MB of conversational
English, already on disk) is the right register.

Two constraints keep it learned rather than authored:
  * a carrier is a token whose next token is an -ing form at a high rate in THIS corpus, with enough
    support to be more than a coincidence
  * a carrier must also show paradigm evidence of being a verb (carrier+s or carrier+ed attested), which
    is what removes `rudyard` without anyone writing a list of verbs

Reported: the learned carriers, and pool recall from frame candidates versus the noun-run baseline.
"""
from __future__ import annotations

import argparse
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
down again further once now also however therefore because while""".split())


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def gold_items(g: str):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def learn_carriers(corpus: str, cache: str, max_lines: int = 300_000):
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            d = json.load(fh)
        return Counter(d["total"]), Counter(d["ing"]), set(d["vocab"])
    total, ing, vocab = Counter(), Counter(), set()
    n = 0
    with open(corpus, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            n += 1
            if n > max_lines:
                break
            try:
                rec = json.loads(line)
            except Exception:
                continue
            text = str(rec.get("text") or "")
            ts = TOK.findall(text.lower())
            vocab.update(ts)
            for a, b in zip(ts, ts[1:]):
                if a in STOP:
                    continue
                total[a] += 1
                if b.endswith("ing") and len(b) > 5:
                    ing[a] += 1
            if n % 50_000 == 0:
                print(f"[carriers] lines={n} tokens={len(total)}", flush=True)
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump({"total": dict(total), "ing": dict(ing), "vocab": sorted(vocab)}, fh)
    return total, ing, vocab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=ROOT + "/data/corpora/dialogue/personachat.jsonl")
    ap.add_argument("--cache", default=ROOT + "/scratch/dialogue_carriers.json")
    ap.add_argument("--min-rate", type=float, default=0.15)
    ap.add_argument("--min-count", type=int, default=25)
    args = ap.parse_args()

    total, ing, vocab = learn_carriers(args.corpus, args.cache)
    cands = [(ing[w] / total[w], w, total[w], ing[w]) for w in total
             if total[w] >= args.min_count and ing[w] >= 4]
    cands.sort(reverse=True)

    def is_verb(w: str) -> bool:
        return (w + "s") in vocab or (w + "ed") in vocab

    carriers = {w for r, w, t, i in cands if r >= args.min_rate and is_verb(w)}
    print(f"learned carriers (rate>={args.min_rate}, n>={args.min_count}, paradigm-verified): "
          f"{len(carriers)}")
    print("  sample:", sorted(carriers)[:30])
    print("  top by rate:", [(w, round(r, 2)) for r, w, t, i in cands[:12]])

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
            tail = [x for x in ts[i + 1: i + 5] if x not in STOP]
            if not tail:
                continue
            head = tail[0]
            if head.endswith("ing") and len(head) > 5:
                stem = head[:-3]
                out.append(stem if paradigm_ok(stem) else head)
            else:
                out.append(" ".join(tail[:3]))
        return out

    tot = base_tot = frame_tot = both_tot = all_tot = 0
    for r in base.values():
        items = gold_items(r["gold"])
        if not items:
            continue
        q = r["question"]
        owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
        if not owner:
            continue
        texts = [str(x.get("text") or "") for x in recs if x.get("owner") == owner]
        both_texts = [str(x.get("text") or "") for x in recs]
        n_pool, f_pool = set(), set()
        for t in texts:
            n_pool.update(value_phrases(t, nouns))
            f_pool.update(frame_candidates(t))
        # hypothesis: the owner-only restriction (not extraction) is what caps recall
        all_pool = set()
        for t in both_texts:
            all_pool.update(value_phrases(t, nouns))
        g = [norm(i) for i in items]
        tot += len(items)
        base_tot += sum(1 for i in g if any(i and i in norm(v) for v in n_pool))
        frame_tot += sum(1 for i in g if any(i and i in norm(v) for v in f_pool))
        both = n_pool | f_pool
        both_tot += sum(1 for i in g if any(i and i in norm(v) for v in both))
        all_tot += sum(1 for i in g if any(i and i in norm(v) for v in all_pool))
    print(f"pool recall | noun runs        : {base_tot}/{tot} ({100 * base_tot / tot:.0f}%)")
    print(f"pool recall | learned frames   : {frame_tot}/{tot} ({100 * frame_tot / tot:.0f}%)")
    print(f"pool recall | both             : {both_tot}/{tot} ({100 * both_tot / tot:.0f}%)"
          f"   gate 60%")
    print(f"pool recall | ALL speakers     : {all_tot}/{tot} ({100 * all_tot / tot:.0f}%)"
          f"   (attribution hypothesis)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
