"""Does a TYPE vocabulary learned from conversational text fix the candidate pool?

Every candidate source measured so far plateaus at 40% item recall, and the research brief
(docs/BRAIN_COMPOSITION.md) says the missing piece is not extraction but knowing *which* nominal is an
activity — a type judgement. Simple English Wikipedia is the wrong register for that (definitional
prose), but `data/corpora/dialogue/personachat.jsonl` (267 MB of conversational English) is the right
one, and it is already on disk.

Learned here, with no list:
  * an ACTIVITY VOCABULARY: -ing forms that conversational speakers use in a leisure frame
    (`I love going X`, `I enjoy X`, `I like X`, `I go X`, `my hobby is X`)
  * the frame carriers themselves are learned the same way: tokens with a high rate of -ing complement
    in THIS corpus (re-measured here, because the Wikipedia version produced `rudyard`, `giscard`)
Then: filter the owner's candidates by vocabulary membership and measure item recall and pool size.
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
down again further once now also however therefore because while""".split())


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def gold_items(g):
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", g)]
    return [p for p in parts if len(p) >= 2] if len(parts) >= 3 else []


def learn_from_dialogue(cache=ROOT + "/scratch/dialogue_frames.json", max_lines=400_000):
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            d = json.load(fh)
        return set(d["activities"]), Counter(d["carriers"]), set(d["vocab"])
    total, ing = Counter(), Counter()
    activities: Counter = Counter()
    vocab: set = set()
    n = 0
    with open(ROOT + "/data/corpora/dialogue/personachat.jsonl", encoding="utf-8",
              errors="ignore") as fh:
        for line in fh:
            n += 1
            if n > max_lines:
                break
            try:
                rec = json.loads(line)
            except Exception:
                continue
            for utt in [rec.get("text") or ""]:
                low = str(utt).lower()
                ts = TOK.findall(low)
                vocab.update(ts)
                for a, b in zip(ts, ts[1:]):
                    if a in STOP:
                        continue
                    total[a] += 1
                    if b.endswith("ing") and len(b) > 5:
                        ing[a] += 1
                # first-person leisure frames: the -ing nominal that follows is an activity mention
                for m in re.finditer(
                        r"\b(?:i|we)\s+(?:really\s+|also\s+|just\s+)?"
                        r"(?:love|like|enjoy|prefer|go|went|going|adore|spend time|"
                        r"am into|'m into|am good at|'m good at|am interested in|'m interested in)"
                        r"\s+([a-z]{5,}ing)\b", low):
                    activities[m.group(1)] += 1
                for m in re.finditer(r"\bmy hob(?:by|bies) (?:is|are)\s+([a-z][a-z' -]{2,30})", low):
                    activities[m.group(1).strip().split()[-1]] += 1
                # "i like to go hunting" -> hunting is the activity nominal
                for m in re.finditer(r"\bi\s+(?:like|love|enjoy|prefer)\s+to\s+go\s+([a-z]{4,})", low):
                    activities[m.group(1) + "ing"] += 1
                    activities[m.group(1)] += 1
            if n % 100_000 == 0:
                print(f"[dialogue] lines={n} activities={len(activities)}", flush=True)
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump({"activities": sorted(activities), "carriers": dict(ing),
                   "vocab": sorted(vocab)}, fh)
    return set(activities), ing, vocab


def main() -> int:
    activities, ing, vocab = learn_from_dialogue()
    print(f"activity vocabulary from dialogue: {len(activities)} types")
    print("  sample:", sorted(activities)[:25])

    snap = pickle.load(open(ROOT + "/scratch/locomo_snap/replay_snapshot.pkl", "rb"))
    recs = snap["stores"]["index"].records
    nouns = learn_noun_class([r.get("text") or "" for r in recs], 1)
    base = {json.loads(l)["case_id"]: json.loads(l)
            for l in open(ROOT + "/scratch/f0_replay2.jsonl", encoding="utf-8")}

    tot = raw = filt = 0
    sizes = []
    for r in base.values():
        items = gold_items(r["gold"])
        if not items:
            continue
        q = r["question"]
        owner = next((c for c in ("caroline", "melanie") if c in q.lower()), None)
        if not owner:
            continue
        texts = [str(x.get("text") or "") for x in recs if x.get("owner") == owner]
        pool = set()
        for t in texts:
            pool.update(value_phrases(t, nouns))
            for w in TOK.findall(t.lower()):
                if w.endswith("ing"):
                    pool.add(w)
        kept = {v for v in pool if v.split()[-1] in activities or v in activities}
        sizes.append(len(kept))
        g = [norm(i) for i in items]
        tot += len(items)
        raw += sum(1 for i in g if any(i and i in norm(v) for v in pool))
        filt += sum(1 for i in g if any(i and i in norm(v) for v in kept))
    print(f"pool recall | raw candidates      : {raw}/{tot} ({100 * raw / tot:.0f}%)")
    print(f"pool recall | activity-typed pool : {filt}/{tot} ({100 * filt / tot:.0f}%)"
          f"  avg pool size {sum(sizes) / max(len(sizes), 1):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
