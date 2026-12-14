"""Let RAVANA learn for a while, then measure whether it helped.

Controlled burst: enable the curiosity drive, run background web learning for a
fixed number of minutes, and compare the SAME measurements before and after.

What is measured (all from the store, no model):
    rows / subjects / definitions   store size
    ground                          share of factual answers whose content words
                                    are attested for that subject
    answer                          share of factual questions not abstaining
    novelty                         share of newly stored rows whose subject was
                                    unknown before the burst (real coverage gain)

    uv run python scripts/learn_burst.py --minutes 10
"""
import argparse
import os
import json
import re
import sys
import time

sys.path.insert(0, "ravana-v2/src")
sys.path.insert(0, "ravana/src")
sys.path.insert(0, "ravana_ml/src")

STOP = set("""a an the is are was were of in on at to for with and or that which
who it its this these those from by as into than their they them some any such
very more most i you he she we be been being""".split())
SCAFFOLD = set("""also known as called says say sources source one another disagree
according web search results intentforge uses used has have had both same other
others basically essentially""".split())

FACTS = ["what is water?", "what is a river?", "what is photosynthesis?",
         "what is gravity?", "what is a star?", "what is a tree?",
         "what is music?", "what is electricity?", "what is rain?",
         "what is an ocean?", "what is light?", "what is a plant?"]

ABSTAIN = re.compile(r"(don't know|don't have|outside what i know|not sure|"
                     r"couldn't|can't verify|no idea|didn't come across)", re.I)


def cw(t):
    return {w for w in re.findall(r"[a-z][a-z'\-]+", (t or "").lower())
            if w not in STOP and w not in SCAFFOLD and len(w) > 2}


import os


def store_rows():
    """Rows on DISK, non-retracted. In-memory _learned_props is created lazily,
    so counting it before learning reports 0 and makes the delta meaningless."""
    total = 0
    subj = set()
    for path in ("data/props.jsonl", "data/props_learned.jsonl",
                 "data/props_dep.jsonl"):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if '"retracted": true' in line:
                    continue
                m = re.search(r'"subject":\s*"([^"]*)"', line)
                if m and m.group(1):
                    subj.add(m.group(1).lower())
                    total += 1
    return total, len(subj)


def measure(eng):
    lp = getattr(eng, "_learned_props", None)
    keys = list(getattr(lp, "_keys", ())) if lp else []
    subjects = {k[0] for k in keys}
    defs = getattr(eng, "_definitions", {}) or {}
    answered = grounded = 0
    details = []
    for q in FACTS:
        subj = re.sub(r"^what is (a |an |the )?", "", q.lower()).rstrip("?")
        r = eng.process_turn(q)
        r = r if isinstance(r, str) else str(r)
        if not ABSTAIN.search(r):
            answered += 1
        allowed = cw(defs.get(subj))
        for (s2, _r2, t2) in keys:
            if s2 in (subj, subj + "s"):
                allowed |= cw(t2)
        r2 = re.sub(r"according to a web source,?", " ", r, flags=re.I)
        r2 = re.sub(r"sources disagree[^.]*\.?", " ", r2, flags=re.I)
        w = cw(re.sub(r"^\W*\w+", "", r2))
        good = bool(w and allowed and len(w & allowed) / len(w) >= 0.34)
        grounded += good
        details.append((subj, good, r[:70]))
    disk_rows, disk_subjects = store_rows()
    try:
        nodes = len(eng.graph.nodes)
        edges = len(eng.graph.edges)
    except Exception:
        nodes = edges = 0
    return {
        "nodes": nodes,
        "edges": edges,
        "rows": disk_rows,
        "subjects": disk_subjects,
        "subjects": len(subjects),
        "definitions": len(defs),
        "answer": round(answered / len(FACTS), 2),
        "ground": round(grounded / len(FACTS), 2),
    }, details


def disk_rows() -> int:
    """Rows actually written to the learned store on disk.

    The first version counted `len(eng._learned_props._keys)`, an attribute that
    does not exist until some turn or tool path creates it -- so `lp` was None
    for the whole burst and EVERY topic was scored "no gain" no matter what was
    learned. The store is append-only on disk; count that.
    """
    path = os.path.join("data", "props_learned.jsonl")
    try:
        with open(path, "rb") as fh:
            return sum(1 for _ in fh)
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--suffix", default="_burn")
    ap.add_argument("--topics", type=int, default=3)
    ap.add_argument("--json", default="scratch/learn_burst.json")
    args = ap.parse_args()

    from ravana.chat.engine import CognitiveChatEngine

    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=args.suffix)
    eng._curiosity_drive_enabled = True
    eng._bg_learning_active = True
    # The burst has no background THREAD: deep reads would be queued and never
    # run, so the only text reaching the proposition path was a 270-char snippet
    # ("Osmium - Wikipedia. Only two osmium compounds have..."), which is too
    # short to yield propositions. Read synchronously inside the burst.
    eng._deep_read_offload = False

    before, det_before = measure(eng)
    print(f"BEFORE {before}")
    for d in det_before:
        print(f"   {'ok ' if d[1] else 'MISS'} {d[0]:14} {d[2]}")

    known_before = set()
    lp = getattr(eng, "_learned_props", None)
    if lp is not None:
        known_before = {k[0] for k in getattr(lp, "_keys", ())}

    deadline = time.time() + args.minutes * 60
    tried = learned = failed = 0
    topic_log = []
    new_subjects = set()
    cycle = 0
    while time.time() < deadline:
        cycle += 1
        try:
            topics = eng._auto_select_curiosity_topics(args.topics)
        except Exception as ex:
            print(f"cycle {cycle}: selection failed {ex!r}")
            break
        if not topics:
            print(f"cycle {cycle}: no topics selected; stopping")
            break
        for topic in topics:
            if time.time() >= deadline:
                break
            tried += 1
            try:
                _nb = len(getattr(eng.graph, "nodes", {}) or {})
                n_before = disk_rows()
                _summary, _ = eng.learn_from_web(
                    f"{topic} definition meaning explained", max_results=2)
                n_after = disk_rows()
                _na = len(getattr(eng.graph, "nodes", {}) or {})
                nodes_added = _na - _nb
                added = (n_after - n_before) + max(0, nodes_added)
                if added > 0:
                    learned += 1
                    new_subjects.add(topic)
                else:
                    failed += 1
                # The engine's OWN account of what happened, plus the graph
                # delta: the web path writes concepts, not props rows, so a
                # rows-only counter called every successful fetch "no gain".
                print(f"cycle {cycle}: {topic[:30]:32} nodes+{nodes_added} "
                      f"rows+{n_after - n_before} | {_summary[:54]}")
                topic_log.append({"cycle": cycle, "topic": topic,
                                  "nodes_added": nodes_added,
                                  "rows_added": n_after - n_before,
                                  "summary": _summary})
            except Exception as ex:
                failed += 1
                print(f"cycle {cycle}: {topic[:34]:36} FAILED {ex!r}")
        if cycle % 3 == 0:
            try:
                eng.save()
            except Exception:
                pass

    try:
        eng.save()
    except Exception:
        pass

    after, det_after = measure(eng)
    print(f"\nAFTER  {after}")
    for d in det_after:
        print(f"   {'ok ' if d[1] else 'MISS'} {d[0]:14} {d[2]}")

    lp_keys = list(getattr(lp, "_keys", ())) if lp else []
    fresh_subjects = {k[0] for k in lp_keys} - known_before
    summary = {
        "before": before, "after": after,
        "topics": topic_log,
        "topics_tried": tried, "topics_with_new_rows": learned,
        "topics_no_gain": failed,
        "new_subjects_total": len(fresh_subjects),
        "new_subjects_sample": sorted(fresh_subjects)[:20],
        "ground_delta": round(after["ground"] - before["ground"], 2),
        "answer_delta": round(after["answer"] - before["answer"], 2),
        "rows_delta": after["rows"] - before["rows"],
    }
    print(json.dumps(summary, indent=1))
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"written -> {args.json}")


main()
