#!/usr/bin/env python3
"""SUPPLEMENTARY census -- does each query subject's own type edge land in the
focused live stores as a trusted conversation is_a edge (with confidence
>= CONGRUENCE_FLOOR)? Pure sqlite+pickle read-only; no engine, no store write,
no worktree write. Points at the WRITE/ADMISSION seam vs the scorer."""
import json
import os
import pickle
import sqlite3
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "scripts"))
import tra_k_items

FLOOR = 0.20
TRUSTED = ("curated", "web_fact", "definition", "conversation")
DATA = os.path.join(PROJ, "scratch", "tra_k_harness", "live_data")


def meta_of(sm):
    if sm is None:
        return {}
    if isinstance(sm, (bytes, bytearray)):
        try:
            return pickle.loads(sm)
        except Exception:
            return {}
    if isinstance(sm, str):
        try:
            return json.loads(sm)
        except Exception:
            return {}
    if isinstance(sm, dict):
        return sm
    return {}


def census_item(item_dir, subj_words, demo_words):
    db = os.path.join(item_dir, "ravana_weights.db")
    if not os.path.exists(db):
        return None
    con = sqlite3.connect("file:" + db + "?mode=ro", uri=True)
    con.text_factory = str
    cur = con.cursor()
    labels = {}
    for i, l in cur.execute("select id,label from concepts"):
        labels[str(i)] = (l or "").strip().lower()
    subj_hits = {s: [] for s in subj_words}   # subject -> list of (target_label, kind, conf)
    demo_hits = {d: [] for d in demo_words}
    for sid, tid, rel, conf, sm in cur.execute(
            "select source_id,target_id,relation_type,confidence,source_metadata "
            "from edges"):
        md = meta_of(sm)
        kind = md.get("edge_kind", "")
        src = md.get("source")
        st = md.get("source_type", "")
        sl = (labels.get(str(sid)), labels.get(str(tid)))
        if kind in TRUSTED and src == "conversation" and st == "user":
            s_lab = sl[0]
            for s in subj_hits:
                if s in (s_lab, sl[1]):
                    subj_hits[s].append((sl[1], kind, float(conf or 0), rel))
            for d in demo_hits:
                if d in (s_lab, sl[1]):
                    demo_hits[d].append((sl[1], kind, float(conf or 0), rel))
    con.close()
    return subj_hits, demo_hits


def main():
    base = tra_k_items.build_items()
    loaded = tra_k_items.load_channel_evidence(base)
    items = tra_k_items.build_items(channel_override=loaded["facts"])
    subj_map = {}
    for it in items:
        near = it["unseen_test_words"]["near"]["subject"].strip().lower()
        far = it["unseen_test_words"]["far"]["subject"].strip().lower()
        subj_map[it["item_id"]] = {"near": near, "far": far}
    demo_map = {}
    for it in items:
        demo_map[it["item_id"]] = [
            w.lower() for w in tra_k_items.channel_demo_objects(it)]

    rows = []
    n_items = 0
    for iid, subs in subj_map.items():
        d = os.path.join(DATA, iid)
        if not os.path.isdir(d):
            continue
        n_items += 1
        res = census_item(d, list(subs.values()), demo_map.get(iid, []))
        if res is None:
            continue
        subj_hits, demo_hits = res
        # Gold type label for each subject (highest-cred admitted fact).
        it = next((i for i in items if i["item_id"] == iid), None)
        for cond in ("near", "far"):
            s = subs[cond]
            gold = None
            if it:
                f = tra_k_items.admitted_subject_fact(
                    it, it["unseen_test_words"][cond]["subject"])
                gold = str(f.get("object", "")).strip().lower() if f else None
            hits = subj_hits.get(s, [])
            h = hits[0] if hits else None
            rows.append({
                "id": iid, "cond": cond, "subject": s, "gold": gold,
                "subject_has_trusted_edge": bool(hits),
                "best_edge": ({"target": h[0], "kind": h[1], "conf": round(h[2], 4),
                               "rel": h[3]} if h else None),
                "gold_edge_above_floor": bool(
                    h and h[0] == gold and h[2] >= FLOOR),
            })
        # DEMO-side: are demo words' edges present?
        dmo = sum(1 for v in demo_hits.values() if v)

    out = {
        "n_items_with_store": n_items,
        "n_subject_probes": len(rows),
        "subjects_with_any_trusted_edge": sum(1 for r in rows
                                              if r["subject_has_trusted_edge"]),
        "subjects_with_gold_edge_above_floor": sum(1 for r in rows
                                                   if r["gold_edge_above_floor"]),
        "rows": rows,
    }
    path = os.path.join(PROJ, "scratch", "trak_subject_edge_census.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, sort_keys=True)

    n = max(1, out["n_subject_probes"])
    print("=" * 70)
    print("TRA-K subject-type edge census (boot-free, read-only)")
    print("=" * 70)
    print("  items with live store      : %d" % out["n_items_with_store"])
    print("  near/far subject probes    : %d" % out["n_subject_probes"])
    print("  subjects w/ ANY trusted conv edge: %d (%.3f)" % (
        out["subjects_with_any_trusted_edge"],
        out["subjects_with_any_trusted_edge"] / n))
    print("  subjects w/ GOLD edge >= floor   : %d (%.3f)" % (
        out["subjects_with_gold_edge_above_floor"],
        out["subjects_with_gold_edge_above_floor"] / n))
    print("wrote", path)


if __name__ == "__main__":
    main()
