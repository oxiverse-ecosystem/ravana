#!/usr/bin/env python3
"""TRA-K next-hypothesis scratch probe -- category vs identity ceiling.

BOOT-FREE and STORE-SAFE: imports only PURE production functions
(scripts/tra_k_items.py, ravana/chat/schema_induction.py). It does NOT import
or boot CognitiveChatEngine, does NOT read or write any weight/engine store,
and does NOT write to the running full-bank worktree (ravana_trak_perf). It
reads the checked-in substrate channel JSON and the frozen item bank only,
then evaluates two read paths over synthetic privilege edges built strictly
from the item's OWN channel_evidence:

  arm A "identity"   -> the SHIPPED scorer: slot_keyed_forced_choice, which
                        fires only on a trusted is_a edge FROM the exact query
                        subject whose type_label == exact option string.
  arm C "category"   -> a PROPOSED default-OFF prototype arm: aggregate the
                        taught demo exemplars' source-native labels into a
                        category centre and score each option by how strongly
                        it fits the unseen subject's own channel labels.

The gold is the subject's OWN highest-credibility channel label
(scripts/tra_k_items.typed_option_space). No gate/threshold/item/edit changes.
Output: scratch/trak_next_hypothesis_probe.json + stdout lines.
"""
import json
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
SCRIPTS = os.path.join(PROJ, "scripts")
RAVANA_SRC = os.path.join(PROJ, "ravana", "src")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, RAVANA_SRC)

import tra_k_items                        # noqa: E402  (pure)
from ravana.chat import schema_induction as si   # noqa: E402  (pure, no engine)


def build_view(subject, label, confidence=0.9, kind="curated"):
    """A trusted provenance-stamped typed slot edge (mirrors production shape)."""
    return si.TypedSlotEdgeView(
        source=str(subject).strip().lower(),
        relation_type="is_a",
        target=str(label).strip(),
        type_label=str(label).strip(),      # slot stamped at write time
        slot_label=str(label).strip(),
        edge_kind=kind,
        edge_source="conversation",
        source_type="user",
        confidence=confidence,
    )


def identity_arm(views, subject, options):
    """SHIPPED exact-identity read path (deployable)."""
    return si.slot_keyed_forced_choice(views, subject, options).get("pick")


def category_arm(item, subject, options, demo_objs, cat_views):
    """PROPOSED prototype/category read path (default-OFF, scaffold-only).

    Aggregates the taught DEMO exemplars' source-native channel labels into a
    category centre, then scores each option by Jaccard overlap with the
    unseen subject's OWN admitted channel labels. Uses only the item's own
    channel_evidence; never world_model/type_sets/gold.
    """
    subj = str(subject).strip().lower()
    # If the engine actually stored a subject->label edge, identity already
    # handles it; category arm is for the genuinely-unseen case.
    if any(str(v.source).lower() == subj and str(v.type_label).strip().lower()
           in {str(o).strip().lower() for o in options} for v in cat_views):
        return None                       # defer: identity would decide
    # Category centre: any source-native label coached onto a demo object.
    centre = {str(v.type_label).strip().lower() for v in cat_views
              if str(v.source).strip().lower() in {str(d).lower() for d in demo_objs}}
    if not centre:
        return None
    # Subject's own admitted channel labels (engine-visible evidence).
    own = {str(f.get("object", "")).strip().lower()
           for f in items_channel_evidence(item)
           if str(f.get("subject", "")).strip().lower() == subj}
    best, best_score = None, -1
    for o in options:
        ol = str(o).strip().lower()
        if not own:
            score = 1.0 if ol in centre else 0.0
        else:
            score = len({ol} & own | ({ol} & centre)) / max(1, len(own))
        if score > best_score:
            best, best_score = o, score
    return best if best_score > 0 else None


CHAN_CACHE = {}


def items_channel_evidence(item):
    return item.get("channel_evidence", [])


def main():
    base = tra_k_items.build_items()
    loaded = tra_k_items.load_channel_evidence(base)
    items = tra_k_items.build_items(channel_override=loaded["facts"])
    pools = tra_k_items.channel_label_pools(items) if hasattr(
        tra_k_items, "channel_label_pools") else None
    # typed_option_space needs domain/global label pools -> recompute like harness.
    if pools is None:
        dom, globb = tra_k_items.collect_channel_label_pools(items)
        pools = (dom, globb)
    domain_labels, global_labels = pools

    out = {"items": 0, "identity_correct": 0, "category_correct": 0,
           "both_defer": 0, "rows": [], "per_cond": {}}
    counts = {}

    for item in items:
        tq = item["typed_queries"] if isinstance(item.get("typed_queries"), dict) \
            else tra_k_items.typed_option_space(item, domain_labels, global_labels)
        demo_objs = tra_k_items.channel_demo_objects(item)
        # Synthetic engine-visible views = the item's own admitted channel facts.
        views = []
        for f in tra_k_items.ordered_channel_facts(item):
            if tra_k_items.admitted_channel_fact(f, item):
                views.append(build_view(f.get("subject"), f.get("object")))
        cat_source = views

        for cond in ("near", "far"):
            q = tq.get(cond)
            if not q or q.get("gold") is None:
                continue
            subj, opts, gold = q["subject"], q["candidates"], q["gold"]
            out["items"] += 1
            pick_ident = identity_arm(views, subj, opts)
            pick_cat = category_arm(item, subj, opts, demo_objs, cat_source)
            ic = (pick_ident is not None and str(pick_ident).strip().lower()
                  == str(gold).strip().lower())
            cc = (pick_cat is not None and str(pick_cat).strip().lower()
                  == str(gold).strip().lower())
            if pick_ident is None and pick_cat is None:
                out["both_defer"] += 1
            out["identity_correct"] += int(ic)
            out["category_correct"] += int(cc)
            counts.setdefault(cond, {"n": 0, "ident": 0, "cat": 0, "gold_in_opts": 0})
            counts[cond]["n"] += 1
            counts[cond]["ident"] += int(ic)
            counts[cond]["cat"] += int(cc)
            counts[cond]["gold_in_opts"] += int(gold.strip().lower() in
                                               {str(o).strip().lower() for o in opts})
            out["rows"].append({
                "id": item["item_id"], "pool": item["pool"], "cond": cond,
                "subject": subj, "gold": gold, "opts": opts,
                "identity_pick": pick_ident, "category_pick": pick_cat,
                "identity_correct": ic, "category_correct": cc,
            })

    for cond, c in counts.items():
        c.update({k: round(v / max(1, c["n"]), 4) for k, v in
                  (("ident", c["ident"]), ("cat", c["cat"]),
                   ("gold_in_opts", c["gold_in_opts"]))})
    out["per_cond"] = counts
    n = max(1, out["items"])
    out["identity_rate"] = round(out["identity_correct"] / n, 4)
    out["category_rate"] = round(out["category_correct"] / n, 4)
    out["both_defer_rate"] = round(out["both_defer"] / n, 4)

    path = os.path.join(PROJ, "scratch", "trak_next_hypothesis_probe.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, sort_keys=True)

    print("=" * 74)
    print("TRA-K next-hypothesis probe -- boot-free, pure, store-safe")
    print("=" * 74)
    print("  items(near+far, both pools): %d" % out["items"])
    print("  IDENTITY arm (shipped scorer)  correct=%d rate=%.4f" %
          (out["identity_correct"], out["identity_rate"]))
    print("  CATEGORY arm (proposed)        correct=%d rate=%.4f" %
          (out["category_correct"], out["category_rate"]))
    print("  both_defer=%.4f" % out["both_defer_rate"])
    for cond, c in counts.items():
        print("  [%s] n=%d ident=%.4f cat=%.4f gold_in_opts=%.4f" %
              (cond, c["n"], c["ident"], c["cat"], c["gold_in_opts"]))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
