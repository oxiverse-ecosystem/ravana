"""Tombstone contaminated rows in the learned proposition store.

The web path is now gated at write time, but rows written before those gates
exist in the store: foreign-language sentences ("les | gneiss | appartiennent
généralement..."), disambiguation navigation ("for | other | uses see Savannah
(disambiguation)"), clause fragments ("wetlands | has_part | unique
characteristics: they are generally..."), and relations the composer cannot
speak.

This pass appends TOMBSTONES (never rewrites evidence): the store is append-only,
and a withdrawn fact must remain traceable to what withdrew it.

    uv run python scripts/purge_contaminated_rows.py            # dry run
    uv run python scripts/purge_contaminated_rows.py --apply
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, "ravana/src")

SPEAKABLE = {
    "is_a", "subclass_of", "instance_of", "kind_of", "type_of",
    "causes", "used_for", "has_part", "part_of", "located_in",
    "made_of", "has_property", "produces", "requires", "eats",
    "lives_in", "border_to", "grows_in", "composed_of", "freezes_at",
}

BAD_LEAD = {"for", "and", "or", "but", "with", "by", "from", "in", "on", "at",
            "to", "as", "if", "when", "while", "les", "des", "der", "la",
            "the", "a", "an"}

BAD_TARGET_LEAD = {"they", "it", "which", "that", "this", "these", "those",
                   "are", "is", "was", "were"}

NOISE = ("disambiguation", "may refer to", "see also", "redirects here")


def is_contaminated(rec: dict) -> str:
    """Return a reason string when the row should be withdrawn, else ""."""
    subj = (rec.get("subject") or "").strip().lower()
    rel = (rec.get("relation") or "").strip().lower()
    tgt = (rec.get("target") or "").strip()
    ev = rec.get("evidence") or ""
    if not subj or not rel or not tgt:
        return "incomplete"
    if any(ord(c) > 127 for c in (subj + tgt + ev)):
        return "non-ascii"
    low = (tgt + " " + ev).lower()
    if any(n in low for n in NOISE):
        return "navigation"
    if rel not in SPEAKABLE:
        return "unspoken-relation"
    if subj.split()[0] in BAD_LEAD and subj.split()[0] != "the":
        return "fragment-subject"
    if tgt.split()[0].lower() in BAD_TARGET_LEAD:
        return "clause-target"
    if any(c in tgt for c in (":", ";", "(", ")", '"')):
        return "clause-target"
    if len(tgt.split()) > 6:
        return "target-too-long"
    if not re.search(r"[a-z]", subj):
        return "subject-not-textual"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--file", default="data/props_learned.jsonl")
    ap.add_argument("--classes",
                    default="non-ascii,navigation,clause-target,fragment-subject",
                    help="comma separated reason classes to withdraw. The default "
                         "set is the one where the row is unambiguously broken. "
                         "'target-too-long' and 'unspoken-relation' are dead "
                         "weight rather than falsehood, so they are opt-in.")
    args = ap.parse_args()

    if not os.path.exists(args.file):
        print(f"no such file: {args.file}")
        return 1

    _WANTED = {c.strip() for c in args.classes.split(",") if c.strip()}
    reasons = {}
    doomed = []
    total = 0
    with open(args.file, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("tombstone") or rec.get("deleted"):
                continue
            total += 1
            why = is_contaminated(rec)
            if why and why in _WANTED:
                reasons[why] = reasons.get(why, 0) + 1
                doomed.append(rec)

    print(f"rows scanned: {total}")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22} {v}")
    print(f"would tombstone: {len(doomed)}")

    if args.apply and doomed:
        with open(args.file, "a", encoding="utf-8") as fh:
            for rec in doomed:
                out = dict(rec)
                out["tombstone"] = True
                out["reason"] = "contaminated"
                fh.write(json.dumps(out) + "\n")
        print(f"appended {len(doomed)} tombstones to {args.file}")
    elif doomed:
        print("(dry run -- pass --apply to write tombstones)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
