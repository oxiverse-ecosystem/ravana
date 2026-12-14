"""Run the consolidation pass: rebuild data/consolidated_taxonomy.json.

Dry-run by default (prints the stats and the biggest subjects). --apply writes
the view. Safe to run at any time: the view is DERIVED, and the source stores
remain append-only evidence.

Usage (from the repo root):
    uv run python scripts/consolidate.py            # dry run
    uv run python scripts/consolidate.py --apply    # write the view
    uv run python scripts/consolidate.py --apply --show dog,bird,tree
"""
import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the view")
    ap.add_argument("--show", default="", help="comma separated words to inspect")
    ap.add_argument("--graph", action="store_true",
                    help="include the live concept graph (loads the engine)")
    args = ap.parse_args()

    sys.path.insert(0, "ravana/src")
    sys.path.insert(0, "ravana-v2/src")
    sys.path.insert(0, "ravana_ml/src")

    from ravana.language.consolidation import Consolidator, parents_of

    graph = None
    if args.graph:
        from ravana.chat.engine import CognitiveChatEngine
        eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                  user_suffix="_consolidate_cli")
        graph = eng.graph

    c = Consolidator()
    view = c.run(graph=graph, write=args.apply)
    stats = view["stats"]
    print("consolidation stats:")
    for k in ("propositions", "subjects_with_parents", "direct_edges",
              "strong_edges", "inherited_edges", "conflicts"):
        print(f"  {k:22} {stats.get(k)}")
    if args.apply:
        print(f"  written                {c.out_path}")
    else:
        print("  (dry run -- pass --apply to write)")

    if args.show:
        for w in args.show.split(","):
            w = w.strip()
            if w:
                print(f"  {w:16} {parents_of(view, w)[:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
