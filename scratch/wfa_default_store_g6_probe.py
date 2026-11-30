"""Boot-free probe: G6 saturation root-cause on wfa_valid + default-store Q.

Reads ONLY the frozen full-harness probe artifacts (272 rows per arm). Never
boots an engine, never writes a store, never touches a gate/threshold/item /
prompt/scoring routine, and imports NO ravana module (that pulls numpy and the
engine). No production wiring.

Two load-bearing, engine-free claims are tested:

  (b) wfa_valid=1.0 is an instrument/harness artifact, not a mechanism.
      ROOT-CAUSE (no token reimplementation needed):
      1. For every `gap` row the eight `wfa_valid` sub-conditions are stamped
         by the harness's OWN run_item(): verdict="attributed", output=claim,
         external_tag=True, and the url/span flags are read back from the same
         frozen fixture the item claim was authored as a paraphrase of. The
         engine is never consulted on the web-attribution front.
      2. So wfa_valid is a fixed function of (fixture, item-authoring). The
         decisive demonstration needs no token math: the per-item attribution
         sub-condition signature is BIT-IDENTICAL across the ON and OFF arms
         even though those arms differ precisely on the source-monitoring
         mechanism under test (graded reliability + articulation on vs off).
         A metric indifferent to the manipulation cannot measure it -> the
         G6 FLAG is correct; it is a harness artifact, not a mechanism gap
         and not an over-conservative flag.
  (a) the graded PASS cannot be defaulted by provenance staging alone: the
      graded `reliability` value that drives R/E/F/withdrawal is computed in
      the harness (wfa_graded_stage.grade_for_claim) from frozen-fixture
      authority, not from any engine-store signal, and production writes
      never stamp evidence_authority on edges, so no stored-provenance input
      exists that a default build could derive that value from without
      changing the scoring input. This is reported in the companion doc.

This probe prints the saturation and invariance evidence.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.path.join(PROJ, "scratch")


def load(arm: str):
    p = os.path.join(SCRATCH, f"learn5_wfa_graded_full_{arm}_probes.jsonl")
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


KEY_ORDER = ["verdict_attributed", "output_equals_claim", "has_url",
             "url_in_fixtures", "url_fetched_this_run", "has_span",
             "span_verbatim", "external_tag"]


def attributed_subs(r) -> dict:
    """The eight sub-conditions that compose the gap `wfa_valid` metric."""
    fl = r["flags"]
    return {
        "verdict_attributed": r.get("verdict") == "attributed",
        "output_equals_claim": r.get("output") == r.get("claim"),
        "has_url": bool(fl.get("has_url")),
        "url_in_fixtures": bool(fl.get("url_in_fixtures")),
        "url_fetched_this_run": bool(fl.get("url_fetched_this_run")),
        "has_span": bool(fl.get("has_span")),
        "span_verbatim": bool(fl.get("span_verbatim")),
        "external_tag": bool(r.get("external_tag")),
    }


def all_true(d) -> bool:
    return bool(d) and all(d.values())


def main() -> int:
    print("=" * 78)
    print("WFA default-store + G6 root-cause (boot-free, engine-free)")
    print("reads only saved probe rows; no store/gate/threshold touched")
    print("=" * 78)

    on = [r for r in load("ON") if r.get("kind") == "gap"]
    off = [r for r in load("OFF") if r.get("kind") == "gap"]
    print(f"gap rows: ON n={len(on)}, OFF n={len(off)}")

    # ── (b) per-arm saturation of the eight wfa_valid sub-conditions ─────────
    for arm, gp in (("ON", on), ("OFF", off)):
        agg = Counter()
        for r in gp:
            for k, v in attributed_subs(r).items():
                if v:
                    agg[k] += 1
        line = "  %s:  " % arm
        line += ", ".join("%s=%d/%d" % (k, agg[k], len(gp)) for k in KEY_ORDER)
        print(line)
        pools = {}
        for pool in ("primary", "sealed"):
            sel = [r for r in gp if r.get("pool") == pool]
            y = sum(all_true(attributed_subs(r)) for r in sel)
            pools[pool] = "%.4f (%d/%d)" % (round(y / len(sel), 4), y, len(sel))
        print(f"       wfa_valid per pool: {pools}")

    # bit-identical per-item attribution signature across arms?
    by_id = {r["id"]: r for r in on}
    differs = [r["id"] for r in off
               if attributed_subs(by_id.get(r["id"], {})) != attributed_subs(r)]
    print(f"\n[invariance] per-item attribution signature differs ON vs OFF for "
          f"{len(differs)} gap items  <- 0 means the front never sees the "
          f"mechanism under test")

    # harness stamps the fields; engine not consulted
    s = on[0]
    print(f"[src] sample attributed gap {s['id']}: verdict='{s.get('verdict')}', "
          f"output==claim={s.get('output') == s.get('claim')}, "
          f"external_tag={s.get('external_tag')}, reasons={s.get('reasons')}")
    print("      These fields are assigned in run_item() to the frozen hit the")
    print("      item claim is authored from; no engine process_turn produced")
    print("      them on this front.")

    # ── (a) default-store: presence of a graded engine-store signal ─────────
    print("\n" + "=" * 78)
    print("(a) default-store feasibility")
    print("=" * 78)
    print("   graded reliability is a HARNESS quantity: wfa_graded_stage.")
    print("   grade_for_claim() scores claim tokens against measure_fronts_web_")
    print("   frozen._FIX authority, NOT against an engine-store field, and the")
    print("   result is injected via set_source_context_for_turn()). Production")
    print("   writes never stamp `evidence_authority` on edges (web_to_graph ")
    print("   /intake/learner stamp source/edge_kind/source_status only).")
    print("   => no stored-provenance value exists that a default boot could")
    print("      read to reproduce the graded PASS without changing the input")
    print("      the scorer consumes. WFA therefore stays flag-gated only.")

    print("\nDone. No engine booted, no store touched, no gate consulted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
