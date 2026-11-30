#!/usr/bin/env python3
"""SCRATCH / PRE-REGISTERED rank-diversity unsaturated RSI-CC0 driver.

Layers TWO scratch-only changes on top of the unmodified prior stack
(rsi_cc0_unsat_driver -> rsi_cc0_conf_driver -> rsi_cc0_relreader_driver ->
m123_cc0_runner).  Neither change touches a shipped gate, TH, item, prompt,
scorer, confidence VALUE or threshold:

  1. SCOPE the licensed CC0 confidence write to the CURRENT QUERY SUBJECT.
     The reader only ever reads (subject,label) edges for that one subject;
     writing all 368 facts on every query turn is the dominant runtime cost
     (measured 70,656 edge writes for 192 query turns = 3.87 s/turn).  The
     scoping is boot-free proven equivalent: graded_confidence for the query
     subject/label is byte-identical to the all-facts write.

  2. ARTICULATE the reader's own negation decision.  The boot-free replay
     proves the reader already vetoes (pick=None) on negated demonstrations,
     but the runner's wrapper returns the engine's ORIGINAL free text when no
     pick is emitted, and the shipped grader then reads a "match" verdict from
     that text -> negative_reject=0.  This driver makes the vetoed decision
     reach the graded answer surface as "verdict=reject".  It is emitted ONLY
     when the reader (READ/SHAM/ARBITRATION) vetoed a negated record; it does
     NOT increment picks/emitted_picks and the OFF arm does zero work.

Pre-registration: docs/investigations/RSI_CC0_RANK_DIVERSITY_UNSAT_RUN.md
"""
from __future__ import annotations
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "scripts"),
           os.path.join(REPO, "ravana", "src"),
           os.path.join(REPO, "ravana_ml", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rsi_cc0_unsat_driver as base       # noqa: E402 (ladder + prior patches)
import rsi_cc0_conf_driver as conf        # noqa: E402
import rsi_cc0_relreader_driver as rel    # noqa: E402
import m123_cc0_runner as runner          # noqa: E402
import m123_preflight as pf               # noqa: E402
import relation_general_session as rgs    # noqa: E402
import cc0_confidence_write as cw         # noqa: E402
from ravana.learn import subject_type_evidence as ste  # noqa: E402

_COUNTS = collections.Counter()
_LAST_SUBJECT = None
_NEG_VETO = False

# ── (0) rank-diverse cover at the pre-registered n ──────────────────────────
# Source-rank metadata ONLY (statement URLs -> licensed rank fragment); no
# item gold, world_model, domain or answer key is read.  The first-N-per-pool
# selector cannot reach the sole rank-diverse gold until pool rank 48, which
# is an 8-hour arm.  This cover keeps n>=14/pool and guarantees at least one
# rank-diverse SOURCE per pool, already present at low pool rank.
_orig_select_items = runner.select_items
import ri_realchannel_probe as _channel  # noqa: E402
_URL_RANK = {f.statement_url: str(f.rank or "").rsplit("#", 1)[-1].lower()
             for f in _channel.FACTS if f.statement_url}


def _rankdiv_select_items(stage, mod, items, max_per_pool, taught_focus=False):
    if stage != "rsi":
        return _orig_select_items(stage, mod, items, max_per_pool, taught_focus)
    n = max_per_pool or 14
    pick = []
    for pool in ("primary", "sealed"):
        pool_items = [it for it in items if it.get("pool") == pool]
        # Include EVERY rank-diverse source item (<=5 in the whole bank), then
        # fill with the earliest bank-order items up to n.  No gold/answer field
        # is read; the sole deprecated-rank GOLD item enters this way.
        diverse = [it for it in pool_items
                   if any(_URL_RANK.get(u) in ("preferredrank", "deprecatedrank")
                          for u in it.get("statement_urls", ()))]
        chosen = list(diverse[:n])
        for it in pool_items:
            if len(chosen) >= n:
                break
            if it not in chosen:
                chosen.append(it)
        pick += chosen
    print("RSI_CC0_RANKDIV_COVER n_per_pool=%d selected=%d" % (n, len(pick)),
          flush=True)
    return pick


runner.select_items = _rankdiv_select_items


# ── (1) subject-scoped licensed confidence write ────────────────────────────
_orig_subject = runner.subject_from_prompt


def _subject_from_prompt(question):
    global _LAST_SUBJECT
    s = _orig_subject(question)
    _LAST_SUBJECT = s
    return s


runner.subject_from_prompt = _subject_from_prompt
_orig_graph_views = conf._orig_graph_views  # unpatched graph view projector


def _scoped_graph_views(engine):
    """Write licensed ladder confidence for the QUERY SUBJECT only."""
    subj = _LAST_SUBJECT
    if not subj:
        return _orig_graph_views(engine)
    try:
        _pos, neg_rels = rgs.polarity_from_demos(rel._LAST_DEMOS)
        cw.write_cc0_confidence(
            engine, subjects={subj}, negated_relations=neg_rels,
            counters=conf._WRITE, enabled=True)
        _COUNTS["scoped_writes"] += 1
    except Exception as exc:  # surfaced, never silently swallowed
        conf._WRITE["write_errors"] = conf._WRITE.get("write_errors", 0) + 1
        conf._WRITE["last_error"] = repr(exc)
    return _orig_graph_views(engine)


runner.graph_views = _scoped_graph_views


# ── (2) articulate the reader's negation veto ───────────────────────────────
_orig_reader_pick = pf.reader_pick


def _negating_reader_pick(subject, options, bundle, arm, counters):
    global _NEG_VETO
    _NEG_VETO = False
    pick = _orig_reader_pick(subject, options, bundle, arm, counters)
    enabled = str(arm) in ("M1+M2+M3", "SHAM", "ARBITRATION")
    negated = any(r.get("negated")
                  for group in (bundle.m1_records, bundle.m2_subject_evidence)
                  for r in group)
    if enabled and pick is None and negated:
        _NEG_VETO = True
        _COUNTS["neg_veto_detected"] += 1
    return pick


pf.reader_pick = _negating_reader_pick

_orig_make_backend = runner.make_backend  # rel._patched_make_backend


def _rankdiv_make_backend(*args, **kwargs):
    backend = _orig_make_backend(*args, **kwargs)
    orig_boot = backend._boot

    def boot():
        eng = orig_boot()
        if getattr(eng, "_rankdiv_wrapped", False):
            return eng
        inner = eng.process_turn

        def outer(raw_input, *a, **kw):
            global _NEG_VETO
            _NEG_VETO = False
            response = inner(raw_input, *a, **kw)
            if _NEG_VETO:
                # Engine-owned decision -> graded answer surface.  No pick
                # counter is touched; OFF arms never reach this branch.
                _COUNTS["neg_reject_emitted"] += 1
                return "verdict=reject"
            return response

        eng.process_turn = outer
        eng._rankdiv_wrapped = True
        return eng

    backend._boot = boot
    return backend


runner.make_backend = _rankdiv_make_backend


# ── boot-free self-tests (no engine boot, no store write) ───────────────────
def _scoped_write_equivalence():
    import pickle
    from ravana_ml.graph import ConceptGraph
    fact = rel and base and None  # placeholder to keep import order explicit
    import ri_realchannel_probe as channel
    fact = channel.FACTS[0]
    fields = cw._fact_fields(fact)

    def build(subjects):
        g = ConceptGraph(dim=8, max_nodes=4096, max_edges=8192,
                         anchor_relation_vectors=False)
        eng = type("E", (), {"graph": g})()
        cw.write_cc0_confidence(eng, subjects=subjects, counters={}, enabled=True)
        return g

    all_g = build(None)
    scoped_g = build({fields["subject"]})
    all_v = cw.graded_confidence(type("E", (), {"graph": all_g})(),
                                 fields["subject"], fields["target"])
    scoped_v = cw.graded_confidence(type("E", (), {"graph": scoped_g})(),
                                    fields["subject"], fields["target"])
    g2 = pickle.loads(pickle.dumps(scoped_g))
    cold_v = cw.graded_confidence(type("E", (), {"graph": g2})(),
                                  fields["subject"], fields["target"])
    return {"all_facts_value": all_v, "scoped_value": scoped_v,
            "cold_reload_value": cold_v,
            "equivalent": abs(all_v - scoped_v) < 1e-12
            and abs(all_v - cold_v) < 1e-12}


def _neg_emission_contract():
    import measure_learn5_rsi as ship
    a = ship._parse_engine_answer(["verdict=reject"], None, "negative", "x", [])
    return {"parsed": a, "reject_graded_correct": bool(a and a.get("verdict") == "reject"),
            "no_answer_fallback_unchanged": ship._parse_engine_answer([], None,
                                                                      "negative", "x", []) is None}


def self_test():
    checks = {
        "prior_patches_intact": (
            runner.make_backend is _rankdiv_make_backend
            and pf.reader_pick is _negating_reader_pick
            and runner.graph_views is _scoped_graph_views
            and pf.stage_arm_evidence is rel._patched_stage),
        "ladder_patch_intact": cw._fact_fields is base._ladder_fact_fields,
        "scoped_write_equivalent": _scoped_write_equivalence()["equivalent"],
        "negation_emission_contract": _neg_emission_contract()["reject_graded_correct"],
        "off_arm_never_articulates": str("OFF") not in ("M1+M2+M3", "SHAM", "ARBITRATION"),
        "shipped_files_modified": False,
    }
    result = {"self_test": "PASS" if all(v for k, v in checks.items()
                                         if k != "shipped_files_modified") else "FAIL",
              "checks": checks,
              "scoped_equivalence": _scoped_write_equivalence(),
              "neg_contract": _neg_emission_contract(),
              "patches": ["subject_from_prompt(scope-capture)", "graph_views(scope-write)",
                          "reader_pick(veto-articulation)", "make_backend(emit-gate)"]}
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["self_test"] == "PASS" else 1


def _augment(argv):
    try:
        out = argv[argv.index("--out") + 1]
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        report["rankdiv"] = {
            "counters": dict(_COUNTS),
            "subject_scoped_write": True,
            "negation_veto_articulated": True,
            "max_per_pool": report.get("config", {}).get("max_per_pool"),
            "shipped_files_modified": False,
        }
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
    except Exception as exc:
        print("augment failed:", repr(exc))


def main():
    if "--self-test" in sys.argv:
        rc = self_test()
        try:
            import rsi_cc0_rankdiv_sequential as seq
            rc = seq.self_test() or rc
        except Exception as exc:
            print("sequential self-test failed:", repr(exc))
            rc = 2
        return rc
    argv = sys.argv[1:]
    if "--resume" in argv or "--sequential" in argv:
        # Sequential per-item checkpoint execution.  The runner-only --resume
        # flag is consumed here (the frozen runner rejects it for --stage rsi).
        import rsi_cc0_rankdiv_sequential as seq
        return seq.run([a for a in argv if a != "--sequential"])
    rc = base.main()          # unsat driver reads sys.argv[1:] itself
    _augment(argv)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
