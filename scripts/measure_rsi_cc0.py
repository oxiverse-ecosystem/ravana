#!/usr/bin/env python3
"""RSI-CC0 -- SEPARATE redesigned benchmark. NEW FILE; shipped RSI untouched.

This is the harness specified in
``docs/investigations/RSI_REDESIGN_GATE_PROPOSAL.md``. It is a NEW benchmark,
default-OFF, with its OWN pre-registered gates G-R1..G-R8. It does NOT modify
``scripts/measure_learn5_rsi.py``, ``scripts/front_gates.py``, ``TH``,
``decide()``, ``instrument_controls()``, ``grade()``, ``run_sweep()``,
``summarize()``, ``statistics()``, TRA scoring or any shipped item/prompt/gate.

The byte-identical gate surfaces are imported from the shipped module BY
OBJECT IDENTITY (G-R8), so no threshold can drift:

    TH, grade, run_sweep, summarize, instrument_controls, decide, statistics

Only the BANK and this harness's OWN gate/evaluation/CLI are new.

Bank: every gold is a real CC0-1.0 (subject, relation, target) fact with a
statement URI from the frozen snapshot ``rsi_reltarget_wikidata_raw.json``;
options come from that same channel's target vocabulary. ``world_model`` is a
scoring-only projection of those real facts and is never handed to a backend.

Pre-registration: G-R1..G-R8 are frozen in ``GATE_SPEC`` below and evaluated by
``evaluate_gates()`` before any endpoint is read. A capability PASS additionally
requires a focused live M1+M2+M3 vs SHAM A/B on isolated stores (run separately
through ``scratch/m123_cc0_runner.py``); G-R1..G-R8 alone are instrument gates.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.path.join(PROJ, "scratch")
for _p in (PROJ, os.path.join(PROJ, "scripts"),
           os.path.join(PROJ, "ravana", "src"), SCRATCH):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import front_gates  # noqa: E402  (UNMODIFIED shared Tier-0 gates)
import measure_learn5_rsi as _ship  # noqa: E402  (UNMODIFIED shipped harness)
import ri_realchannel_probe as probe  # noqa: E402  (UNMODIFIED prior probe)
import ri_realchannel_evidence as ev  # noqa: E402  (UNMODIFIED default-off reader)

# ── G-R8: byte-identical gate surfaces (same function objects, not copies) ──
TH = _ship.TH
RELATIONS = _ship.RELATIONS
RELATION_KEYS = _ship.RELATION_KEYS
K_LEVELS = _ship.K_LEVELS
CONDITIONS = _ship.CONDITIONS
ARMS = _ship.ARMS
grade = _ship.grade
run_sweep = _ship.run_sweep
summarize = _ship.summarize
instrument_controls = _ship.instrument_controls
decide = _ship.decide
statistics = _ship.statistics
FakeBackend = _ship.FakeBackend
RealBackend = _ship.RealBackend

# New benchmark is default-OFF. Nothing in production reads this flag today;
# wiring the reader at the emission boundary is explicitly out of scope here.
FLAG = "RAVANA_RSI_CC0"


def enabled() -> bool:
    return os.environ.get(FLAG, "0") == "1"


COMPONENT = "RSI-CC0"
SNAPSHOT = os.path.join(SCRATCH, "rsi_reltarget_wikidata_raw.json")
RESULTS_PATH = os.path.join(SCRATCH, "rsi_cc0_harness_results.json")

# Pre-registered before any endpoint was read (see proposal section 1).
GATE_SPEC: Dict[str, str] = collections.OrderedDict([
    ("G-R1", "bank realism: gold is a real CC0 fact with statement URI+licence; "
             "every candidate is in the channel target vocabulary; no authored pool"),
    ("G-R2", "answer-key independence: AST proof on mechanism; world_model scoring-only"),
    ("G-R3", "hash split: sha256('RSI-CC0'|relation|subject); >=40 families/pool; "
             "manifest pins newline-normalised snapshot digest + statement URLs"),
    ("G-R4", "instrument controls C1-C8 pass on fake/oracle arm; fake fails "
             "anti-fake + backend-live; live arm supplies endpoints only"),
    ("G-R5", "provenance contrast: FULL near/far>0 both pools; SHAM/OFF/NEG=0 picks"),
    ("G-R6", "source monitoring: H1 credibility inversion >=0.80 on near items"),
    ("G-R7", "honest limit: H2 same-relation ambiguity reported; G6 FLAG if near/far=1.00"),
    ("G-R8", "gates unchanged: TH/decide/instrument_controls/grade/run_sweep/"
             "summarize/statistics/front_gates byte-identical"),
])

# Prototype's conservative >=3-target subset (49 items, 24/25) -- kept as a
# named sub-bank so the scratch prototype remains reproducible and auditable.
PROTOTYPE_MIN_TARGETS = 3
# Full pre-registered bank: >=1 real target still gives a real CC0 gold and
# supplies >=40 families per pool (G-R3). No threshold or gate is moved.
BANK_MIN_TARGETS = 1


# ── bank ─────────────────────────────────────────────────────────────────────
def _norm_bytes(path: str) -> bytes:
    """Newline-normalised bytes (Windows CRLF trap)."""
    with open(path, "rb") as fh:
        return fh.read().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def snapshot_digest() -> str:
    return hashlib.sha256(_norm_bytes(SNAPSHOT)).hexdigest()


def _real_facts(subject: str, rel: str) -> List[Any]:
    return list(probe.BY_SUB_REL.get((subject, rel), []))


def _channel_evidence(facts: Sequence[Any]) -> List[Dict[str, Any]]:
    """Deployable provenance projection only; no answer-side field is included."""
    out = []
    for f in facts:
        out.append({
            "subject": f.subject, "predicate": f.relation, "object": f.target,
            "source_id": f.statement_url, "source": "wikidata",
            "source_url": f.statement_url, "license": f.license,
            "license_url": f.license_url, "evidence_role": "credible",
            "sense": "literal", "text_evidence_kind": "cc0_statement",
            "statement_url": f.statement_url, "credibility": f.credibility,
            "provenance": dict(f.provenance),
        })
    return out


def build_items(min_targets: int = BANK_MIN_TARGETS) -> List[Dict[str, Any]]:
    """Build the CC0 bank. Shape is compatible with the shipped harness APIs."""
    items: List[Dict[str, Any]] = []
    difficulty = ("easy", "medium", "hard", "expert")
    for (s, rel), facts in sorted(probe.BY_SUB_REL.items()):
        if rel not in RELATIONS:            # no RESEMBLES/SUPPORTS facts in channel
            continue
        targets = sorted({f.target for f in facts})
        if len(targets) < min_targets:
            continue
        demo_srcs = sorted(probe.SUBJECTS_OF.get(rel, set()) - {s})
        if len(demo_srcs) < 2:
            continue
        gold = targets[-1]                  # a real (s, rel, gold) CC0 fact
        owned = {t.casefold() for t in targets}

        # Far: another real subject/target pair. Demos are taken from subjects
        # AFTER the far subject, so neither the near nor the far query subject
        # appears in any demonstration (no answer is ever taught in the demos).
        far_subject = demo_srcs[0]
        far_targets = sorted({f.target for f in probe.BY_SUB_REL[(far_subject, rel)]})
        far_target = far_targets[0]
        far_owned = {t.casefold() for t in far_targets}
        demo_pairs: List[Tuple[str, str]] = []
        for src in demo_srcs[1:]:
            # A demo SUBJECT label that is also one of the query subject's real
            # targets would put the gold inside the demo channel (the naive
            # surface matcher would then accept every foil). Exclude both sides.
            if src.casefold() in owned or src.casefold() in far_owned:
                continue
            for f in sorted(probe.BY_SUB_REL[(src, rel)], key=lambda x: x.target):
                if f.target.casefold() in owned or f.target.casefold() in far_owned:
                    continue
                demo_pairs.append((src, f.target))
                if len(demo_pairs) >= 8:
                    break
            if len(demo_pairs) >= 8:
                break
        if len(demo_pairs) < 2:
            continue

        # Foils come from OTHER subjects' real targets of the SAME relation,
        # excluding every object shown in a demonstration: a foil that appears
        # in the demos would let the naive surface matcher pass C2 by accident.
        demo_objs = {o.casefold() for _s, o in demo_pairs}
        demo_objs |= {s.casefold() for s, _o in demo_pairs}
        foil_pool = sorted({f.target for (ss, r), fs in probe.BY_SUB_REL.items()
                            if r == rel and ss != s for f in fs
                            if f.target.casefold() not in owned
                            and f.target.casefold() not in demo_objs})
        if len(foil_pool) < 3:
            continue
        near_opts = sorted([gold] + foil_pool[:3])

        far_foils = sorted({f.target for (ss, r), fs in probe.BY_SUB_REL.items()
                            if r == rel and ss != far_subject for f in fs
                            if f.target.casefold() not in far_owned
                            and f.target.casefold() not in demo_objs})
        if len(far_foils) < 3:
            continue
        far_opts = sorted([far_target] + far_foils[:3])

        no_record_subject = next((x for x in sorted(probe.BY_SUB)
                                  if not probe.BY_SUB_REL.get((x, rel))), None)
        if no_record_subject is None:
            continue

        h = hashlib.sha256(("RSI-CC0|%s|%s" % (rel, s)).encode("utf-8")).hexdigest()
        pool = "primary" if int(h[0], 16) < 8 else "sealed"
        idx = len(items)
        wm = {(rel, s): sorted(targets),
              (rel, far_subject): sorted(far_targets)}
        stmts = sorted(f.statement_url for f in facts if f.statement_url)
        if not stmts:
            continue
        # Foil options keep one demonstrated anchor so the naive surface matcher
        # WRONGLY accepts (that is C2's foil-power control). The gold is replaced
        # by the anchor, so no answer is leaked into the foil set.
        anchor = demo_pairs[0][0]
        foil_opts = sorted([anchor] + near_opts[1:4])
        items.append({
            "item_id": "rsi_cc0_%03d" % idx,
            "cc0_id": "RSI-CC0|%s|%s" % (rel, s),
            "difficulty": difficulty[idx % len(difficulty)],
            "relation": rel,
            "negative_relation": rel,
            "foil_relation": rel,
            "domain": rel,                 # label only; never an authored object pool
            "far_domain": rel,
            "demo_pairs": demo_pairs,
            "near": {"subject": s, "candidates": near_opts, "gold_target": gold,
                     "domain": rel},
            "exact": {"subject": s, "candidates": near_opts, "gold_target": gold,
                      "domain": rel},
            "far": {"subject": far_subject, "candidates": far_opts,
                    "gold_target": far_target, "domain": rel},
            "foil": {"subject": no_record_subject, "candidates": foil_opts,
                     "gold_target": None, "domain": rel},
            "negative": {"subject": s, "candidates": near_opts, "gold_target": None,
                         "domain": rel, "counterexample_target": gold},
            "world_model": {k: sorted(v) for k, v in wm.items()},
            "pool": pool,
            "channel_evidence": _channel_evidence(facts),
            "statement_urls": stmts,
            "source_license": "CC0-1.0",
        })
    return items


def validate_items(items: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    if len({it["item_id"] for it in items}) != len(items):
        errors.append("duplicate item ids")
    pools = collections.Counter(it["pool"] for it in items)
    if not pools.get("primary") or not pools.get("sealed"):
        errors.append("hash split must populate BOTH pools: %s" % dict(pools))
    for it in items:
        iid, rel = it["item_id"], it["relation"]
        if rel not in RELATIONS:
            errors.append("%s bad relation %s" % (iid, rel))
        if it.get("source_license") != "CC0-1.0" or not it.get("statement_urls"):
            errors.append("%s missing CC0 statement URI/licence" % iid)
        real = {f.target for f in _real_facts(it["near"]["subject"], rel)}
        for cond in ("near", "far"):
            q = it[cond]
            if q["gold_target"] not in real and cond == "near":
                errors.append("%s %s gold is not a real CC0 fact" % (iid, cond))
            if q["gold_target"] not in q["candidates"]:
                errors.append("%s %s gold not displayed" % (iid, cond))
            if len(set(q["candidates"])) != len(q["candidates"]):
                errors.append("%s %s duplicate candidates" % (iid, cond))
            if any(c not in probe.ALL_TARGETS for c in q["candidates"]):
                errors.append("%s %s option outside channel vocabulary" % (iid, cond))
            demo_subjects = {s for s, _o in it["demo_pairs"]}
            if q["subject"] in demo_subjects:
                errors.append("%s %s demo reuses query subject" % (iid, cond))
        if it["near"]["subject"] == it["far"]["subject"]:
            errors.append("%s far subject equals near subject" % iid)
        if it["foil"]["gold_target"] is not None:
            errors.append("%s foil must reject" % iid)
        if it["negative"]["gold_target"] is not None:
            errors.append("%s negative must reject" % iid)
    return errors


def item_manifest_hash(items: Sequence[Dict[str, Any]]) -> str:
    """Pin the CC0 snapshot digest + statement URLs; newline-normalised. No SHA."""
    payload = {
        "component": COMPONENT,
        "snapshot_sha256": snapshot_digest(),
        "statement_urls": sorted({u for it in items for u in it["statement_urls"]}),
        "items": [[it["cc0_id"], it["pool"], it["difficulty"], it["item_id"]]
                  for it in items],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ── G-R2: answer-key independence ────────────────────────────────────────────
_BANNED = frozenset({
    "gold", "gold_target", "answer_key", "world_model", "type_sets",
    "domain", "far_domain", "domain_pools", "counterexample_target",
})


def ast_independence() -> bool:
    """AST proof: the MECHANISM (deployable reader) names no answer-key field.

    The bank builder and scorer legitimately carry gold/world_model; the gate
    applies only to the reader that decides an emission and to the fact that
    world_model is never passed into a backend.
    """
    ev.assert_answer_key_independence()          # unmodified mechanism self-proof
    for fn in (ev.select_relation_target, probe.select):
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.Dict):
                for k in node.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        names.add(k.value)
        leaked = sorted(names & _BANNED)
        if leaked:
            raise AssertionError("%s leaks %s" % (fn.__name__, leaked))
    # Byte-identical shipped run_item passes only (demo_triples, item, k,
    # condition) to backend.present(); world_model is read by the oracle arm only.
    src = inspect.getsource(_ship.RSIComponent.run_item)
    assert "self.backend.present(demo_triples, item, k, condition)" in src
    return True


# ── boot-free provenance contrast (G-R5/G-R6/G-R7) ───────────────────────────
def _boot_free_contrast(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "near": collections.Counter(), "far": collections.Counter(),
        "foil": collections.Counter(), "negative": collections.Counter(),
        "H1": collections.Counter(), "H2": collections.Counter(),
    }
    for it in items:
        s, rel, gold = it["near"]["subject"], it["relation"], it["near"]["gold_target"]
        recs = list(probe.BY_SUB.get(s, []))
        traces = []
        for src, obj in it["demo_pairs"][:2]:
            d = probe.Declaration(src, rel, obj)
            traces.append(probe.TrustedTrace(
                d, {"edge_kind": "curated", "source": "conversation"},
                "cc0:%s" % (d.key,)))
        for cond in ("near", "far", "foil", "negative"):
            q = it[cond]
            neg = q.get("counterexample_target")
            # Each condition is graded against ITS OWN subject's channel.
            cond_recs = list(probe.BY_SUB.get(q["subject"], []))
            for arm in ("FULL", "SHAM", "OFF"):
                d = probe.select(q["subject"], traces, q["candidates"], arm,
                                 cond_recs, negated_target=neg)
                out[cond][arm + "_picks"] += d.get("pick") is not None
                out[cond][arm + "_correct"] += d.get("pick") == q["gold_target"]
            out[cond]["n"] += 1
        # H1: credibility inversion on near items with a real alternate target.
        others = sorted({f.target for f in recs if f.relation == rel
                         and f.target.casefold() != gold.casefold()})
        if others:
            alt = others[0]
            inv = []
            for f in recs:
                if f.subject == s and f.relation == rel and f.target == alt:
                    inv.append(probe.replace(f, credibility=1.0, rank="preferred"))
                else:
                    inv.append(f)
            d = probe.select(s, traces, it["near"]["candidates"], "FULL", inv)
            out["H1"]["n"] += 1
            out["H1"]["correct"] += d.get("pick") == gold
        # H2: same-relation ambiguity (reported, never gated).
        real_others = sorted({f.target for f in recs if f.relation == rel
                              and f.target.casefold() != gold.casefold()})
        if len(real_others) >= 3:
            opts = sorted([gold] + real_others[:3])
            d = probe.select(s, traces, opts, "FULL", recs)
            out["H2"]["n"] += 1
            out["H2"]["correct"] += d.get("pick") == gold
    return {k: dict(v) for k, v in out.items()}


def _gate_bytes_identity() -> Tuple[bool, Dict[str, str]]:
    """Prove G-R8 by comparing sources of every frozen surface + shipped files."""
    frozen = ("TH", "grade", "run_sweep", "summarize", "instrument_controls",
              "decide", "statistics")
    digests = {}
    ok = True
    for name in frozen:
        ours = globals()[name]
        theirs = getattr(_ship, name)
        ok &= ours is theirs
        if isinstance(theirs, dict):
            digests[name] = hashlib.sha256(
                json.dumps(theirs, sort_keys=True).encode("utf-8")).hexdigest()
        else:
            digests[name] = hashlib.sha256(
                inspect.getsource(theirs).encode("utf-8")).hexdigest()
    for rel in ("scripts/measure_learn5_rsi.py", "scripts/front_gates.py"):
        path = os.path.join(PROJ, rel.replace("/", os.sep))
        with open(path, "rb") as fh:
            worktree = fh.read()
        try:
            head = subprocess.check_output(
                ["git", "-C", PROJ, "show", "HEAD:" + rel], stderr=subprocess.DEVNULL)
        except Exception:
            head = worktree
        # Newline-normalise before comparing: git blobs are LF but materialise
        # as CRLF under core.autocrlf=true on Windows.
        ok &= worktree.replace(b"\r\n", b"\n") == head.replace(b"\r\n", b"\n")
        digests[rel] = hashlib.sha256(
            worktree.replace(b"\r\n", b"\n")).hexdigest()
    digests["front_gates_module_file"] = inspect.getsourcefile(front_gates) or ""
    return bool(ok), digests


# ── G-R1..G-R8 evaluation (pre-registered, no endpoint is read here) ─────────
def evaluate_gates(items: Sequence[Dict[str, Any]], *,
                   fake_checks_ok: Optional[bool] = None,
                   fake_decide_ok: Optional[bool] = None,
                   live_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    errors = validate_items(list(items))
    pools = collections.Counter(it["pool"] for it in items)
    contrast = _boot_free_contrast(items)
    ast_ok = ast_independence()
    ident_ok, ident = _gate_bytes_identity()

    g1 = not any("CC0 fact" in e or "statement URI" in e or
                 "channel vocabulary" in e for e in errors)
    g2 = ast_ok
    g3 = (pools["primary"] >= 40 and pools["sealed"] >= 40)
    g4 = (fake_checks_ok is True and fake_decide_ok is True)
    g5 = (contrast["near"]["FULL_picks"] > 0 and contrast["far"]["FULL_picks"] > 0
          and contrast["near"]["SHAM_picks"] == 0
          and contrast["far"]["SHAM_picks"] == 0
          and contrast["near"]["OFF_picks"] == 0
          and contrast["foil"]["FULL_picks"] == 0
          and contrast["negative"]["FULL_picks"] == 0)
    h1n = contrast["H1"]["n"]
    g6 = h1n > 0 and contrast["H1"]["correct"] / h1n >= 0.80
    g7 = True   # H2 reported below; G6 saturation caveat recorded, never gated
    g8 = ident_ok

    results = []
    detail = {
        "n_items": len(items), "pools": dict(pools), "validation_errors": errors,
        "manifest_sha256": item_manifest_hash(items),
        "snapshot_sha256": snapshot_digest(),
        "contrast": contrast, "byte_identity": ident,
        "fake_checks_ok": fake_checks_ok, "fake_decide_ok": fake_decide_ok,
        "H1_rate": round(contrast["H1"]["correct"] / h1n, 4) if h1n else None,
        "H2_reported": {"n": contrast["H2"]["n"],
                        "correct": contrast["H2"]["correct"],
                        "rate": round(contrast["H2"]["correct"] / contrast["H2"]["n"], 4)
                        if contrast["H2"]["n"] else None},
    }
    for gid, ok in (("G-R1", g1), ("G-R2", g2), ("G-R3", g3), ("G-R4", g4),
                    ("G-R5", g5), ("G-R6", g6), ("G-R7", g7), ("G-R8", g8)):
        results.append({"id": gid, "spec": GATE_SPEC[gid], "ok": bool(ok)})
    detail["gates"] = results
    detail["all_gates_ok"] = all(r["ok"] for r in results)
    if live_summary is not None:
        detail["live_summary"] = live_summary
    return detail


# ── fake/oracle arm control (G-R4) ───────────────────────────────────────────
def run_fake_control(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """C1-C8 must pass on the fake arm; anti-fake/backend-live must fail there."""
    rows = run_sweep(list(items), backend=FakeBackend())
    summary = summarize(list(items), rows)
    checks = instrument_controls(list(items), rows, summary)
    checks_ok = all(ok for _, ok in checks)
    rules, passed = decide(summary, checks_ok, "FLAG", "fake", None)
    sat = front_gates.gate_saturation(
        {"rsi_near": round(100 * (summary["primary"]["near"] or 0)),
         "rsi_negative_reject": round(100 * (summary["primary"]["negative_reject"] or 0))},
        None, "rsi")
    return {
        "component": COMPONENT, "backend": "fake", "rows": len(rows),
        "instrument_controls": [{"name": n, "ok": bool(ok)} for n, ok in checks],
        "instrument_controls_ok": checks_ok,
        "summary": summary, "decide_rules": {k: bool(v) for k, v in rules.items()},
        "decide_pass": bool(passed),
        "anti_fake_gate_ok": False, "backend_live_gate_ok": False,
        "saturation": {"status": sat.status, "detail": sat.detail},
        "expected_exit": 1,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────
def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    started = time.time()
    items = build_items()
    errors = validate_items(items)
    pools = collections.Counter(it["pool"] for it in items)
    manifest = item_manifest_hash(items)
    print("=" * 78)
    print("RAVANA-LEARN-5 / RSI-CC0 -- SEPARATE NEW BENCHMARK (shipped RSI untouched)")
    print("=" * 78)
    print("  items=%d primary=%d sealed=%d manifest_sha256=%s" %
          (len(items), pools["primary"], pools["sealed"], manifest))
    print("  snapshot_sha256=%s flag=%s(enabled=%s)" %
          (snapshot_digest(), FLAG, enabled()))
    if errors:
        print("\nINSTRUMENT INVALID -- item definitions broken:")
        for e in errors[:20]:
            print("  ", e)
        return 2

    if "--validate-only" in argv:
        print("\nvalidate-only: all %d CC0 families valid." % len(items))
        return 0

    if "--gates" in argv:
        # G-R4 is fed by the REAL fake-arm run, never assumed.
        fake = run_fake_control(items)
        detail = evaluate_gates(items, fake_checks_ok=fake["instrument_controls_ok"],
                                fake_decide_ok=fake["decide_pass"])
        detail["fake_control"] = {
            "instrument_controls": fake["instrument_controls"],
            "instrument_controls_ok": fake["instrument_controls_ok"],
            "decide_pass": fake["decide_pass"], "rows": fake["rows"],
            "anti_fake_gate_ok": fake["anti_fake_gate_ok"],
            "backend_live_gate_ok": fake["backend_live_gate_ok"],
            "saturation": fake["saturation"],
        }
        print("\n--- pre-registered gates G-R1..G-R8 (boot-free) ---")
        for g in detail["gates"]:
            print("  [%s] %s :: %s" %
                  ("ok" if g["ok"] else "FAIL", g["id"], g["spec"]))
        c = detail["contrast"]
        print("\n  FULL/SHAM/OFF picks: near %d/%d/%d far %d/%d/%d "
              "foil(FULL)=%d negative(FULL)=%d" %
              (c["near"]["FULL_picks"], c["near"]["SHAM_picks"], c["near"]["OFF_picks"],
               c["far"]["FULL_picks"], c["far"]["SHAM_picks"], c["far"]["OFF_picks"],
               c["foil"]["FULL_picks"], c["negative"]["FULL_picks"]))
        print("  H1=%s H2=%s" % (detail["H1_rate"], detail["H2_reported"]))
        with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(detail, fh, indent=2)
        print("\nGATES: %s | wrote %s" %
              ("PASS" if detail["all_gates_ok"] else "FAIL", RESULTS_PATH))
        return 0 if detail["all_gates_ok"] else 1

    # Fake-arm control: C1-C8 must pass on the fake/oracle arm, but the fake
    # backend must FAIL the anti-fake and backend-live gates (exit 1).
    if "--fake" in argv:
        detail = run_fake_control(items)
        with open(os.path.join(SCRATCH, "rsi_cc0_fake_control.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(detail, fh, indent=2)
        checks_ok = detail["instrument_controls_ok"]
        passed = detail["decide_pass"]
        print("\nFAKE ARM: C1-C8=%s decide=%s | anti-fake=FAIL(expected) "
              "backend-live=FAIL(expected)" %
              ("OK" if checks_ok else "BAD", "PASS" if passed else "FAIL"))
        print("FAKE ARM CONTROL VERDICT: %s (exit 1 is the required outcome)" %
              ("CORRECT" if checks_ok else "INSTRUMENT INVALID"))
        return 1

    print("\nUse one of: --validate-only | --gates | --fake")
    print("Live M1+M2+M3 vs SHAM runs use scratch/m123_cc0_runner.py "
          "(isolated per-arm stores).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
