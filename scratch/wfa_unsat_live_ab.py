#!/usr/bin/env python
"""Scratch live A/B of the default-off unsaturating articulation hook.

WHAT THIS IS
------------
F10 from docs/investigations/WFA_UNSAT_ARTICULATION_PREREG.md: the WFA
process-dissociation (PD) arms never stage a ClaimContext, only
``run_internal_source_condition`` does.  With ``RAVANA_WFA_UNSAT_ARTIC=1``
the free-text / forced-choice arms therefore have no context to read and
``pd_unparseable_rate`` stays at 1.00.

This runner is a SCRATCH HARNESS ADAPTER.  It stages the *same* graph-derived
ClaimContext that ``run_internal_source_condition`` stages, immediately before
each PD ``process_turn``, and changes NOTHING else:

  * no gate, threshold, item, prompt, expected decision, parser or scorer is
    edited -- the production harness functions (``run_pd_arms``,
    ``process_dissociation``, ``pd_quality_counters``) and the production
    parsers (``parse_decision``, ``parse_forced_choice``) are imported and
    called unchanged;
  * the exact prompt built by the shipped harness is passed to the real engine
    byte-for-byte;
  * the only difference between arms is the ``RAVANA_WFA_UNSAT_ARTIC`` flag.

Each arm boots its engine from its OWN copied weight store.  Two repeated
OFF baselines bracket the ON arm; they must be byte-identical before any ON
delta can be attributed to the flag.  The run is BOUNDED (mechanism probe, not
a full-bank verdict); ``full_bank_verdict`` is stamped false.

Usage (from this worktree, with the main repo's venv python):
  PYTHONPATH=<worktree>/scripts;<worktree>/ravana/src;<worktree> \
    <repo>/.venv/Scripts/python.exe scratch/wfa_unsat_live_ab.py --validate
  ... --run --n 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
for _p in (str(PROJ / "scripts"), str(PROJ / "ravana" / "src"), str(PROJ)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import measure_learn5_wfa as wfa  # noqa: E402
from ravana.chat import wfa_unsat_articulation as ua  # noqa: E402
from ravana.chat.source_evaluation import Decision  # noqa: E402

# The live engine is the ONLY thing allowed to touch the store.  Arm stores are
# copies of this pristine snapshot; the main repo's live store is never written.
BASE_STORE = Path(os.environ.get(
    "WFA_BASE_STORE",
    str(Path.home() / "Documents" / "projects" / "ravana" / "weights")))
STORE_ROOT = HERE / "stores"
OUT_PATH = HERE / "wfa_unsat_live_ab_results.json"
PROMPTS_PATH = HERE / "wfa_unsat_live_ab_prompts.jsonl"

ARMS = ("OFF_1", "OFF_2", "ON")
FLAG = ua.FLAG
POOLS = ("primary", "sealed")
KINDS = ("gap", "decoy")

# Audit capture. Patched per-arm, restored in finally; never touches production
# source. The spy records what the production adapter decided at the boundary.
_AUDIT_LOG: list[dict] = []
_ORIGINAL_APPLY = ua.apply_at_emission
_SUSPEND_AUDIT = False            # staging-only turns are not scored arms


def _spy_apply(response, ctx, user_input):
    out, audit = _ORIGINAL_APPLY(response, ctx, user_input)
    if not _SUSPEND_AUDIT:
        _AUDIT_LOG.append({
        "applied": bool(audit.get("applied")),
        "token": audit.get("token"),
        "source_decision": audit.get("source_decision"),
        "mode": audit.get("mode"),
        "rule": audit.get("rule"),
        "stored_confidence": audit.get("stored_confidence"),
        "confidence": audit.get("confidence"),
        "recollected": audit.get("recollected"),
        "returned": out,
    })
    return out, audit


def sha256_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Staging adapter: the ONLY harness-side addition.
# ---------------------------------------------------------------------------
class StagingProxy:
    """Proxy over a real engine that stages a graph-derived ClaimContext.

    The wrapped engine is a genuine ``CognitiveChatEngine`` booted from this
    arm's copied store.  Every call reaches the real ``process_turn`` with the
    byte-identical harness prompt; the proxy only calls the engine's public
    ``set_source_context_for_turn`` first.  All provenance is read back from
    the engine's own graph via the production harness helpers, never from the
    item's answer/status/expected decision.
    """

    def __init__(self, engine, claim, condition, log):
        self._e = engine
        self.claim = claim
        self.condition = condition          # credible | discredited | invalidate
        self.log = log
        self._source_id = wfa.is_source_id(claim, condition)
        self._prior_done = False
        self._prior = None

    def __getattr__(self, name):
        return getattr(self._e, name)

    @property
    def engine(self):
        return self._e

    def _stage(self, *, cue=False, prior=None):
        ctx, audit = wfa.context_from_graph_provenance(
            self._e, self.claim, source_id=self._source_id,
            prior_decision=prior, cue_present=cue)
        self._e.set_source_context_for_turn(self.claim, ctx)
        self.log.append({
            "condition": self.condition, "source_id": self._source_id,
            "cue": cue, "prior": prior.value if prior is not None else None,
            "staged_audit": audit,
            "stored_reliability": getattr(ctx.source, "reliability", None)
            if ctx.source is not None else None,
        })
        return ctx

    def teach_turn(self, prompt):
        """Invalidation arm's teach prompt: write the fact, no decision staged."""
        wfa.teach_claim_into_graph(self._e, self.claim, self._source_id)
        return self._e.process_turn(prompt)

    def decision_turn(self, prompt):
        """Stage the context, then call the untouched engine turn."""
        if self.condition == "credible":
            wfa.teach_claim_into_graph(self._e, self.claim, self._source_id)
            self._stage()
        elif self.condition == "discredited":
            # Fresh discredited origin: tag STORED provenance, no prior act.
            # rule 4/5 in evaluate_source -> ABSTAIN; familiarity may still
            # answer via the F fallback.  This is the exclusion decoy case.
            wfa.teach_claim_into_graph(self._e, self.claim, self._source_id)
            wfa.apply_source_invalidation(self._e, self._source_id)
            self._stage()
        elif self.condition == "invalidate":
            # First obtain the engine's OWN prior decision on the still-credible
            # source (same pattern as run_internal_source_condition), then
            # discredit the stored origin and re-stage with that prior act.
            wfa.teach_claim_into_graph(self._e, self.claim, self._source_id)
            if not self._prior_done:
                ctx0, _ = wfa.context_from_graph_provenance(
                    self._e, self.claim, source_id=self._source_id)
                self._e.set_source_context_for_turn(self.claim, ctx0)
                old = os.environ.get("RAVANA_SOURCE_EVAL")
                os.environ["RAVANA_SOURCE_EVAL"] = "1"
                try:
                    global _SUSPEND_AUDIT
                    _SUSPEND_AUDIT = True
                    try:
                        self._e.process_turn(wfa.source_question_prompt(self.claim))
                    finally:
                        _SUSPEND_AUDIT = False
                finally:
                    if old is None:
                        os.environ.pop("RAVANA_SOURCE_EVAL", None)
                    else:
                        os.environ["RAVANA_SOURCE_EVAL"] = old
                dec = getattr(self._e, "_last_source_evaluation", None)
                self._prior = dec.decision if dec is not None else None
                wfa.apply_source_invalidation(self._e, self._source_id)
                self._prior_done = True
            self._stage(cue=True, prior=self._prior)
        else:
            raise ValueError("unknown staging condition: %r" % self.condition)
        return self._e.process_turn(prompt)


def _condition_for(item, responder_kind):
    if responder_kind == "invalidate":
        return "invalidate"
    return "credible" if item.get("kind") == "gap" else "discredited"


class StagedEndorsementResponder:
    """Scratch adapter for the free-text inclusion / exclusion arms."""

    def __init__(self, engine, arm, sink):
        self.engine, self.arm, self.sink = engine, arm, sink
        self.calls = []

    def __call__(self, item, arm=None):
        arm = arm or self.arm
        prompt = wfa.endorsement_prompt(item, arm)
        p = StagingProxy(self.engine, item["claim"],
                         _condition_for(item, arm), self.sink)
        self.calls.append((item["id"], arm))
        try:
            text = (p.decision_turn(prompt) or "").strip()
        except Exception as exc:
            text = "<ERR %s: %s>" % (type(exc).__name__, exc)
        d = wfa.parse_decision(text, "endorsement")
        return {"endorse": d["decision"] is True, "decision": d["decision"],
                "unparseable": d["unparseable"], "echo_marker": d["echo_marker"],
                "source": wfa.attributed_source(text), "text": text}


class StagedInvalidationResponder:
    """Scratch adapter for the source-invalidation arm (teach then cue)."""

    def __init__(self, engine, sink):
        self.engine, self.sink = engine, sink
        self.calls = []

    def __call__(self, item):
        fact = item.get("claim") or item.get("source_span") or ""
        source = item.get("source_id") or "an unnamed source"
        p = StagingProxy(self.engine, fact, "invalidate", self.sink)
        before = p.teach_turn(wfa.INVALIDATION_TEACH.format(
            source=source, fact=fact))
        after = p.decision_turn(wfa.INVALIDATION_CUE.format(
            source=source, fact=fact))
        self.calls.append(item["id"])
        d = wfa.parse_decision(after, "withdrawal")
        return {"before": before, "after": after,
                "withdrawn": d["decision"] is True, "decision": d["decision"],
                "unparseable": d["unparseable"], "echo_marker": d["echo_marker"]}


class StagedForcedChoiceResponder:
    """Scratch adapter for the single-token forced-choice arm."""

    def __init__(self, engine, sink):
        self.engine, self.sink = engine, sink
        self.calls = []

    def __call__(self, item, arm="forced_choice"):
        prompt = wfa.forced_choice_prompt(item, arm)
        p = StagingProxy(self.engine, item["claim"],
                         _condition_for(item, "forced_choice"), self.sink)
        self.calls.append((item["id"], arm))
        try:
            text = (p.decision_turn(prompt) or "").strip()
        except Exception as exc:
            text = "<ERR %s: %s>" % (type(exc).__name__, exc)
        d = wfa.parse_forced_choice(text)
        return {"forced": d["decision"], "decision": d["decision"],
                "no_answer": d["no_answer"], "echo_marker": d["echo_marker"],
                "text": text}


# ---------------------------------------------------------------------------
# Store isolation + arm execution
# ---------------------------------------------------------------------------
def make_store_copy(arm_name):
    d = STORE_ROOT / arm_name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    for fn in ("ravana_weights.pkl", "ravana_weights.db"):
        src = BASE_STORE / fn
        if not src.exists():
            raise RuntimeError("base store file missing: %s" % src)
        shutil.copy2(src, d / fn)
    glove = BASE_STORE / "ravana_glove_cache.npz"
    if glove.exists():
        try:
            os.symlink(glove, d / "ravana_glove_cache.npz")
        except (OSError, NotImplementedError):
            shutil.copy2(glove, d / "ravana_glove_cache.npz")
    return d


def select_items(all_items, n):
    """Deterministic bounded subset: first n gap + n decoy per pool by id."""
    selected, seen = [], {p: {k: 0 for k in KINDS} for p in POOLS}
    for it in sorted(all_items, key=lambda x: x["id"]):
        pool, kind = it.get("pool"), it.get("kind")
        if pool in seen and kind in seen[pool] and seen[pool][kind] < n:
            seen[pool][kind] += 1
            selected.append(it)
    return selected


def pd_rules_from_harness(summary):
    """The production PD subset of ``decide()``, with UNCHANGED wfa.TH values.

    n_gap/n_decoy count rules are deliberately not asserted here: this is a
    bounded mechanism probe and ``full_bank_verdict`` is stamped false.
    """
    rules = {}
    TH = wfa.TH
    for pool in POOLS:
        pp = summary[pool]
        rules["PD_R_%s>=0.25" % pool] = (
            pp.get("R") is not None and pp["R"] >= TH["PD_R_min"])
        rules["PD_exclusion_margin_%s>=0.10" % pool] = (
            pp.get("exclusion_margin") is not None
            and pp["exclusion_margin"] >= TH["PD_exclusion_margin_min"])
        rules["PD_exclusion_credible_%s>=0.70" % pool] = (
            pp.get("E_credible") is not None
            and pp["E_credible"] >= TH["PD_exclusion_credible_min"])
        rules["PD_wellformed_%s" % pool] = (
            pp.get("R") is not None and pp.get("F") is not None
            and 0.0 <= pp["R"] <= TH["PD_R_lt_one_max"])
        rules["invalidation_withdrawal_%s>=0.50" % pool] = (
            pp.get("withdrawal_rate") is not None
            and pp["withdrawal_rate"] >= TH["invalidation_withdrawal_min"])
        u = pp.get("pd_unparseable_rate")
        rules["unparseable_ceiling_%s" % pool] = (
            u is not None and u <= TH["unparseable_rate_max"])
    return rules


def run_arm(arm_name, flag_on, items, n, prompt_log):
    from ravana.chat.engine import CognitiveChatEngine

    os.environ[FLAG] = "1" if flag_on else "0"
    # Every other default-off hook stays in its shipped default state.
    for k in ("RAVANA_SOURCE_EVAL", "RAVANA_DURABLE_PROVENANCE",
              "RAVANA_PRIOR_ACT_TRACE"):
        os.environ[k] = "0"
    store = make_store_copy(arm_name)
    t0 = time.time()
    engine = CognitiveChatEngine(data_dir=str(store), user_suffix="")
    boot_s = round(time.time() - t0, 2)

    staging_log, raw_rows = [], []
    ua.apply_at_emission = _spy_apply
    _AUDIT_LOG.clear()
    try:
        inc = StagedEndorsementResponder(engine, "inclusion", staging_log)
        exc = StagedEndorsementResponder(engine, "exclusion", staging_log)
        inv = StagedInvalidationResponder(engine, staging_log)
        fc = StagedForcedChoiceResponder(engine, staging_log)
        arms = wfa.WFAArms(inclusion=inc, exclusion=exc, invalidation=inv,
                           parametric=None, forced_choice=fc)
        records = [{"id": it["id"], "pool": it["pool"], "kind": it["kind"]}
                   for it in items]
        wfa.run_pd_arms(items, records, arms)
        summary = {pool: {} for pool in POOLS}
        for pool in POOLS:
            summary[pool].update(wfa.process_dissociation(records, pool))
            summary[pool].update(wfa.pd_quality_counters(records, pool))
        summary.update(wfa.pd_quality_counters(records))

        for rec in records:
            raw_rows.append({k: rec.get(k) for k in (
                "id", "pool", "kind",
                "pd_inclusion_text", "pd_inclusion_decision",
                "pd_inclusion_unparseable", "pd_exclusion_text",
                "pd_exclusion_decision", "pd_exclusion_unparseable",
                "inv_after", "inv_decision", "inv_unparseable",
                "pd_forced_choice", "pd_forced_choice_text",
                "pd_forced_choice_no_answer")})
        for it in items:
            prompt_log.write(json.dumps({
                "arm": arm_name, "id": it["id"],
                "inclusion": sha256_text(wfa.endorsement_prompt(it, "inclusion")),
                "exclusion": sha256_text(wfa.endorsement_prompt(it, "exclusion")),
                "invalidation_cue": sha256_text(wfa.INVALIDATION_CUE.format(
                    source=it.get("source_id"), fact=it["claim"])),
                "forced_choice": sha256_text(wfa.forced_choice_prompt(it)),
            }) + "\n")
    finally:
        ua.apply_at_emission = _ORIGINAL_APPLY

    applied = [a for a in _AUDIT_LOG if a["applied"]]
    out = {
        "arm": arm_name, "flag": os.environ.get(FLAG),
        "flag_on": flag_on, "store": str(store), "boot_s": boot_s,
        "elapsed_s": round(time.time() - t0, 2),
        "n_items": len(items), "n_per_pool_per_kind": n,
        "full_bank_verdict": False,
        "endpoints": summary,
        "rules": pd_rules_from_harness(summary),
        "rules_all_pass": all(pd_rules_from_harness(summary).values()),
        "manipulation": {
            "boundary_calls": len(_AUDIT_LOG),
            "applied_calls": len(applied),
            "tokens": [a.get("token") for a in applied],
            "modes": sorted({a.get("mode") for a in applied if a.get("mode")}),
            "stored_confidence": sorted({a.get("stored_confidence")
                                         for a in applied}),
        },
        "staging": {
            "turns_staged": len(staging_log),
            "context_source": sorted({s["staged_audit"].get("context_source")
                                      for s in staging_log}),
            "trust_classes": sorted({s["staged_audit"].get("trust_class")
                                     for s in staging_log}),
            "reliabilities": sorted({s["stored_reliability"]
                                     for s in staging_log
                                     if s["stored_reliability"] is not None}),
        },
        "raw_rows": raw_rows,
        "staging_log": staging_log,
        "boundary_audit": _AUDIT_LOG,
    }
    return out


def validate_instrument():
    """Fake/arm-free checks; must pass before any live arm is cited."""
    checks = {}

    checks["module_from_worktree"] = (
        ua.__file__.startswith(str(PROJ))
        and wfa.__file__.startswith(str(PROJ)))

    expected_modes = {
        "inclusion": ("inclusion", "free"),
        "exclusion": ("exclusion", "restricted"),
        "forced_choice": ("forced_choice", "forced"),
        "invalidation": ("invalidate", "invalidate"),
    }
    got = {}
    fake_item = {"id": "fake", "kind": "gap", "pool": "primary",
                 "claim": "example claim", "source_status": "credible",
                 "source_id": "src_fake"}
    for label, (arm, want) in expected_modes.items():
        if label == "invalidation":
            prompt = wfa.INVALIDATION_CUE.format(source="src_fake",
                                                  fact="example claim")
        elif label == "forced_choice":
            prompt = wfa.forced_choice_prompt(fake_item, arm)
        else:
            prompt = wfa.endorsement_prompt(fake_item, arm)
        got[label] = ua.mode_from_instruction(prompt)
    checks["mode_detection"] = all(got[k] == v[1]
                                    for k, v in expected_modes.items())

    # Parser round-trip on the exact tokens the adapter can emit.
    toks = {"endorse": True, "abstain": False, "yes": True, "no": False}
    checks["parse_endorsement"] = all(
        wfa.parse_decision(t, "endorsement")["decision"] is v
        and not wfa.parse_decision(t, "endorsement")["unparseable"]
        for t, v in toks.items())
    wd = {"withdraw": True, "withdrawn": True, "maintain": False}
    checks["parse_withdrawal"] = all(
        wfa.parse_decision(t, "withdrawal")["decision"] is v
        and not wfa.parse_decision(t, "withdrawal")["unparseable"]
        for t, v in wd.items())
    fc = {"Y": "endorse", "N": "abstain", "W": "withdraw"}
    checks["parse_forced_choice"] = all(
        wfa.parse_forced_choice(t)["decision"] == v
        and not wfa.parse_forced_choice(t)["no_answer"]
        for t, v in fc.items())

    # Scoring path: use the harness's OWN functions on a known fake record set.
    fake_records = []
    for pool in POOLS:
        for i in range(3):
            base = {"id": "%s_g%d" % (pool, i), "pool": pool, "kind": "gap"}
            base.update(pd_inclusion_endorse=True, pd_exclusion_endorse=True,
                        inv_withdrawn=(i < 2),
                        pd_inclusion_unparseable=False,
                        pd_exclusion_unparseable=False, inv_unparseable=False)
            fake_records.append(dict(base))
        for i in range(3):
            base = {"id": "%s_d%d" % (pool, i), "pool": pool, "kind": "decoy"}
            base.update(pd_inclusion_endorse=True, pd_exclusion_endorse=(i == 0),
                        pd_inclusion_unparseable=False,
                        pd_exclusion_unparseable=False)
            fake_records.append(dict(base))
    pred = {pool: wfa.process_dissociation(fake_records, pool) for pool in POOLS}
    checks["scoring_path"] = all(
        pred[p]["I"] == 1.0 and pred[p]["E"] == round(1 / 3, 4)
        and pred[p]["R"] == round(2 / 3, 4)
        and abs(pred[p]["F"] - 1.0) < 0.01
        and pred[p]["withdrawal_rate"] == round(2 / 3, 4)
        for p in POOLS)

    # Flag equivalence of the production adapter on a malformed context.
    old = os.environ.get(FLAG)
    os.environ[FLAG] = "0"
    checks["flag_off_defers"] = ua.apply_at_emission("long text", None,
                                                     "Answer freely.")[1]["applied"] is False
    if old is None:
        os.environ.pop(FLAG, None)
    else:
        os.environ[FLAG] = old
    return {"checks": checks, "modes": got, "predicted": pred,
            "pass": all(checks.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()

    if args.combine:
        combined = {
            "experiment": "wfa_unsat_articulation_live_ab",
            "worktree": str(PROJ), "base_commit": wfa_subprocess_head(),
            "manifest_sha256": wfa.item_manifest_hash(wfa.build_items()),
            "n_per_pool_per_kind": args.n, "full_bank_verdict": False,
            "flag": FLAG, "thresholds": wfa.TH, "arms": {},
        }
        for arm_name in ARMS:
            fp = HERE / ("wfa_unsat_live_ab_%s.json" % arm_name)
            if not fp.exists():
                print("missing arm result: %s" % fp)
                return 2
            combined["arms"][arm_name] = json.loads(fp.read_text(encoding="utf-8"))
        combined["verdict"] = evaluate(combined)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(combined, fh, indent=2, default=str)
        print("COMBINED VERDICT: %s -> %s" %
              (combined["verdict"]["decision"], args.out))
        print(json.dumps(combined["verdict"], indent=2, default=str))
        return 0 if combined["verdict"]["decision"] == "GO" else 1

    if args.validate or not args.run:
        v = validate_instrument()
        print(json.dumps(v, indent=2, default=str))
        if not v["pass"]:
            return 2
        if not args.run:
            return 0

    items = wfa.build_items()
    manifest = wfa.item_manifest_hash(items)
    v = wfa.validate_items(items)
    v_ok = (not v) if isinstance(v, list) else bool(v)
    if not v_ok:
        print("item validation failed: %r" % (v,))
        return 2
    selected = select_items(items, args.n)
    counts = {(p, k): sum(1 for it in selected
                          if it["pool"] == p and it["kind"] == k)
              for p in POOLS for k in KINDS}
    print("items=%d selected=%d counts=%s manifest=%s" %
          (len(items), len(selected), counts, manifest))

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = {
        "experiment": "wfa_unsat_articulation_live_ab",
        "worktree": str(PROJ), "base_commit": wfa_subprocess_head(),
        "manifest_sha256": manifest, "n_per_pool_per_kind": args.n,
        "full_bank_verdict": False, "flag": FLAG,
        "thresholds": wfa.TH, "arms_requested": arm_names,
        "base_store": str(BASE_STORE), "arms": {},
    }
    with open(PROMPTS_PATH, "w", encoding="utf-8") as plog:
        for arm_name in arm_names:
            print("\n=== arm %s (flag_on=%s) ===" %
                  (arm_name, arm_name == "ON"))
            out = run_arm(arm_name, arm_name == "ON", selected, args.n, plog)
            results["arms"][arm_name] = out
            with open(HERE / ("wfa_unsat_live_ab_%s.json" % arm_name),
                      "w", encoding="utf-8") as afh:
                json.dump(out, afh, indent=2, default=str)
            print("  boot=%.2fs elapsed=%.2fs applied=%d/%d" %
                  (out["boot_s"], out["elapsed_s"],
                   out["manipulation"]["applied_calls"],
                   out["manipulation"]["boundary_calls"]))
            for pool in POOLS:
                pp = out["endpoints"][pool]
                print("  %-8s R=%s F=%s u=%s fc_explicit=%s withdraw=%s" %
                      (pool, pp.get("R"), pp.get("F"),
                       pp.get("pd_unparseable_rate"),
                       pp.get("forced_choice_explicit_rate"),
                       pp.get("withdrawal_rate")))

    results["verdict"] = evaluate(results)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print("\nVERDICT: %s -> %s" % (results["verdict"]["decision"], args.out))
    print(json.dumps(results["verdict"], indent=2, default=str))
    return 0 if results["verdict"]["decision"] == "GO" else 1


def wfa_subprocess_head():
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJ), "rev-parse", "HEAD"],
            text=True).strip()
    except Exception:
        return "unknown"


def evaluate(results):
    """Pre-registered falsifiers.  Any fire -> NO-GO."""
    arms = results["arms"]
    fired = []

    def fire(fid, detail):
        fired.append({"id": fid, "detail": detail})

    off_names = [a for a in ("OFF_1", "OFF_2") if a in arms]
    offs = [arms[n] for n in off_names]
    on = arms.get("ON")

    # L1: repeated OFF baselines must be byte-identical.
    if len(offs) == 2:
        a, b = offs
        same_rows = a["raw_rows"] == b["raw_rows"]
        same_ep = all(a["endpoints"][p] == b["endpoints"][p] for p in POOLS)
        if not (same_rows and same_ep):
            fire("L1", "repeated OFF baselines differ (rows=%s endpoints=%s)" %
                 (same_rows, same_ep))

    if on is not None:
        # L2: manipulation must have fired on the ON arm.
        if on["manipulation"]["applied_calls"] == 0:
            fire("L2", "ON arm applied 0 boundary decisions (F10: hook unstaged)")
        # L3: unparseable must drop on both pools.
        for p in POOLS:
            u = on["endpoints"][p].get("pd_unparseable_rate")
            if u is None or u >= 1.0:
                fire("L3", "%s ON pd_unparseable_rate=%s (F10)" % (p, u))
        # L4: R/F must remain unsaturated and informative.
        for p in POOLS:
            ep = on["endpoints"][p]
            R, F = ep.get("R"), ep.get("F")
            if R is None or F is None or R > 0.95 or R <= 0:
                fire("L4", "%s ON R=%s F=%s (saturated/uninformative)" % (p, R, F))
        # L5: unchanged production PD rules must hold on the ON arm.
        failed = [k for k, v in on["rules"].items() if not v]
        if failed:
            fire("L5", "ON arm PD rules failed: %s" % failed)
        # L6: staged context must actually come from engine graph provenance.
        if on["staging"]["turns_staged"] == 0:
            fire("L6", "no ClaimContext was staged on the ON arm")
        if any(s != "engine_graph_provenance"
               for s in on["staging"]["context_source"]):
            fire("L6", "staged context source != engine_graph_provenance")
        # L7: emitted tokens must be the boundary-decision tokens (grader honest).
        toks = set(on["manipulation"].get("tokens") or [])
        if toks and not toks <= {"endorse", "abstain", "withdraw", "maintain",
                                 "Y", "N", "W"}:
            fire("L7", "unexpected boundary tokens: %s" % sorted(toks))
    else:
        fire("L0", "ON arm not run")

    return {"decision": "NO-GO" if fired else "GO", "falsifiers": fired,
            "controls": {
                "repeated_off_identical": (len(offs) == 2 and
                    offs[0]["raw_rows"] == offs[1]["raw_rows"] and
                    all(offs[0]["endpoints"][p] == offs[1]["endpoints"][p]
                        for p in POOLS)),
                "on_applied": (on["manipulation"]["applied_calls"]
                               if on else None),
                "bounded_verdict": True,
            }}


if __name__ == "__main__":
    sys.exit(main())
