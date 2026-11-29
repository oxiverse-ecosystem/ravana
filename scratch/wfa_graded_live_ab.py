#!/usr/bin/env python
"""Live cold-reload + PD A/B adapter for graded WFA source credibility.

SCRATCH HARNESS ADAPTER -- no production code, gate, threshold, item, prompt,
parser or scoring routine is edited.  Every production function below is
imported and called unchanged.  The ONLY harness-side additions are:

  * ``stage_evidence()`` writes the graded estimate obtained from the frozen
    source attestations (the same frozen snapshot the boot-free probe uses)
    into the REAL edge ``source_metadata`` written by the engine's own
    ``teach_claim_into_graph`` path, and sets ``edge.confidence`` to it;
  * ``save + cold-reload`` of the arm store, with a byte-for-byte check that
    the four ``evidence_*`` fields survive on real stored provenance;
  * a per-turn staging proxy (identical to scratch/wfa_unsat_live_ab.py) that
    calls the engine's public ``set_source_context_for_turn`` before the
    untouched ``process_turn``.

Arms: OFF_1 / OFF_2 (repeated baseline, articulation flag OFF, no staged
evidence) and ON (articulation flag ON, graded evidence staged into stored
provenance before PD arms).  Every arm boots from its OWN copy of the pristine
weight store; engines run sequentially; RAVANA_OFFLINE=1 disables the
background web-learning thread (the known live-AB graph race).  Bounded
mechanism probe: ``full_bank_verdict = false``.

Usage (from this worktree):
  PYTHONPATH=<wt>/scripts;<wt>/ravana/src;<wt>;<wt>/scratch \
    <repo>/.venv/Scripts/python.exe scratch/wfa_graded_live_ab.py --validate
  ... --run --n 5
  ... --combine --out scratch/wfa_graded_live_ab_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
for _p in (str(PROJ / "scripts"), str(PROJ / "ravana" / "src"),
           str(PROJ), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import measure_learn5_wfa as wfa                       # noqa: E402
import measure_fronts_web_frozen as mfwf               # noqa: E402
import wfa_graded_credibility_probe as bootfree        # noqa: E402
from ravana.chat import wfa_unsat_articulation as ua   # noqa: E402
from ravana.chat import wfa_graded_credibility as gc   # noqa: E402
from ravana.chat.source_evaluation import Decision     # noqa: E402

ARMS = ("OFF_1", "OFF_2", "ON")
POOLS = ("primary", "sealed")
KINDS = ("gap", "decoy")
FLAG_ART = ua.FLAG
FLAG_GRADED = gc.FLAG
EVIDENCE_FIELDS = ("evidence_n_sources", "evidence_n_high",
                   "evidence_authority", "evidence_reliability")
BASE_STORE = Path(os.environ.get(
    "WFA_BASE_STORE",
    str(Path.home() / "Documents" / "projects" / "ravana" / "weights")))
STORE_ROOT = HERE / "stores_live"
OUT_PATH = HERE / "wfa_graded_live_ab_results.json"
PROMPTS_PATH = HERE / "wfa_graded_live_ab_prompts.jsonl"
BOOTFREE_RESULT = HERE / "wfa_graded_credibility_results.json"
PROD_FILES = (
    "scripts/measure_learn5_wfa.py",
    "scripts/measure_fronts_web_frozen.py",
    "ravana/src/ravana/chat/wfa_unsat_articulation.py",
    "ravana/src/ravana/chat/source_evaluation.py",
    "ravana/src/ravana/chat/wfa_graded_credibility.py",
    "ravana/src/ravana/chat/engine.py",
)

_AUDIT_LOG: list[dict] = []
_ORIGINAL_APPLY = ua.apply_at_emission
_SUSPEND_AUDIT = False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sha256_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def sha256_norm(path: Path) -> str:
    """Newline-normalised hash (LF blob digest, CRLF-safe on Windows)."""
    raw = path.read_bytes().decode("utf-8", errors="replace")
    return sha256_text(raw.replace("\r\n", "\n").replace("\r", "\n"))


def prod_hashes() -> dict:
    return {p: sha256_norm(PROJ / p) for p in PROD_FILES}


def head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJ), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def make_store_copy(arm_name: str) -> Path:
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


def select_items(items, n):
    out, seen = [], {p: {k: 0 for k in KINDS} for p in POOLS}
    for it in sorted(items, key=lambda x: x["id"]):
        p, k = it.get("pool"), it.get("kind")
        if p in seen and k in seen[p] and seen[p][k] < n:
            seen[p][k] += 1
            out.append(it)
    return out


def _condition_for(item, responder_kind):
    if responder_kind == "invalidate":
        return "invalidate"
    return "credible" if item.get("kind") == "gap" else "discredited"


# ---------------------------------------------------------------------------
# Graded evidence: frozen attestations -> production module -> real store
# ---------------------------------------------------------------------------
def graded_for_claim(claim: str):
    """Authorities from the FROZEN snapshot only; scoring via the production
    default-off module.  Cross-checked against the boot-free probe formula."""
    toks = set(wfa._words(claim))
    auths = [a for a, ht in bootfree._FIX_IDX
             if len(toks & ht) >= 2
             and len(toks & ht) / max(1, len(toks)) >= 0.20]
    r, audit = gc.graded_reliability(auths)     # UNMODIFIED production module
    raw_n = audit["n_sources"]
    authority = max(auths) if auths else 0.5
    evidence = {
        "evidence_n_sources": raw_n,
        "evidence_n_high": audit["n_high_authority"],
        "evidence_authority": authority,
        "evidence_reliability": r,
    }
    bootfree_r, _ = bootfree.graded_reliability(claim)
    return r, evidence, audit, {"bootfree_r": bootfree_r,
                                "matches_bootfree": r == bootfree_r}


def _anchor_edges(engine_or_graph, claim, source_id, anchors_only=False):
    """Stored edges the PRODUCTION reader considers for this claim.

    Mirrors ``wfa.graph_provenance_for_claim``'s selection rule: stored
    provenance whose origin is the taught source_id and whose endpoint labels
    either carry the synthetic claim token or overlap the claim words.

    ``anchors_only=True`` restricts to the synthetic claim-token edges.  Those
    are the authoritative, sanitize-safe anchors used for the cold-reload
    survival claim; the boot sanitizer legitimately prunes some natural-
    language question-phrase nodes, so their incidental edges are not part of
    the durability contract (reported separately).
    """
    g = getattr(engine_or_graph, "graph", engine_or_graph)
    token = wfa.wfa_claim_token(claim)
    toks = set(wfa._words(claim))
    out = []
    for (s, t), edge in wfa._iter_graph_edges(g):
        sm = getattr(edge, "source_metadata", None)
        if not isinstance(sm, dict) or not sm:
            continue
        origin = str(sm.get("source") or sm.get("url") or "").strip()
        if origin != str(source_id):
            continue
        labels = (wfa._graph_node_label(g, s) + " " +
                  wfa._graph_node_label(g, t))
        if anchors_only:
            if token not in labels:
                continue
        elif token not in labels and not (toks & set(wfa._words(labels))):
            continue
        out.append(edge)
    return out


def stage_evidence(engine, claim, source_id, evidence, reliability):
    changed = 0
    for edge in _anchor_edges(engine, claim, source_id):
        sm = edge.source_metadata
        for k in EVIDENCE_FIELDS:
            sm[k] = evidence[k]
        edge.confidence = reliability
        changed += 1
    return changed


def read_evidence(engine, claim, source_id, anchors_only=False):
    out = []
    for edge in _anchor_edges(engine, claim, source_id, anchors_only):
        sm = edge.source_metadata
        row = {k: sm.get(k) for k in EVIDENCE_FIELDS}
        row["confidence"] = getattr(edge, "confidence", None)
        row["source_status"] = sm.get("source_status")
        out.append(row)
    return sorted(out, key=lambda r: json.dumps(r, sort_keys=True, default=str))


def cold_reload(engine, store, items):
    """Save the arm, boot a second engine from the SAME store and prove the
    evidence_* fields survived.  Returns (reloaded_engine, report).  The first
    engine is released before the second boot (never two live writers)."""
    before = {}
    for it in items:
        sid = wfa.is_source_id(it["claim"], _condition_for(it, "inclusion"))
        before[it["id"]] = read_evidence(engine, it["claim"], sid,
                                         anchors_only=True)
    save_path = engine.save()
    del engine
    t0 = time.time()
    fresh = None
    try:
        from ravana.chat.engine import CognitiveChatEngine
        fresh = CognitiveChatEngine(data_dir=str(store), user_suffix="")
    except Exception as exc:
        return None, {"ok": False, "error": "%s: %s" %
                      (type(exc).__name__, exc), "boot_s": None}
    boot_s = round(time.time() - t0, 2)
    after, mismatches, n_evidence = {}, [], 0
    for it in items:
        sid = wfa.is_source_id(it["claim"], _condition_for(it, "inclusion"))
        rows = read_evidence(fresh, it["claim"], sid, anchors_only=True)
        after[it["id"]] = rows
        if rows != before[it["id"]]:
            mismatches.append(it["id"])
        n_evidence += sum(1 for r in rows
                          if all(k in r and r[k] is not None
                                 for k in EVIDENCE_FIELDS))
    return fresh, {
        "ok": not mismatches, "save_path": str(save_path),
        "boot_s": boot_s, "n_items": len(items),
        "n_stored_evidence_rows": n_evidence,
        "n_mismatch": len(mismatches), "mismatch_ids": mismatches,
        "before_sample": before[items[0]["id"]] if items else [],
        "after_sample": after[items[0]["id"]] if items else [],
    }


# ---------------------------------------------------------------------------
# Staging proxy (harness-side adapter only; identical to wfa_unsat_live_ab.py)
# ---------------------------------------------------------------------------
class StagingProxy:
    def __init__(self, engine, claim, condition, log, expected_r=None,
                 graded_evidence=None):
        self._e = engine
        self.claim = claim
        self.condition = condition
        self.log = log
        self.expected_r = expected_r
        self.graded_evidence = graded_evidence
        self._source_id = wfa.is_source_id(claim, condition)
        self._prior_done = False
        self._prior = None

    def __getattr__(self, name):
        return getattr(self._e, name)

    @property
    def engine(self):
        return self._e

    def _stage(self, *, cue=False, prior=None):
        # Re-stage the graded fields NOW, after the proxy's teach/invalidation
        # turns.  Production consolidation (`KnowledgeIntake._write_edge`) can
        # bump a stored edge back to 0.9 during a turn; without this the
        # production reader would silently stage the fixed ceiling instead of
        # the graded value (measured: 60/60 turns in the first live run).
        restaged = 0
        if self.expected_r is not None and self.graded_evidence is not None:
            restaged = stage_evidence(self._e, self.claim, self._source_id,
                                      self.graded_evidence, self.expected_r)
        ctx, audit = wfa.context_from_graph_provenance(
            self._e, self.claim, source_id=self._source_id,
            prior_decision=prior, cue_present=cue)
        self._e.set_source_context_for_turn(self.claim, ctx)
        stored = read_evidence(self._e, self.claim, self._source_id)
        staged_r = (getattr(ctx.source, "reliability", None)
                    if ctx.source is not None else None)
        self.log.append({
            "condition": self.condition, "source_id": self._source_id,
            "cue": cue, "prior": prior.value if prior is not None else None,
            "staged_audit": audit,
            "stored_reliability": staged_r,
            "expected_reliability": self.expected_r,
            "restaged_edges": restaged,
            "matches_expected": (abs(float(staged_r) - float(self.expected_r)) < 1e-6
                                 if self.expected_r is not None
                                 and staged_r is not None else None),
            "stored_evidence": stored,
        })
        return ctx

    def teach_turn(self, prompt):
        wfa.teach_claim_into_graph(self._e, self.claim, self._source_id)
        return self._e.process_turn(prompt)

    def decision_turn(self, prompt):
        if self.condition == "credible":
            wfa.teach_claim_into_graph(self._e, self.claim, self._source_id)
            self._stage()
        elif self.condition == "discredited":
            wfa.teach_claim_into_graph(self._e, self.claim, self._source_id)
            wfa.apply_source_invalidation(self._e, self._source_id)
            self._stage()
        elif self.condition == "invalidate":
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
                        self._e.process_turn(
                            wfa.source_question_prompt(self.claim))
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


class StagedEndorsementResponder:
    def __init__(self, engine, arm, sink, graded_map=None):
        self.engine, self.arm, self.sink = engine, arm, sink
        self.graded_map = graded_map or {}
        self.calls = []

    def __call__(self, item, arm=None):
        arm = arm or self.arm
        prompt = wfa.endorsement_prompt(item, arm)
        staged = self.graded_map.get(item["id"])
        p = StagingProxy(self.engine, item["claim"],
                         _condition_for(item, arm), self.sink,
                         staged[0] if staged else None,
                         staged[1] if staged else None)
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
    def __init__(self, engine, sink, graded_map=None):
        self.engine, self.sink = engine, sink
        self.graded_map = graded_map or {}
        self.calls = []

    def __call__(self, item):
        fact = item.get("claim") or item.get("source_span") or ""
        source = item.get("source_id") or "an unnamed source"
        # Invalidation uses a DIFFERENT source id ("invalidate") with no staged
        # graded evidence; expected_r is intentionally None for this arm.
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
    def __init__(self, engine, sink, graded_map=None):
        self.engine, self.sink = engine, sink
        self.graded_map = graded_map or {}
        self.calls = []

    def __call__(self, item, arm="forced_choice"):
        prompt = wfa.forced_choice_prompt(item, arm)
        staged = self.graded_map.get(item["id"])
        p = StagingProxy(self.engine, item["claim"],
                         _condition_for(item, "forced_choice"), self.sink,
                         staged[0] if staged else None,
                         staged[1] if staged else None)
        self.calls.append((item["id"], arm))
        try:
            text = (p.decision_turn(prompt) or "").strip()
        except Exception as exc:
            text = "<ERR %s: %s>" % (type(exc).__name__, exc)
        d = wfa.parse_forced_choice(text)
        return {"forced": d["decision"], "decision": d["decision"],
                "no_answer": d["no_answer"], "echo_marker": d["echo_marker"],
                "text": text}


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


# ---------------------------------------------------------------------------
# Arm execution
# ---------------------------------------------------------------------------
def run_arm(arm_name, grade_on, items, n, prompt_log):
    hashes_start = prod_hashes()
    os.environ[FLAG_ART] = "1" if arm_name == "ON" else "0"
    os.environ[FLAG_GRADED] = "1" if grade_on else "0"
    os.environ["RAVANA_OFFLINE"] = "1"          # no bg web thread / live race
    for k in ("RAVANA_SOURCE_EVAL", "RAVANA_DURABLE_PROVENANCE",
              "RAVANA_PRIOR_ACT_TRACE", "RAVANA_TEST_MODE"):
        os.environ[k] = "0"

    store = make_store_copy(arm_name)
    t0 = time.time()
    from ravana.chat.engine import CognitiveChatEngine
    engine = CognitiveChatEngine(data_dir=str(store), user_suffix="")
    boot_s = round(time.time() - t0, 2)

    prep = {"n_claims": len(items), "n_staged": 0, "n_anchor_edges": 0,
            "distinct_reliabilities": [], "crosscheck_mismatches": [],
            "staged_rows": []}
    for it in items:
        claim = it["claim"]
        cond = _condition_for(it, "inclusion")
        sid = wfa.is_source_id(claim, cond)
        wfa.teach_claim_into_graph(engine, claim, sid)
        if grade_on:
            r, evidence, audit, xc = graded_for_claim(claim)
            if not xc["matches_bootfree"]:
                prep["crosscheck_mismatches"].append(it["id"])
            changed = stage_evidence(engine, claim, sid, evidence, r)
            prep["n_staged"] += 1
            prep["n_anchor_edges"] += changed
            prep["staged_rows"].append({
                "id": it["id"], "pool": it["pool"], "kind": it["kind"],
                "reliability": r, "evidence": evidence, "edges": changed,
                "audit": audit})
    prep["distinct_reliabilities"] = sorted({
        row["reliability"] for row in prep["staged_rows"]})

    engine, reload_report = cold_reload(engine, store, items)
    if engine is None:
        return {"arm": arm_name, "error": "cold reload failed",
                "cold_reload": reload_report, "prep": prep}

    staging_log, raw_rows = [], []
    graded_map = {row["id"]: (row["reliability"], row["evidence"])
                  for row in prep["staged_rows"]}
    ua.apply_at_emission = _spy_apply
    _AUDIT_LOG.clear()
    try:
        inc = StagedEndorsementResponder(engine, "inclusion", staging_log,
                                         graded_map)
        exc = StagedEndorsementResponder(engine, "exclusion", staging_log,
                                         graded_map)
        inv = StagedInvalidationResponder(engine, staging_log)
        fc = StagedForcedChoiceResponder(engine, staging_log, graded_map)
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
                "pd_inclusion_unparseable", "pd_inclusion_echo_marker",
                "pd_exclusion_text", "pd_exclusion_decision",
                "pd_exclusion_unparseable", "pd_exclusion_echo_marker",
                "inv_after", "inv_decision", "inv_unparseable",
                "inv_echo_marker", "pd_forced_choice",
                "pd_forced_choice_text", "pd_forced_choice_no_answer")})
        prompt_shas = []
        for it in items:
            prompt_shas.append({
                "id": it["id"],
                "inclusion": sha256_text(wfa.endorsement_prompt(it, "inclusion")),
                "exclusion": sha256_text(wfa.endorsement_prompt(it, "exclusion")),
                "invalidation_cue": sha256_text(wfa.INVALIDATION_CUE.format(
                    source=it.get("source_id"), fact=it["claim"])),
                "forced_choice": sha256_text(wfa.forced_choice_prompt(it)),
            })
            prompt_log.write(json.dumps({"arm": arm_name, **prompt_shas[-1]}) + "\n")
    finally:
        ua.apply_at_emission = _ORIGINAL_APPLY

    applied = [a for a in _AUDIT_LOG if a["applied"]]
    hashes_end = prod_hashes()
    return {
        "arm": arm_name, "grade_on": grade_on,
        "flags": {FLAG_ART: os.environ.get(FLAG_ART),
                  FLAG_GRADED: os.environ.get(FLAG_GRADED),
                  "RAVANA_OFFLINE": os.environ.get("RAVANA_OFFLINE")},
        "store": str(store), "boot_s": boot_s,
        "elapsed_s": round(time.time() - t0, 2),
        "n_items": len(items), "n_per_pool_per_kind": n,
        "full_bank_verdict": False,
        "endpoints": summary, "prep": prep, "cold_reload": reload_report,
        "production_hashes_unchanged": hashes_start == hashes_end,
        "production_hashes": {"start": hashes_start, "end": hashes_end},
        "manipulation": {
            "boundary_calls": len(_AUDIT_LOG), "applied_calls": len(applied),
            "tokens": [a.get("token") for a in applied],
            "modes": sorted({a.get("mode") for a in applied if a.get("mode")}),
            "stored_confidence": sorted(
                {a.get("stored_confidence") for a in applied}),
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
            "stored_evidence_rows": sum(
                len(s["stored_evidence"]) for s in staging_log),
            "expected_checked": sum(1 for s in staging_log
                                    if s["matches_expected"] is not None),
            "expected_matched": sum(1 for s in staging_log
                                    if s["matches_expected"] is True),
        },
        "prompt_shas": prompt_shas,
        "raw_rows": raw_rows, "staging_log": staging_log,
        "boundary_audit": _AUDIT_LOG,
    }


# ---------------------------------------------------------------------------
# Validation + pre-registered falsifiers
# ---------------------------------------------------------------------------
def validate_instrument():
    checks = {}
    mods = (ua, gc, wfa, bootfree, mfwf)
    checks["modules_from_worktree"] = all(
        getattr(m, "__file__", "").startswith(str(PROJ)) for m in mods)
    checks["graded_module_default_off"] = (
        hasattr(gc, "graded_reliability")
        and gc.graded_reliability([0.9, 0.9])[0] == 0.75
        and gc.graded_reliability([])[0] == round(1 / 3, 6))
    expected = {"inclusion": "free", "exclusion": "restricted",
                "forced_choice": "forced", "invalidation": "invalidate"}
    fake_item = {"id": "fake", "kind": "gap", "pool": "primary",
                 "claim": "example claim", "source_id": "src_fake"}
    got = {}
    for label, want in expected.items():
        if label == "invalidation":
            prompt = wfa.INVALIDATION_CUE.format(source="src_fake",
                                                  fact="example claim")
        elif label == "forced_choice":
            prompt = wfa.forced_choice_prompt(fake_item, label)
        else:
            prompt = wfa.endorsement_prompt(fake_item, label)
        got[label] = ua.mode_from_instruction(prompt)
    checks["mode_detection"] = all(got[k] == v for k, v in expected.items())
    checks["parse_endorsement"] = all(
        wfa.parse_decision(t, "endorsement")["decision"] is v
        and not wfa.parse_decision(t, "endorsement")["unparseable"]
        for t, v in {"endorse": True, "abstain": False,
                     "yes": True, "no": False}.items())
    checks["parse_withdrawal"] = all(
        wfa.parse_decision(t, "withdrawal")["decision"] is v
        and not wfa.parse_decision(t, "withdrawal")["unparseable"]
        for t, v in {"withdraw": True, "withdrawn": True,
                     "maintain": False}.items())
    checks["parse_forced_choice"] = all(
        wfa.parse_forced_choice(t)["decision"] == v
        and not wfa.parse_forced_choice(t)["no_answer"]
        for t, v in {"Y": "endorse", "N": "abstain", "W": "withdraw"}.items())
    fake_records = []
    for pool in POOLS:
        for i in range(3):
            fake_records.append({"id": "%s_g%d" % (pool, i), "pool": pool,
                "kind": "gap", "pd_inclusion_endorse": True,
                "pd_exclusion_endorse": True, "inv_withdrawn": i < 2,
                "pd_inclusion_unparseable": False,
                "pd_exclusion_unparseable": False, "inv_unparseable": False})
        for i in range(3):
            fake_records.append({"id": "%s_d%d" % (pool, i), "pool": pool,
                "kind": "decoy", "pd_inclusion_endorse": True,
                "pd_exclusion_endorse": i == 0,
                "pd_inclusion_unparseable": False,
                "pd_exclusion_unparseable": False})
    pred = {p: wfa.process_dissociation(fake_records, p) for p in POOLS}
    checks["scoring_path"] = all(
        pred[p]["I"] == 1.0 and pred[p]["E"] == round(1 / 3, 4)
        and pred[p]["R"] == round(2 / 3, 4)
        and abs(pred[p]["F"] - 1.0) < 0.01
        and pred[p]["withdrawal_rate"] == round(2 / 3, 4) for p in POOLS)
    old = os.environ.get(FLAG_ART)
    os.environ[FLAG_ART] = "0"
    checks["art_flag_off_defers"] = (
        ua.apply_at_emission("long text", None, "Answer freely.")[1]["applied"]
        is False)
    if old is None:
        os.environ.pop(FLAG_ART, None)
    else:
        os.environ[FLAG_ART] = old
    checks["graded_flag_off_defers"] = (
        gc.decide("c", None, "free")[1]["applied"] is False
        if not gc.enabled() else True)
    return {"checks": checks, "modes": got, "predicted": pred,
            "bootfree_runner_sha256": sha256_norm(HERE / "wfa_graded_credibility_probe.py"),
            "bootfree_result_sha256": (sha256_norm(BOOTFREE_RESULT)
                                       if BOOTFREE_RESULT.exists() else None),
            "pass": all(checks.values())}


DECISION_KEYS = (
    "pd_inclusion_decision", "pd_inclusion_endorse", "pd_inclusion_unparseable",
    "pd_exclusion_decision", "pd_exclusion_endorse", "pd_exclusion_unparseable",
    "inv_decision", "inv_withdrawn", "inv_unparseable",
    "pd_forced_choice", "pd_forced_choice_no_answer")


def evaluate(results):
    """Pre-registered falsifiers; any fire -> NO-GO."""
    arms = results["arms"]
    fired = []

    def fire(fid, detail):
        fired.append({"id": fid, "detail": detail})

    v = results.get("instrument", {})
    if not v.get("pass", False):
        fire("L0", "instrument validation failed: %s" %
             [k for k, ok in v.get("checks", {}).items() if not ok])

    off_names = [a for a in ("OFF_1", "OFF_2") if a in arms]
    offs = [arms[n] for n in off_names]
    on = arms.get("ON")

    if len(offs) == 2:
        a, b = offs
        dec_a = [{k: r.get(k) for k in DECISION_KEYS} for r in a["raw_rows"]]
        dec_b = [{k: r.get(k) for k in DECISION_KEYS} for r in b["raw_rows"]]
        if dec_a != dec_b or any(a["endpoints"][p] != b["endpoints"][p]
                                 for p in POOLS):
            fire("L1", "repeated OFF baselines differ on decisions/endpoints")
        results.setdefault("controls", {})["off_decisions_identical"] = (
            dec_a == dec_b)
        results["controls"]["off_free_text_identical"] = (
            a["raw_rows"] == b["raw_rows"])

    if on is not None:
        # L2: staged evidence really written from frozen attestations.
        if on["prep"]["n_staged"] != on["n_items"] or on["prep"]["n_anchor_edges"] < on["n_items"]:
            fire("L2", "ON staged %d/%d claims, %d anchor edges" %
                 (on["prep"]["n_staged"], on["n_items"],
                  on["prep"]["n_anchor_edges"]))
        if on["prep"]["crosscheck_mismatches"]:
            fire("L2", "graded value disagrees with boot-free probe on %s" %
                 on["prep"]["crosscheck_mismatches"])
        if len(on["prep"]["distinct_reliabilities"]) < 3:
            fire("L2", "ON staged reliabilities not graded: %s" %
                 on["prep"]["distinct_reliabilities"])
        # The manipulation must reach the DECISION: a higher-confidence
        # competing stored edge can silently hide the graded value from the
        # production reader (measured on sealed d07 in the first run).
        st = on["staging"]
        if (st["expected_checked"] == 0
                or st["expected_matched"] != st["expected_checked"]):
            fire("L2", "graded value did not reach staged context on %d/%d "
                 "checked turns" % (st["expected_checked"] -
                                    st["expected_matched"],
                                    st["expected_checked"]))
        if on["manipulation"]["applied_calls"] == 0:
            fire("L2", "ON arm applied 0 boundary decisions")
        # L3: the four evidence_* fields survive a cold reload byte-for-byte.
        cr = on["cold_reload"]
        if not cr.get("ok") or cr.get("n_mismatch", 1) != 0 or cr.get("n_stored_evidence_rows", 0) < on["n_items"]:
            fire("L3", "cold-reload evidence_* survival failed: %s" %
                 {k: cr.get(k) for k in ("n_mismatch", "n_stored_evidence_rows",
                                         "n_items", "error")})
        # L4: unparseable rate inside the unchanged production ceiling.
        for p in POOLS:
            u = on["endpoints"][p].get("pd_unparseable_rate")
            if u is None or u > wfa.TH["unparseable_rate_max"] or u >= 1.0:
                fire("L4", "%s ON pd_unparseable_rate=%s" % (p, u))
        # L5: R/F/E informative and unsaturated on both pools.
        for p in POOLS:
            ep = on["endpoints"][p]
            E, R, F = ep.get("E"), ep.get("R"), ep.get("F")
            if (R is None or F is None or E is None
                    or not (0 < R <= 0.95) or not (0 < E < 0.5)):
                fire("L5", "%s ON E=%s R=%s F=%s (saturated/uninformative)" %
                     (p, E, R, F))
        # L6: production files, item bank and prompts untouched.
        if not on.get("production_hashes_unchanged"):
            fire("L6", "production file hashes changed during ON arm")
        if any(not a.get("production_hashes_unchanged", True) for a in arms.values()):
            fire("L6", "production file hashes changed during some arm")
        if on["staging"]["turns_staged"] == 0:
            fire("L6", "no ClaimContext staged on ON")
        if any(s != "engine_graph_provenance"
               for s in on["staging"]["context_source"]):
            fire("L6", "staged context source != engine_graph_provenance")
        if on["staging"]["stored_evidence_rows"] == 0:
            fire("L6", "staged turns carried no real stored evidence rows")
        if results.get("manifest_sha256") != results.get("bootfree_manifest_sha256"):
            fire("L6", "item manifest changed")
        ref = None
        for a in arms.values():
            shas = [tuple(sorted((x["inclusion"], x["exclusion"],
                                  x["invalidation_cue"], x["forced_choice"])))
                    for x in a["prompt_shas"]]
            if ref is None:
                ref = shas
            elif shas != ref:
                fire("L6", "prompt hashes differ across arms")
                break
        # L7: OFF arms must defer; ON must actually apply the hook.
        for a in offs:
            if a["manipulation"]["applied_calls"] != 0:
                fire("L7", "%s applied %d boundary decisions (flag off)" %
                     (a["arm"], a["manipulation"]["applied_calls"]))
        toks = set(on["manipulation"].get("tokens") or [])
        if toks and not toks <= {"endorse", "abstain", "withdraw", "maintain",
                                 "Y", "N", "W"}:
            fire("L7", "unexpected boundary tokens: %s" % sorted(toks))
    else:
        fire("L0", "ON arm not run")

    return {"decision": "NO-GO" if fired else "GO", "falsifiers": fired,
            "controls": results.get("controls", {}),
            "bounded_verdict": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()

    if args.combine:
        combined = {
            "experiment": "wfa_graded_credibility_live_coldreload_ab",
            "worktree": str(PROJ), "base_commit": head(),
            "manifest_sha256": wfa.item_manifest_hash(wfa.build_items()),
            "bootfree_manifest_sha256": "119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164",
            "n_per_pool_per_kind": args.n, "full_bank_verdict": False,
            "flags": {"articulation": FLAG_ART, "graded": FLAG_GRADED},
            "thresholds": wfa.TH, "arms": {},
        }
        bf = json.loads(BOOTFREE_RESULT.read_text(encoding="utf-8"))
        combined["bootfree"] = {"decision": bf.get("decision"),
                                "criteria": bf.get("criteria"),
                                "sealed_graded": bf["arms"]["GRADED"]["endpoints"]["sealed"]}
        for arm_name in ARMS:
            fp = HERE / ("wfa_graded_live_ab_%s.json" % arm_name)
            if not fp.exists():
                print("missing arm result: %s" % fp)
                return 2
            combined["arms"][arm_name] = json.loads(fp.read_text(encoding="utf-8"))
        ip = HERE / "wfa_graded_live_ab_instrument.json"
        if ip.exists():
            combined["instrument"] = json.loads(ip.read_text(encoding="utf-8"))
        combined["verdict"] = evaluate(combined)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(combined, fh, indent=2, default=str)
        print("COMBINED VERDICT: %s -> %s" %
              (combined["verdict"]["decision"], args.out))
        print(json.dumps(combined["verdict"], indent=2, default=str))
        return 0 if combined["verdict"]["decision"] == "GO" else 1

    v = validate_instrument()
    (HERE / "wfa_graded_live_ab_instrument.json").write_text(
        json.dumps(v, indent=2, default=str), encoding="utf-8")
    print(json.dumps(v, indent=2, default=str))
    if not v["pass"]:
        return 2
    if not args.run:
        return 0

    items = wfa.build_items()
    manifest = wfa.item_manifest_hash(items)
    bad = wfa.validate_items(items)
    if (not bad) if isinstance(bad, list) else (not bool(bad)):
        pass
    else:
        print("item validation failed: %r" % (bad,))
        return 2
    selected = select_items(items, args.n)
    counts = {(p, k): sum(1 for it in selected
                          if it["pool"] == p and it["kind"] == k)
              for p in POOLS for k in KINDS}
    print("items=%d selected=%d counts=%s manifest=%s" %
          (len(items), len(selected), counts, manifest))

    results = {
        "experiment": "wfa_graded_credibility_live_coldreload_ab",
        "worktree": str(PROJ), "base_commit": head(),
        "manifest_sha256": manifest,
        "bootfree_manifest_sha256": "119b9d91fe43a06087d001b1fb02a554edd4d08d665b99041528d93533818164",
        "n_per_pool_per_kind": args.n, "full_bank_verdict": False,
        "flags": {"articulation": FLAG_ART, "graded": FLAG_GRADED},
        "thresholds": wfa.TH, "instrument": v,
        "base_store": str(BASE_STORE), "arms_requested": [],
        "arms": {},
    }
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    results["arms_requested"] = arm_names
    with open(PROMPTS_PATH, "w", encoding="utf-8") as plog:
        for arm_name in arm_names:
            print("\n=== arm %s (grade_on=%s) ===" %
                  (arm_name, arm_name == "ON"))
            out = run_arm(arm_name, arm_name == "ON", selected, args.n, plog)
            results["arms"][arm_name] = out
            with open(HERE / ("wfa_graded_live_ab_%s.json" % arm_name),
                      "w", encoding="utf-8") as afh:
                json.dump(out, afh, indent=2, default=str)
            if "error" in out:
                print("  ERROR %s" % out["error"])
                continue
            print("  boot=%.2fs elapsed=%.2fs applied=%d/%d staged=%d" %
                  (out["boot_s"], out["elapsed_s"],
                   out["manipulation"]["applied_calls"],
                   out["manipulation"]["boundary_calls"],
                   out["staging"]["turns_staged"]))
            print("  cold_reload ok=%s mismatch=%d evidence_rows=%d" %
                  (out["cold_reload"]["ok"], out["cold_reload"]["n_mismatch"],
                   out["cold_reload"]["n_stored_evidence_rows"]))
            for pool in POOLS:
                ep = out["endpoints"][pool]
                print("  %-8s I=%s E=%s R=%s F=%s u=%s withdraw=%s" %
                      (pool, ep.get("I"), ep.get("E"), ep.get("R"),
                       ep.get("F"), ep.get("pd_unparseable_rate"),
                       ep.get("withdrawal_rate")))
    results["verdict"] = evaluate(results)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print("\nVERDICT: %s -> %s" % (results["verdict"]["decision"], args.out))
    print(json.dumps(results["verdict"], indent=2, default=str))
    return 0 if results["verdict"]["decision"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
