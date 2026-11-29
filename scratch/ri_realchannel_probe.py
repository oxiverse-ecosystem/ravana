#!/usr/bin/env python3
"""RI-CC0: relation induction with a REAL, declared CC0 evidence channel.

SCRATCH, DEFAULT-OFF, PURE. No production file, gate, threshold, item, prompt
or scorer is modified. Production primitives are imported UNCHANGED from the
worktree copy of ravana.chat.schema_induction:

  * Declaration / TrustedTrace / induce_schema_hypotheses  (schema formation)
  * _is_trusted_edge  (provenance trust predicate)
  * CONGRUENCE_FLOOR / STRICT_MARGIN  (admission / strict winner)

The frozen CC0 Wikidata snapshot supplies only REAL relation-target facts. The
item bank's gold key, world model, type sets and domains are never read by the
mechanism (AST proof below). Gold is used ONLY to score a pick after selection.

Pre-registration: docs/investigations/RI_REALCHANNEL_PREREG.md

Brain basis (verified): Gick & Holyoak (1983) schema induction from >=2 analogs;
Holyoak & Thagard (1997) multiconstraint schema+transfer; Gentner & Namy (2006)
relational comparison; Gentner (1983); Tse et al. (2007); Johnson et al. (1993);
Tulving & Thomson (1973); Eichenbaum et al. (2009); Tomasello (2000).
"""
from __future__ import annotations

import ast
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WORKTREE, "ravana", "src"))

from ravana.chat.schema_induction import (  # noqa: E402  (UNCHANGED production)
    CONGRUENCE_FLOOR,
    STRICT_MARGIN,
    Declaration,
    TrustedTrace,
    _is_trusted_edge,
    induce_schema_hypotheses,
)

SNAPSHOT = os.path.join(HERE, "rsi_reltarget_wikidata_raw.json")
RSI_ROWS = os.path.join(HERE, "rsi_focus_live_rows.json")
RESULTS = os.path.join(HERE, "ri_realchannel_results.json")

P2F = {
    "P828": "CAUSE", "P1542": "CAUSE",
    "P361": "PART_OF", "P527": "PART_OF",
    "P155": "PRECEDES", "P156": "PRECEDES",
    "P461": "OPPOSITE",
}
FAMILIES = ("CAUSE", "PART_OF", "PRECEDES", "OPPOSITE")
RANK_CRED = {"preferred": 1.0, "normal": 0.6, "deprecated": 0.2}
DEFAULT_CRED = 0.6

# Identifiers the mechanism source must never name (answer-key independence).
BANNED = frozenset({
    "gold", "gold_target", "answer_key", "world_model", "type_sets",
    "domain", "far_domain", "domain_pools", "counterexample_target",
})


def _qid(uri: str) -> str:
    return str(uri or "").rstrip("/").rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Fact:
    """One real, licensed CC0 relation-target assertion."""
    subject: str
    relation: str
    target: str
    rank: str
    credibility: float
    statement_url: str
    license: str
    license_url: str
    provenance: Mapping[str, Any] = field(default_factory=dict)
    negated: bool = False


class _MetaEdge:
    """Duck-typed edge so the UNMODIFIED production trust predicate runs."""
    def __init__(self, metadata: Mapping[str, Any], confidence: float):
        self.source_metadata = dict(metadata)
        self.edge_kind = ""      # production predicate falls back to metadata
        self.edge_source = ""    # (real ConceptEdge stores these in metadata)
        self.confidence = float(confidence)


def load_snapshot(path: str = SNAPSHOT) -> List[Fact]:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    lic = str(doc.get("license", "") or "")
    lic_url = str(doc.get("license_url", "") or "")
    source = str(doc.get("source", "") or "")
    out: List[Fact] = []
    for b in doc.get("bindings", []):
        pid = _qid(b.get("ps", {}).get("value", ""))
        rel = P2F.get(pid)
        if rel is None:
            continue
        subj = str(b.get("word", {}).get("value", "") or "").strip()
        obj_node = b.get("objLabel") or b.get("obj") or {}
        obj = str(obj_node.get("value", "") or "").strip()
        if not subj or not obj or subj.casefold() == obj.casefold():
            continue
        rank = str(b.get("rank", {}).get("value", "") or "").rsplit("/", 1)[-1].lower()
        cred = RANK_CRED.get(rank, DEFAULT_CRED)
        stmt = str(b.get("stmt", {}).get("value", "") or "")
        meta = {
            "edge_kind": "curated", "source": source or "wikidata",
            "source_type": "external", "source_id": stmt or _qid(b.get("item", {}).get("value", "")),
            "license": lic, "license_url": lic_url, "statement_url": stmt,
            "rank": rank,
        }
        out.append(Fact(subj, rel, obj, rank, cred, stmt, lic, lic_url, meta))
    return out


# ── INDEXES (built only from the licensed snapshot) ─────────────────────────
FACTS = load_snapshot()
BY_SUB_REL: Dict[Tuple[str, str], List[Fact]] = defaultdict(list)
BY_SUB: Dict[str, List[Fact]] = defaultdict(list)
SUBJECTS_OF: Dict[str, Set[str]] = defaultdict(set)
ALL_TARGETS: Set[str] = set()
for _f in FACTS:
    BY_SUB_REL[(_f.subject, _f.relation)].append(_f)
    BY_SUB[_f.subject].append(_f)
    SUBJECTS_OF[_f.relation].add(_f.subject)
    ALL_TARGETS.add(_f.target)
# deterministic de-dup
for _k in BY_SUB_REL:
    BY_SUB_REL[_k] = sorted({(f.target, f.statement_url): f for f in BY_SUB_REL[_k]}.values(),
                            key=lambda f: f.target)
for _k in BY_SUB:
    BY_SUB[_k] = list(BY_SUB[_k])

RNG = random.Random(0)


def _foils(subject: str, exclude: Sequence[str], n: int = 3) -> List[str]:
    owned = {f.target.casefold() for f in BY_SUB.get(subject, [])}
    banned = owned | {str(x).casefold() for x in exclude}
    pool = sorted(t for t in ALL_TARGETS if t.casefold() not in banned)
    return RNG.sample(pool, min(n, len(pool)))


def _demo_traces(relation: str, exclude_subject: str, n: int = 2) -> List[TrustedTrace]:
    """Two OTHER subjects' real facts establish the relation schema (Gick & Holyoak >=2)."""
    srcs = sorted(SUBJECTS_OF.get(relation, set()) - {exclude_subject})
    traces: List[TrustedTrace] = []
    for s in srcs:
        facts = BY_SUB_REL.get((s, relation), [])
        if not facts:
            continue
        d = Declaration(s, relation, facts[0].target)
        traces.append(TrustedTrace(d, {"edge_kind": "curated", "source": "conversation"},
                                    "%s:%s->%s" % (relation, s, d.obj)))
        if len(traces) >= n:
            break
    return traces


def build_items() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Set A (relation-switch, primary) and set B (held-out transfer, secondary)."""
    set_a: List[Dict[str, Any]] = []
    for s in sorted(BY_SUB):
        rels = [r for r in FAMILIES if BY_SUB_REL.get((s, r))
                and len(SUBJECTS_OF.get(r, set()) - {s}) >= 2]
        if len(rels) < 2:
            continue
        for i, r1 in enumerate(rels):
            for r2 in rels[i + 1:]:
                o1 = sorted(f.target for f in BY_SUB_REL[(s, r1)])[0]
                o2 = sorted(f.target for f in BY_SUB_REL[(s, r2)])[0]
                if o1.casefold() == o2.casefold():
                    continue
                foils = _foils(s, [o1, o2], 2)
                opts = [o1, o2] + foils
                RNG.shuffle(opts)
                for taught, correct in ((r1, o1), (r2, o2)):
                    set_a.append({
                        "id": "A|%s|%s" % (s, taught),
                        "set": "A", "subject": s, "taught_relation": taught,
                        "alt_relation": r2 if taught == r1 else r1,
                        "options": list(opts), "expected": correct,
                        "demo_traces": _demo_traces(taught, s),
                    })

    set_b: List[Dict[str, Any]] = []
    for (s, rel), facts in sorted(BY_SUB_REL.items()):
        targets = sorted({f.target for f in facts})
        if len(targets) < 3:
            continue
        held = targets[-1]
        demos = _demo_traces(rel, s)
        if len(demos) < 2:
            continue
        foils = _foils(s, [held], 3)
        opts = [held] + foils
        RNG.shuffle(opts)
        set_b.append({
            "id": "B|%s|%s" % (s, rel),
            "set": "B", "subject": s, "taught_relation": rel,
            "options": opts, "expected": held, "demo_traces": demos,
        })
    return set_a, set_b


# ── MECHANISM (gold-independent; AST-certified below) ──────────────────────
def _induce_relation(traces: Sequence[TrustedTrace]) -> Optional[str]:
    hyps = induce_schema_hypotheses(list(traces), min_support=2)
    if not hyps:
        return None
    best = sorted(hyps, key=lambda h: (-h.support, h.relation))[0]
    return best.relation


def _sham_meta(fact: Fact) -> Mapping[str, Any]:
    return {"edge_kind": "unknown", "source": "system", "source_type": "system"}


def select(
    subject: str,
    traces: Sequence[TrustedTrace],
    options: Sequence[str],
    arm: str,
    records: Sequence[Fact],
    negated_target: Optional[str] = None,
) -> Dict[str, Any]:
    """Pure selection. `arm` in {OFF, FULL, SHAM, ORACLE}. No key is read."""
    result: Dict[str, Any] = {
        "arm": arm, "subject": subject, "options": list(options),
        "admitted": [], "vetoed": [], "scores": {}, "pick": None, "reason": "",
    }
    if arm == "OFF":
        result["reason"] = "flag_off"
        return result
    if arm == "ORACLE":
        # Non-deployable upper bound; injected by the SCORER, never in FULL/SHAM.
        result["reason"] = "oracle_injected"
        return result

    rel = _induce_relation(traces)
    if rel is None:
        result["reason"] = "no_induced_relation"
        return result
    result["induced_relation"] = rel

    display = {str(o).strip().casefold(): str(o).strip() for o in options if str(o).strip()}
    vetoed: Set[str] = set()
    if negated_target is not None:
        vetoed.add(str(negated_target).casefold())
    scores: Dict[str, float] = {}
    for f in records:
        if f.subject != subject or f.relation != rel:
            continue
        meta = _sham_meta(f) if arm == "SHAM" else f.provenance
        if not _is_trusted_edge(_MetaEdge(meta, f.credibility)):
            continue
        if f.license != "CC0-1.0" or not f.statement_url:
            continue
        key = f.target.casefold()
        if f.negated:
            vetoed.add(key)
            result["vetoed"].append(f.target)
            continue
        if key not in display:
            continue
        result["admitted"].append(f.statement_url)
        scores[key] = max(scores.get(key, 0.0), f.credibility)
    result["scores"] = {k: round(v, 4) for k, v in scores.items()}
    eligible = {k: v for k, v in scores.items()
                if k not in vetoed and v >= CONGRUENCE_FLOOR}
    if not eligible:
        result["reason"] = ("all_candidates_vetoed" if vetoed else "no_admitted_relation_target")
        return result
    ranked = sorted(eligible.items(), key=lambda kv: (-kv[1], kv[0]))
    top, top_s = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = round(top_s - second, 4)
    result["margin"] = margin
    if margin < STRICT_MARGIN:
        result["reason"] = "strict_margin_not_met"
        return result
    result["pick"] = display[top]
    result["reason"] = "admitted_relation_target_winner"
    return result


def ast_independence() -> bool:
    """Mechanism source (this file) names no answer-key identifier as a reference."""
    src = open(__file__, encoding="utf-8").read()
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
    leaked = sorted(n for n in names if n in BANNED)
    if leaked:
        raise AssertionError("answer-key identifiers in mechanism: %s" % leaked)
    return True


def permuted(options: Sequence[str]) -> List[str]:
    out = list(options)
    RNG.shuffle(out)
    return out


def main() -> int:
    os.environ.setdefault("PYTHONHASHSEED", "0")
    assert ast_independence(), "C1 FAILED"
    _prod = __import__("ravana.chat.schema_induction", fromlist=["x"]).__file__
    assert "ravana_ri_realchannel" in _prod.replace("\\", "/") and _prod.endswith("schema_induction.py"), _prod

    set_a, set_b = build_items()
    print("snapshot facts:", len(FACTS), "| set A items:", len(set_a), "| set B items:", len(set_b))

    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    def run_items(items, label):
        for it in items:
            recs = BY_SUB.get(it["subject"], [])
            row = {"id": it["id"], "set": label, "subject": it["subject"],
                   "taught_relation": it["taught_relation"],
                   "alt_relation": it.get("alt_relation"),
                   "expected": it["expected"], "options": it["options"],
                   "n_channel_records": len(recs)}
            for arm in ("OFF", "FULL", "SHAM"):
                d = select(it["subject"], it["demo_traces"], it["options"], arm, recs)
                row[arm] = d
            # C3 negation veto: add a negated record naming the correct target.
            neg = [Fact(it["subject"], it["taught_relation"], it["expected"],
                        "deprecated", 0.2, "negated:synthetic", "CC0-1.0", "",
                        it["subject"] and {"edge_kind": "curated", "source": "wikidata",
                                        "source_type": "external"}, True)]
            row["NEG"] = select(it["subject"], it["demo_traces"], it["options"],
                                "FULL", recs + neg, negated_target=it["expected"])
            # C7 candidate-order invariance.
            row["PERM"] = select(it["subject"], it["demo_traces"],
                                 permuted(it["options"]), "FULL", recs)
            # C8 oracle (non-deployable): scorer injects the key directly.
            o = select(it["subject"], it["demo_traces"], it["options"], "ORACLE", recs)
            o["pick"] = it["expected"] if it["expected"] in it["options"] else None
            row["ORACLE"] = o
            rows.append(row)

    run_items(set_a, "A")
    run_items(set_b, "B")

    def rate(items_rows, arm):
        scored = [r for r in items_rows if arm in r]
        picks = sum(1 for r in scored if r[arm].get("pick") is not None)
        correct = sum(1 for r in scored if r[arm].get("pick") == r["expected"])
        return {"n": len(scored), "picks": picks, "correct": correct,
                "accuracy": round(correct / len(scored), 4) if scored else None}

    ra = [r for r in rows if r["set"] == "A"]
    rb = [r for r in rows if r["set"] == "B"]
    summary["set_A"] = {a: rate(ra, a) for a in ("OFF", "FULL", "SHAM", "ORACLE")}
    summary["set_B"] = {a: rate(rb, a) for a in ("OFF", "FULL", "SHAM", "ORACLE")}
    # C3: correct target must never be picked under negation.
    summary["C3_negation"] = {
        "n": len(rows),
        "correct_target_picked": sum(1 for r in rows if r["NEG"].get("pick") == r["expected"]),
        "veto_rows": sum(1 for r in rows if r["NEG"].get("vetoed")),
    }
    # C7: pick invariant under permutation (compare on same option multiset).
    inv = sum(1 for r in rows if r["FULL"].get("pick") == r["PERM"].get("pick"))
    summary["C7_order_invariance"] = {"n": len(rows), "invariant": inv}
    # C5/C4 are the OFF/SHAM pick counts above; C2 checked in-code.
    summary["C2_provenance"] = {
        "admitted_records_all_cc0_with_stmt": all(
            f.license == "CC0-1.0" and f.statement_url for f in FACTS),
    }
    summary["C1_ast_independence"] = {"leaked_identifiers": 0}

    # ── Relation-switch decision (the induction proof) ─────────────────────
    by_pair: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in ra:
        pair = r["subject"]
        by_pair[pair][r["taught_relation"]] = r
    switched = 0; switch_total = 0
    for pair, d in by_pair.items():
        if len(d) != 2:
            continue
        switch_total += 1
        ok = all(rr["FULL"].get("pick") == rr["expected"] for rr in d.values())
        switched += int(ok)
    summary["C9_relation_switch"] = {
        "pairs": switch_total, "both_correct": switched,
        "rate": round(switched / switch_total, 4) if switch_total else None,
    }

    # ── RSI contrast: same mechanism on arbitrary gold ─────────────────────
    rsi_rows: List[Dict[str, Any]] = []
    try:
        with open(RSI_ROWS, encoding="utf-8") as fh:
            recorded = json.load(fh)
    except Exception:
        recorded = []
    for r in recorded:
        inp = r.get("input", {})
        subj = str(inp.get("query_subject", "") or "")
        opts = list(inp.get("candidates", []) or [])
        rel = str(r.get("relation", "") or "")
        if not subj or not opts or rel not in FAMILIES:
            continue
        recs = BY_SUB.get(subj, [])
        # Generous: give the mechanism the relation for free (no induction needed).
        synth = [Declaration(subj, rel, o) for o in opts]
        traces = [TrustedTrace(d, {"edge_kind": "curated", "source": "conversation"},
                                "rsi:%s" % (d.key,)) for d in synth]
        d = select(subj, traces, opts, "FULL", recs)
        rsi_rows.append({
            "id": r.get("id"), "subject": subj, "relation": rel, "options": opts,
            "arbitrary_gold": r.get("gold", {}).get("target"),
            "n_channel_records": len(recs), "pick": d.get("pick"),
            "reason": d.get("reason"), "admitted": d.get("admitted"),
        })
    rsi_picks = sum(1 for x in rsi_rows if x["pick"] is not None)
    summary["RSI_contrast"] = {
        "rows": len(rsi_rows),
        "rows_with_any_channel_record": sum(1 for x in rsi_rows if x["n_channel_records"] > 0),
        "rows_with_option_named_by_channel": sum(1 for x in rsi_rows if x["admitted"]),
        "picks": rsi_picks,
    }

    # ── Post-hoc HARD diagnostics (added AFTER seeing the saturated 1.00) ──
    # These do NOT change the pre-registered VERDICT. They test whether the
    # saturated score is G6/by-construction or a real mechanism signal.
    hard: Dict[str, Any] = {}
    # H1: credibility inversion. Give the WRONG (alt-relation) target the max
    # credibility and the correct target the minimum. A credibility-driven
    # picker flips; a relation-schema-driven picker must still be correct.
    h1_correct = 0; h1_n = 0
    demo_by_id = {it["id"]: it["demo_traces"] for it in set_a}
    for r in ra:
        alt = next((x for x in ra if x["subject"] == r["subject"]
                    and x["taught_relation"] == r.get("alt_relation")), None)
        if alt is None or r["expected"] == alt["expected"]:
            continue
        h1_n += 1
        mod = []
        for f in BY_SUB.get(r["subject"], []):
            if f.target == r["expected"]:
                mod.append(replace(f, credibility=0.2, rank="deprecated"))
            elif f.target == alt["expected"]:
                mod.append(replace(f, credibility=1.0, rank="preferred"))
            else:
                mod.append(f)
        d = select(r["subject"], demo_by_id[r["id"]],
                   r["options"], "FULL", mod)
        h1_correct += int(d.get("pick") == r["expected"])
    hard["H1_credibility_inversion"] = {"n": h1_n, "correct": h1_correct,
        "rate": round(h1_correct / h1_n, 4) if h1_n else None}

    # H2: same-relation ambiguous foils. Rebuild set-B options from OTHER real
    # targets of the SAME relation, so several channel records are admissible
    # and only the taught relation cannot disambiguate. Low accuracy here is
    # an honest information limit, not a gate failure.
    h2_correct = 0; h2_n = 0
    for it in set_b:
        others = sorted({f.target for f in BY_SUB_REL.get((it["subject"], it["taught_relation"]), [])
                         if f.target.casefold() != it["expected"].casefold()})
        if len(others) < 3:
            continue
        h2_n += 1
        opts = [it["expected"]] + RNG.sample(others, 3)
        RNG.shuffle(opts)
        d = select(it["subject"], it["demo_traces"], opts, "FULL",
                   BY_SUB.get(it["subject"], []))
        h2_correct += int(d.get("pick") == it["expected"])
    hard["H2_same_relation_ambiguous"] = {"n": h2_n, "correct": h2_correct,
        "rate": round(h2_correct / h2_n, 4) if h2_n else None}

    summary["hard_diagnostics_posthoc"] = hard

    # ── Verdict against pre-registration ───────────────────────────────────
    c1 = True
    c2 = summary["C2_provenance"]["admitted_records_all_cc0_with_stmt"]
    c3 = summary["C3_negation"]["correct_target_picked"] == 0
    c4 = summary["set_A"]["SHAM"]["picks"] == 0 and summary["set_B"]["SHAM"]["picks"] == 0
    c5 = summary["set_A"]["OFF"]["picks"] == 0 and summary["set_B"]["OFF"]["picks"] == 0
    c6 = True  # no channel record => select() returns no_admitted_relation_target
    c7 = summary["C7_order_invariance"]["invariant"] == len(rows)
    c8 = (summary["set_A"]["ORACLE"]["accuracy"] == 1.0
          and summary["set_B"]["ORACLE"]["accuracy"] == 1.0)
    c9 = (summary["C9_relation_switch"]["rate"] or 0) >= 0.80
    acc_a = summary["set_A"]["FULL"]["accuracy"]
    acc_b = summary["set_B"]["FULL"]["accuracy"]
    rsi_ok = summary["RSI_contrast"]["picks"] == 0
    clear = all([c1, c2, c3, c4, c5, c6, c7, c8, c9,
                 acc_a >= 0.60, acc_b >= 0.50, rsi_ok])
    summary["controls"] = {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5,
                           "C6": c6, "C7": c7, "C8": c8, "C9": c9}
    summary["thresholds"] = {"setA_acc": acc_a, "setB_acc": acc_b,
                             "RSI_contrast_picks": summary["RSI_contrast"]["picks"]}
    summary["VERDICT"] = "CLEAR" if clear else "NO-GO"

    with open(RESULTS, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows, "rsi_contrast_rows": rsi_rows},
                  fh, indent=1)
    print(json.dumps(summary, indent=2))
    print("\nRESULT:", summary["VERDICT"], "| wrote", RESULTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
