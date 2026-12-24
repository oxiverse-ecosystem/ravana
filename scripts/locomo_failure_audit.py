"""Evaluation-only provenance joins and complete cycle ledgers; no runtime imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "benchmarks" / "locomo" / "locomo10.json"


def read_rows(path, recover_tail=False):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    if not recover_tail or line.endswith("\n"):
                        raise
                    warnings.warn(f"Discarded incomplete final line in {path}; completed rows retained", RuntimeWarning)
    index_rows(rows)
    return rows


def index_rows(rows):
    result = {}
    for row in rows:
        cid = row["case_id"]
        if cid in result:
            raise ValueError(f"duplicate case: {cid}")
        result[cid] = row
    return result


def qa_index(sample):
    eligible = [q for q in sample["qa"]
                if q.get("question") is not None and q.get("answer") is not None]
    return {f"conv0_q{i}": q for i, q in enumerate(eligible, 1)}


def validate_rows(rows, sample, complete=False):
    expected = qa_index(sample)
    actual = index_rows(rows)
    if complete and actual.keys() != expected.keys():
        raise ValueError("complete ledger membership differs from dataset")
    for cid, row in actual.items():
        if cid not in expected:
            raise ValueError(f"unknown case: {cid}")
        qa = expected[cid]
        for field, value in (("question", qa["question"]), ("gold", str(qa["answer"])),
                             ("category", qa.get("category"))):
            if row.get(field) != value:
                raise ValueError(f"{cid}: {field} drift")


def merge_ledger(base, measured, sample, source):
    validate_rows(base, sample, complete=True)
    validate_rows(measured, sample)
    updates = index_rows(measured)
    result = []
    for old in base:
        cid = old["case_id"]
        row = dict(updates.get(cid, old))
        row["measured_this_cycle"] = cid in updates
        if cid in updates:
            row["measurement_source"] = source
        result.append(row)
    return result


def diff_rows(base, measured):
    a, b = index_rows(base), index_rows(measured)
    common = sorted(a.keys() & b.keys())
    drift = [c for c in common if any(a[c].get(k) != b[c].get(k)
                                     for k in ("question", "gold", "category"))]
    if drift:
        raise ValueError(f"case identity drift: {drift}")
    return {
        "matched_n": len(common), "unmeasured": sorted(a.keys() - b.keys()),
        "new_ids": sorted(b.keys() - a.keys()),
        "recovered": [c for c in common if a[c]["exact"] != 1 and b[c]["exact"] == 1],
        "lost": [c for c in common if a[c]["exact"] == 1 and b[c]["exact"] != 1],
        "f1_decreases": [{"case_id": c, "old": a[c]["f1"], "new": b[c]["f1"]}
                         for c in common if b[c]["f1"] < a[c]["f1"]],
        "changed": [c for c in common if any(a[c].get(k) != b[c].get(k)
                                            for k in ("response", "exact", "f1"))],
    }


def dialogue_index(sample):
    turns = {}
    conv = sample["conversation"]
    for key, session in conv.items():
        if not re.fullmatch(r"session_\d+", key):
            continue
        number = int(key.split("_")[1])
        for position, turn in enumerate(session, 1):
            did = turn.get("dia_id")
            if not did or did in turns:
                raise ValueError(f"missing/duplicate dialogue ID: {did}")
            turns[did] = {"conversation": 0, "session": number, "turn": position,
                          "evidence_id": did, "speaker": turn.get("speaker"),
                          "text": turn.get("text", ""), "caption": turn.get("blip_caption"),
                          "session_date": conv.get(f"{key}_date_time")}
    return turns


def resolve_annotations(annotations, turns):
    result = []
    for annotation in annotations or []:
        for part in re.split(r"\s*[;,]\s*", annotation):
            did = part.strip()
            result.append({"annotation": annotation, "evidence_id": did,
                           "status": "resolved" if did in turns else "missing",
                           "source": turns.get(did)})
    return result


def locate_excerpts(recall, turns):
    excerpts = []
    if recall.get("winner_text"):
        excerpts.append(recall["winner_text"])
    excerpts.extend(recall.get("members") or [])
    result = []
    for excerpt in excerpts:
        matches = [t for t in turns.values() if excerpt and excerpt in t["text"]]
        result.append({"excerpt": excerpt, "method": "literal_trace_span",
                       "status": "unique" if len(matches) == 1 else "ambiguous" if matches else "unresolved",
                       "sources": matches})
    return result


def audit_rows(sample, rows, low_f1=0.5):
    validate_rows(rows, sample, complete=True)
    questions, turns = qa_index(sample), dialogue_index(sample)
    result = []
    for row in rows:
        qa = questions[row["case_id"]]
        recall = row.get("recall") or {}
        cited = resolve_annotations(qa.get("evidence"), turns)
        located = locate_excerpts(recall, turns)
        cohort = "miss" if row["exact"] != 1 else "low_f1_pass" if row["f1"] < low_f1 else "pass"
        result.append({**row, "cohort": cohort, "cited_evidence": cited,
                       "annotation_status": "empty" if not cited else
                       "missing" if any(c["status"] == "missing" for c in cited) else "resolved",
                       "retrieved_evidence": located,
                       "failure_stage": "unresolved" if cohort != "pass" else "not_assessed",
                       "root_cause_confidence": "unresolved",
                       "hypothesis": "Inspect source-bound selection, argument binding, inference support and realization separately; trace does not establish a causal stage.",
                       "diagnostic_gaps": [name for name, value in
                                           (("ranked_candidates", recall.get("ranked_top")),
                                            ("temporal_provenance", row.get("temporal_provenance")))
                                           if value is None]})
    return result


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# LoCoMo provenance audit", "", "```json", json.dumps(report["summary"], indent=2), "```", "",
             "Evaluation-only joins. Unresolved stages are not causal diagnoses.", ""]
    for row in report["cases"]:
        lines += [f"## {row['case_id']} — {row['cohort']}",
                  f"Q: {row['question']}", f"Gold: {row['gold']}", f"Reply: {row['response']}",
                  f"Exact={row['exact']}; F1={row['f1']:.4f}; stage={row['failure_stage']}"]
        if row.get("review"):
            lines.append(f"Review: {row['review']}")
        for evidence in row["cited_evidence"]:
            source = evidence["source"]
            lines.append(f"- {evidence['evidence_id']}: " +
                         (f"{source['speaker']} ({source['session_date']}): {source['text']} [caption: {source['caption']}]"
                          if source else "MISSING"))
        if not row["cited_evidence"]:
            lines.append("- EMPTY evidence annotation; no support invented.")
        for evidence in row["retrieved_evidence"]:
            lines.append(f"- Trace span ({evidence['status']}): {evidence['excerpt']} -> " +
                         ", ".join(f"{s['evidence_id']} ({s['speaker']})" for s in evidence["sources"]))
        lines.append("")
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--low-f1", type=float, default=0.5)
    ap.add_argument("--updates", help="partial trace to merge into the complete input ledger")
    ap.add_argument("--reviews", type=Path, help="evaluation-only manual review, bound to input trace hash")
    ap.add_argument("--recover-tail", action="store_true", help="explicitly recover completed rows from a truncated updates trace")
    args = ap.parse_args()
    sample = json.loads(args.data.read_text(encoding="utf-8"))[0]
    rows = read_rows(args.trace)
    for row in rows:
        row.setdefault("measurement_source", args.trace)
    delta = None
    if args.updates:
        updates = read_rows(args.updates, recover_tail=args.recover_tail)
        delta = diff_rows(rows, updates)
        rows = merge_ledger(rows, updates, sample, args.updates)
    cases = audit_rows(sample, rows, args.low_f1)
    trace_hash = hashlib.sha256(Path(args.trace).read_bytes()).hexdigest()
    if args.reviews:
        reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
        if args.updates or reviews["trace_sha256"] != trace_hash:
            raise ValueError("manual reviews require their original, unchanged trace")
        indexed = index_rows(cases)
        for cid, review in reviews["cases"].items():
            if cid not in indexed:
                raise ValueError(f"unknown reviewed case: {cid}")
            indexed[cid].update({k: review[k] for k in
                                 ("failure_stage", "root_cause_confidence", "hypothesis", "review")})
    summary = {"n": len(cases), "hits": sum(r["exact"] for r in cases),
               "exact": sum(r["exact"] for r in cases) / len(cases),
               "f1": sum(r["f1"] for r in cases) / len(cases),
               "misses": sum(r["cohort"] == "miss" for r in cases),
               "low_f1_passes": sum(r["cohort"] == "low_f1_pass" for r in cases),
               "empty_annotations": sum(r["annotation_status"] == "empty" for r in cases),
               "missing_annotations": sum(r["annotation_status"] == "missing" for r in cases)}
    summary["manually_reviewed"] = sum("review" in r for r in cases)
    report = {"protocol": "local-legacy-conv0-v1", "seed": 42, "low_f1_threshold": args.low_f1,
              "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "trace": args.trace, "trace_sha256": trace_hash,
              "updates": args.updates, "tail_recovery_requested": args.recover_tail,
              "summary": summary, "diff": delta, "cases": cases}
    write_report(args.out, report)
    ledger = args.out.with_suffix(".jsonl")
    ledger.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()