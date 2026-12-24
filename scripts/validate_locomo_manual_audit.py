"""Local evidence checks: python -m pytest scripts/validate_locomo_manual_audit.py -q -s.

Requires the supplied local trace, dataset and regenerated audit artifacts. Kept
outside automatic unit-test discovery because these inputs are not distributed
in Git. Missing inputs fail explicitly; no checks are skipped or weakened.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from scripts.locomo_failure_audit import dialogue_index, read_rows, validate_rows


ROOT = Path(__file__).resolve().parents[1]


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        assert key not in result, f"duplicate JSON key: {key}"
        result[key] = value
    return result


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


@pytest.fixture(scope="module")
def artifacts():
    report = load_json(ROOT / "reports/locomo_step1_audit.json")
    reviews = load_json(ROOT / "reports/locomo_step1_reviews.json")
    dataset = ROOT / "data/benchmarks/locomo/locomo10.json"
    sample = load_json(dataset)[0]
    trace = ROOT / report["trace"]
    rows = read_rows(trace)
    return report, reviews, dataset, sample, trace, rows


def test_frozen_identity_and_scores(artifacts):
    report, reviews, dataset, sample, trace, rows = artifacts
    assert hashlib.sha256(trace.read_bytes()).hexdigest() == reviews["trace_sha256"]
    assert report["trace_sha256"] == reviews["trace_sha256"]
    assert report["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert report["protocol"] == "local-legacy-conv0-v1"
    assert report["seed"] == 42
    assert report["low_f1_threshold"] == 0.5
    validate_rows(rows, sample, complete=True)
    validate_rows(report["cases"], sample, complete=True)
    baseline = {r["case_id"]: r for r in rows}
    ledger = read_rows(ROOT / "reports/locomo_step1_audit.jsonl")
    validate_rows(ledger, sample, complete=True)
    for row in report["cases"] + ledger:
        for key, value in baseline[row["case_id"]].items():
            assert row[key] == value, (row["case_id"], key)
    summary = report["summary"]
    assert summary["n"] == 154
    assert summary["hits"] == 80
    assert summary["exact"] == 80 / 154
    assert summary["f1"] == pytest.approx(0.3597793486762869, abs=1e-15)


def test_complete_manual_coverage_and_explicit_uncertainty(artifacts):
    report, reviews, _, _, _, rows = artifacts
    targets = {r["case_id"] for r in rows if r["exact"] != 1 or r["f1"] < 0.5}
    assert len(targets) == 106
    assert set(reviews["cases"]) == targets | {"conv0_q64", "conv0_q140"}
    actual = {r["case_id"]: r for r in report["cases"]}
    cohorts = Counter(actual[c]["cohort"] for c in targets)
    assert cohorts == {"miss": 74, "low_f1_pass": 32}
    assert report["summary"]["manually_reviewed"] == 108
    for cid, review in reviews["cases"].items():
        for field in ("failure_stage", "root_cause_confidence", "hypothesis", "review"):
            assert review[field].strip(), (cid, field)
            assert actual[cid][field] == review[field], (cid, field)
        assert review["failure_stage"] not in {"unresolved", "not_assessed"}
        assert review["root_cause_confidence"].startswith(("high", "medium"))
        if cid in targets:
            assert "unresolved" in review["root_cause_confidence"], cid
    print(f"Manual coverage: {cohorts}; retained ordinary passes: 2; total reviews: 108")


def test_all_annotation_and_manual_source_ids_resolve(artifacts):
    report, reviews, _, sample, _, _ = artifacts
    turns = dialogue_index(sample)
    empty = []
    reference_count = 0
    for row in report["cases"]:
        if not row["cited_evidence"]:
            empty.append(row["case_id"])
        for evidence in row["cited_evidence"]:
            assert evidence["status"] == "resolved"
            assert evidence["source"] == turns[evidence["evidence_id"]]
        for located in row["retrieved_evidence"]:
            for source in located["sources"]:
                assert source == turns[source["evidence_id"]]
                assert located["excerpt"] in source["text"]
    assert set(empty) == {"conv0_q31", "conv0_q47"}
    assert report["summary"]["empty_annotations"] == 2
    assert report["summary"]["missing_annotations"] == 0
    for cid, review in reviews["cases"].items():
        ids = set(re.findall(r"\bD\d+:\d+\b", review["review"]))
        assert ids, cid
        assert ids <= turns.keys(), (cid, ids - turns.keys())
        reference_count += len(ids)
    print(f"Manual case/source links: {reference_count}; unknown source IDs: 0")


def test_duplicate_review_keys_are_rejected():
    with pytest.raises(AssertionError, match="duplicate JSON key"):
        json.loads('{"conv0_q1": {}, "conv0_q1": {}}', object_pairs_hook=unique_object)