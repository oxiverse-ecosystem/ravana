import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import locomo_replay as replay
from scripts import locomo_failure_audit as audit


def test_compare_still_writes_output(tmp_path, monkeypatch):
    sample = [{"qa": [{"question": "Where?", "answer": "here", "category": 1}]}]
    data = tmp_path / "data.json"
    data.write_text(json.dumps(sample), encoding="utf-8")
    monkeypatch.setattr(replay, "DATA", str(data))
    engine = SimpleNamespace(process_turn=lambda q: "here")
    monkeypatch.setattr(replay, "load_snapshot", lambda p: {"n_records": 1})
    monkeypatch.setattr(replay, "isolated_row", lambda p, cid: replay._ask_row(engine, cid, sample[0]["qa"][0]))
    base = tmp_path / "base.jsonl"
    base.write_text(json.dumps({"case_id": "conv0_q1", "question": "Where?",
                                "gold": "here", "category": 1, "response": "here",
                                "exact": 1.0, "f1": 1.0}) + "\n", encoding="utf-8")
    out = tmp_path / "run" / "cases.jsonl"
    args = SimpleNamespace(failed_from="", limit=0, compare=str(base), out=str(out))
    assert replay.do_ask(str(tmp_path), args) == 0
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8"))["case_id"] == "conv0_q1"


def sample_and_rows():
    sample = {"qa": [{"question": "Where?", "answer": "here", "category": 1,
                       "evidence": ["D1:1; D1:2"]},
                      {"question": "Who?", "answer": "Nia", "category": 3, "evidence": []}],
              "conversation": {"session_1_date_time": "May 2023", "session_1": [
                  {"dia_id": "D1:1", "speaker": "Nia", "text": "I am here."},
                  {"dia_id": "D1:2", "speaker": "Sol", "text": "Hello.", "blip_caption": "a tree"}]}}
    rows = [{"case_id": cid, "question": qa["question"], "gold": str(qa["answer"]),
             "category": qa["category"], "response": "here", "exact": 1.0, "f1": 0.2}
            for cid, qa in audit.qa_index(sample).items()]
    return sample, rows


def test_composite_empty_missing_and_ambiguous_evidence():
    sample, rows = sample_and_rows()
    rows[0]["recall"] = {"winner_text": "I am here."}
    cases = audit.audit_rows(sample, rows)
    assert [r["evidence_id"] for r in cases[0]["cited_evidence"]] == ["D1:1", "D1:2"]
    assert cases[0]["retrieved_evidence"][0]["sources"][0]["speaker"] == "Nia"
    assert cases[0]["cohort"] == "low_f1_pass"
    assert cases[1]["annotation_status"] == "empty"
    assert cases[0]["failure_stage"] == "unresolved"
    turns = audit.dialogue_index(sample)
    assert audit.resolve_annotations(["D9:1"], turns)[0]["status"] == "missing"
    turns["D2:1"] = dict(turns["D1:1"], evidence_id="D2:1")
    assert audit.locate_excerpts(rows[0]["recall"], turns)[0]["status"] == "ambiguous"


def test_ledger_keeps_unmeasured_and_rejects_drift():
    sample, rows = sample_and_rows()
    rows[0]["measurement_source"] = "old"
    updated = dict(rows[1], response="Nia", f1=1.0)
    merged = audit.merge_ledger(rows, [updated], sample, "new")
    assert len(merged) == 2
    assert merged[0]["measurement_source"] == "old"
    assert merged[0]["measured_this_cycle"] is False
    assert merged[1]["measurement_source"] == "new"
    with pytest.raises(ValueError, match="duplicate"):
        audit.merge_ledger(rows, [updated, updated], sample, "new")
    with pytest.raises(ValueError, match="question drift"):
        audit.merge_ledger(rows, [dict(updated, question="Changed?")], sample, "new")
    with pytest.raises(ValueError, match="membership"):
        audit.merge_ledger(rows[:1], [updated], sample, "new")


def test_diff_membership_gains_losses_and_f1():
    _, rows = sample_and_rows()
    rows[1]["exact"] = 0
    updated = [dict(rows[0], exact=0, f1=0), dict(rows[1], exact=1)]
    delta = audit.diff_rows(rows, updated)
    assert delta["recovered"] == ["conv0_q2"]
    assert delta["lost"] == ["conv0_q1"]
    assert delta["f1_decreases"][0]["case_id"] == "conv0_q1"
    assert audit.diff_rows(rows, updated[:1])["unmeasured"] == ["conv0_q2"]


def test_interrupted_run_retains_completed_row(tmp_path, monkeypatch):
    sample, rows = sample_and_rows()
    data = tmp_path / "data.json"
    data.write_text(json.dumps([sample]), encoding="utf-8")
    monkeypatch.setattr(replay, "DATA", str(data))
    monkeypatch.setattr(replay, "load_snapshot", lambda p: {"n_records": 2})

    def ask(path, cid):
        if cid == "conv0_q2":
            raise KeyboardInterrupt()
        return rows[0]

    monkeypatch.setattr(replay, "isolated_row", ask)
    out = tmp_path / "run" / "cases.jsonl"
    args = SimpleNamespace(failed_from="", limit=0, compare="", out=str(out))
    with pytest.raises(KeyboardInterrupt):
        replay.do_ask(str(tmp_path), args)
    assert audit.read_rows(out) == rows[:1]
    assert json.loads((out.parent / "summary.json").read_text())["status"] == "interrupted"


def test_stale_snapshot_rejected_before_engine(tmp_path, monkeypatch):
    with (tmp_path / replay.SNAP_NAME).open("wb") as fh:
        pickle.dump({"sig": "old"}, fh)
    monkeypatch.setattr(replay, "_sig", lambda: "new")
    with pytest.raises(SystemExit, match="STALE"):
        replay.load_snapshot(str(tmp_path))


def test_resource_changes_invalidate_context(tmp_path, monkeypatch):
    data = tmp_path / "dataset.json"
    data.write_text("[]")
    resource = tmp_path / "resource.txt"
    resource.write_text("v1")
    manifest = tmp_path / "resources.json"
    manifest.write_text(json.dumps([str(resource)]))
    monkeypatch.setattr(replay, "DATA", str(data))
    monkeypatch.setattr(replay, "_sig", lambda: "fixed")
    monkeypatch.setenv("RAVANA_OFFLINE", "1")
    snapshot = {"sig": "fixed", "resource_manifest": str(manifest),
                "context": replay.snapshot_context(manifest)}
    with (tmp_path / replay.SNAP_NAME).open("wb") as fh:
        pickle.dump(snapshot, fh)
    assert replay.load_snapshot(str(tmp_path))["sig"] == "fixed"
    resource.write_text("v2")
    with pytest.raises(SystemExit, match="context/resources"):
        replay.load_snapshot(str(tmp_path))


def test_worker_uses_disposable_store_per_question(tmp_path, monkeypatch):
    source = tmp_path / "baseline"
    source.mkdir()
    (source / "state.txt").write_text("baseline")
    monkeypatch.setattr(replay, "_ROOT", str(tmp_path))
    directories = []

    def run(command, cwd, env, check, timeout):
        store = Path(env["RAVANA_DATA_DIR"])
        directories.append(store)
        assert store != source
        assert (store / "state.txt").read_text() == "baseline"
        (store / "state.txt").write_text("mutated")
        output = Path(command[command.index("--out") + 1])
        output.parent.mkdir()
        cid = command[command.index("--case-id") + 1]
        output.write_text(json.dumps({"case_id": cid}) + "\n")
        assert check and timeout == 120

    monkeypatch.setattr(replay.subprocess, "run", run)
    for cid in ("conv0_q2", "conv0_q1", "conv0_q2"):
        assert replay.isolated_row(str(source), cid)["case_id"] == cid
    assert len(set(directories)) == 3
    assert (source / "state.txt").read_text() == "baseline"
    assert not any(p.exists() for p in directories)


def test_historical_grading_is_not_equality():
    assert replay.grade("Yes — unrelated material", "Yes; it's classical music")[0] == 1
    assert replay.grade("prefix here suffix", "here", mode="strict")[0] == 1


def test_truncated_tail_recovery_is_explicit(tmp_path):
    _, rows = sample_and_rows()
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(rows[0]) + '\n{"case_id": "conv0_q2",', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        audit.read_rows(path)
    with pytest.warns(RuntimeWarning, match="incomplete final line"):
        assert audit.read_rows(path, recover_tail=True) == rows[:1]
    path.write_text('{broken}\n' + json.dumps(rows[0]) + '\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        audit.read_rows(path, recover_tail=True)