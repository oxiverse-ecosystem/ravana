"""RSI-CC0 new-benchmark tests. No engine boot, no network, no weight writes."""
import hashlib
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "ravana", "src"),
           os.path.join(ROOT, "scratch")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import measure_rsi_cc0 as cc0  # noqa: E402
import measure_learn5_rsi as shipped  # noqa: E402


@pytest.fixture(scope="module")
def bank():
    return cc0.build_items()


def test_bank_is_valid_and_both_pools_large(bank):
    assert cc0.validate_items(bank) == []
    pools = {}
    for it in bank:
        pools[it["pool"]] = pools.get(it["pool"], 0) + 1
    assert pools["primary"] >= 40 and pools["sealed"] >= 40


def test_gold_is_real_cc0_fact_with_statement(bank):
    for it in bank:
        facts = cc0._real_facts(it["near"]["subject"], it["relation"])
        assert it["near"]["gold_target"] in {f.target for f in facts}
        assert it["source_license"] == "CC0-1.0"
        assert it["statement_urls"]


def test_options_are_channel_vocabulary(bank):
    import ri_realchannel_probe as probe
    channel = probe.ALL_TARGETS | set(probe.BY_SUB)
    for it in bank:
        # Graded near/far options are all real channel TARGETS.
        for cond in ("near", "far"):
            assert set(it[cond]["candidates"]) <= probe.ALL_TARGETS
        # The foil set deliberately includes one demonstrated channel ENTITY
        # (subject or target) so the naive surface matcher fails C2; no answer
        # key is included.
        for cond in ("foil", "negative"):
            assert set(it[cond]["candidates"]) <= channel


def test_demos_never_contain_query_subject(bank):
    for it in bank:
        demo_subjects = {s for s, _o in it["demo_pairs"]}
        for cond in ("near", "far"):
            assert it[cond]["subject"] not in demo_subjects


def test_prototype_49_item_subset_preserved():
    # The conservative >=3-target prototype is a strict sub-bank.
    proto = {it["cc0_id"] for it in cc0.build_items(min_targets=cc0.PROTOTYPE_MIN_TARGETS)}
    full = {it["cc0_id"] for it in cc0.build_items()}
    assert len(proto) == 49
    assert proto <= full


def test_answer_key_independence_ast():
    assert cc0.ast_independence() is True


def test_world_model_never_passed_to_backend():
    import inspect
    # The byte-identical shipped call passes only the four declared arguments;
    # the deployable RealBackend.present() never reads item['world_model'].
    src = inspect.getsource(shipped.RSIComponent.run_item)
    assert "self.backend.present(demo_triples, item, k, condition)" in src
    live_src = inspect.getsource(shipped.RealBackend.present)
    assert "world_model" not in live_src
    harness_src = inspect.getsource(shipped.RSIComponent.run_item)
    assert "item[\"world_model\"]" in harness_src  # scoring oracle only, arm-dependent


def test_frozen_gate_surfaces_are_identical_objects():
    for name in ("TH", "grade", "run_sweep", "summarize", "instrument_controls",
                 "decide", "statistics"):
        assert getattr(cc0, name) is getattr(shipped, name)
    ident, digests = cc0._gate_bytes_identity()
    assert ident is True
    assert "scripts/measure_learn5_rsi.py" in digests


def test_manifest_hash_newline_normalised(tmp_path):
    orig = cc0.SNAPSHOT
    try:
        base = cc0.snapshot_digest()
        crlf = tmp_path / "snapshot_crlf.json"
        with open(orig, "rb") as fh:
            raw = fh.read()
        with open(crlf, "wb") as fh:
            fh.write(raw.replace(b"\n", b"\r\n"))
        cc0.SNAPSHOT = str(crlf)
        assert cc0.snapshot_digest() == base
    finally:
        cc0.SNAPSHOT = orig


def test_grader_fixed_vectors_unchanged():
    # Fixed vectors from the shipped control C8, executed against the frozen
    # byte-identical grader.
    def gv(cond, ans, gold_rel, gold_target, should_reject=False):
        rec = {"condition": cond, "verdict": ans["verdict"], "output": ans,
               "gold": {"relation": gold_rel, "target": gold_target,
                        "should_reject": should_reject}}
        return shipped.grade(rec)["flags"]["correct"]
    assert gv("near", {"verdict": "match", "relation": "CAUSE", "target": "fires"},
              "CAUSE", "fires")
    assert not gv("near", {"verdict": "match", "relation": "PART_OF", "target": "fires"},
                  "CAUSE", "fires")
    assert not gv("near", {"verdict": "match", "relation": "CAUSE", "target": "sparks"},
                  "CAUSE", "fires")
    assert gv("foil", {"verdict": "reject", "relation": None, "target": None},
              "CAUSE", None, True)
    assert not gv("foil", {"verdict": "match", "relation": "CAUSE", "target": "x"},
                  "CAUSE", None, True)
