"""The resume guard: a checkpoint from a different source tree must be refused.

2026-12-06: ARBITRATION, SHAM and M1+M2+M3 were scored before PR #596, OFF and
OFF2 after it. Every arm reported `status=OK` and the comparison between them
was invalid. Nothing in a checkpoint recorded which build produced it, so a
resume happily stitched two codebases into one arm.

`load_checkpoints` now compares the recorded fingerprint against the current one
and raises unless the caller explicitly opts in.
"""
import json
import os
import sys

import pytest

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (PROJ, os.path.join(PROJ, "scripts"), os.path.join(PROJ, "scratch"),
           os.path.join(PROJ, "ravana", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_fingerprint as bfp          # noqa: E402
import m123_combined_runner as mcr       # noqa: E402


BUILD_A = {"rev": "a" * 40, "digest": "aaaaaaaaaaaaaaaa", "files": 120, "dirty": False}
BUILD_B = {"rev": "b" * 40, "digest": "bbbbbbbbbbbbbbbb", "files": 120, "dirty": False}


def _write_checkpoint(cp_dir, iid, seq, build):
    os.makedirs(cp_dir, exist_ok=True)
    rec = {
        "schema": mcr.CHECKPOINT_SCHEMA,
        "item_id": iid,
        "seq": seq,
        "rows": [{"id": iid}] * mcr.expected_rows_per_item(),
        "state": {"counters": {}, "backend": {}},
        "item_seconds": 1.0,
    }
    if build is not None:
        rec["build"] = build
    with open(os.path.join(cp_dir, iid + ".json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh)


ITEMS = [{"item_id": "tra_k_0000"}]


def test_resume_refuses_a_different_build(tmp_path):
    _write_checkpoint(str(tmp_path), "tra_k_0000", 0, BUILD_A)
    with pytest.raises(bfp.BuildMismatch) as ei:
        mcr.load_checkpoints(str(tmp_path), ITEMS, expect_build=BUILD_B)
    assert ei.value.recorded["digest"] == "aaaaaaaaaaaaaaaa"
    assert ei.value.current["digest"] == "bbbbbbbbbbbbbbbb"
    # The message must say why, not just that it refused.
    assert "BUILD MISMATCH" in str(ei.value)


def test_resume_accepts_the_same_build(tmp_path):
    _write_checkpoint(str(tmp_path), "tra_k_0000", 0, BUILD_A)
    rows, state, done, prior = mcr.load_checkpoints(
        str(tmp_path), ITEMS, expect_build=BUILD_A)
    assert done == {"tra_k_0000"}
    assert len(rows) == mcr.expected_rows_per_item()
    assert prior == pytest.approx(1.0)


def test_explicit_opt_in_allows_mixing(tmp_path):
    """The escape hatch exists but must be asked for by name."""
    _write_checkpoint(str(tmp_path), "tra_k_0000", 0, BUILD_A)
    rows, state, done, prior = mcr.load_checkpoints(
        str(tmp_path), ITEMS, expect_build=BUILD_B, allow_mixed=True)
    assert done == {"tra_k_0000"}


def test_checkpoint_without_a_build_is_not_silently_trusted(tmp_path):
    """Pre-fingerprint checkpoints record no build; they must not pass quietly."""
    _write_checkpoint(str(tmp_path), "tra_k_0000", 0, build=None)
    with pytest.raises(bfp.BuildMismatch):
        mcr.load_checkpoints(str(tmp_path), ITEMS, expect_build=BUILD_A)


def test_no_expectation_means_no_check(tmp_path):
    """Callers that pass no fingerprint keep the old behaviour."""
    _write_checkpoint(str(tmp_path), "tra_k_0000", 0, BUILD_A)
    rows, state, done, prior = mcr.load_checkpoints(str(tmp_path), ITEMS)
    assert done == {"tra_k_0000"}
