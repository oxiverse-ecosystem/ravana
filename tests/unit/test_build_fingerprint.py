"""Tests for the build fingerprint guard.

The property that matters: two source trees that could score an item
differently must not share a digest, and the same tree must be stable.
"""
import os
import subprocess

import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))

from build_fingerprint import (  # noqa: E402
    BuildMismatch, describe_mismatch, digest_of, fingerprint,
)


def _write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


def _tree(root):
    _write(root, "ravana/src/engine.py", "VALUE = 1\n")
    _write(root, "ravana/src/core/coherence.py", "def settle():\n    pass\n")
    _write(root, "scripts/measure_tra_k.py", "def run_sweep():\n    pass\n")
    return ("ravana/src", "scripts/measure_tra_k.py")


def test_fingerprint_is_stable(tmp_path):
    paths = _tree(str(tmp_path))
    a = fingerprint(str(tmp_path), paths)
    b = fingerprint(str(tmp_path), paths)
    assert a["digest"] == b["digest"]
    assert a["files"] == 3


def test_content_change_changes_digest(tmp_path):
    paths = _tree(str(tmp_path))
    before = fingerprint(str(tmp_path), paths)
    _write(str(tmp_path), "ravana/src/engine.py", "VALUE = 2\n")
    after = fingerprint(str(tmp_path), paths)
    assert before["digest"] != after["digest"]


def test_identical_trees_agree(tmp_path):
    a_dir = tmp_path / "a"
    b_dir = tmp_path / "b"
    paths_a = _tree(str(a_dir))
    paths_b = _tree(str(b_dir))
    assert fingerprint(str(a_dir), paths_a)["digest"] == \
        fingerprint(str(b_dir), paths_b)["digest"]


def test_irrelevant_file_does_not_change_digest(tmp_path):
    paths = _tree(str(tmp_path))
    before = fingerprint(str(tmp_path), paths)
    _write(str(tmp_path), "ravana/src/notes.txt.log", "chatter\n")
    _write(str(tmp_path), "unrelated/other.py", "X = 1\n")
    assert fingerprint(str(tmp_path), paths)["digest"] == before["digest"]


def test_bytecode_is_ignored(tmp_path):
    paths = _tree(str(tmp_path))
    before = fingerprint(str(tmp_path), paths)
    _write(str(tmp_path), "ravana/src/engine.pyc", "junk")
    assert fingerprint(str(tmp_path), paths)["digest"] == before["digest"]


def test_missing_paths_are_reported_not_silent(tmp_path):
    fp = fingerprint(str(tmp_path), ("does/not/exist",))
    assert fp["files"] == 0
    # A blind guard must say so rather than pass quietly.
    assert "0 files" in describe_mismatch({"digest": "abc", "files": 3}, fp)


def test_describe_mismatch_names_both_builds(tmp_path):
    paths = _tree(str(tmp_path))
    rec = fingerprint(str(tmp_path), paths)
    _write(str(tmp_path), "ravana/src/engine.py", "VALUE = 99\n")
    cur = fingerprint(str(tmp_path), paths)
    msg = describe_mismatch(rec, cur)
    assert "BUILD MISMATCH" in msg
    assert digest_of(rec) in msg
    assert digest_of(cur) in msg


def test_matching_builds_report_no_mismatch(tmp_path):
    paths = _tree(str(tmp_path))
    fp = fingerprint(str(tmp_path), paths)
    assert describe_mismatch(fp, fp) == "build fingerprint matches"


def test_build_mismatch_exception_carries_both(tmp_path):
    paths = _tree(str(tmp_path))
    rec = fingerprint(str(tmp_path), paths)
    _write(str(tmp_path), "ravana/src/engine.py", "VALUE = 7\n")
    cur = fingerprint(str(tmp_path), paths)
    with pytest.raises(BuildMismatch) as ei:
        raise BuildMismatch(rec, cur)
    assert ei.value.recorded["digest"] == digest_of(rec)
    assert ei.value.current["digest"] == digest_of(cur)


def test_git_revision_is_recorded_when_available(tmp_path):
    root = str(tmp_path)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=root, check=True)
    paths = _tree(root)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=root, check=True)

    fp = fingerprint(root, paths)
    assert fp["rev"] and len(fp["rev"]) == 40
    assert fp["dirty"] is False

    _write(root, "ravana/src/engine.py", "VALUE = 3\n")
    assert fingerprint(root, paths)["dirty"] is True
