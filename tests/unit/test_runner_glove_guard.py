"""The vectors preflight: a run must know whether the engine has embeddings.

2026-12-05..07: every TRA-K arm on the linked worktree ran with no GloVe vectors
(1,633 "No local GloVe file found" lines in one run log). The engine falls back
to lexical definitions and near-transfer collapses 0.4300 -> 0.1200. That was
misdiagnosed for two days as a code regression, because nothing in the report
said the run had no vectors.
"""
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (PROJ, os.path.join(PROJ, "scripts"), os.path.join(PROJ, "scratch"),
           os.path.join(PROJ, "ravana", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m123_combined_runner as mcr  # noqa: E402


def _touch(path, n=64):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * n)


def test_no_vectors_is_reported_as_unavailable(tmp_path):
    got = mcr.glove_preflight(str(tmp_path))
    assert got["available"] is False
    assert got["source"] is None


def test_repo_level_cache_counts_as_available(tmp_path):
    _touch(str(tmp_path / "data" / "ravana_glove_cache.npz"), 1024)
    got = mcr.glove_preflight(str(tmp_path))
    assert got["available"] is True
    assert got["source"] == "data/ravana_glove_cache.npz"
    assert got["bytes"] == 1024


def test_100d_file_counts_as_available(tmp_path):
    _touch(str(tmp_path / "data" / "glove" / "glove.6B.100d.txt"))
    got = mcr.glove_preflight(str(tmp_path))
    assert got["available"] is True
    assert got["source"] == "data/glove/glove.6B.100d.txt"


def test_50d_file_is_a_valid_fallback(tmp_path):
    _touch(str(tmp_path / "data" / "glove" / "glove.6B.50d.txt"))
    got = mcr.glove_preflight(str(tmp_path))
    assert got["available"] is True
    assert got["source"] == "data/glove/glove.6B.50d.txt"


def test_cache_takes_precedence_over_the_raw_file(tmp_path):
    _touch(str(tmp_path / "data" / "ravana_glove_cache.npz"))
    _touch(str(tmp_path / "data" / "glove" / "glove.6B.100d.txt"))
    assert mcr.glove_preflight(str(tmp_path))["source"] == "data/ravana_glove_cache.npz"


def test_the_real_worktree_has_vectors():
    """Regression guard for this checkout: the benchmark must not run blind."""
    got = mcr.glove_preflight(PROJ)
    assert got["available"] is True, (
        "no GloVe vectors under %s/data -- copy data/glove from the main repo "
        "before scoring anything" % PROJ)
