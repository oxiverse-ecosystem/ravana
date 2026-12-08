"""Identify the exact source tree that produced a measurement.

Why this exists
---------------
A long benchmark is scored in chunks and resumed across process restarts. If
the source changes underneath it -- a merge, an uncommitted edit, a hotfix --
the checkpoints silently mix builds. The result still looks valid: every arm is
`status=OK`, every falsifier is empty, and the numbers are simply not
comparable.

That is not hypothetical. On 2026-12-05 PR #596 (per-engine ``FunctionClass``)
removed a process-wide mutable singleton that had been inflating the ``near``
endpoint by ~3.6x. Four of five arms had already been scored on the older tree
and still carried the inflated value. Nothing in a checkpoint, a report or the
evaluator recorded which build produced it, so the mixed experiment read as
green.

This module gives a measurement an identity, so that mixing can be refused
instead of discovered later.

Design
------
The digest covers the *content* of the scoring-relevant paths, not just the
git revision, because a dirty working tree is the common case here (the harness
and the engine both get edited in place). Two runs with the same HEAD but
different uncommitted engine edits must NOT share a fingerprint.

It is also stable across machines and orderings: paths are sorted, bytes are
hashed, no timestamps or absolute paths enter the digest.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from typing import Dict, Iterable, List, Optional, Sequence

__all__ = [
    "DEFAULT_PATHS",
    "fingerprint",
    "digest_of",
    "describe_mismatch",
    "BuildMismatch",
]

# Paths whose content can change a scored number. Add to this deliberately:
# every entry makes checkpoints more sensitive to edits, which is the point,
# but a path that changes on every run (logs, outputs) would make every resume
# look like a build change and defeat the guard.
DEFAULT_PATHS: Sequence[str] = (
    "ravana/src",
    "ravana_ml/src",
    "scripts/measure_tra_k.py",
    "scripts/tra_k_items.py",
    "scripts/measure_tra.py",
    "scratch/m123_combined_runner.py",
    "scratch/m123_preflight.py",
)

_SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache"}
_SKIP_SUFFIX = (".pyc", ".pyo", ".log")


class BuildMismatch(RuntimeError):
    """A measurement was produced by a different source tree than the current one."""

    def __init__(self, recorded: dict, current: dict):
        self.recorded = recorded
        self.current = current
        super().__init__(describe_mismatch(recorded, current))


def _git(repo: str, *args: str) -> Optional[str]:
    """Run a git command, returning stdout or None. Never raises.

    git is optional: a tarball checkout with no .git should still fingerprint,
    it just cannot report a revision.
    """
    try:
        out = subprocess.run(
            ["git", "-C", repo, *args],
            capture_output=True, timeout=30,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.decode("utf-8", "replace").strip()


def _iter_files(root: str, rel: str) -> Iterable[str]:
    """Yield repo-relative file paths for a file or directory entry."""
    full = os.path.join(root, rel)
    if os.path.isfile(full):
        yield rel.replace(os.sep, "/")
        return
    if not os.path.isdir(full):
        return
    for dirpath, dirnames, filenames in os.walk(full):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(_SKIP_SUFFIX):
                continue
            p = os.path.join(dirpath, name)
            yield os.path.relpath(p, root).replace(os.sep, "/")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(repo: str, paths: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """Return a fingerprint dict for the source tree at ``repo``.

    Keys:
        rev       -- git HEAD sha, or None when not a git checkout
        digest    -- short sha256 over (rev, every relevant file's path+content)
        files     -- number of files hashed (sanity signal; 0 means the paths
                     were wrong and the guard is blind)
        dirty     -- True when the working tree has modifications under the
                     relevant paths (informational; the digest already covers it)
    """
    paths = tuple(paths or DEFAULT_PATHS)
    entries: List[str] = []
    n = 0
    for rel in paths:
        for p in _iter_files(repo, rel):
            try:
                h = _sha256_file(os.path.join(repo, p))
            except OSError:
                h = "MISSING"
            entries.append("%s\0%s" % (p, h))
            n += 1
    entries.sort()
    rev = _git(repo, "rev-parse", "HEAD")
    h = hashlib.sha256()
    h.update(("rev=%s\n" % (rev or "none")).encode())
    for e in entries:
        h.update(e.encode())
        h.update(b"\n")

    dirty = False
    if rev is not None:
        status = _git(repo, "status", "--porcelain", "--", *paths)
        dirty = bool(status)
    return {
        "rev": rev,
        "digest": h.hexdigest()[:16],
        "files": n,
        "dirty": dirty,
    }


def digest_of(fp: dict) -> str:
    """Short digest of a fingerprint dict, tolerant of partial records."""
    if not isinstance(fp, dict):
        return "none"
    return str(fp.get("digest") or "none")


def describe_mismatch(recorded: dict, current: dict) -> str:
    """Human-readable reason a resume/report must not be trusted."""
    rec = recorded or {}
    cur = current or {}
    rd, cd = digest_of(rec), digest_of(cur)
    if rd == cd:
        return "build fingerprint matches"
    lines = [
        "BUILD MISMATCH: this measurement was produced by a different source tree.",
        "  recorded: rev=%s digest=%s files=%s"
        % (rec.get("rev"), rd, rec.get("files")),
        "  current : rev=%s digest=%s files=%s"
        % (cur.get("rev"), cd, cur.get("files")),
        "Mixing checkpoints from two builds produces a report in which every",
        "arm can be status=OK while the comparison between them is invalid.",
        "Re-score the arm on current source, or pass the explicit override if",
        "the difference is known to be scoring-inert.",
    ]
    if not cur.get("files"):
        lines.append(
            "  NOTE: current fingerprint hashed 0 files -- DEFAULT_PATHS is "
            "probably wrong, which would disable the guard silently."
        )
    return "\n".join(lines)
