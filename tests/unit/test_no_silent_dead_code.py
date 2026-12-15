"""No module may reference a name that does not exist.

Four mechanisms in this codebase were found disabled by exactly this defect, each
hidden behind a bare `except`:

  * `_is_verb` probed on the wrong object (getattr default None -> no-op);
  * `_gap_tracker` (the accessor is `_curiosity_tracker()`) -> no-op;
  * `_load` called in a constructor that never defined it -> store could not be built;
  * `extract_sentence` used in `web_learning` without ever importing it -> NameError
    inside `except Exception: pass`, so the path had never run at all.

A static check is the only thing that catches this class before runtime, because the
runtime behaviour of a swallowed NameError is indistinguishable from "nothing to do".

Also pinned here: no ORPHANED BLOCKS (code that follows a `return` at the same
indent, hence unreachable). Two were found — a helper pasted into the middle of
`_route_self_query` and into `_metaphor_for_category_error` — and both silently
disabled the code that came after them.
"""
import ast
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "ravana", "src")


def test_no_undefined_names_anywhere():
    import subprocess
    out = subprocess.run([sys.executable, "-m", "pyflakes", _SRC],
                         capture_output=True, text=True, timeout=600)
    # pyflakes format: "path:line:col: undefined name 'x'". A star-import notice
    # ("unable to detect undefined names") is not an error and must not match.
    bad = [l for l in (out.stdout + out.stderr).splitlines()
           if ": undefined name " in l]
    assert not bad, "modules reference names that do not exist:\n" + "\n".join(bad[:20])


def _unreachable_after_return(path):
    """Yield line numbers of statements that can never run after a return."""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    except SyntaxError:
        return []
    bad = []
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body[:-1]):
            if isinstance(stmt, (ast.Return, ast.Raise)):
                nxt = body[i + 1]
                # blank lines / comments are not statements, so anything here is real
                bad.append((getattr(nxt, "lineno", 0), path))
    return bad


def test_no_orphaned_code_after_return():
    bad = []
    for dirpath, _dirs, files in os.walk(_SRC):
        if "__pycache__" in dirpath:
            continue
        for fn in files:
            if fn.endswith(".py"):
                bad.extend(_unreachable_after_return(os.path.join(dirpath, fn)))
    assert not bad, "unreachable statements after return:\n" + "\n".join(
        f"{p}:{ln}" for ln, p in bad[:20])
