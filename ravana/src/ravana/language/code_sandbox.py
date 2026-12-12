"""Run a snippet without giving it the host.

Why this exists
---------------
Every code path in the project executes the string it is handed:
`execution_trace.record` uses `exec` in-process, `repair_engine.run_tests` writes
a temp file and runs it. That is fine for a probe with our own snippets and
unacceptable for a chat message, which is untrusted input. This module is the one
place allowed to run foreign code, so the guards live here and nowhere else.

Guards (and what each actually buys)
------------------------------------
  isolated interpreter  `-I` ignores PYTHON* env vars and user site-packages;
                        `-S` skips site, so our own imports are not on the path
  scrubbed environment  a minimal env (PATH, SYSTEMROOT, TEMP); no tokens, no
                        PYTHONPATH, no proxy credentials
  temp working dir      the snippet cannot read the project by relative path
  hard timeout          a loop or a sleep is killed, not waited on
  no shell              argv list, never `shell=True`
  truncated output      a print bomb cannot fill memory with the result

What it does NOT buy — say this plainly, do not imply otherwise
---------------------------------------------------------------
  * **No network isolation.** A snippet can open a socket. Blocking that reliably
    on Windows needs a firewall rule or a container; neither is here. Treat the
    module as "cannot damage the repo or hang the caller", not "cannot phone home".
  * **No filesystem jail.** It can still read absolute paths it has permissions
    for. The temp cwd only removes the accident, not the capability.
  * **No memory cap.** A snippet can allocate until the OS complains.

Therefore: default OFF, and callers must require an explicit user request before
calling this. It is a guard against accidents and casual abuse, not a security
boundary against a determined attacker.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

MAX_OUTPUT = 4000


def _clean_env() -> Dict[str, str]:
    keep = ["PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP",
            "COMSPEC", "PATHEXT", "LANG", "LC_ALL"]
    env = {k: os.environ[k] for k in keep if k in os.environ}
    # Nothing that could carry a credential or redirect an import.
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_snippet(source: str, timeout: int = 5,
                stdin_text: Optional[str] = None) -> Dict[str, object]:
    """Execute `source` in a child interpreter. Never raises for the snippet's sake.

    Returns {"ok", "stdout", "stderr", "returncode", "timed_out", "truncated"}.
    """
    workdir = tempfile.mkdtemp(prefix="ravana_run_")
    path = os.path.join(workdir, "snippet.py")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(source)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", path],
                cwd=workdir,
                env=_clean_env(),
                input=stdin_text if stdin_text is not None else "",
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "stderr": "timed out after %ds" % timeout,
                    "returncode": None, "timed_out": True, "truncated": False}
        out = proc.stdout or ""
        err = (proc.stderr or "").strip()
        truncated = len(out) > MAX_OUTPUT
        return {
            "ok": proc.returncode == 0,
            "stdout": out[:MAX_OUTPUT],
            "stderr": err[-MAX_OUTPUT:],
            "returncode": proc.returncode,
            "timed_out": False,
            "truncated": truncated,
        }
    finally:
        for name in ("snippet.py",):
            try:
                os.unlink(os.path.join(workdir, name))
            except OSError:
                pass
        try:
            os.rmdir(workdir)
        except OSError:
            pass


def _tidy(code: str) -> str:
    """Normalise a pasted snippet before parsing.

    Measured (P53): `code_learning._extract_code` returns the snippet with a trailing
    continuation backslash, so `compile()` raised SyntaxError and the describer returned
    None - the turn then fell through to "learned that". Sanitising here keeps the fix
    local to the consumer rather than changing the chat extractor's format.
    """
    c = code or ""
    c = c.replace(chr(13) + chr(10), chr(10)).replace(chr(13), chr(10))
    c = c.strip()
    while c.endswith("\\"):
        c = c[:-1].rstrip()
    return c


def code_prefix(code: str):
    """(tree, source) for the longest leading prefix that parses with a def.

    The chat extractor appends the user's question to the snippet, so the raw text never
    parses. Both infer_calls and describe_calls must use the SAME trimmed source - an
    earlier version trimmed only inside infer_calls, so the execution harness still
    compiled the question and failed.
    """
    import ast as _ast
    code = _tidy(code)
    lines = code.split(chr(10))
    for cut in range(len(lines), 0, -1):
        candidate = chr(10).join(lines[:cut])
        try:
            t = _ast.parse(candidate)
        except SyntaxError:
            continue
        if any(isinstance(n, _ast.FunctionDef) for n in t.body):
            return t, candidate
    return None, code


def infer_calls(code: str) -> List[Tuple[str, List[object]]]:
    """Synthesise call arguments for the last `def` in a snippet.

    Measured (P53): `describe()` execs the module but never CALLS the function, so any
    snippet of the form "def f(n): ..." traces nothing and the chat path fell through to
    a learn-acknowledgement ("learned that - 15 new code symbols"). It could run code; it
    could not invoke it.

    Argument synthesis is by USAGE, not by per-function knowledge: a parameter iterated
    over gets a list, one used inside range() or compared with an int gets an int, one
    concatenated with a literal gets a string. That is inference from the parse, which is
    the honest source for guessing inputs.
    """
    import ast as _ast

    tree, code = code_prefix(code)
    if tree is None:
        return []
    fns = [n for n in tree.body if isinstance(n, _ast.FunctionDef)]
    if not fns:
        return []
    fn = fns[-1]
    params = [a.arg for a in fn.args.args]
    if not params:
        return [(fn.name, [])]

    src = _ast.get_source_segment(code, fn) or ""
    kinds = {}
    for name in params:
        if re.search(r"for\s+\w+\s+in\s+%s\b" % re.escape(name), src):
            kinds[name] = "list"
        elif re.search(r"range\(\s*%s\b" % re.escape(name), src):
            kinds[name] = "int"
        elif re.search(r"%s\s*[<>]=?\s*-?\d" % re.escape(name), src):
            kinds[name] = "int"
        elif re.search(r"\[\s*\w+\s+for\s+\w+\s+in\s+%s" % re.escape(name), src):
            kinds[name] = "list"
        elif re.search(r"%s\s*\+\s*['\"]" % re.escape(name), src):
            kinds[name] = "str"
        else:
            kinds[name] = "int"

    samples = {
        "int": [3, 0],
        "list": [[1, 2, 3], [5, 1]],
        "str": ["ab"],
    }
    calls: List[Tuple[str, List[object]]] = []
    for i in range(2):
        args = []
        for pos, name in enumerate(params):
            vals = samples[kinds[name]]
            # offset by parameter position: identical arguments to every slot cannot
            # show a permutation ("rotate(3, 3, 3)" returns its own input)
            args.append(vals[(i + pos) % len(vals)])
        calls.append((fn.name, args))
    return calls


def describe_calls(code: str, timeout: int = 6) -> Optional[str]:
    """Describe a function by CALLING it and reporting what it returns.

    Execution-grounded: every value in the reply is a real return value from a real call.
    If the call raises, the exception is reported as the behaviour rather than hidden.
    """
    tree, code = code_prefix(code)
    if tree is None:
        return None
    calls = infer_calls(code)
    if not calls:
        return None
    harness = (
        "import json, sys\n"
        "_code = compile(%r, '<snippet>', 'exec')\n"
        "_scope = {'__name__': '__snippet__'}\n"
        "exec(_code, _scope)\n"
        "_out = []\n"
        "for _name, _args in %r:\n"
        "    try:\n"
        "        _r = _scope[_name](*_args)\n"
        "        _out.append([_args, 'ok', repr(_r)[:120]])\n"
        "    except Exception as _e:\n"
        "        _out.append([_args, type(_e).__name__, str(_e)[:80]])\n"
        "print(json.dumps(_out))\n"
    ) % (code, [[n, a] for n, a in calls])
    res = run_snippet(harness, timeout=timeout)
    ok = bool(res.get("ok"))
    out = str(res.get("stdout") or "")
    if not ok or not out:
        return None
    try:
        rows = json.loads(out.strip().splitlines()[-1])
    except Exception:
        return None
    parts = []
    name = calls[0][0]
    for args, status, value in rows[:2]:
        call = "%s(%s)" % (name, ", ".join(repr(a) for a in args))
        if status == "ok":
            parts.append("%s returns %s" % (call, value))
        else:
            parts.append("%s raises %s" % (call, status))
    if not parts:
        return None
    return "I ran it: " + "; ".join(parts) + "."


def describe(code: str, target: str, timeout: int = 5) -> Optional[str]:
    """What a pasted snippet does to `target`, stated from a recorded trace.

    The snippet runs in the child; the TRACE is rebuilt from a small harness that
    prints the binding sequence, so the parent never execs foreign code.
    """
    harness = (
        "import json, sys\n"
        "_T = %r\n"
        "_steps = []\n"
        "def _tracer(f, e, a):\n"
        "    if e == 'line' and f.f_code.co_filename == '<snippet>':\n"
        "        v = f.f_locals.get(_T, '<unset>')\n"
        "        s = repr(v)\n"
        "        if not _steps or _steps[-1][1] != s:\n"
        "            _steps.append([f.f_lineno, s])\n"
        "    return _tracer\n"
        "_scope = {'__name__': '__snippet__'}\n"
        "try:\n"
        "    _code = compile(%r, '<snippet>', 'exec')\n"
        "    sys.settrace(_tracer)\n"
        "    exec(_code, _scope)\n"
        "finally:\n"
        "    sys.settrace(None)\n"
        "    if _T in _scope:\n"
        "        s = repr(_scope[_T])\n"
        "        if not _steps or _steps[-1][1] != s:\n"
        "            _steps.append([_steps[-1][0] if _steps else 0, s])\n"
        "print(json.dumps({'steps': _steps}))\n"
    ) % (target, code)

    res = run_snippet(harness, timeout=timeout)
    if not res["ok"]:
        reason = str(res["stderr"]).splitlines()[-1:] or ["it did not run"]
        return "that snippet does not run: %s." % reason[0]

    import json
    try:
        steps = json.loads(str(res["stdout"]).strip()).get("steps", [])
    except Exception:
        return None

    values = [v for _, v in steps if v != "'<unset>'"]
    if not values:
        return "nothing in this snippet assigns %s, so it keeps its incoming value." % target
    if len(values) == 1:
        return "%s is set once, to %s, and never changes after that." % (target, values[0])
    ladder = " -> ".join(values[:3]) + ("" if len(values) <= 3 else " -> ... -> %s" % values[-1])
    return "%s runs %s over %d change%s while the code executes." % (
        target, ladder, len(values) - 1, "" if len(values) == 2 else "s")
