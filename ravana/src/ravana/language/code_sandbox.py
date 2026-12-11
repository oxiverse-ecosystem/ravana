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

import os
import subprocess
import sys
import tempfile
from typing import Dict, Optional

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
