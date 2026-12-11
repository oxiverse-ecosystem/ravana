"""The sandbox is the only place untrusted code runs, so its guards need tests.

Each test names the guard it protects. If one of these fails, the guard is gone
and the module must not be used from the chat path.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.code_sandbox import describe, run_snippet  # noqa: E402


def test_runs_and_reports_stdout():
    r = run_snippet("print(2 + 2)")
    assert r["ok"] and r["stdout"].strip() == "4"


def test_timeout_kills_a_loop():
    # guard: hard timeout
    r = run_snippet("while True:\n    pass", timeout=2)
    assert r["timed_out"] is True and not r["ok"]


def test_cannot_import_project_modules():
    # guard: -I -S means our own package is not importable in the child
    r = run_snippet("import ravana\nprint('leak')")
    assert not r["ok"]
    assert "leak" not in r["stdout"]


def test_environment_is_scrubbed():
    # guard: no inherited secrets
    r = run_snippet("import os; print(os.environ.get('PYTHONPATH', 'absent'))")
    assert r["stdout"].strip() == "absent"


def test_cwd_is_a_temp_dir_not_the_repo():
    r = run_snippet("import os; print(os.path.basename(os.getcwd()))")
    assert r["stdout"].strip().startswith("ravana_run_")


def test_output_is_truncated():
    r = run_snippet("print('x' * 20000)")
    assert r["truncated"] is True and len(r["stdout"]) <= 4000


def test_describe_traces_a_loop():
    code = "total = 0\nfor x in [1, 2, 3, 4]:\n    total = total + x\n"
    said = describe(code, "total")
    assert said and "10" in said and "total" in said


def test_describe_reports_a_syntax_error_without_raising():
    said = describe("def broken(:\n    pass", "x")
    assert said and "does not run" in said


def test_parent_process_is_unaffected_by_child_crash():
    r = run_snippet("import sys; sys.exit(3)")
    assert r["returncode"] == 3 and not r["ok"]
