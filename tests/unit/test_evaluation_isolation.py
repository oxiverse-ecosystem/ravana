import os
from pathlib import Path
import subprocess
import sys


def test_real_stores_are_copied_and_shared_write_is_fatal(tmp_path):
    root = Path(__file__).resolve().parents[2]
    program = '''
import hashlib
from pathlib import Path
import sys
from scripts.evaluation_isolation import prepare_isolation, IsolationViolation
root, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
paths = [root / "data" / name for name in ("definitions.jsonl", "case_dist.json")]
before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}
prepare_isolation(work)
from ravana.language.definition_store import DefinitionStore
from ravana.chat import case_distribution
store = DefinitionStore(str(root))
assert Path(store.path).resolve() == work / "data" / "definitions.jsonl"
store.add("isolation_control", "a test value", source="unit-test")
case_distribution.get_store().save()
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in before.items())
blocked = False
try:
    try:
        (root / "data" / "isolation_falsifier.txt").write_text("must not write")
    except Exception:
        raise AssertionError("guard must not be swallowed")
except IsolationViolation:
    blocked = True
assert blocked
assert not (root / "data" / "isolation_falsifier.txt").exists()
'''
    result = subprocess.run([sys.executable, "-c", program, str(root), str(tmp_path)],
                            cwd=root, env=dict(os.environ, RAVANA_OFFLINE="1"),
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr