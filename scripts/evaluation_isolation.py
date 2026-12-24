"""Evaluation-only routing for mutable source-root stores; no answer changes."""
import os
from pathlib import Path
import shutil
import sys


class IsolationViolation(BaseException):
    """Must escape runtime handlers that otherwise silently ignore failed writes."""


def prepare_isolation(data_dir):
    root = Path(__file__).resolve().parents[1]
    store = Path(data_dir).resolve()
    if store == root or store == root / "data":
        raise ValueError("evaluation requires a separate data directory")
    (store / "data").mkdir(parents=True, exist_ok=True)
    for name in ("definitions.jsonl", "case_dist.json"):
        source, target = root / "data" / name, store / "data" / name
        if source.exists() and not target.exists():
            shutil.copy2(source, target)
    from ravana.chat import case_distribution
    from ravana.language import definition_store

    case_distribution._CASE_JSON = str(store / "data" / "case_dist.json")
    case_distribution._STORE_CACHE = None
    original = definition_store.DefinitionStore.__init__

    def initialize(self, root, quality_fn=None):
        original(self, str(store), quality_fn=quality_fn)

    definition_store.DefinitionStore.__init__ = initialize

    def guard(event, values):
        paths = []
        if event == "open":
            name, mode, flags = values
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                paths = [name]
        elif event == "sqlite3.connect":
            paths = [values[0]]
        elif event in ("os.remove", "os.rmdir", "os.mkdir"):
            paths = [values[0]]
        elif event in ("os.rename", "os.replace"):
            paths = values[:2]
        for name in paths:
            if not isinstance(name, (str, bytes, os.PathLike)):
                continue
            path = Path(os.fsdecode(name)).resolve()
            if not path.is_relative_to(root) or path.is_relative_to(store):
                continue
            if path.is_relative_to(root / "reports") or path.is_relative_to(root / "scratch"):
                continue
            if "__pycache__" in path.parts:
                continue
            raise IsolationViolation(f"shared project write blocked: {path}")

    sys.addaudithook(guard)
    return store