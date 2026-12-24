"""Observe file dependencies of an offline command without changing its answers.

Run with --out reports/inventory.json -- scripts/chat_probe.py --out ... .
The companion .manifest.json lists existing non-code read dependencies. Missing
reads and writes remain visible; observation is coverage evidence, not proof
that unexecuted branches have no dependencies.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest-from", default="", help="extend a file manifest without running a command")
    parser.add_argument("--model", action="append", default=[], help="include an entire cached HF model snapshot")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command and not args.manifest_from:
        parser.error("a Python script is required after --")
    root = Path(__file__).resolve().parents[1]
    output = Path(args.out).resolve()
    if args.manifest_from:
        from huggingface_hub import snapshot_download
        resources = json.loads(Path(args.manifest_from).read_text(encoding="utf-8"))
        models = {}
        for model in args.model:
            snapshot = Path(snapshot_download(model, local_files_only=True))
            models[model] = str(snapshot)
            resources.extend(str(p.resolve()) for p in snapshot.rglob("*") if p.is_file())
        output.write_text(json.dumps({"models": models, "base": args.manifest_from,
                                      "files": len(set(resources))}, indent=2), encoding="utf-8")
        output.with_suffix(".manifest.json").write_text(json.dumps(sorted(set(resources)), indent=2), encoding="utf-8")
        print(f"[inventory] declared {len(set(resources))} files, including {len(models)} cached model snapshots")
        return 0
    store = Path(os.environ["RAVANA_DATA_DIR"]).resolve()
    events = set()
    enabled = True

    def observe(event, values):
        if not enabled or event not in ("open", "sqlite3.connect"):
            return
        name = values[0]
        if not isinstance(name, (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(name)).resolve()
        if event == "open":
            mode, flags = values[1:3]
            write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            read = not (flags & os.O_WRONLY)
        else:
            write, read = True, True
        events.add((str(path), read, write))

    sys.addaudithook(observe)
    started = time.perf_counter()
    status = 0
    try:
        sys.path.insert(0, str(root))
        sys.argv = command
        runpy.run_path(command[0], run_name="__main__")
    except SystemExit as exc:
        status = exc.code or 0
    except BaseException:
        status = 1
        raise
    finally:
        enabled = False
        rows = []
        resources = []
        for name, read, write in sorted(events):
            path = Path(name)
            code = path.suffix.lower() in {".py", ".pyc", ".pyd", ".dll"}
            environment = any(p in {".venv", ".git", "__pycache__"} for p in path.parts)
            isolated = path.is_relative_to(store)
            exists = path.is_file()
            rows.append(dict(path=name, read=read, write=write, exists=exists,
                             code=code, environment=environment, isolated=isolated))
            if read and exists and not (code or environment or isolated):
                resources.append(name)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(command=command, elapsed_seconds=time.perf_counter()-started,
                                         status=status, store=str(store), files=rows), indent=2), encoding="utf-8")
        output.with_suffix(".manifest.json").write_text(json.dumps(sorted(set(resources)), indent=2), encoding="utf-8")
        print(f"[inventory] {len(rows)} accesses; {len(set(resources))} external non-code reads")
    return status


if __name__ == "__main__":
    raise SystemExit(main())