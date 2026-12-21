"""Persist every benchmark case, so investigating a miss never needs a re-run.

A benchmark run that only prints a number is evidence you can't inspect: the
next question ("what did it actually say, and which handler answered?") costs
another 20-40 minute run. This module writes, per run and incrementally:

  reports/traces/<UTC>_<bench>_<sha8>/
    meta.json     bench, git sha, argv, env flags, python, config
    cases.jsonl   one line per case, flushed as it happens (crash-safe)
    summary.json  totals, per-category rollup, and the reply-shape taxonomy

`classify_reply` is the shared taxonomy the 2026-12-18 root-cause pass used by
hand: ECHO_OF_USER_TURN / PARTIAL_GROUND / REFUSAL / FRAGMENT / EMPTY / ERROR /
OTHER. Because it is applied at write time, a fresh run answers "how many of the
misses were echoes vs refusals vs wrong records" without any further compute.

CLI:
  uv run python scripts/bench_trace.py reports/traces/<run_dir>
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, Optional

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SHAPES = ("ECHO_OF_USER_TURN", "PARTIAL_GROUND", "REFUSAL", "FRAGMENT",
          "EMPTY", "ERROR", "OTHER")

_REFUSAL = re.compile(
    r"\b(i don'?t know|not that i recall|don'?t have that stored|i don'?t have|"
    r"no idea|can'?t recall|haven'?t stored|not sure about|i don'?t think)", re.I)
_FRAGMENT = re.compile(r"\bcurious about\b.*\bwhat is it\b", re.I)
_ECHO = re.compile(r'^\s*(?:you mentioned:|you told me earlier:|as before,)', re.I)


def classify_reply(response: str) -> str:
    """Reply SHAPE, not correctness: how did it fail (or answer)?"""
    r = (response or "").strip()
    if not r:
        return "EMPTY"
    if r.startswith("<error"):
        return "ERROR"
    if _ECHO.match(r):
        return "ECHO_OF_USER_TURN"
    if "— what i do know:" in r:
        return "PARTIAL_GROUND"
    if _FRAGMENT.search(r):
        return "FRAGMENT"
    if _REFUSAL.search(r):
        return "REFUSAL"
    return "OTHER"


def _git_sha() -> str:
    """Short HEAD sha, read from .git when git cannot be spawned.

    Spawning git fails in this environment (WinError 5 / "Access is denied"),
    so the file-based read is the primary path and the subprocess is only a
    fallback for exotic layouts.
    """
    try:
        gitdir = os.path.join(_PROJ, ".git")
        head_path = os.path.join(gitdir, "HEAD")
        if os.path.isfile(gitdir):                      # worktree: "gitdir: X"
            with open(gitdir, encoding="utf-8") as fh:
                line = fh.read().strip()
            if line.startswith("gitdir:"):
                gitdir = line.split(":", 1)[1].strip()
                head_path = os.path.join(gitdir, "HEAD")
        with open(head_path, encoding="utf-8") as fh:
            head = fh.read().strip()
        if head.startswith("ref:"):
            ref = head.split(" ", 1)[1].strip()
            ref_path = os.path.join(gitdir, *ref.split("/"))
            if os.path.isfile(ref_path):
                with open(ref_path, encoding="utf-8") as fh:
                    return fh.read().strip()[:8]
            packed = os.path.join(gitdir, "packed-refs")
            if os.path.isfile(packed):
                with open(packed, encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.strip().split(" ", 1)
                        if len(parts) == 2 and parts[1] == ref:
                            return parts[0][:8]
            return "unknown"
        if len(head) >= 8:
            return head[:8]
    except Exception:
        pass
    return "unknown"


class RunTrace:
    """Incremental, crash-safe per-case trace for one benchmark run."""

    def __init__(self, bench: str, root: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None) -> None:
        self.bench = bench
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = root or os.path.join(_PROJ, "reports", "traces")
        self.dir = os.path.join(base, f"{stamp}_{bench}_{_git_sha()}")
        os.makedirs(self.dir, exist_ok=True)
        self.cases_path = os.path.join(self.dir, "cases.jsonl")
        self._fh = open(self.cases_path, "w", encoding="utf-8")
        self._n = 0
        self._shapes: Dict[str, int] = {}
        self._by_cat: Dict[str, Dict[str, Any]] = {}
        self._closed = False
        meta = {
            "bench": bench,
            "git_sha": _git_sha(),
            "started_at": stamp,
            "argv": sys.argv,
            "python": sys.version.split()[0],
            "env": {k: v for k, v in os.environ.items()
                    if k.startswith("RAVANA_")},
            "config": config or {},
        }
        with open(os.path.join(self.dir, "meta.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)

    # ── writing ──────────────────────────────────────────────────────────
    def add_case(self, *, case_id: Any, question: str, gold: Any,
                 response: str, exact: float, f1: float,
                 category: Any = None, strategy: str = "",
                 latency_s: float = 0.0,
                 extra: Optional[Dict[str, Any]] = None) -> None:
        shape = classify_reply(response)
        rec = {
            "i": self._n,
            "case_id": case_id,
            "category": category,
            "question": question,
            "gold": gold,
            "response": response,
            "exact": exact,
            "f1": round(float(f1), 4),
            "shape": shape,
            "strategy": strategy,
            "latency_s": round(float(latency_s), 3),
        }
        if extra:
            rec.update(extra)
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._n += 1
        self._shapes[shape] = self._shapes.get(shape, 0) + 1
        c = str(category)
        agg = self._by_cat.setdefault(c, {"n": 0, "exact": 0.0, "f1": 0.0,
                                          "shapes": {}})
        agg["n"] += 1
        agg["exact"] += float(exact)
        agg["f1"] += float(f1)
        agg["shapes"][shape] = agg["shapes"].get(shape, 0) + 1

    # ── closing ──────────────────────────────────────────────────────────
    def close(self) -> Dict[str, Any]:
        if self._closed:
            return {}
        self._closed = True
        try:
            self._fh.close()
        except Exception:
            pass
        n = max(1, self._n)
        summary = {
            "bench": self.bench,
            "n": self._n,
            "exact": round(sum(c["exact"] for c in self._by_cat.values()) / n, 4),
            "f1": round(sum(c["f1"] for c in self._by_cat.values()) / n, 4),
            "shapes": self._shapes,
            "by_category": {
                k: {"n": v["n"],
                    "exact": round(v["exact"] / max(1, v["n"]), 4),
                    "f1": round(v["f1"] / max(1, v["n"]), 4),
                    "shapes": v["shapes"]}
                for k, v in self._by_cat.items()},
            "dir": self.dir,
        }
        with open(os.path.join(self.dir, "summary.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
        return summary

    def __enter__(self) -> "RunTrace":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ── reading an existing trace ────────────────────────────────────────────
def load_cases(path: str) -> list:
    """Read a run dir, a cases.jsonl, or an older JSON array of results."""
    if os.path.isdir(path):
        path = os.path.join(path, "cases.jsonl")
    with open(path, encoding="utf-8") as fh:
        blob = fh.read().strip()
    if not blob:
        return []
    if blob.startswith("["):                 # older harness output: a JSON array
        data = json.loads(blob)
        out = []
        for i, r in enumerate(data):
            out.append({
                "i": i,
                "case_id": r.get("case_id", i),
                "category": r.get("cat", r.get("type", r.get("category"))),
                "question": r.get("q", r.get("question")),
                "gold": r.get("gold"),
                "response": r.get("resp", r.get("response", "")),
                "exact": r.get("exact", r.get("score", 0.0)),
                "f1": r.get("f1", 0.0),
                "strategy": r.get("strategy", ""),
            })
        return out
    return [json.loads(line) for line in blob.splitlines() if line.strip()]


def summarize(cases: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    cases = list(cases)
    n = max(1, len(cases))
    shapes: Dict[str, int] = {}
    by_cat: Dict[str, Dict[str, Any]] = {}
    strat: Dict[str, int] = {}
    for c in cases:
        s = c.get("shape") or classify_reply(c.get("response", ""))
        shapes[s] = shapes.get(s, 0) + 1
        cat = str(c.get("category"))
        a = by_cat.setdefault(cat, {"n": 0, "exact": 0.0, "f1": 0.0, "shapes": {}})
        a["n"] += 1
        a["exact"] += float(c.get("exact") or 0.0)
        a["f1"] += float(c.get("f1") or 0.0)
        a["shapes"][s] = a["shapes"].get(s, 0) + 1
        st = c.get("strategy") or "(none)"
        strat[st] = strat.get(st, 0) + 1
    return {
        "n": len(cases),
        "exact": round(sum(float(c.get("exact") or 0.0) for c in cases) / n, 4),
        "f1": round(sum(float(c.get("f1") or 0.0) for c in cases) / n, 4),
        "shapes": dict(sorted(shapes.items(), key=lambda kv: -kv[1])),
        "strategies": dict(sorted(strat.items(), key=lambda kv: -kv[1])),
        "by_category": {
            k: {"n": v["n"],
                "exact": round(v["exact"] / max(1, v["n"]), 4),
                "f1": round(v["f1"] / max(1, v["n"]), 4),
                "shapes": v["shapes"]}
            for k, v in by_cat.items()},
    }


def _diff(a: str, b: str) -> int:
    """Per-category delta between two traces (b - a)."""
    sa, sb = summarize(load_cases(a)), summarize(load_cases(b))
    print(f"A {a}\n  n={sa['n']} exact={sa['exact']} f1={sa['f1']}")
    print(f"B {b}\n  n={sb['n']} exact={sb['exact']} f1={sb['f1']}")
    cats = sorted(set(sa["by_category"]) | set(sb["by_category"]))
    print(f"\n{'category':>12} {'nA':>4} {'nB':>4} {'exactA':>8} {'exactB':>8} "
          f"{'Δexact':>8} {'f1A':>7} {'f1B':>7} {'Δf1':>7}")
    for c in cats:
        ca = sa["by_category"].get(c, {"n": 0, "exact": 0.0, "f1": 0.0})
        cb = sb["by_category"].get(c, {"n": 0, "exact": 0.0, "f1": 0.0})
        print(f"{c:>12} {ca['n']:>4} {cb['n']:>4} {ca['exact']:>8.3f} "
              f"{cb['exact']:>8.3f} {cb['exact'] - ca['exact']:>+8.3f} "
              f"{ca['f1']:>7.3f} {cb['f1']:>7.3f} {cb['f1'] - ca['f1']:>+7.3f}")
    print(f"\nshapes A: {sa['shapes']}\nshapes B: {sb['shapes']}")
    return 0


def _main(argv: list) -> int:
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "--diff":
        if len(argv) < 3:
            print("usage: bench_trace.py --diff <traceA> <traceB>")
            return 2
        return _diff(argv[1], argv[2])
    cases = load_cases(argv[0])
    s = summarize(cases)
    print(json.dumps(s, indent=1))
    misses = [c for c in cases if not c.get("exact")]
    if misses:
        print(f"\n{len(misses)} miss(es) — first 5:")
        for c in misses[:5]:
            print(f"  [{c.get('shape')}] cat={c.get('category')} "
                  f"strat={c.get('strategy')}")
            print(f"    Q  {str(c.get('question'))[:90]}")
            print(f"    G  {str(c.get('gold'))[:70]}")
            print(f"    A  {str(c.get('response'))[:90]}")
            _r = c.get("recall") or {}
            if isinstance(_r, dict) and _r.get("winner_text"):
                print(f"    R  cov={_r.get('top_coverage')} "
                      f"qualified={_r.get('n_qualified')} "
                      f"cues={','.join(_r.get('cues') or [])[:60]}")
                print(f"       won: {str(_r.get('winner_text'))[:90]}")
                for _ru in (_r.get("runner_up") or [])[:2]:
                    print(f"       alt({_ru.get('cov')}): "
                          f"{str(_ru.get('text'))[:90]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
