"""One scoreboard: the canonical bars in one command.

Why this exists: four measurement defects in one arc (vacuous absolute bar, constant
column captured after the loop, shared store across arms, rubric counting quoted text)
all survived because each result lived in its own probe and its own log section. A single
table of the canonical numbers is the cheapest defence against the next one.

Usage:
    uv run python scripts/measure_all.py          # fast checks (~1 min)
    uv run python scripts/measure_all.py --full   # adds engine-booting probes (~15 min)
"""
import json
import re
import subprocess
import sys
import time

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
BAR_DIRECTION = {  # name: (metric, bar, higher_is_better)
    "recitation": ("recited_rate", 0.15, False),
    "pbe": ("P1_solved_count", 3, True),
    "transitions": ("X1_correct", 8, True),
    "gates": ("G1_precision", 0.80, True),
    "repair": ("repaired", 8, True),
}

FAST = [
    ("pbe", "scripts/probe_pbe.py"),
    ("transitions", "scripts/probe_transition_trace.py"),
    ("gates", "scripts/probe_gates_paired.py"),
]
FULL = [
    ("recitation", "scripts/probe_recitation_audit.py"),
    ("repair", "scripts/repair_probe.py"),
]


def run_probe(script: str, timeout: int = 420):
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, script], cwd=PROJ, capture_output=True,
                           text=True, timeout=timeout)
        return p.stdout + p.stderr, time.time() - t0, p.returncode
    except subprocess.TimeoutExpired:
        return "", time.time() - t0, -9


def extract(output: str) -> dict:
    """Pull a RESULT json blob if present, else the last {...} block."""
    i = output.find("RESULT ")
    if i >= 0:
        try:
            return json.loads(output[i + 7:output.rindex("}") + 1])
        except Exception:
            pass
    start = output.find("{")
    end = output.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(output[start:end + 1])
        except Exception:
            pass
    return {}


def metric_of(name: str, blob: dict):
    if name == "pbe":
        s = blob.get("P1_solved")
        return (int(s.split("/")[0]) if isinstance(s, str) else None)
    if name == "transitions":
        s = blob.get("X1_final_state_correct")
        return (int(s.split("/")[0]) if isinstance(s, str) else None)
    if name == "gates":
        return blob.get("G1_precision_kept")
    if name == "recitation":
        return blob.get("recited_rate")
    if name == "repair":
        s = blob.get("R1_fixed")
        if isinstance(s, str) and "/" in s:
            return int(s.split("/")[0])
        return blob.get("repaired")
    return None


def main():
    full = "--full" in sys.argv
    checks = FAST + (FULL if full else [])
    rows = []
    for name, script in checks:
        out, secs, rc = run_probe(script)
        blob = extract(out)
        val = metric_of(name, blob)
        key, bar, higher = BAR_DIRECTION.get(name, (None, None, True))
        verdict = "?"
        if val is not None and bar is not None:
            ok = (val >= bar) if higher else (val <= bar)
            verdict = "PASS" if ok else "FAIL"
        rows.append((name, val, bar, verdict, round(secs, 1), rc))

    w = max(len(r[0]) for r in rows) + 2
    print("%-*s %10s %8s %6s %7s" % (w, "capability", "measured", "bar", "", "secs"))
    print("-" * (w + 36))
    for name, val, bar, verdict, secs, rc in rows:
        print("%-*s %10s %8s %6s %7s" % (w, name, str(val), str(bar), verdict, secs))
    failed = [r[0] for r in rows if r[3] == "FAIL"]
    print()
    print(json.dumps({"checks": len(rows), "failed": failed,
                      "mode": "full" if full else "fast"}, indent=1))


if __name__ == "__main__":
    main()
