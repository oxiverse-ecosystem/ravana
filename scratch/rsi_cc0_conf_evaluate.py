#!/usr/bin/env python3
"""Evaluate F1-F11 for the confidence-write A/B (read-only on saved reports).

Reuses the handed-off F1-F11 evaluator UNCHANGED, pointed at this run's output
directory, and appends the write-path counters as endpoint evidence.
"""
from __future__ import annotations
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rsi_cc0_relreader_evaluate as ev  # noqa: E402  (UNCHANGED evaluator)

ev.OUT = os.path.join(HERE, "rsi_cc0_conf_out")


def main():
    rc = ev.main()
    path = os.path.join(ev.OUT, "live_ab_verdict.json")
    try:
        with open(path, encoding="utf-8") as fh:
            verdict = json.load(fh)
        for tag in ("m123", "sham", "off1"):
            rp = os.path.join(ev.OUT, "rsi_%s.json" % tag)
            with open(rp, encoding="utf-8") as fh:
                r = json.load(fh)
            verdict.setdefault("confidence_write", {})[tag] = r.get("confidence_write", {})
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(verdict, fh, indent=1, ensure_ascii=False, default=str)
    except Exception as exc:
        print("augment failed:", repr(exc))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
