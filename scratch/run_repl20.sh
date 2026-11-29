#!/usr/bin/env bash
# Runs the SHIPPED, unchanged adapter at --n 20. No tuning.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_wfa_repl20 || exit 90
export PYTHONPATH=".;scripts;ravana/src"
export WFA_BASE_STORE="C:/Users/Likhith/Documents/projects/ravana_wfa_repl20/scratch/base_store"
export PYTHONHASHSEED=0
PY=/c/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe
LOGDIR=scratch
# The adapter returns exit 1 for a NO-GO verdict even when the single arm
# completed successfully. Treat a written, well-formed arm JSON as the
# completion sentinel; keep the adapter's rc in the log for the audit.
for ARM in OFF_1 OFF_2 ON; do
  ARMJSON="$LOGDIR/wfa_unsat_live_ab_${ARM}.json"
  if [ -f "$ARMJSON" ] && grep -q '"n_items": 80' "$ARMJSON" && grep -q '"arm": "'"$ARM"'"' "$ARMJSON"; then
    echo "=== SKIP $ARM (n=20 artifact already present) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    continue
  fi
  echo "=== START $ARM $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  "$PY" scratch/wfa_unsat_live_ab.py --run --n 20 --arms "$ARM" > "$LOGDIR/live_repl20_${ARM}.log" 2>&1
  RC=$?
  echo "=== END $ARM adapter_rc=$RC $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  if [ ! -f "$ARMJSON" ] || ! grep -q '"n_items": 80' "$ARMJSON"; then
    echo "=== ARM $ARM produced no n=20 JSON, stopping (no combine) ==="
    echo "EXIT=91"
    exit 91
  fi
  cp "$LOGDIR/wfa_unsat_live_ab_prompts.jsonl" "$LOGDIR/prompts_${ARM}.jsonl"
done
"$PY" scratch/wfa_unsat_live_ab.py --combine --n 20 > "$LOGDIR/live_repl20_combine.log" 2>&1
RC=$?
echo "=== COMBINE adapter_rc=$RC $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
cat "$LOGDIR/live_repl20_combine.log"
echo "ADAPTER_EXIT=$RC"
echo "EXIT=0"
