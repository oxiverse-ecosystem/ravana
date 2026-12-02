#!/usr/bin/env bash
# RSI-CC0 unsaturated-ladder live A/B: READ / SHAM / OFF, sequential,
# one process + one FRESH isolated store copy per arm.  The ONLY addition over
# the frozen graded-confidence run is the scratch rank-derived unsaturated
# ladder in scratch/rsi_cc0_unsat_driver.py.  No shipped gate, threshold,
# item, prompt, scorer, confidence value or engine default is changed.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_evalrepair || exit 9
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
BASE="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_evalrepair/scratch/rsi_cc0_unsat_data"
OUT="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_evalrepair/scratch/rsi_cc0_unsat_out"
mkdir -p "$BASE" "$OUT"
for SPEC in "M1+M2+M3:m123" "SHAM:sham" "OFF:off1"; do
  ARM="${SPEC%%:*}"
  TAG="${SPEC##*:}"
  echo "ARM_START $ARM $(date -u +%FT%TZ)"
  timeout 1800 "$PY" scratch/rsi_cc0_unsat_driver.py \
    --stage rsi --arm "$ARM" --tag "$TAG" \
    --base "$BASE/$TAG" --out "$OUT/rsi_${TAG}.json" --max-per-pool 1 \
    > "$OUT/rsi_${TAG}.log" 2>&1
  echo "ARM_END $ARM EXIT=$? $(date -u +%FT%TZ)"
done
echo DRIVER_DONE
