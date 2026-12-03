#!/usr/bin/env bash
# RSI-CC0 rank-diversity unsaturated live A/B (PRE-REGISTERED).
# Three arms on ISOLATED stores, one process each, launched in parallel.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv || exit 9
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
BASE="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv/scratch/rsi_cc0_rankdiv_data"
OUT="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv/scratch/rsi_cc0_rankdiv_out"
mkdir -p "$BASE" "$OUT"
CAP="${CAP:-14}"
PIDS=""
for SPEC in "M1+M2+M3:m123" "SHAM:sham" "OFF:off1"; do
  ARM="${SPEC%%:*}"
  TAG="${SPEC##*:}"
  echo "ARM_START $ARM $(date -u +%FT%TZ)"
  timeout 14400 "$PY" scratch/rsi_cc0_rankdiv_driver.py \
    --stage rsi --arm "$ARM" --tag "$TAG" \
    --base "$BASE/$TAG" --out "$OUT/rsi_${TAG}.json" \
    --max-per-pool "$CAP" \
    > "$OUT/rsi_${TAG}.log" 2>&1 &
  PIDS="$PIDS $!"
done
echo "PIDS:$PIDS"
wait
echo DRIVER_DONE $(date -u +%FT%TZ)
