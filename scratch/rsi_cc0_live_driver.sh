#!/usr/bin/env bash
# RSI-CC0 focused live A/B: one process + one isolated store per arm, sequential.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0 || exit 9
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
BASE="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0/scratch/rsi_cc0_live_data3"
OUT="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0/scratch/rsi_cc0_live_out3"
mkdir -p "$BASE" "$OUT"
for SPEC in "M1+M2+M3:m123" "SHAM:sham" "OFF:off1"; do
  ARM="${SPEC%%:*}"
  TAG="${SPEC##*:}"
  echo "ARM_START $ARM $(date -u +%FT%TZ)"
  timeout 1800 "$PY" scratch/m123_cc0_runner.py \
    --stage rsi --arm "$ARM" --tag "$TAG" \
    --base "$BASE" --out "$OUT/rsi_${TAG}.json" --max-per-pool 1 \
    > "$OUT/rsi_${TAG}.log" 2>&1
  echo "ARM_END $ARM EXIT=$? $(date -u +%FT%TZ)"
done
echo DRIVER_DONE
