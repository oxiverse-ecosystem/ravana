#!/usr/bin/env bash
# RSI-CC0 live A/B WITH the scratch graded CC0 confidence write path.
# One process + one FRESH isolated store copy per arm, sequential. The only
# addition over the handed-off NO-GO run is the default-off write path that
# stores licensed CC0 rank-derived credibility on engine-stored edges.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_conf || exit 9
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
BASE="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_conf/scratch/rsi_cc0_conf_data"
OUT="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_conf/scratch/rsi_cc0_conf_out"
mkdir -p "$BASE" "$OUT"
for SPEC in "M1+M2+M3:m123" "SHAM:sham" "OFF:off1"; do
  ARM="${SPEC%%:*}"
  TAG="${SPEC##*:}"
  echo "ARM_START $ARM $(date -u +%FT%TZ)"
  timeout 1800 "$PY" scratch/rsi_cc0_conf_driver.py \
    --stage rsi --arm "$ARM" --tag "$TAG" \
    --base "$BASE/$TAG" --out "$OUT/rsi_${TAG}.json" --max-per-pool 1 \
    > "$OUT/rsi_${TAG}.log" 2>&1
  echo "ARM_END $ARM EXIT=$? $(date -u +%FT%TZ)"
done
echo DRIVER_DONE
