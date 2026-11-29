#!/usr/bin/env bash
# RSI-CC0 live A/B for the relation-general reader.
# One process + one FRESH isolated store copy per arm, sequential.  Only the
# relation-general reader changes between READ and SHAM/OFF; all shipped RSI
# gates, thresholds, scoring, items, prompts and engine code are byte-identical.
# Pre-registered criterion: near/far > 0 on BOTH pools with foil/negative = 0,
# SHAM = 0, OFF = 0, matched process_turn / query_turn / hook call counts.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_rsi_relreader || exit 9
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
BASE="C:/Users/Likhith/Documents/projects/ravana_rsi_relreader/scratch/rsi_cc0_relread_data"
OUT="C:/Users/Likhith/Documents/projects/ravana_rsi_relreader/scratch/rsi_cc0_relread_out"
mkdir -p "$BASE" "$OUT"
# Tags are fixed by m123_preflight.TAGS; isolation is by directory, not tag.
for SPEC in "M1+M2+M3:m123" "SHAM:sham" "OFF:off1"; do
  ARM="${SPEC%%:*}"
  TAG="${SPEC##*:}"
  echo "ARM_START $ARM $(date -u +%FT%TZ)"
  timeout 1800 "$PY" scratch/rsi_cc0_relreader_driver.py \
    --stage rsi --arm "$ARM" --tag "$TAG" \
    --base "$BASE/$TAG" --out "$OUT/rsi_${TAG}.json" --max-per-pool 1 \
    > "$OUT/rsi_${TAG}.log" 2>&1
  echo "ARM_END $ARM EXIT=$? $(date -u +%FT%TZ)"
done
echo DRIVER_DONE
