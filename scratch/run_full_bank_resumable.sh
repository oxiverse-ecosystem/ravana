#!/usr/bin/env bash
# Bounded, resumable FULL-BANK TRA-K A/B (400 families x 5 arms).
# Each invocation is capped at 2700 s; --resume skips already-scored items and
# rebuilds the report from per-item detail checkpoints. Gates/scoring unchanged.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_trak_perf || exit 9
PY=C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe
export PYTHONHASHSEED=0
export RAVANA_OFFLINE=1
export TRAK_CHANNEL_JSON="C:/Users/Likhith/Documents/projects/ravana_trak_perf/scratch/trak_channel_from_substrate.json"
BASE="C:/Users/Likhith/Documents/projects/ravana_trak_perf/scratch/full_bank_data"
OUT="C:/Users/Likhith/Documents/projects/ravana_trak_perf/scratch/full_bank_out"
mkdir -p "$BASE" "$OUT"
echo "FULL_BANK_START $(date -u +%FT%TZ)" >> "$OUT/driver.log"
for SPEC in "OFF:off1" "OFF2:off2" "M1+M2+M3:m123" "ARBITRATION:arb" "SHAM:sham"; do
  A="${SPEC%%:*}"; T="${SPEC##*:}"
  REPORT="$OUT/trak_${T}.json"
  CP="$REPORT.checkpoints"
  echo "ARM_START $A $T $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  for N in $(seq 1 120); do
    timeout 2700 "$PY" scratch/m123_combined_runner.py --stage trak \
      --arm "$A" --tag "$T" --full-bank --resume \
      --base "$BASE" --out "$REPORT" >> "$OUT/run.log" 2>&1
    RC=$?
    DONE=$(find "$CP" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
    echo "ARM=$A CHUNK=$N EXIT=$RC ITEMS_DONE=$DONE $(date -u +%FT%TZ)" \
      >> "$OUT/driver.log"
    if [ "$DONE" -ge 400 ]; then
      echo "ARM_COMPLETE $A $T $(date -u +%FT%TZ)" >> "$OUT/driver.log"
      break
    fi
  done
done
echo "FULL_BANK_DONE $(date -u +%FT%TZ)" >> "$OUT/driver.log"
