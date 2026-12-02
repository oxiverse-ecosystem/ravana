#!/usr/bin/env bash
# Resumable TRA-K ARBITRATION 20/pool replication in bounded chunks.
# Identical args on every chunk; --resume skips scored items and rebuilds the
# aggregate from the per-item DETAIL checkpoints. No gate/threshold/item change.
set -u
cd C:/Users/Likhith/Documents/projects/ravana_trak_perf || exit 9
PY=C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe
export PYTHONHASHSEED=0
export RAVANA_OFFLINE=1
export TRAK_CHANNEL_JSON="C:/Users/Likhith/Documents/projects/ravana_trak_perf/scratch/trak_channel_from_substrate.json"
BASE="C:/Users/Likhith/Documents/projects/ravana_trak_perf/scratch/m123_perf_data"
OUT="C:/Users/Likhith/Documents/projects/ravana_trak_perf/scratch/m123_perf_out"
CP="$OUT/trak_arb.json.checkpoints"
mkdir -p "$BASE" "$OUT"
echo "RESUME20_START $(date -u +%FT%TZ)" >> "$OUT/driver.log"
for N in 1 2 3 4 5 6; do
  echo "CHUNK $N START $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  timeout 2700 "$PY" scratch/m123_combined_runner.py --stage trak \
    --arm ARBITRATION --tag arb --base "$BASE" --out "$OUT/trak_arb.json" \
    --max-per-pool 20 --taught-focus --resume >> "$OUT/ab.log" 2>&1
  RC=$?
  DONE=$(find "$CP" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
  echo "CHUNK $N EXIT=$RC ITEMS_DONE=$DONE $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  if [ "$DONE" -ge 40 ]; then
    echo "RESUME20_COMPLETE $(date -u +%FT%TZ)" >> "$OUT/driver.log"
    break
  fi
done
