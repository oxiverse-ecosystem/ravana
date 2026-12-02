#!/usr/bin/env bash
# RSI-CC0 rank-diversity UNSATURATED — SEQUENTIAL, CHECKPOINTED live A/B.
# PRE-REGISTERED rules, item cover, ladder, evaluator and both scratch fixes
# are untouched: this script only changes EXECUTION (one arm at a time, with
# atomic per-item checkpoints and --resume across bounded chunks).
#
#   CAP=2400 MAX_CHUNKS=12 bash scratch/rsi_cc0_rankdiv_sequential_live_driver.sh
set -u
cd C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv || exit 9
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
export PYTHONHASHSEED=0 RAVANA_OFFLINE=1
BASE="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv/scratch/rsi_cc0_rankdiv_data"
OUT="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv/scratch/rsi_cc0_rankdiv_out"
LOGS="C:/Users/Likhith/Documents/projects/ravana_rsi_cc0_rankdiv/scratch/rsi_cc0_rankdiv_seq_logs"
CAP="${CAP:-2400}"          # seconds per bounded chunk (default 40 min)
MAX_CHUNKS="${MAX_CHUNKS:-12}"
NP="${NP:-14}"              # PRE-REGISTERED n per pool (rank-diverse cover)
mkdir -p "$OUT" "$LOGS"

valid_report() {
  [ -f "$1" ] && "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1],encoding="utf-8")); sys.exit(0 if isinstance(d,dict) and d.get("status") and d.get("scored") is not None else 1)' "$1" >/dev/null 2>&1
}

for SPEC in "M1+M2+M3:m123:READ" "SHAM:sham:SHAM" "OFF:off1:OFF"; do
  ARM="${SPEC%%:*}"; REST="${SPEC#*:}"; TAG="${REST%%:*}"; LABEL="${REST##*:}"
  REPORT="$OUT/rsi_${TAG}.json"
  LOG="$LOGS/rsi_${TAG}.log"
  echo "ARM_START $LABEL($ARM) $(date -u +%FT%TZ) cap=${CAP}s n=${NP}"
  n=0
  while [ "$n" -lt "$MAX_CHUNKS" ]; do
    if valid_report "$REPORT"; then
      echo "ARM_REPORT_PRESENT $TAG chunk=$n $(date -u +%FT%TZ)"
      break
    fi
    n=$((n+1))
    echo "CHUNK_START $TAG $n $(date -u +%FT%TZ)"
    timeout "$CAP" "$PY" scratch/rsi_cc0_rankdiv_driver.py \
      --stage rsi --arm "$ARM" --tag "$TAG" \
      --base "$BASE/$TAG" --out "$REPORT" \
      --max-per-pool "$NP" --resume >> "$LOG" 2>&1
    rc=$?
    echo "CHUNK_END $TAG $n EXIT=$rc $(date -u +%FT%TZ)"
    if [ "$rc" -eq 0 ]; then break; fi
  done
  if valid_report "$REPORT"; then
    echo "ARM_DONE $LABEL chunks=$n $(date -u +%FT%TZ)"
  else
    echo "ARM_RUNTIME_BLOCKED $LABEL chunks=$n $(date -u +%FT%TZ)"
  fi
done
echo "DRIVER_DONE $(date -u +%FT%TZ)" | tee -a "$LOGS/driver_console.log"
