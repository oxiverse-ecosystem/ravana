#!/usr/bin/env bash
# Single-arm (ON: RAVANA_HRR_BIND_CACHE=1) full 272-item GloVe-present WFA.
# Exact command from docs/investigations/WFA_HRR_BIND_CACHE.md, with only the
# timeout raised from 3600 to 18000 s (5 h). No gate/item/prompt/scoring change.
# Progress is flushed every 300 s so a gateway restart cannot hide the state.
set -u
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
ON_PROJ="C:/Users/Likhith/Documents/projects/ravana_hrr_encode"
CODE="import sys; sys.path.insert(0,'scripts'); import measure_learn5_wfa as w; sys.exit(w.main([]))"

cd "$ON_PROJ" || exit 99

# Preserve the prior (no-GloVe, 855.5 s) summary; a timeout must not leave a
# stale summary that looks like this run's endpoint.
if [ -f scratch/learn5_wfa_summary.json ]; then
  cp -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_summary_pre5h.json
fi
rm -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_probes.jsonl

LOG=scratch/wfa_full_glove_hrr_cache_5h.log
STATUS=scratch/wfa_5h_on_progress.log
printf "RUN_START %s\n" "$(date)" > "$LOG"
printf "ARM=ON PROJ=%s RAVANA_HRR_BIND_CACHE=1 cap=18000\n" "$ON_PROJ" >> "$LOG"
echo "STATUS_START $(date)" > "$STATUS"

PYTHONPATH="$ON_PROJ/ravana_ml/src;$ON_PROJ/ravana/src;$ON_PROJ/." \
RAVANA_OFFLINE=1 PYTHONHASHSEED=0 RAVANA_PRIOR_ACT_TRACE=1 \
RAVANA_GLOVE_BOOT_MEMO=1 RAVANA_HRR_BIND_CACHE=1 \
timeout 18000 "$PY" -c "$CODE" >> "$LOG" 2>&1 &
PID=$!

while kill -0 "$PID" 2>/dev/null; do
  SZ=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  N=$(grep -c -F '[ground_query] input=' "$LOG" 2>/dev/null || echo 0)
  PD=$(grep -c -F -- '--- process-dissociation arms' "$LOG" 2>/dev/null || echo 0)
  IS=$(grep -c -F -- '--- internal-source arm' "$LOG" 2>/dev/null || echo 0)
  echo "PROGRESS $(date '+%F %T') bytes=$SZ inputs=$N pd_header=$PD is_header=$IS" >> "$STATUS"
  sleep 300
done
wait "$PID"
EC=$?
echo "WFA_FULL_EXIT=$EC $(date)" >> "$LOG"
echo "RUN_DONE $(date) exit=$EC" >> "$STATUS"
if [ -f scratch/learn5_wfa_summary.json ]; then
  cp -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_hrr_cache_5h_summary.json
  echo "SUMMARY_SAVED $(date)" >> "$STATUS"
else
  echo "NO_SUMMARY $(date)" >> "$STATUS"
fi
if [ -f scratch/learn5_wfa_probes.jsonl ]; then
  cp -f scratch/learn5_wfa_probes.jsonl scratch/learn5_wfa_hrr_cache_5h_probes.jsonl
fi
exit "$EC"
