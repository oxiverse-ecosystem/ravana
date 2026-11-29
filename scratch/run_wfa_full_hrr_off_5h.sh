#!/usr/bin/env bash
# Matched OFF control for the 5 h-cap GloVe-present WFA full-bank run.
# Identical command to the ON arm EXCEPT RAVANA_HRR_BIND_CACHE is unset.
# Separate worktree and byte-identical copied store; no gate/item/prompt/scoring
# change. Progress is flushed every 300 s.
set -u
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
OFF_PROJ="C:/Users/Likhith/Documents/projects/ravana_hrr_wfa_off"
CODE="import sys; sys.path.insert(0,'scripts'); import measure_learn5_wfa as w; sys.exit(w.main([]))"

cd "$OFF_PROJ" || exit 99

if [ -f scratch/learn5_wfa_summary.json ]; then
  cp -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_summary_pre5h.json
fi
rm -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_probes.jsonl

LOG=scratch/wfa_full_glove_hrr_off_5h.log
STATUS=scratch/wfa_5h_off_progress.log
printf "RUN_START %s\n" "$(date)" > "$LOG"
printf "ARM=OFF PROJ=%s RAVANA_HRR_BIND_CACHE=<unset> cap=18000\n" "$OFF_PROJ" >> "$LOG"
echo "STATUS_START $(date)" > "$STATUS"

PYTHONPATH="$OFF_PROJ/ravana_ml/src;$OFF_PROJ/ravana/src;$OFF_PROJ/." \
RAVANA_OFFLINE=1 PYTHONHASHSEED=0 RAVANA_PRIOR_ACT_TRACE=1 \
RAVANA_GLOVE_BOOT_MEMO=1 \
timeout 18000 "$PY" -c "$CODE" >> "$LOG" 2>&1 &
PID=$!

while kill -0 "$PID" 2>/dev/null; do
  SZ=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  N=$(grep -F '[ground_query] input=' "$LOG" 2>/dev/null | wc -l)
  PD=$(grep -F -- '--- process-dissociation arms' "$LOG" 2>/dev/null | wc -l)
  IS=$(grep -F -- '--- internal-source arm' "$LOG" 2>/dev/null | wc -l)
  echo "PROGRESS $(date '+%F %T') bytes=$SZ inputs=$N pd_header=$PD is_header=$IS" >> "$STATUS"
  sleep 300
done
wait "$PID"
EC=$?
echo "WFA_FULL_EXIT=$EC $(date)" >> "$LOG"
echo "RUN_DONE $(date) exit=$EC" >> "$STATUS"
if [ -f scratch/learn5_wfa_summary.json ]; then
  cp -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_hrr_off_5h_summary.json
  echo "SUMMARY_SAVED $(date)" >> "$STATUS"
else
  echo "NO_SUMMARY $(date)" >> "$STATUS"
fi
if [ -f scratch/learn5_wfa_probes.jsonl ]; then
  cp -f scratch/learn5_wfa_probes.jsonl scratch/learn5_wfa_hrr_off_5h_probes.jsonl
fi
exit "$EC"
