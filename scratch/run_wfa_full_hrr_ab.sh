#!/usr/bin/env bash
# Full 272-item WFA, GloVe present. Exact commands from
# docs/investigations/WFA_HRR_BIND_CACHE.md, one per isolated store copy.
# ON arm: cache flag=1 in ravana_hrr_encode. OFF arm: flag unset in a second
# worktree with a byte-identical copied store. 3600 s cap each, sequential.
set -u
PY="C:/Users/Likhith/Documents/projects/ravana/.venv/Scripts/python.exe"
ON_PROJ="C:/Users/Likhith/Documents/projects/ravana_hrr_encode"
OFF_PROJ="C:/Users/Likhith/Documents/projects/ravana_hrr_wfa_off"
CODE="import sys; sys.path.insert(0,'scripts'); import measure_learn5_wfa as w; sys.exit(w.main([]))"

echo "AB_START $(date)" 

# ── ARM 1: HRR bind cache ON (exact doc command) ─────────────────────────────
cd "$ON_PROJ" || exit 99
rm -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_probes.jsonl
LOG=scratch/wfa_full_glove_hrr_cache.log
printf "RUN_START %s\n" "$(date)" > "$LOG"
echo "ARM=ON PROJ=$ON_PROJ RAVANA_HRR_BIND_CACHE=1" >> "$LOG"
PYTHONPATH="$ON_PROJ/ravana_ml/src;$ON_PROJ/ravana/src;$ON_PROJ/." \
RAVANA_OFFLINE=1 PYTHONHASHSEED=0 RAVANA_PRIOR_ACT_TRACE=1 \
RAVANA_GLOVE_BOOT_MEMO=1 RAVANA_HRR_BIND_CACHE=1 \
timeout 3600 "$PY" -c "$CODE" >> "$LOG" 2>&1
EC_ON=$?
echo "WFA_FULL_EXIT=$EC_ON $(date)" >> "$LOG"
cp -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_hrr_cache_summary.json 2>/dev/null || echo "NO_SUMMARY_ON" >> "$LOG"
cp -f scratch/learn5_wfa_probes.jsonl scratch/learn5_wfa_hrr_cache_probes.jsonl 2>/dev/null || echo "NO_PROBES_ON" >> "$LOG"
echo "ARM_DONE ON exit=$EC_ON $(date)"

# ── ARM 2: matched OFF control, cache unset, separate copied store ──────────
cd "$OFF_PROJ" || exit 99
rm -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_probes.jsonl
LOG=scratch/wfa_full_glove_hrr_off.log
printf "RUN_START %s\n" "$(date)" > "$LOG"
echo "ARM=OFF PROJ=$OFF_PROJ RAVANA_HRR_BIND_CACHE=<unset>" >> "$LOG"
PYTHONPATH="$OFF_PROJ/ravana_ml/src;$OFF_PROJ/ravana/src;$OFF_PROJ/." \
RAVANA_OFFLINE=1 PYTHONHASHSEED=0 RAVANA_PRIOR_ACT_TRACE=1 \
RAVANA_GLOVE_BOOT_MEMO=1 \
timeout 3600 "$PY" -c "$CODE" >> "$LOG" 2>&1
EC_OFF=$?
echo "WFA_FULL_EXIT=$EC_OFF $(date)" >> "$LOG"
cp -f scratch/learn5_wfa_summary.json scratch/learn5_wfa_hrr_off_summary.json 2>/dev/null || echo "NO_SUMMARY_OFF" >> "$LOG"
cp -f scratch/learn5_wfa_probes.jsonl scratch/learn5_wfa_hrr_off_probes.jsonl 2>/dev/null || echo "NO_PROBES_OFF" >> "$LOG"
echo "ARM_DONE OFF exit=$EC_OFF $(date)"

echo "AB_DONE $(date) ON_EXIT=$EC_ON OFF_EXIT=$EC_OFF"
