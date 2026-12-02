#!/bin/bash
# [T-003] EuRoC mono reproduction: 11 sequences x 3 runs, original code, official defaults, --probe off.
# Order: run number outer (r0 for all 11, then r1, then r2), sequences inner, fewest frames first (ticket order).
# 20-min timeout per run (-> status timeout in run.json, counted as oom in metrics.json). Failed runs are kept, never re-run.
# Before every run: wait until nvidia-smi shows no compute process (except dwm.exe) and memory.used < 1500 MB.
# Resume-safe: a run whose run.json already has a final status (ok/failed/oom/timeout) is skipped, never replaced.
cd /d/Robotics/DroidSLAM; T=T-003; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
TO=1200
SEQS="V1_02_medium V2_03_difficult MH_04_difficult V1_03_difficult MH_05_difficult V2_01_easy V2_02_medium MH_03_medium V1_01_easy MH_02_easy MH_01_easy"
echo start=$(date +%s) > $P; n=0; total=33; rc=0
echo "[$(date +%T)] job (re)started"

# Compute processes on the GPU other than dwm.exe (Windows desktop compositor; listed with 0 MiB even when idle).
other_apps() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r' | while read pid; do
    [ -z "$pid" ] && continue
    name=$(tasklist //FI "PID eq $pid" //NH //FO CSV 2>/dev/null | head -1 | cut -d, -f1 | tr -d '"\r')
    [ "$name" = "dwm.exe" ] && continue
    echo -n "$pid:$name "
  done
}

wait_gpu() {
  while true; do
    apps=$(other_apps)
    all=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | tr -d '\r' | tr '\n' ';')
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r')
    if [ -z "$apps" ] && [ -n "$used" ] && [ "$used" -lt 1500 ]; then
      echo "[$(date +%T)] GPU free: used=${used}MB (nvidia-smi list: [$all])"; return 0
    fi
    echo "[$(date +%T)] GPU busy: used=${used}MB apps=[$apps]; waiting 30 s"
    [ -f logs/$T.stop ] && return 1
    sleep 30
  done
}

for r in 0 1 2; do
  for s in $SEQS; do
    [ -f logs/$T.stop ] && break 2
    d=results/$T/${s}_r$r
    if [ -f $d/run.json ] && grep -qE '"status": "(ok|failed|oom|timeout)"' $d/run.json; then
      echo "[$(date +%T)] skip $s r$r (already finished: $(grep -oE '"status": "[a-z]+"' $d/run.json))"
      n=$((n+1)); echo done=$n total=$total >> $P; continue
    fi
    wait_gpu || break 2
    mkdir -p $d
    nvidia-smi > $d/nvidia_smi_before.txt 2>&1
    echo "[$(date +%T)] start $s r$r"
    timeout $TO $PY scripts/run_euroc.py --seq $s --weights data/weights/droid.pth --disable_vis --probe off --out $d > $d/stdout.log 2>&1
    x=$?
    if [ $x -eq 124 ]; then $PY scripts/T-003_mark_timeout.py $d $TO; echo "[$(date +%T)] TIMEOUT $s r$r"; fi
    [ $x -ne 0 ] && rc=$x
    echo "[$(date +%T)] end $s r$r rc=$x $(grep -a 'ATE rmse' $d/stdout.log | tail -1) | $(tail -1 $d/stdout.log)"
    n=$((n+1)); echo done=$n total=$total >> $P
    sleep 10   # let WDDM release the finished process's memory before the next GPU check
  done
done
echo finished=1 exit=$rc >> $P
