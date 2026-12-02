#!/bin/bash
# [T-008] 5 MH sequences (fewest frames first), mono, official config, --probe off, 1 run each, 20-min timeout per run.
# GPU exclusivity: first wait until T-004's GPU job has finished (logs/T-004.progress has finished=1) and the runner
# writes gpu_used_mb_before (edited only after T-004 finished, so T-004's runs are not affected).
# Before every run: wait until nvidia-smi shows no compute process and memory.used < 1500 MB; snapshot nvidia-smi.
cd /d/Robotics/DroidSLAM; T=T-008; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
TO=1200
echo start=$(date +%s) > $P; n=0; total=5; rc=0
echo "[$(date +%T)] job (re)started"

echo "[$(date +%T)] waiting for T-004 GPU job to finish (logs/T-004.progress finished=1)"
until grep -q 'finished=1' logs/T-004.progress 2>/dev/null; do
  [ -f logs/$T.stop ] && { echo finished=1 exit=0 >> $P; exit 0; }
  sleep 30
done
echo "[$(date +%T)] T-004 finished: $(tail -1 logs/T-004.progress)"
until grep -q 'gpu_used_mb_before' scripts/run_euroc.py; do
  [ -f logs/$T.stop ] && { echo finished=1 exit=0 >> $P; exit 0; }
  sleep 30
done
echo "[$(date +%T)] runner has gpu_used_mb_before"

# Compute processes on the GPU other than dwm.exe (Windows desktop compositor; nvidia-smi lists it with 0 MiB and
# "[Insufficient Permissions]" even when the GPU is idle, so it is not another compute job).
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
      echo "[$(date +%T)] GPU free: used=${used}MB, no compute process except dwm.exe (nvidia-smi list: [$all])"; return 0
    fi
    echo "[$(date +%T)] GPU busy: used=${used}MB apps=[$apps]; waiting 30 s"
    [ -f logs/$T.stop ] && return 1
    sleep 30
  done
}

for s in MH_04_difficult MH_05_difficult MH_03_medium MH_02_easy MH_01_easy; do
  [ -f logs/$T.stop ] && break
  wait_gpu || break
  d=results/$T/${s}_r0; mkdir -p $d
  nvidia-smi > $d/nvidia_smi_before.txt 2>&1
  echo "[$(date +%T)] start $s"
  timeout $TO $PY scripts/run_euroc.py --seq $s --weights data/weights/droid.pth --disable_vis --probe off --out $d > $d/stdout.log 2>&1
  x=$?
  if [ $x -eq 124 ]; then $PY scripts/T-008_mark_timeout.py $d $TO; echo "[$(date +%T)] TIMEOUT $s"; fi
  [ $x -ne 0 ] && rc=$x
  echo "[$(date +%T)] end $s rc=$x $(grep -a 'ATE rmse' $d/stdout.log | tail -1) $(tail -1 $d/stdout.log)"
  n=$((n+1)); echo done=$n total=$total >> $P
  sleep 10   # let WDDM release the finished process's memory before the next GPU check
done
echo finished=1 exit=$rc >> $P
