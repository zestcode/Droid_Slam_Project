#!/bin/bash
# [T-001] 6 V sequences (shortest first), mono, official config, 1 run each, 20-min timeout per run.
cd /d/Robotics/DroidSLAM; T=T-001; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
TO=1200
echo start=$(date +%s) > $P; n=0; total=6; rc=0
for s in V1_02_medium V2_03_difficult V1_03_difficult V2_01_easy V2_02_medium V1_01_easy; do
  [ -f logs/$T.stop ] && break
  d=results/$T/${s}_r0; mkdir -p $d
  echo "[$(date +%T)] start $s" 
  timeout $TO $PY scripts/run_euroc.py --seq $s --weights data/weights/droid.pth --disable_vis --out $d > $d/stdout.log 2>&1
  r=$?
  if [ $r -eq 124 ]; then $PY scripts/T-001_mark_timeout.py $d $TO; echo "[$(date +%T)] TIMEOUT $s"; fi
  [ $r -ne 0 ] && rc=$r
  echo "[$(date +%T)] end $s rc=$r $(tail -1 $d/stdout.log)"
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
