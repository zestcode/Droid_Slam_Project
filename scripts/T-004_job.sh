#!/bin/bash
# [T-004] V1_01_easy mono, base (--probe off) vs probe (--probe L1), 5 runs each, interleaved base_r0, probe_r0, base_r1, ...
# One fresh process per run, 30-min timeout per run.
cd /d/Robotics/DroidSLAM; T=T-004; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
TO=1800
echo start=$(date +%s) > $P; n=0; total=10; rc=0
for r in 0 1 2 3 4; do
  for c in base probe; do
    [ -f logs/$T.stop ] && break 2
    if [ $c = base ]; then pr=off; else pr=L1; fi
    d=results/$T/${c}_r$r; mkdir -p $d
    echo "[$(date +%T)] start ${c}_r$r probe=$pr"
    timeout $TO $PY scripts/run_euroc.py --seq V1_01_easy --weights data/weights/droid.pth --disable_vis --probe $pr --out $d > $d/stdout.log 2>&1
    x=$?
    if [ $x -eq 124 ]; then $PY scripts/T-004_mark_timeout.py $d $TO; echo "[$(date +%T)] TIMEOUT ${c}_r$r"; fi
    [ $x -ne 0 ] && rc=$x
    echo "[$(date +%T)] end ${c}_r$r rc=$x $(grep -a 'ATE rmse' $d/stdout.log | tail -1) $(tail -1 $d/stdout.log)"
    n=$((n+1)); echo done=$n total=$total >> $P
  done
done
echo finished=1 exit=$rc >> $P
