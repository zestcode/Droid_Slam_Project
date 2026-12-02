#!/usr/bin/env bash
# T-010: official demo.py on TUM fr1_desk and fr1_room, one run each, one after the other (fresh process per run).
cd /d/Robotics/DroidSLAM; T=T-010; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
echo start=$(date +%s) > $P; n=0; total=2; rc=0
for s in rgbd_dataset_freiburg1_desk rgbd_dataset_freiburg1_room; do
  [ -f logs/$T.stop ] && break
  $PY scripts/T-010_run_demo.py $s || rc=$?
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
