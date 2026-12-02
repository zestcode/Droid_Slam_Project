#!/bin/bash
# T-007 final rebuild (kind analyze, CPU only): analysis -> figures -> index.html. Read-only on results/T-004, results/T-005.
cd /d/Robotics/DroidSLAM; T=T-007; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=""
mkdir -p logs results/$T
echo start=$(date +%s) > $P; n=0; total=3; rc=0
for u in analyze figures index; do
  [ -f logs/$T.stop ] && break
  $PY -I scripts/${T}_${u}.py > results/${T}/${u}.log 2>&1 || rc=$?
  n=$((n+1)); echo done=$n total=$total unit=$u rc=$rc >> $P
  [ $rc -ne 0 ] && break
done
echo finished=1 exit=$rc >> $P
exit $rc
