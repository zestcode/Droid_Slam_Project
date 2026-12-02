#!/bin/bash
# T-006 (kind: analyze, gpu: none): rebuild every deliverable from the T-004 probe_r0 dump. CPU only.
cd /d/Robotics/DroidSLAM; T=T-006; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=""          # CPU-only ticket: never touch the GPU
echo start=$(date +%s) > $P; n=0; total=4; rc=0
for u in analyze figures viewer index; do
  [ -f logs/$T.stop ] && break
  echo "== $u $(date +%T)"
  $PY scripts/T-006_$u.py || rc=$?
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
exit $rc
