#!/bin/bash
# T-005 (kind: analyze, gpu: none): unit test -> epipolar analysis + metrics -> figures. CPU only.
cd /d/Robotics/DroidSLAM; T=T-005; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=""   # CPU-only ticket: hide the GPU (nothing here imports torch)
mkdir -p results/$T
echo start=$(date +%s) > $P; n=0; total=3; rc=0
for unit in unit_test analyze figures; do
  [ -f logs/$T.stop ] && break
  case $unit in
    unit_test) $PY tools/droid_probe/tests/test_epipolar.py > results/$T/unit_test.log 2>&1 || rc=$? ;;
    analyze)   $PY scripts/T-005_analyze.py > results/$T/analyze.log 2>&1 || rc=$? ;;
    figures)   $PY scripts/T-005_figures.py > results/$T/figures.log 2>&1 || rc=$? ;;
  esac
  echo "unit $unit rc_so_far=$rc $(date +%T)"
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
