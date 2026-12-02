#!/bin/bash
# [T-002] download + integrity check of 14 sequences, two lanes in parallel (EuRoC MH, TUM fr1). CPU/network only.
cd /d/Robotics/DroidSLAM; T=T-002; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=""
mkdir -p logs results/$T/status downloads
echo start=$(date +%s) > $P; total=14
lane() {  # $1 = lane name, rest = sequences
  local name=$1; shift; local rc=0
  for s in "$@"; do
    [ -f logs/$T.stop ] && break
    $PY -I scripts/T-002_fetch.py $s > logs/$T.$s.log 2>&1 || rc=1
    n=$(ls results/$T/status/*.json 2>/dev/null | wc -l)
    echo done=$n total=$total >> $P
    echo "$(date +%T) lane=$name seq=$s $(tail -1 logs/$T.$s.log)"
  done
  return $rc
}
lane euroc MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult & pe=$!
lane tum rgbd_dataset_freiburg1_360 rgbd_dataset_freiburg1_desk rgbd_dataset_freiburg1_desk2 rgbd_dataset_freiburg1_floor \
  rgbd_dataset_freiburg1_plant rgbd_dataset_freiburg1_room rgbd_dataset_freiburg1_rpy rgbd_dataset_freiburg1_teddy \
  rgbd_dataset_freiburg1_xyz & pt=$!
rc=0; wait $pe || rc=1; wait $pt || rc=1
echo finished=1 exit=$rc >> $P
