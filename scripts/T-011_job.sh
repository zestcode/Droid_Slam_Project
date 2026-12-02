#!/usr/bin/env bash
# T-011: download + extract TUM fr3_long_office_household, then the official demo.py once (own fresh process).
cd /d/Robotics/DroidSLAM; T=T-011; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
SEQ=rgbd_dataset_freiburg3_long_office_household
URL=https://vision.in.tum.de/rgbd/dataset/freiburg3/$SEQ.tgz
DL=data/tum/_dl_T-011   # new empty download dir for the archive
echo start=$(date +%s) > $P; n=0; total=3; rc=0
mkdir -p $DL
# download: abort if < 2 MB/s for 15 s, then retry on a fresh connection (resume), at most 2 retries
c=1
for a in 0 1 2; do
  [ -f logs/$T.stop ] && break
  echo "download attempt=$a t=$(date +%s)"
  if [ $a -eq 0 ]; then
    curl -L --fail -sS --speed-limit 2000000 --speed-time 15 -o $DL/$SEQ.tgz "$URL"; c=$?
  else
    curl -L --fail -sS --speed-limit 2000000 --speed-time 15 -C - -o $DL/$SEQ.tgz "$URL"; c=$?
  fi
  echo "curl exit=$c t=$(date +%s) size=$(stat -c %s $DL/$SEQ.tgz 2>/dev/null)"
  [ $c -eq 0 ] && break
done
n=$((n+1)); echo done=$n total=$total >> $P
if [ $c -ne 0 ]; then echo "download failed"; echo finished=1 exit=$c >> $P; exit $c; fi
[ -f logs/$T.stop ] && { echo finished=1 exit=0 >> $P; exit 0; }
echo "extract t=$(date +%s)"
tar -xzf $DL/$SEQ.tgz -C data/tum || rc=$?
echo "extract exit=$rc t=$(date +%s) n_rgb=$(ls data/tum/$SEQ/rgb | wc -l)"
n=$((n+1)); echo done=$n total=$total >> $P
if [ $rc -ne 0 ]; then echo finished=1 exit=$rc >> $P; exit $rc; fi
[ -f logs/$T.stop ] && { echo finished=1 exit=0 >> $P; exit 0; }
$PY scripts/T-011_run_demo.py $SEQ || rc=$?
n=$((n+1)); echo done=$n total=$total >> $P
echo finished=1 exit=$rc >> $P
