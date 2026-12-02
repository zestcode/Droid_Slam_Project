#!/bin/bash
# [T-001] wrapper: run scripts/build_ext.cmd (MSVC + CUDA 13.0) and log to logs/T-001_build.log
cd /d/Robotics/DroidSLAM
export CUDA_VISIBLE_DEVICES=0
MSYS_NO_PATHCONV=1 cmd.exe /c "D:\Robotics\DroidSLAM\scripts\build_ext.cmd" > logs/T-001_build.log 2>&1
rc=$?
echo "build_exit=$rc" >> logs/T-001_build.log
exit $rc
