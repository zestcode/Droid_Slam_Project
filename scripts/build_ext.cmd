@echo off
rem [T-001] Rebuild droid_backends (editable) from D:\Robotics\DroidSLAM\external\DROID-SLAM in env "droid", then self-test.
rem Only package operation allowed by T-001: pip install --no-build-isolation -e . (lietorch / torch untouched).
rem Adapted from the old environment's scripts\build_ext.cmd (ROOT changed; lietorch build step removed).
setlocal
set ROOT=D:\Robotics\DroidSLAM
set REPO=%ROOT%\external\DROID-SLAM
set PY=D:\Softeware\miniconda\envs\droid\python.exe
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" || goto :fail
set DISTUTILS_USE_SDK=1
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0
set TORCH_CUDA_ARCH_LIST=12.0
set MAX_JOBS=12
echo [T-001] build_ext start %DATE% %TIME%
if exist %REPO%\build rmdir /s /q %REPO%\build
cd /d %REPO%
%PY% -m pip install --no-build-isolation -v -e . || goto :fail
echo [T-001] step droid_backends done %TIME%
cd /d %ROOT%
%PY% -c "import torch, lietorch, droid_backends, torch_scatter, cv2, evo; from lietorch import SE3; x=SE3.Random(4, device='cuda'); print('lietorch ok', (x*x.inv()).log().abs().max().item()); print('droid_backends', droid_backends.__file__)" || goto :fail
echo [T-001] ENV_DONE %DATE% %TIME%
exit /b 0
:fail
echo [T-001] ENV_FAILED %DATE% %TIME%
exit /b 1
