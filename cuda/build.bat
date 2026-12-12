@echo off
cd /d "%~dp0"
rem CUDA 12.9 (its binaries run on NVIDIA drivers from 575), VS 2022 for nvcc and the C++20 host bench (it includes ..\src)
if "%CUDA_PATH_V12_9%"=="" set "CUDA_PATH_V12_9=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not exist build mkdir build
call ..\tool\vcvars.bat 2022 || exit /b 1
rem sm_86 code (RTX 30 and 40) and its PTX (JIT on later GPUs), sm_120a with the FP4 kernels
"%CUDA_PATH_V12_9%\bin\nvcc" -c -O3 -std=c++17 -lineinfo -gencode arch=compute_86,code=[sm_86,compute_86] -DFB_SM120A -gencode arch=compute_120a,code=sm_120a -o build\fbcu.obj fbcu.cu || exit /b 1
cl /nologo /c /O2 /std:c++20 /EHsc /MT /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /I"%CUDA_PATH_V12_9%\include" /Fobuild\ fbcu_bench.cpp || exit /b 1
link /nologo /OUT:fbcu.exe build\fbcu_bench.obj build\fbcu.obj "/LIBPATH:%CUDA_PATH_V12_9%\lib\x64" cudart_static.lib || exit /b 1
echo built fbcu.exe
