@echo off
cd /d "%~dp0"
rem CUDA 11.2, whose binaries also run on drivers too old for CUDA 13's. nvcc 11.2 needs the VS 2019 host compiler;
rem the C++20 host bench (it includes ..\src) needs VS 2022, which also links (MSVC 2015+ objects mix).
if "%CUDA_PATH_V11_2%"=="" set "CUDA_PATH_V11_2=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2"
if not exist build mkdir build
setlocal
call ..\tool\vcvars.bat 2019 || exit /b 1
rem sm_86 code plus compute_86 PTX (JIT on newer GPUs)
"%CUDA_PATH_V11_2%\bin\nvcc" -c -O3 -std=c++17 -lineinfo -gencode arch=compute_86,code=[sm_86,compute_86] -o build\fbcu.obj fbcu.cu || exit /b 1
endlocal
call ..\tool\vcvars.bat 2022 || exit /b 1
cl /nologo /c /O2 /std:c++20 /EHsc /MT /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /I"%CUDA_PATH_V11_2%\include" /Fobuild\ fbcu_bench.cpp || exit /b 1
link /nologo /OUT:fbcu.exe build\fbcu_bench.obj build\fbcu.obj "/LIBPATH:%CUDA_PATH_V11_2%\lib\x64" cudart_static.lib || exit /b 1
echo built fbcu.exe
