@echo off
rem fbop.exe, the kernels' standalone verifier and benchmark (README.md). The engine builds its own copies of the ISA
rem objects (rt\build.bat); this is not needed to run Flashbang.
setlocal
cd /d "%~dp0"
where cl >nul 2>nul && goto build
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do call "%%i\VC\Auxiliary\Build\vcvars64.bat" >nul
:build
if not exist build mkdir build

rem one TU per ISA, each compiled with its own /arch and namespace
set CF=/nologo /c /O2 /Oi /GS- /std:c++20 /EHsc /Z7 /W3 /MT /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /MP /Fobuild\
cl %CF% fbop_bench.cpp isa\scalar.cpp isa\sse42.cpp || exit /b 1
cl %CF% /arch:AVX2 isa\avx2.cpp isa\avxvnni.cpp || exit /b 1
cl %CF% /arch:AVX512 isa\avx512.cpp isa\avx512vnni.cpp isa\amx.cpp || exit /b 1

rem baseline objects first: shared COMDATs (CRT/std) resolve to the non-/arch copies
rem NOICF keeps every kernel a distinct symbol for the profiler
link /nologo /DEBUG:FULL /OPT:REF /OPT:NOICF /OUT:fbop.exe build\fbop_bench.obj build\scalar.obj build\sse42.obj ^
    build\avx2.obj build\avxvnni.obj build\avx512.obj build\avx512vnni.obj build\amx.obj dbghelp.lib || exit /b 1
echo built src\fbop.exe
