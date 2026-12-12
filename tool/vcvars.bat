@echo off
rem The x64 MSVC environment of Visual Studio 2022 (any edition with the C++ tools, found through vswhere), for the
rem build scripts: call tool\vcvars.bat 2022. It is the host compiler of CUDA 12.9's nvcc and builds the C++20 code.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSRANGE="
if "%1"=="2022" set "VSRANGE=[17.0,18.0)"
if not defined VSRANGE (echo usage: vcvars.bat 2022 & exit /b 1)
set "VSDIR="
if exist "%VSWHERE%" "%VSWHERE%" -version "%VSRANGE%" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\flashbang-vs.txt"
if exist "%TEMP%\flashbang-vs.txt" set /p VSDIR=<"%TEMP%\flashbang-vs.txt"
del "%TEMP%\flashbang-vs.txt" 2>nul
if not defined VSDIR (echo Visual Studio %1 with the C++ build tools was not found & exit /b 1)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
