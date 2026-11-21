@echo off
rem The x64 MSVC environment of Visual Studio 2019 or 2022 (any edition with the C++ tools, found through vswhere), for
rem the build scripts: call tool\vcvars.bat 2019|2022. CUDA 11.2's nvcc needs the VS 2019 host compiler; the C++20
rem host code needs VS 2022.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSRANGE="
if "%1"=="2019" set "VSRANGE=[16.0,17.0)"
if "%1"=="2022" set "VSRANGE=[17.0,18.0)"
if not defined VSRANGE (echo usage: vcvars.bat 2019^|2022 & exit /b 1)
set "VSDIR="
if exist "%VSWHERE%" "%VSWHERE%" -version "%VSRANGE%" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\flashbang-vs.txt"
if exist "%TEMP%\flashbang-vs.txt" set /p VSDIR=<"%TEMP%\flashbang-vs.txt"
del "%TEMP%\flashbang-vs.txt" 2>nul
if not defined VSDIR (echo Visual Studio %1 with the C++ build tools was not found & exit /b 1)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
