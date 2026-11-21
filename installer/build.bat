@echo off
rem The engine, the front end and the installer: dist\Flashbang-Setup-<version>.exe, the version the front end's
rem (fe\Cargo.toml). Needs Inno Setup 6 (winget install JRSoftware.InnoSetup).
setlocal
cd /d "%~dp0.."
call rt\build.bat || exit /b 1
call fe\build.bat || exit /b 1
for /f "tokens=3" %%v in ('findstr /b /c:"version = " fe\Cargo.toml') do set VER=%%~v
set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
"%ISCC%" /Q /DAppVersion=%VER% installer\flashbang.iss || exit /b 1
echo built dist\Flashbang-Setup-%VER%.exe
