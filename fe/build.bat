@echo off
setlocal
cd /d "%~dp0"
cargo build --release --locked || exit /b 1
copy /y target\release\flashbang-desktop.exe flashbang-desktop.exe >nul || exit /b 1
echo built fe\flashbang-desktop.exe
