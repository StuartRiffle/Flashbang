@echo off
rem Starts the Flashbang tray app (building the front end if needed). Select a model from its menu to start the engine.
rem UI: http://127.0.0.1:11434/  OpenAI API: http://127.0.0.1:11434/v1 (the port is a setting: Settings, Server; --port overrides it)
rem Optional: --model qfn|27b|9b (an installed quant) or qfn-q3 and the like; engine settings follow --, e.g. -- --kv-format e4m3.
setlocal
cd /d "%~dp0"
if not exist "%~dp0rt\flashbang.exe" echo The engine is not built yet: run rt\build.bat before loading a model.
if not exist "%~dp0fe\flashbang-desktop.exe" call "%~dp0fe\build.bat"
if not exist "%~dp0fe\flashbang-desktop.exe" exit /b 1
start "" "%~dp0fe\flashbang-desktop.exe" %*
echo Flashbang is in the system tray. Double-click for status and Dashboard; right-click to load a model or quit.
