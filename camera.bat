@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" camera.py %*
if errorlevel 1 pause
