@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B server.py
) else if exist "D:\conda\envs\qwen-vl\python.exe" (
  "D:\conda\envs\qwen-vl\python.exe" -B server.py
) else (
  python -B server.py
)
if errorlevel 1 (
  echo Deep model unavailable. Opening offline demo.
  start "" "index.html"
  pause
)
