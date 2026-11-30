@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "..\.venv\Scripts\python.exe" (
  echo ERROR: Khong tim thay ..\.venv\Scripts\python.exe
  pause
  exit /b 1
)
"..\.venv\Scripts\python.exe" "step4_gui_compact.py"
if errorlevel 1 pause
