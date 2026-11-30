@echo off
setlocal
cd /d "%~dp0"
if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" "step4_gui.py"
) else (
  python "step4_gui.py"
)
if errorlevel 1 (
  echo.
  echo Co loi khi khoi dong. Kiem tra Python va cac thu vien trong requirements.txt.
  pause
)
