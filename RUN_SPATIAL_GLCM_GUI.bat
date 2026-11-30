@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "step4_spatial_glcm_gui.py"
) else if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" "step4_spatial_glcm_gui.py"
) else (
  python "step4_spatial_glcm_gui.py"
)
if errorlevel 1 pause
