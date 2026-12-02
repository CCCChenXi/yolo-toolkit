@echo off
rem Start the annotation station with the local or shared vision Python.
setlocal
cd /d "%~dp0"
set "PY=%~dp0..\..\projects\wechat-vision\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 annotator\app.py --host 0.0.0.0 --images data\v19_priority_full2\images --labels data\v19_priority_full2\labels --prelabel data\v19_priority_full2\prelabel --classes data\classes.json --open %*
if errorlevel 1 pause
