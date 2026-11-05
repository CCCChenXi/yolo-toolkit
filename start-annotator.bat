@echo off
rem 启动 YOLO 标注台（Windows 双击即可）
rem ASCII-only on purpose: cmd.exe 在混用 LF 与多字节文本时会切行
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -X utf8 annotator\app.py --open %*
) else (
  python -X utf8 annotator\app.py --open %*
)
if errorlevel 1 pause
