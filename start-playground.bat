@echo off
rem 启动 YOLO 试炼场（Windows 双击即可）
rem ASCII-only on purpose: cmd.exe 在混用 LF 与多字节文本时会切行
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -X utf8 playground\server.py --open %*
) else (
  python -X utf8 playground\server.py --open %*
)
if errorlevel 1 pause
