@echo off
rem Launch the WeChat vision playground with the real v16 clean model first, then comparison models.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "VISION=%~dp0..\..\projects\wechat-vision"
set "RUNS=%VISION%\training\runs"
set "V16=%VISION%\models\v16_clean_20261127.pt"
set "V15=%RUNS%\yolo26n_960_v15_friend_moments\weights\best.pt"
set "V14=%RUNS%\yolo26n_960_v14_friend_moments\weights\best.pt"
set "V13=%RUNS%\yolo26n_960_v13_uia_20261124\weights\best.pt"
set "V12=%RUNS%\yolo26n_960_v12_train_data_from_v11_20261124\weights\best.pt"
set "V11=%RUNS%\yolo26n_960_v11_full\weights\best.pt"
set "WEIGHTS=%V16%,%V15%,%V14%,%V13%,%V12%,%V11%"
set "CLASSES=%~dp0data\classes.json"
set "PY=%VISION%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 playground\server.py --runs "%RUNS%" --weights "%WEIGHTS%" --no-auto --classes "%CLASSES%" --device 0 %*
if errorlevel 1 pause
