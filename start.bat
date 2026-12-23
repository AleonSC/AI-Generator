@echo off
setlocal
cd /d "%~dp0"
title AI Generator

if exist .venv\installed.txt goto run

echo First-time setup. This downloads about 3 GB and only happens once.
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>nul
if errorlevel 1 goto nopython
py -3 -m venv .venv
if errorlevel 1 goto failed
.venv\Scripts\python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
if errorlevel 1 goto failed
.venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo done> .venv\installed.txt

:run
.venv\Scripts\python app.py
pause
exit /b

:nopython
echo Python 3.11 or newer is needed. Get it from https://www.python.org/downloads/ and run this again.
pause
exit /b 1

:failed
echo Setup failed. See the error above, then run this again.
pause
exit /b 1
