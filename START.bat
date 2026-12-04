@echo off
title Green AI Estimator
cd /d "%~dp0"
if not exist app.py goto noapp
if not exist requirements.txt goto noapp

set "PY=python"
python --version >nul 2>&1
if errorlevel 1 set "PY=py"
%PY% --version
if errorlevel 1 goto nopython

if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed

echo Installing packages. The first time can take several minutes...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo Starting the dashboard at http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py
goto end

:noapp
echo ERROR: app.py or requirements.txt was not found.
echo Extract the whole zip first, then run START.bat from that folder, then try again.
echo Files in this folder:
dir /b
goto end

:nopython
echo ERROR: Python was not found. Install it from python.org and tick "Add Python to PATH".
goto end

:failed
echo ERROR: Setup failed. Take a screenshot of the messages above.

:end
pause
