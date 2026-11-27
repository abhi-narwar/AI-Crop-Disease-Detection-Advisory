@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE=D:\Anaconda\envs\myenv\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE="
    for /f "delims=" %%I in ('where python 2^>nul') do (
        echo %%I | findstr /i "WindowsApps" >nul
        if errorlevel 1 (
            if not defined PY_EXE set "PY_EXE=%%I"
        )
    )
)

if not defined PY_EXE (
    echo [ERROR] Could not locate Anaconda myenv Python interpreter at D:\Anaconda\envs\myenv\python.exe
    echo Activate your Python 3.10 environment and run: python -m backend.main
    exit /b 1
)

echo Launching AgriCure AI using: %PY_EXE%
"%PY_EXE%" -B -m backend.main %*
