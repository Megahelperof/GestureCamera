@echo off
title GestureCamera v2.2
color 0A
echo.
echo  +==========================================+
echo  ^|       GestureCamera  v2.2                ^|
echo  ^|  OBS pipe + 17 gestures + Settings UI   ^|
echo  +==========================================+
echo.

py --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found.
    echo         Download from https://python.org
    echo         IMPORTANT: Check "Add Python to PATH" during install!
    pause & exit /b
)
echo [INFO] & py --version

echo [INFO] Checking dependencies...
py -m pip install -q --upgrade pip 2>nul
py -m pip install -q opencv-python mediapipe numpy 2>nul

if not exist "%~dp0images\" mkdir "%~dp0images"

echo.
echo [INFO] Starting GestureCamera...
echo        VIRTUAL CAMERA: Open OBS Studio and click
echo        "Start Virtual Camera" before launching!
echo.
echo        S = Settings    Q = Quit
echo.
py "%~dp0gesture_camera.py"

if errorlevel 1 (
    echo.
    echo [ERROR] Crashed. See error above.
    echo.
    echo  Common fixes:
    echo    1. OBS Virtual Camera: Open OBS ^> Start Virtual Camera
    echo    2. Wrong camera: Open Settings ^> Camera ^> Scan
    echo    3. Reinstall mediapipe:  py -m pip install mediapipe --force-reinstall
    echo.
    pause
)
