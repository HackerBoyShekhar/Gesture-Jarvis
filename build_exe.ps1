# Build standalone Windows GestureJARVIS.exe using PyInstaller
$ErrorActionPreference = "Stop"

Write-Host "Ensuring MediaPipe hand_landmarker.task exists..." -ForegroundColor Cyan
if (-not (Test-Path "models\hand_landmarker.task")) {
    New-Item -ItemType Directory -Force -Path "models" | Out-Null
    Invoke-WebRequest `
        -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" `
        -OutFile "models\hand_landmarker.task"
}

Write-Host "Installing PyInstaller if missing..." -ForegroundColor Cyan
python -m pip show pyinstaller | Out-Null
if ($LASTEXITCODE -ne 0) {
    python -m pip install pyinstaller
}

Write-Host "Building dist\GestureJARVIS\GestureJARVIS.exe..." -ForegroundColor Cyan
python -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --name "GestureJARVIS" `
    --icon "assets\jarvis_icon.ico" `
    --add-data "models\hand_landmarker.task;models" `
    --add-data "assets\jarvis_icon.ico;assets" `
    --add-data "assets\jarvis_icon.png;assets" `
    --collect-all mediapipe `
    --collect-all customtkinter `
    --collect-submodules sklearn.neighbors `
    --hidden-import pystray._win32 `
    --hidden-import sklearn.neighbors `
    --hidden-import edge_tts `
    --hidden-import sounddevice `
    main.py

if ($LASTEXITCODE -eq 0) {
    Write-Host "Build complete! Run: dist\GestureJARVIS\GestureJARVIS.exe" -ForegroundColor Green
}
