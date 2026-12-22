@echo off
cd /d "%~dp0"
python -m PyInstaller --noconfirm --clean SystemAudioRecorder.spec
if errorlevel 1 (
    echo PyInstaller failed. Install it with: pip install pyinstaller
    exit /b 1
)
echo Built "%~dp0dist\SystemAudioRecorder.exe"
