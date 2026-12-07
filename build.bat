@echo off
REM Build Automated Breast Ultrasound - single-file BreastUltrasound.exe
REM Run from the project root (the folder containing this file).

setlocal
cd /d "%~dp0"

echo === [1/3] Checking build dependencies ===
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo Installing build requirements from requirements-build.txt ...
    python -m pip install -r requirements-build.txt || goto :fail
)

echo === [2/3] Running PyInstaller (onefile) ===
python -m PyInstaller BreastUltrasound.spec --noconfirm || goto :fail

echo === [3/3] Done ===
echo Output: dist\BreastUltrasound.exe  (single file, ~300 MB)
echo First launch unpacks to a temp folder and may take 30-60 seconds.
goto :eof

:fail
echo BUILD FAILED - see the output above.
exit /b 1
