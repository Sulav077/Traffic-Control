@echo off
REM ===========================================================================
REM Nepal Traffic AI System - Windows Installation Script
REM ===========================================================================
REM Target: Windows 11, Intel i7-1255U (Iris Xe graphics), CPU + OpenVINO
REM ===========================================================================

setlocal enabledelayedexpansion
cd /d "%~dp0"

echo.
echo ============================================================
echo  Nepal Traffic AI System - Installer
echo ============================================================
echo  Target: Intel Iris Xe with OpenVINO acceleration
echo  OS: Windows 11+
echo ============================================================
echo.

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+ from python.org
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo [OK] Python version: %PYTHON_VERSION%

REM Check pip
pip --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: pip not found
    pause
    exit /b 1
)

echo.
echo [STEP 1] Upgrading pip, setuptools, and wheel...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto error

echo.
echo [STEP 2] Installing PyTorch for CPU (Intel optimized)...
echo   - This will download ~200MB
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto error

echo.
echo [STEP 3] Installing YOLOv8 (Ultralytics)...
pip install ultralytics
if errorlevel 1 goto error

echo.
echo [STEP 4] Installing OpenVINO for Intel Iris Xe acceleration...
echo   - This enables 2-3x speedup on CPU
pip install openvino openvino-dev
if errorlevel 1 goto error

echo.
echo [STEP 5] Installing OpenCV for video processing...
pip install opencv-python
if errorlevel 1 goto error

echo.
echo [STEP 6] Installing EasyOCR for license plate recognition...
echo   - This will download ~100MB of model files on first use
pip install easyocr
if errorlevel 1 goto error

echo.
echo [STEP 7] Installing data science tools...
pip install numpy pandas scikit-learn matplotlib
if errorlevel 1 goto error

echo.
echo [STEP 8] Installing Jupyter for notebooks...
pip install jupyter jupyterlab ipywidgets
if errorlevel 1 goto error

echo.
echo ============================================================
echo  ✅ INSTALLATION COMPLETE
echo ============================================================
echo.
echo Next steps:
echo   1. Add video file to: input\
echo   2. Run the pipeline:  python analyze.py
echo   3. Check output:      output\annotated_traffic.mp4
echo.
echo To convert model to OpenVINO format:
echo   python scripts\convert_to_openvino.py
echo.
echo To run training (Colab):
echo   - Upload notebooks\phase1_training_colab.ipynb to Google Colab
echo   - Run: notebooks\phase2_finetune_local.py
echo.
echo ============================================================
echo.
pause
exit /b 0

:error
echo.
echo ============================================================
echo  ❌ INSTALLATION FAILED
echo ============================================================
echo.
pause
exit /b 1
