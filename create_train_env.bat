@echo off
setlocal
cd /d "%~dp0"

echo.
echo =====================================================
echo   Guardian Eye -- Training Environment Setup
echo   Creates: train_venv\
echo   Used for: step1 through step4 (building the model)
echo =====================================================
echo.

REM ── Check Python ─────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.11 from python.org
    pause & exit /b 1
)

REM ── Create venv ──────────────────────────────────────
echo [1/4] Creating train_venv ...
python -m venv train_venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause & exit /b 1
)

REM ── Activate ─────────────────────────────────────────
call train_venv\Scripts\activate.bat

REM ── Upgrade pip ──────────────────────────────────────
echo [2/4] Upgrading pip ...
python -m pip install --upgrade pip --quiet

REM ── PyTorch ──────────────────────────────────────────
echo [3/4] Installing PyTorch ...
echo.
echo   Choose your PyTorch build:
echo     [1] CUDA 12.4  (recommended if you have an NVIDIA GPU)
echo     [2] CPU only   (slower training, no GPU needed)
echo.
set /p TORCH_CHOICE="Enter 1 or 2: "

if "%TORCH_CHOICE%"=="1" (
    echo Installing PyTorch with CUDA 12.4 ...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
) else (
    echo Installing PyTorch CPU-only ...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

if errorlevel 1 (
    echo [ERROR] PyTorch installation failed.
    pause & exit /b 1
)

REM ── Training dependencies ─────────────────────────────
echo.
echo [4/4] Installing training dependencies ...
pip install "numpy<2.0" roboflow onnx onnxruntime

if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause & exit /b 1
)

echo.
echo =====================================================
echo   Done!  train_venv is ready.
echo.
echo   Run the training pipeline in this order:
echo.
echo   1. Activate the env:
echo         train_venv\Scripts\activate
echo.
echo   2. Patch and install ultralytics:
echo         python training\step1_setup_ultralytics.py
echo.
echo   3. Train the custom 4-class head (~2h GPU / ~10h CPU):
echo         python training\step2_train_custom_head.py
echo.
echo   4. Build the merged dual-head model:
echo         python training\step3_build_merged_model.py
echo.
echo   5. Export to ONNX (produces models\merged_v2.onnx):
echo         python training\step4_export_onnx.py
echo.
echo   After step 5, deactivate train_venv and use
echo   guaard_venv (create_run_env.bat) to run the app.
echo =====================================================
echo.
pause
