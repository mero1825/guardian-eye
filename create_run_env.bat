@echo off
setlocal
cd /d "%~dp0"

echo.
echo =====================================================
echo   Guardian Eye -- Runtime Environment Setup
echo   Creates: guaard_venv\
echo   Used for: main.py and test_video_distance_only.py
echo =====================================================
echo.

REM ── Check Python ─────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.11 from python.org
    pause & exit /b 1
)

REM ── Create venv ──────────────────────────────────────
echo [1/5] Creating guaard_venv ...
python -m venv guaard_venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause & exit /b 1
)

REM ── Activate ─────────────────────────────────────────
call guaard_venv\Scripts\activate.bat

REM ── Upgrade pip ──────────────────────────────────────
echo [2/5] Upgrading pip ...
python -m pip install --upgrade pip --quiet

REM ── PyTorch ──────────────────────────────────────────
echo [3/5] Installing PyTorch ...
echo.
echo   Choose your PyTorch build:
echo     [1] CUDA 12.4  (recommended if you have an NVIDIA GPU)
echo     [2] CPU only   (fine for running -- ONNX inference uses CPU anyway)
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

REM ── Core dependencies (incl. EasyOCR for text recognition) ──
echo.
echo [4/5] Installing core runtime dependencies ...
echo   Note: OCR uses EasyOCR (ARM64-compatible; PaddleOCR has no Raspberry Pi build).
pip install ^
    ultralytics>=8.3.0 ^
    "opencv-python>=4.8.0" ^
    "numpy<2.0" ^
    "onnxruntime>=1.18.0" ^
    "easyocr==1.7.2" ^
    "sounddevice>=0.4.6" ^
    "openai-whisper>=20240930" ^
    "symspellpy>=6.7.7" ^
    arabic-reshaper ^
    python-bidi ^
    lapx

if errorlevel 1 (
    echo [ERROR] Some dependencies failed to install.
    echo   Check the output above and install missing packages manually.
    pause & exit /b 1
)

REM ── Fix OpenCV: EasyOCR pulls in opencv-python-headless, which has
REM    no GUI and would break the cv2.imshow() preview window. Remove it
REM    and force the full opencv-python build to stay active.
echo.
echo   Ensuring full (GUI) OpenCV build is active ...
pip uninstall -y opencv-python-headless
pip install --force-reinstall --no-deps "opencv-python>=4.8.0"

REM ── Voice features (optional) ─────────────────────────
echo.
echo [5/5] Installing voice feature dependencies ...
echo   (scene description + navigation -- optional, app runs without them)
pip install ^
    "faster-whisper>=1.0.3" ^
    "googlemaps>=4.10.0" ^
    "google-generativeai>=0.7.0" ^
    "openwakeword>=0.6.0"

if errorlevel 1 (
    echo [WARN] Some voice-feature packages failed.
    echo   Core detection still works. To use scene description or navigation,
    echo   install manually: pip install faster-whisper googlemaps google-generativeai
)

echo.
echo =====================================================
echo   Done!  guaard_venv is ready.
echo.
echo   To run the app:
echo.
echo     guaard_venv\Scripts\activate
echo     python main.py
echo.
echo   To test with a video file:
echo     1. Open test_video_distance_only.py
echo     2. Set VIDEO_PATH at the top to your video file
echo     3. Run: python test_video_distance_only.py
echo.
echo   Keys while running:
echo     R = read detected text aloud
echo     D = describe the current scene (requires GEMINI_API_KEY)
echo     N = navigate by voice (requires MAPS_API_KEY + ASR model)
echo     X = stop active navigation
echo     Q = quit
echo.
echo   Voice feature setup (optional):
echo     set GEMINI_API_KEY=your_key_here
echo     set MAPS_API_KEY=your_key_here
echo     set ORIGIN_LAT=30.0444
echo     set ORIGIN_LON=31.2357
echo     set ASR_MODEL_PATH=path\to\faster-whisper-model
echo =====================================================
echo.
pause
