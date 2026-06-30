"""
Step 1 — INT8 Quantization using Sony Model Compression Toolkit (MCT)
======================================================================
Converts merged_v2.onnx (float32, 15 MB) to merged_v2_int8.onnx (~4 MB).
INT8 is required by the IMX500 NPU.

Run on: Windows or Linux (your laptop is fine for this step)
Environment: train_venv  (pip install model-compression-toolkit onnx onnxruntime)

Run:
    python imx500/step1_quantize_mct.py

Calibration images:
    Put 100-300 representative images into  imx500/calibration_images/
    Use images that look like what the actual camera will see:
      - indoor corridors, doors, stairs, signs, streets, people
    The more representative, the better INT8 accuracy.

    Quick option: use your training dataset images.
    Copy them from:  training/dataset/train/images/  →  imx500/calibration_images/
"""

import cv2
import glob
import numpy as np
import sys
from pathlib import Path

HERE      = Path(__file__).parent.parent        # guardian_eye/
ONNX_IN   = HERE / "models" / "merged_v2.onnx"
ONNX_OUT  = HERE / "imx500" / "merged_v2_int8.onnx"
CALIB_DIR = HERE / "imx500" / "calibration_images"

IMG_SIZE  = 640   # must match what the model expects

# ── Validate ──────────────────────────────────────────────────────────
if not ONNX_IN.exists():
    print(f"[ERROR] Model not found: {ONNX_IN}")
    print("        Run training steps 1-4 first, or place merged_v2.onnx in models/")
    sys.exit(1)

image_paths = (
    glob.glob(str(CALIB_DIR / "*.jpg")) +
    glob.glob(str(CALIB_DIR / "*.jpeg")) +
    glob.glob(str(CALIB_DIR / "*.png"))
)

if len(image_paths) < 10:
    print(f"[ERROR] Only {len(image_paths)} images found in {CALIB_DIR}")
    print("        Add at least 100 representative images (see script header).")
    sys.exit(1)

print(f"Found {len(image_paths)} calibration images.")

# ── Install check ──────────────────────────────────────────────────────
try:
    import model_compression_toolkit as mct
except ImportError:
    print("[ERROR] model-compression-toolkit not installed.")
    print("        Run: pip install model-compression-toolkit onnx onnxruntime")
    sys.exit(1)

# ── Representative dataset ────────────────────────────────────────────
def representative_dataset():
    """Yields preprocessed images one at a time for MCT calibration."""
    for path in image_paths[:300]:      # cap at 300 images
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0           # normalise to [0, 1]
        img = np.transpose(img, (2, 0, 1))[np.newaxis] # [1, 3, H, W]
        yield [img]

# ── Target platform capabilities for IMX500 ───────────────────────────
print("Loading IMX500 target platform capabilities ...")
target_platform_cap = mct.get_target_platform_capabilities(
    fw_name              = "onnx",
    target_platform_name = "imx500",
    target_platform_version = "v1",
)

# ── Quantize ──────────────────────────────────────────────────────────
print(f"\nQuantizing {ONNX_IN.name} to INT8 ...")
print("This may take 10-30 minutes depending on the number of calibration images.")

quantized_model, quantization_info = mct.ptq.onnx_post_training_quantization(
    onnx_model_file          = str(ONNX_IN),
    representative_data_gen  = representative_dataset,
    target_platform_capabilities = target_platform_cap,
)

# ── Export ────────────────────────────────────────────────────────────
print(f"\nSaving quantized model → {ONNX_OUT} ...")
mct.exporter.onnx_export_model(
    model          = quantized_model,
    save_model_path = str(ONNX_OUT),
    target_platform_capabilities = target_platform_cap,
)

size_mb = ONNX_OUT.stat().st_size / 1e6
print(f"Done. Size: {size_mb:.1f} MB  (was {ONNX_IN.stat().st_size / 1e6:.1f} MB)")

# ── Quick sanity check ────────────────────────────────────────────────
try:
    import onnxruntime as ort
    sess    = ort.InferenceSession(str(ONNX_OUT), providers=["CPUExecutionProvider"])
    dummy   = np.zeros((1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    outputs = sess.run(None, {sess.get_inputs()[0].name: dummy})
    print(f"Verified output shape: {outputs[0].shape}")
except Exception as e:
    print(f"[WARN] Verification failed: {e}")

print("""
══════════════════════════════════════════════════════
  Done!  INT8 model ready.

  Copy to Raspberry Pi, then run:
      python imx500/step2_package_rpk.sh   (on Pi)

  Or transfer just the quantized model:
      scp imx500/merged_v2_int8.onnx  pi@raspberrypi.local:~/guardian_eye/
══════════════════════════════════════════════════════
""")
