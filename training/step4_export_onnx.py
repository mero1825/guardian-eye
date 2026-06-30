"""
Step 4 — Export merged_v2.pt → merged_v2.onnx
===============================================
Loads the dual-head merged_v2.pt model and exports it to standard ONNX format.

The export works because of the ConcatHead fix in architecture/conv.py:
  • Original (broken): concatenated along dim=2 → doubled anchor count (16800)
  • Fixed:             concatenates class scores along dim=1 → standard (8400)

Output tensor shape: [1, 88, 8400]
  • 4   bbox channels    (from COCO head — better trained bbox regressor)
  • 80  COCO class scores
  • 4   custom class scores (door, downstairs, readable_text, upstairs)

After export:
  • merged_v2.onnx runs on ANY machine with standard ultralytics + onnxruntime
  • No patched ultralytics needed for inference — ConcatHead is baked into the graph

Run:
    python training/step4_export_onnx.py

Requirements:
    pip install onnx onnxruntime
    Step 3 must be complete (merged_v2.pt must exist in models/).
"""

import shutil
import numpy as np
from pathlib import Path
from ultralytics import YOLO

HERE       = Path(__file__).parent.parent    # guardian_eye/
INPUT_PT   = HERE / "models" / "merged_v2.pt"
OUTPUT_DIR = HERE / "models"
ONNX_NAME  = "merged_v2.onnx"

# ── Validate ──────────────────────────────────────────────────────────
if not INPUT_PT.exists():
    raise FileNotFoundError(
        f"merged_v2.pt not found: {INPUT_PT}\n"
        "Run step 3 first:  python training/step3_build_merged_model.py"
    )

# ── Export ────────────────────────────────────────────────────────────
print(f"Loading {INPUT_PT} ...")
model = YOLO(str(INPUT_PT))

print("Exporting to ONNX ...")
export_path = model.export(
    format  = "onnx",
    imgsz   = 640,
    opset   = 12,
    dynamic = False,
    simplify = True,
)

# ── Move to models/ ───────────────────────────────────────────────────
export_path = Path(export_path)
dest = OUTPUT_DIR / ONNX_NAME
if export_path != dest:
    shutil.move(str(export_path), str(dest))

size_mb = dest.stat().st_size / 1e6
print(f"\nExported → {dest}  ({size_mb:.1f} MB)")

# ── Verify output shape ───────────────────────────────────────────────
try:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
    outputs = sess.run(None, {sess.get_inputs()[0].name: dummy})
    shape = outputs[0].shape
    print(f"Verified output shape: {shape}")

    expected = (1, 88, 8400)
    if shape == expected:
        print("[PASS] Shape is correct — standard single-head format.")
    else:
        print(f"[WARN] Expected {expected}, got {shape}.")
        print("       Check that architecture/conv.py is the patched version.")
except ImportError:
    print("onnxruntime not installed — skipping shape verification.")
    print("Install with: pip install onnxruntime")

print(f"""
══════════════════════════════════════════════════════
  Done!  {ONNX_NAME} is ready.

  Classes (88 channels):
    0-79  : COCO classes (person, car, bicycle, ...)
    80    : door
    81    : downstairs
    82    : readable_text
    83    : upstairs

  Run the system:
      python main.py
  or test with video:
      python test_video_distance_only.py
══════════════════════════════════════════════════════
""")
