"""
Step 2 — Train the custom 4-class detection head
==================================================
Trains a new YOLOv8n Detect head on 4 custom classes:
    0 = door
    1 = downstairs
    2 = readable_text
    3 = upstairs

The first 22 layers (backbone + neck) are FROZEN so the pretrained
COCO weights are preserved exactly.  Only the new Detect head (layer 22)
learns.

After training the script:
  • Renames the trained head weights from layer 22 → layer 23
    (because in the dual-head model it will occupy slot 23)
  • Saves them to  guardian_eye/training/yolov8n_lp.pth

Run:
    python training/step2_train_custom_head.py

Dataset:
    Downloaded automatically from Roboflow.
    To use your own dataset, set DATASET_YAML below to your data.yaml path
    and set USE_ROBOFLOW = False.

Requirements:
    pip install roboflow
    Step 1 must be complete (patched ultralytics installed).
"""

import os
import sys
import copy
import torch
import shutil
from pathlib import Path

HERE = Path(__file__).parent.parent   # guardian_eye/

# ── Config ────────────────────────────────────────────────────────────
USE_ROBOFLOW   = True          # set False to use your own dataset
ROBOFLOW_KEY   = "THACtQGzzaMzIBeAaavp"
ROBOFLOW_WS    = "mero1825-c02fm"
ROBOFLOW_PROJ  = "new_classes"
ROBOFLOW_VER   = 2

DATASET_YAML   = str(HERE / "training" / "dataset" / "data.yaml")   # used if USE_ROBOFLOW=False
TRAIN_EPOCHS   = 100
FREEZE_LAYERS  = 22    # freeze layers 0-21 (backbone + neck), train layer 22 (custom head)
PATIENCE       = 20
RUNS_DIR       = str(HERE / "training" / "runs")
OUTPUT_WEIGHTS = HERE / "training" / "yolov8n_lp.pth"

# ── Download dataset from Roboflow ────────────────────────────────────
if USE_ROBOFLOW:
    from roboflow import Roboflow
    rf      = Roboflow(api_key=ROBOFLOW_KEY)
    project = rf.workspace(ROBOFLOW_WS).project(ROBOFLOW_PROJ)
    dataset = project.version(ROBOFLOW_VER).download("yolov8", location=str(HERE / "training" / "dataset"))
    DATASET_YAML = str(HERE / "training" / "dataset" / "data.yaml")
    print(f"Dataset downloaded to: {HERE / 'training' / 'dataset'}")

# ── Load pretrained YOLOv8n ───────────────────────────────────────────
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
old_dict = copy.deepcopy(model.state_dict())
print("Loaded yolov8n.pt — pretrained COCO weights.")

# ── Keep BatchNorm layers in eval mode so COCO BN stats don't drift ──
def put_in_eval_mode(trainer, n_layers=22):
    for name, module in trainer.model.named_modules():
        parts = name.split(".")
        if name.endswith("bn") and len(parts) > 1:
            try:
                layer_idx = int(parts[1])
                if layer_idx < n_layers:
                    module.eval()
                    module.track_running_stats = False
            except (ValueError, IndexError):
                pass

model.add_callback("on_train_epoch_start",    put_in_eval_mode)
model.add_callback("on_pretrain_routine_start", put_in_eval_mode)

# ── Train — only layer 22 (custom head) is updated ───────────────────
print(f"\nTraining custom head for {TRAIN_EPOCHS} epochs (freeze={FREEZE_LAYERS}) ...")
results = model.train(
    data      = DATASET_YAML,
    freeze    = FREEZE_LAYERS,
    epochs    = TRAIN_EPOCHS,
    imgsz     = 640,
    plots     = True,
    save      = True,
    val       = True,
    workers   = 4,
    patience  = PATIENCE,
    save_period = 10,
    project   = RUNS_DIR,
    name      = "custom_head",
)

# ── Extract layer-22 weights and rename to layer-23 ──────────────────
# In the dual-head model, the COCO head occupies layer 22 and the custom
# head occupies layer 23.  We rename now so step 3 can load them directly.
print("\nExtracting custom head weights (layer 22 → layer 23) ...")
custom_head_weights = {}
for key, val in model.state_dict().items():
    if key.startswith("model.model.22"):
        new_key = key.replace("model.model.22", "model.model.23")
        custom_head_weights[new_key] = val

torch.save(custom_head_weights, OUTPUT_WEIGHTS)
print(f"Saved {len(custom_head_weights)} tensors → {OUTPUT_WEIGHTS}")

print("""
══════════════════════════════════════════════════════
  Done!  Custom head weights saved.

  Next step:
      python training/step3_build_merged_model.py
══════════════════════════════════════════════════════
""")
