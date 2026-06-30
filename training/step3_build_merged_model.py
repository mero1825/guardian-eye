"""
Step 3 — Build the merged dual-head model
==========================================
Creates the final merged_v2.pt by combining:

  Layer 0-21  — backbone + neck         from yolov8n.pt  (pretrained COCO)
  Layer 22    — COCO Detect head (80)   from yolov8n.pt  (pretrained COCO)
  Layer 23    — Custom Detect head (4)  from yolov8n_lp.pth (trained in step 2)
  Layer 24    — ConcatHead             (no weights — merges layer 22 + 23 output)

Architecture defined in:  guardian_eye/architecture/yolov8n-2xhead.yaml

Output: guardian_eye/models/merged_v2.pt

Run:
    python training/step3_build_merged_model.py

Requirements:
    Step 1 and Step 2 must be complete.
    yolov8n_lp.pth must exist (produced by step 2).
"""

import torch
from pathlib import Path
from ultralytics import YOLO

HERE            = Path(__file__).parent.parent       # guardian_eye/
CUSTOM_WEIGHTS  = HERE / "training" / "yolov8n_lp.pth"
YAML_PATH       = "ultralytics_src/ultralytics/cfg/models/v8/yolov8n-2xhead.yaml"
OUTPUT_PT       = HERE / "models" / "merged_v2.pt"

# ── Validate inputs ───────────────────────────────────────────────────
if not CUSTOM_WEIGHTS.exists():
    raise FileNotFoundError(
        f"Custom head weights not found: {CUSTOM_WEIGHTS}\n"
        "Run step 2 first:  python training/step2_train_custom_head.py"
    )

# ── Build dual-head architecture + load COCO weights ─────────────────
print("Building dual-head architecture from yolov8n-2xhead.yaml ...")
print("Loading pretrained COCO weights (yolov8n.pt) into backbone + head 1 ...")
model = YOLO(YAML_PATH, task="detect").load("yolov8n.pt")
print(f"  Transferred {sum(1 for _ in model.model.parameters())} parameter groups from yolov8n.pt")

# ── Load custom head weights (layer 23) ───────────────────────────────
print(f"\nLoading custom head weights from {CUSTOM_WEIGHTS} ...")
custom_state = torch.load(CUSTOM_WEIGHTS, map_location="cpu")
result = model.load_state_dict(custom_state, strict=False)
print(f"  Loaded: {len(custom_state)} tensors")
if result.unexpected_keys:
    print(f"  Unexpected keys (ignored): {result.unexpected_keys[:3]} ...")

# ── Verify both heads are distinct ────────────────────────────────────
sd = model.state_dict()
head22_keys = [k for k in sd if "model.22" in k]
head23_keys = [k for k in sd if "model.23" in k]
print(f"\n  Layer 22 (COCO head):   {len(head22_keys)} tensors")
print(f"  Layer 23 (Custom head): {len(head23_keys)} tensors")
assert head22_keys, "Layer 22 (COCO head) missing — check YAML and pretrained weights"
assert head23_keys, "Layer 23 (custom head) missing — did step 2 complete successfully?"

# ── Save ──────────────────────────────────────────────────────────────
OUTPUT_PT.parent.mkdir(parents=True, exist_ok=True)
model.ckpt = {"model": model.model}
model.save(str(OUTPUT_PT))
size_mb = OUTPUT_PT.stat().st_size / 1e6
print(f"\nSaved → {OUTPUT_PT}  ({size_mb:.1f} MB)")

print("""
══════════════════════════════════════════════════════
  Done!  merged_v2.pt contains:
    • Backbone + neck      (COCO pretrained, frozen)
    • Detect head 22       (COCO 80 classes)
    • Detect head 23       (custom 4 classes: door / downstairs / readable_text / upstairs)
    • ConcatHead (layer 24) — merges heads 22+23 at inference

  Next step:
      python training/step4_export_onnx.py
══════════════════════════════════════════════════════
""")
