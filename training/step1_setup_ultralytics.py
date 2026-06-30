"""
Step 1 — Set up patched ultralytics
====================================
Clones ultralytics at the exact commit used in this project, installs our
fixed conv.py (which contains ConcatHead), copies the dual-head YAML config,
and installs the package in editable mode so imports resolve correctly.

Run:
    python training/step1_setup_ultralytics.py

Requirements:
    git must be installed and on PATH.
    pip / Python environment must be active.
"""

import subprocess
import shutil
import sys
from pathlib import Path

HERE        = Path(__file__).parent.parent          # guardian_eye/
ARCH        = HERE / "architecture"
ULTRA_DIR   = HERE / "ultralytics_src"              # cloned here

COMMIT = "6806f15396432fffb951250d650454b840eb4c28"  # ultralytics 8.3.28 — tested commit

# ── 1. Clone ──────────────────────────────────────────────────────────
if not ULTRA_DIR.exists():
    print("[1/4] Cloning ultralytics ...")
    subprocess.run(
        ["git", "clone", "https://github.com/ultralytics/ultralytics", str(ULTRA_DIR)],
        check=True,
    )
else:
    print("[1/4] ultralytics_src already exists — skipping clone.")

# ── 2. Pin to tested commit ───────────────────────────────────────────
print(f"[2/4] Pinning to commit {COMMIT[:12]} ...")
subprocess.run(["git", "-C", str(ULTRA_DIR), "reset", "--hard", COMMIT], check=True)

# ── 3. Install our patched conv.py ───────────────────────────────────
print("[3/4] Installing patched conv.py (contains fixed ConcatHead) ...")
src = ARCH / "conv.py"
dst = ULTRA_DIR / "ultralytics" / "nn" / "modules" / "conv.py"
shutil.copy2(src, dst)
print(f"      {src} → {dst}")

# ── 4. Install dual-head YAML config ─────────────────────────────────
print("[3/4] Installing yolov8n-2xhead.yaml ...")
yaml_src = ARCH / "yolov8n-2xhead.yaml"
yaml_dst = ULTRA_DIR / "ultralytics" / "cfg" / "models" / "v8" / "yolov8n-2xhead.yaml"
shutil.copy2(yaml_src, yaml_dst)
print(f"      {yaml_src} → {yaml_dst}")

# ── 5. pip install -e ────────────────────────────────────────────────
print("[4/4] Installing ultralytics in editable mode ...")
subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(ULTRA_DIR)], check=True)

print("""
══════════════════════════════════════════════════════
  Done!  Patched ultralytics installed.

  ConcatHead is now available as a layer in ultralytics.
  The YAML config yolov8n-2xhead.yaml is registered.

  Next step:
      python training/step2_train_custom_head.py
══════════════════════════════════════════════════════
""")
