#!/bin/bash
# =============================================================================
# Step 2 — Package INT8 ONNX → RPK (Sony IMX500 format)
# =============================================================================
# Run on: Raspberry Pi 5 with Raspberry Pi AI Camera attached
# OS:     Raspberry Pi OS (Bookworm, 64-bit)
#
# Usage:
#   chmod +x imx500/step2_package_rpk.sh
#   bash imx500/step2_package_rpk.sh
#
# Input:  imx500/merged_v2_int8.onnx
# Output: imx500/network.rpk
# =============================================================================

set -e   # stop on any error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUARDIAN_EYE="$(dirname "$SCRIPT_DIR")"

ONNX_INT8="$SCRIPT_DIR/merged_v2_int8.onnx"
OUTPUT_DIR="$SCRIPT_DIR/rpk_output"
RPK_DEST="$SCRIPT_DIR/network.rpk"

echo ""
echo "============================================="
echo "  Guardian Eye — IMX500 RPK Packaging"
echo "============================================="
echo ""

# ── Check input exists ────────────────────────────────────────────────
if [ ! -f "$ONNX_INT8" ]; then
    echo "[ERROR] INT8 model not found: $ONNX_INT8"
    echo "        Run step1_quantize_mct.py on your laptop first."
    echo "        Then copy merged_v2_int8.onnx to this Pi."
    exit 1
fi

# ── Install imx500-all if not already installed ───────────────────────
if ! command -v imx500-package &> /dev/null; then
    echo "[INFO] imx500-package not found. Installing imx500-all ..."
    sudo apt update
    sudo apt install -y imx500-all
    echo "[INFO] imx500-all installed."
else
    echo "[INFO] imx500-package found: $(which imx500-package)"
fi

# ── Create output directory ───────────────────────────────────────────
mkdir -p "$OUTPUT_DIR"

# ── Package ───────────────────────────────────────────────────────────
echo ""
echo "[1/2] Packaging $ONNX_INT8 ..."
echo "      This may take 5-15 minutes."
echo ""

imx500-package -i "$ONNX_INT8" -o "$OUTPUT_DIR"

# ── Find and copy RPK ─────────────────────────────────────────────────
RPK_FILE=$(find "$OUTPUT_DIR" -name "*.rpk" | head -1)

if [ -z "$RPK_FILE" ]; then
    echo "[ERROR] No .rpk file found in $OUTPUT_DIR"
    echo "        Check the imx500-package output above for errors."
    exit 1
fi

cp "$RPK_FILE" "$RPK_DEST"
SIZE_KB=$(du -k "$RPK_DEST" | cut -f1)
echo ""
echo "[2/2] RPK saved → $RPK_DEST  (${SIZE_KB} KB)"

echo ""
echo "============================================="
echo "  Done!  network.rpk is ready to load."
echo ""
echo "  Test on camera:"
echo "    python imx500/step3_test_on_pi.py"
echo "============================================="
