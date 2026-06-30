"""
Step 3 — Test the RPK model on the Raspberry Pi AI Camera
==========================================================
Loads network.rpk onto the IMX500 NPU, runs detection, and displays
bounding boxes live using OpenCV.

Run on: Raspberry Pi 5 with Sony IMX500 AI Camera

Install picamera2 if not already available:
    sudo apt install -y python3-picamera2

Run:
    python imx500/step3_test_on_pi.py

Keys:
    Q = quit
"""

import sys
import time
import numpy as np
import cv2
from pathlib import Path

HERE    = Path(__file__).parent.parent
RPK     = HERE / "imx500" / "network.rpk"
YAML    = HERE / "data.yaml"

CONF_THRESH = 0.40
IOU_THRESH  = 0.50
IMG_SIZE    = 640

# ── Load class names from data.yaml ──────────────────────────────────
try:
    import yaml
    with open(YAML) as f:
        CLASS_NAMES = yaml.safe_load(f)["names"]
except Exception:
    CLASS_NAMES = [str(i) for i in range(84)]

# ── Validate ──────────────────────────────────────────────────────────
if not RPK.exists():
    print(f"[ERROR] RPK not found: {RPK}")
    print("        Run step2_package_rpk.sh first.")
    sys.exit(1)

try:
    from picamera2 import Picamera2
    from picamera2.devices.imx500 import IMX500
except ImportError:
    print("[ERROR] picamera2 not installed.")
    print("        Run: sudo apt install python3-picamera2")
    sys.exit(1)

# ── NMS helper ────────────────────────────────────────────────────────
def xywh2xyxy(boxes):
    """Convert [cx, cy, w, h] → [x1, y1, x2, y2]."""
    out = np.zeros_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out

def nms(boxes, scores, iou_threshold):
    """Simple non-maximum suppression."""
    indices = cv2.dnn.NMSBoxes(
        bboxes     = boxes.tolist(),
        scores     = scores.tolist(),
        score_threshold = 0.0,
        nms_threshold   = iou_threshold,
    )
    if isinstance(indices, np.ndarray):
        return indices.flatten()
    return []

def postprocess(output, conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH):
    """
    Convert raw model output [1, 88, 8400] → list of (x1,y1,x2,y2,conf,cls).

    The IMX500 returns the same tensor the ONNX model would — 8400 anchor
    positions, each with 88 channels (4 bbox + 80 COCO + 4 custom classes).
    NMS runs here on the Pi CPU.
    """
    pred = output[0]                         # [88, 8400]
    pred = pred.T                            # [8400, 88]

    boxes_raw  = pred[:, :4]                 # [8400, 4] — cx, cy, w, h (normalised)
    class_scores = pred[:, 4:]               # [8400, 84]

    # Best class per anchor
    cls_ids    = class_scores.argmax(axis=1) # [8400]
    confs      = class_scores.max(axis=1)    # [8400]

    # Filter by confidence
    mask       = confs > conf_thresh
    boxes_raw  = boxes_raw[mask]
    confs      = confs[mask]
    cls_ids    = cls_ids[mask]

    if len(boxes_raw) == 0:
        return []

    # cx,cy,w,h → x1,y1,x2,y2
    boxes_xyxy = xywh2xyxy(boxes_raw)

    # Per-class NMS
    results = []
    for cls_id in np.unique(cls_ids):
        cls_mask   = cls_ids == cls_id
        cls_boxes  = boxes_xyxy[cls_mask]
        cls_confs  = confs[cls_mask]
        keep       = nms(cls_boxes, cls_confs, iou_thresh)
        for k in keep:
            results.append((*cls_boxes[k].tolist(), float(cls_confs[k]), int(cls_id)))

    return results   # list of (x1, y1, x2, y2, conf, cls)

# ── Draw detections ───────────────────────────────────────────────────
def draw(frame, detections, w, h):
    for x1, y1, x2, y2, conf, cls in detections:
        # Denormalise to pixel coords
        px1 = int(x1 * w); py1 = int(y1 * h)
        px2 = int(x2 * w); py2 = int(y2 * h)

        # Unique colour per class
        hue   = int((cls * 137) % 180)
        bgr   = cv2.cvtColor(np.uint8([[[hue, 200, 230]]]), cv2.COLOR_HSV2BGR)[0][0]
        color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
        label = f"{CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else cls} {conf:.2f}"
        cv2.putText(frame, label, (px1, py1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame

# ── Start camera ──────────────────────────────────────────────────────
print(f"Loading {RPK.name} onto IMX500 NPU ...")
print("(First load flashes the model — may take ~30 seconds)")

imx500 = IMX500(str(RPK))
picam2  = Picamera2(imx500.camera_num)

config = picam2.create_preview_configuration(
    main    = {"size": (1280, 720), "format": "RGB888"},
    controls = {"FrameRate": 30},
)
picam2.configure(config)
picam2.start()
print("Camera started. Press Q to quit.\n")

fps_time = time.time()
fps      = 0

try:
    while True:
        frame    = picam2.capture_array()
        metadata = picam2.capture_metadata()
        h, w     = frame.shape[:2]

        # Get raw NPU output — [1, 88, 8400] numpy array
        np_outputs = imx500.get_outputs(metadata, add_batch=True)

        detections = []
        if np_outputs is not None:
            detections = postprocess(np_outputs[0])

        frame = draw(frame, detections, w, h)

        # FPS counter
        fps = 0.9 * fps + 0.1 * (1.0 / (time.time() - fps_time + 1e-9))
        fps_time = time.time()
        cv2.putText(frame, f"FPS: {fps:.1f}  Dets: {len(detections)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("IMX500 — Guardian Eye  (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
