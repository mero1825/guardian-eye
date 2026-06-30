"""
╔══════════════════════════════════════════════════════════════════╗
║   ASSISTIVE NAVIGATION SYSTEM — TEST (VIDEO MODE, DISTANCE)     ║
║              Distance-only danger detection                     ║
╚══════════════════════════════════════════════════════════════════╝

HARDWARE TARGET
───────────────
  Raspberry Pi 5 + Sony IMX500 AI Camera
  On the Pi, YOLO runs ON the camera chip (IMX500 NPU) — not on the
  Pi CPU. This test script runs YOLO on the laptop GPU/CPU instead,
  but the threading architecture mirrors what the Pi will use.

═══════════════════════════════════════════════════════════════════
  THREAD ARCHITECTURE
═══════════════════════════════════════════════════════════════════

  ┌──────────────────────────────────────────────────────────────┐
  │  THREAD 1 — YOLO  (always running, never paused)            │
  │    • Reads latest frame from shared buffer                  │
  │    • Runs YOLO at max achievable FPS (no sleep)             │
  │    • Computes pinhole distance per tracked object           │
  │    • On danger → calls _trigger_danger() → interrupts TTS   │
  │    • Updates shared detection results for display           │
  └────────────────────────┬─────────────────────────────────────┘
                           │ danger detected
                           ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  PRIORITY TTS QUEUE  (single audio output point)            │
  │    P1 = DANGER  → interrupts everything immediately         │
  │    P2 = OCR     → plays when user triggers read             │
  └────────────────────────┬─────────────────────────────────────┘
                           │
  ┌──────────────────────────────────────────────────────────────┐
  │  THREAD 2 — TTS WORKER  (always running)                    │
  │    • Consumes TTS queue in priority order                   │
  │    • sd.wait() is interrupted by sd.stop() on P1 danger     │
  │    • Resets state → SCANNING when queue empties             │
  └──────────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────────────┐
  │  MAIN THREAD — Video + Display + Key input                  │
  │    • Reads video frames → pushes to shared buffer           │
  │    • R pressed → spawns OCR thread (only if SCANNING + box) │
  │    • Draws detections and state HUD on display              │
  └────────────────────────┬─────────────────────────────────────┘
                           │ R pressed
                           ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  THREAD 3 — OCR  (spawned on demand, short-lived)           │
  │    • Sets state → READING                                   │
  │    • Crops high-res snapshot at detected text region        │
  │    • Runs PaddleOCR (English + Arabic)                      │
  │    • Pushes result to TTS queue as P2                       │
  │    • If state changed to SCANNING mid-run (danger hit)      │
  │      → silently discards result, does NOT speak             │
  └──────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════
  STATE MACHINE
═══════════════════════════════════════════════════════════════════

  SCANNING ──(R pressed + box exists)──► READING
  READING  ──(TTS queue empty)──────────► SCANNING
  READING  ──(danger detected)──────────► SCANNING  ← OCR discarded
  SCANNING ──(danger detected)──────────► SCANNING  (no change)

═══════════════════════════════════════════════════════════════════
  DISTANCE-ONLY DANGER LOGIC
═══════════════════════════════════════════════════════════════════

  One metric computed every frame per tracked object:
    • dist  — pinhole model: (real_height × focal_px) / bbox_height_px

  INNER zone fires when object is physically close:
    dist ≤ DANGER_INNER_DIST_M[c]  →  always alert
    Rule: fire ONCE per zone-entry per track ID.  Silent while the
          object stays inside.  Re-fires only after it leaves and
          re-enters.

  OUTER zone fires when object is in early-warning range:
    dist ≤ DANGER_DIST_M[c]
    Extra filters:
      • OUTER_ZONE_CLASSES only (vehicles — car/motorcycle/bus/truck)
      • Center-cell gate — object must be in middle or bottom-center
        cell of the 3×3 grid (directly in the user's path)
      • Once-per-entry per track ID
      • CLASS_OUTER_COOLDOWN_S per-class cooldown

═══════════════════════════════════════════════════════════════════
  AMBIENT DIRECTION ALERTS: INTENTIONALLY DISABLED
═══════════════════════════════════════════════════════════════════

Keys:  R = read detected text | SPACE = pause/resume | Q = quit
"""

import cv2
import numpy as np
import time
import os
import re
import sys
import queue
import wave
import tempfile
import threading
import subprocess
import sounddevice as sd
from enum import Enum
from datetime import datetime, timezone, timedelta

import torch
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ═══════════════════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════════════════

YOLO_SIZE      = 640
READABLE_CLASS = 82
YOLO_CONF      = 0.55
YOLO_IOU       = 0.70
MIN_CONFIDENCE = 0.1
CROP_PADDING   = 10

NIGHT_VISION_FORCE = False

# Danger TTS playback speed multiplier (1.4 = 40% faster).
DANGER_TTS_SPEED = 1.4

# ── Distance estimation ───────────────────────────────────────────
# Calibrate using: FOCAL_LENGTH_PX = current × (real_dist / reported_dist)
# iPhone 13 (26 mm equiv, video resized to 640×640): 26 × (640/24) ≈ 693
FOCAL_LENGTH_PX = 693

# Real-world heights (metres) used by the pinhole distance model.
REAL_HEIGHTS_M = {
    0:1.70, 1:1.00, 2:1.50, 3:1.10, 5:3.20, 7:2.60,
    9:0.80, 10:0.60, 11:0.75, 15:0.25, 16:0.50,
    56:0.90, 57:0.90, 58:0.45, 59:0.60, 60:0.75,
    61:0.75, 68:0.35, 69:0.90, 72:1.80, 80:2.00,
    81:0.50, 83:0.50,
}

# ── Danger detection ─────────────────────────────────────────────
DANGER_CLASSES = {0, 1, 2, 3, 5, 7, 81, 83}

# Outer zone alerts for vehicles only.  Person and bicycle are too common
# on Egyptian streets — alerting on every distant pedestrian causes fatigue.
OUTER_ZONE_CLASSES = {2, 3, 5, 7}

# OUTER zone — distance threshold (metres).
DANGER_DIST_M = {
    0: 4.0,   # person
    1: 8.0,   # bicycle
    2: 10.0,  # car
    3: 8.0,   # motorcycle
    5: 12.0,  # bus
    7: 12.0,  # truck
    81: 3.0,  # downstairs
    83: 3.0,  # upstairs
}

# INNER zone — distance threshold (metres).
DANGER_INNER_DIST_M = {
    0: 3.0,
    1: 4.0,
    2: 5.0,
    3: 4.0,
    5: 6.0,
    7: 6.0,
    81: 1.5,
    83: 1.5,
}

# Per-class cooldowns (seconds after alert finishes before the same class
# can alert again).
CLASS_OUTER_COOLDOWN_S = {2: 5.0, 3: 3.0, 5: 5.0, 7: 5.0, 81: 4.0, 83: 4.0}
CLASS_INNER_COOLDOWN_S = {0: 1.5, 1: 1.5, 2: 1.5, 3: 1.5, 5: 1.5, 7: 1.5, 81: 2.0, 83: 2.0}

# ═══════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════
a=r"D:\graduation project\testing_videos\car_first_trial.mp4"
b=r"D:\graduation project\testing_videos\car_second_trial.mp4"
c=r"D:\graduation project\testing_videos\car_third_trial.mp4"

d=r"D:\graduation project\testing_videos\pedestrian_running.mp4"
e=r"D:\graduation project\testing_videos\pedestrian_walking.mp4"

f=r"D:\graduation project\testing_videos\bike.mp4"

g=r"D:\graduation project\testing_videos\walking_street_1.mp4"
h=r"D:\graduation project\testing_videos\walking_street_2.mp4"
i=r"D:\graduation project\testing_videos\walking_street_3.mp4"
j=r"D:\graduation project\testing_videos\walking_strret_4.mp4"

k=r"D:\graduation project\testing_videos\readble_koshk_sign.mp4"
hh=r"D:\graduation project\testing_videos\ocr\WhatsApp Video 2026-04-19 at 01.53.53.mp4"
car_lisc=r"D:\graduation project\testing_videos\ocr\WhatsApp Video 2026-04-19 at 02.01.45.mp4"
elarby=r"D:\graduation project\testing_videos\ocr\WhatsApp Video 2026-04-19 at 02.03.57.mp4"
stair=r"D:\videos\WhatsApp Video 2026-03-12 at 23.20.22.mp4"
downs=r"D:\videos\IMG_9395.mov"
video_tour=r"C:\Users\pc\Desktop\projectgp\new-york-city-walk-manhattan-virtual-tour-united-states-travel-video-ytshorts.savetube.vip.mp4"

VIDEO_PATH   = video_tour  # ← change this to any video variable above

from pathlib import Path as _P
_HERE = _P(__file__).parent

YOLO_WEIGHTS = str(_HERE / "models" / "merged_v2.onnx")

ZDCE_DIR     = str(_HERE / "zero_dce")
ZDCE_WEIGHTS = str(_HERE / "models" / "zero_dce_Epoch99.pth")
ZDCE_SCALE   = 12

PIPER_EXE         = str(_HERE / "piper" / "piper.exe")
ESPEAK_DATA       = str(_HERE / "piper" / "espeak-ng-data")
ENGLISH_TTS_MODEL = str(_HERE / "models" / "voices" / "en_US-amy-medium.onnx")
ARABIC_TTS_MODEL  = str(_HERE / "models" / "voices" / "ar_JO-kareem-medium.onnx")
OCR_QUANT_DIR     = str(_HERE / "models" / "ocr")
OCR_UPDATE_DIR    = str(_HERE)

# ═══════════════════════════════════════════════════════════════════
# CLASS DEFINITIONS
# ═══════════════════════════════════════════════════════════════════

COCO_NAMES = {
    0:'person',1:'motorcycle',2:'car',3:'motorcycle',4:'airplane',5:'bus',
    6:'train',7:'truck',8:'boat',9:'traffic light',10:'fire hydrant',
    11:'stop sign',12:'parking meter',13:'bench',14:'bird',15:'cat',
    16:'dog',17:'horse',18:'sheep',19:'cow',20:'elephant',21:'bear',
    22:'zebra',23:'giraffe',24:'backpack',25:'umbrella',26:'handbag',
    27:'tie',28:'suitcase',29:'frisbee',30:'skis',31:'snowboard',
    32:'sports ball',33:'kite',34:'baseball bat',35:'baseball glove',
    36:'skateboard',37:'surfboard',38:'tennis racket',39:'bottle',
    40:'wine glass',41:'cup',42:'fork',43:'knife',44:'spoon',45:'bowl',
    46:'banana',47:'apple',48:'sandwich',49:'orange',50:'broccoli',
    51:'carrot',52:'hot dog',53:'pizza',54:'donut',55:'cake',56:'chair',
    57:'couch',58:'potted plant',59:'bed',60:'dining table',61:'toilet',
    62:'tv',63:'laptop',64:'mouse',65:'remote',66:'keyboard',
    67:'cell phone',68:'microwave',69:'oven',70:'toaster',71:'sink',
    72:'refrigerator',73:'book',74:'clock',75:'vase',76:'scissors',
    77:'teddy bear',78:'hair drier',79:'toothbrush',
    80:'door',81:'downstairs',82:'readable_text',83:'upstairs',
}

CLASSES = [0,1,2,3,5,7,9,10,11,15,16,39,42,43,44,45,
           56,57,58,59,60,61,67,68,69,71,72,73,75,80,81,82,83]

# ═══════════════════════════════════════════════════════════════════
# STATE MACHINE
# ═══════════════════════════════════════════════════════════════════

class State(Enum):
    SCANNING = "SCANNING"
    READING  = "READING"

_state      = State.SCANNING
_state_lock = threading.Lock()

# ═══════════════════════════════════════════════════════════════════
# SHARED THREAD BUFFERS
# ═══════════════════════════════════════════════════════════════════

_latest_frame      = None
_latest_frame_lock = threading.Lock()

_detections_lock = threading.Lock()
_last_detections = None
_readable_box    = None
_hires_snapshot  = None
_alerted         = False
_text_spoke_time = 0.0
TEXT_ALERT_COOLDOWN_S = 10.0

# Rolling buffer of readable-text crops.
# Each entry: (timestamp, score, hires_frame, union_box)
# score = yolo_conf × bbox_area — higher means larger / more-certain text region.
# When R is pressed, the highest-scoring entry within the age window is used,
# guaranteeing the frame where the user was closest + YOLO was most confident.
READABLE_BUFFER_MAX_AGE_S = 8.0   # discard frames older than this
READABLE_BUFFER_MAX_SIZE  = 20    # hard cap on entries kept
_readable_buffer:      list = []
_readable_buffer_lock = threading.Lock()

_tts_queue     = queue.PriorityQueue()
_danger_active = threading.Event()

_latest_danger_text  = ""
_latest_danger_name  = ""
_latest_danger_dist  = 0.0
_latest_danger_class = -1
_latest_danger_lock  = threading.Lock()

_danger_audio_cache: dict = {}

_running      = True
_video_paused = False

_audio_clips       = []
_audio_clips_lock  = threading.Lock()
_record_start_time = None

_class_last_spoke:      dict = {}   # c → timestamp when that class last finished speaking
_class_last_spoke_lock = threading.Lock()

_last_danger_active_time  = 0.0
TEXT_AFTER_DANGER_DELAY_S = 3.0

# ═══════════════════════════════════════════════════════════════════
# VALIDATE VIDEO PATH
# ═══════════════════════════════════════════════════════════════════

if not os.path.isfile(VIDEO_PATH):
    print(f"[ERROR] File not found: {VIDEO_PATH}")
    sys.exit(1)

# ═══════════════════════════════════════════════════════════════════
# LOAD MODELS
# ═══════════════════════════════════════════════════════════════════

print("[YOLO] Loading...")
yolo_model = YOLO(YOLO_WEIGHTS)
print("[YOLO] Ready.\n")

print("[OCR] Loading...")

def _build_ocr(lang):
    kwargs = dict(lang=lang, use_textline_orientation=False,
                  cpu_threads=4, text_recognition_batch_size=1)
    det_q = os.path.join(OCR_QUANT_DIR, f"{lang}_det_int8")
    rec_q = os.path.join(OCR_QUANT_DIR, f"{lang}_rec_int8")
    # PaddleOCR 3.x (PaddleX backend) requires inference.yml — old 2.x quantized dirs lack it
    if os.path.isfile(os.path.join(det_q, "inference.yml")):
        kwargs["text_detection_model_dir"] = det_q
    if os.path.isfile(os.path.join(rec_q, "inference.yml")):
        kwargs["text_recognition_model_dir"] = rec_q
    return PaddleOCR(**kwargs)

ocr_en = _build_ocr("en")
ocr_ar = _build_ocr("ar")
print("[OCR] Ready.\n")

print("[WordCompleter] Loading...")
sys.path.insert(0, OCR_UPDATE_DIR)
from word_completer import WordCompleter
_word_completer = WordCompleter(min_prefix_len=2, min_confidence=MIN_CONFIDENCE)
print("[WordCompleter] Ready.\n")

# ═══════════════════════════════════════════════════════════════════
# NIGHT VISION (Zero-DCE++)
# ═══════════════════════════════════════════════════════════════════

_EGYPT_TZ    = timezone(timedelta(hours=2))
_NIGHT_START = 19
_NIGHT_END   = 6

def _is_night_egypt():
    hour = datetime.now(_EGYPT_TZ).hour
    return hour >= _NIGHT_START or hour < _NIGHT_END

def night_vision_enabled():
    return NIGHT_VISION_FORCE or _is_night_egypt()

print("[Zero-DCE++] Loading...")
sys.path.insert(0, ZDCE_DIR)
import model as _zdce_model

_zdce_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_dce_net = _zdce_model.enhance_net_nopool(ZDCE_SCALE).to(_zdce_device)
_dce_net.load_state_dict(torch.load(ZDCE_WEIGHTS, map_location=_zdce_device))
_dce_net.eval()
print(f"[Zero-DCE++] Ready on {_zdce_device}.\n")


def enhance_frame(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    h_c = (h // ZDCE_SCALE) * ZDCE_SCALE
    w_c = (w // ZDCE_SCALE) * ZDCE_SCALE
    tensor = torch.from_numpy(rgb[:h_c, :w_c]).permute(2, 0, 1).unsqueeze(0).to(_zdce_device)
    with torch.no_grad():
        enhanced, _ = _dce_net(tensor)
    out = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h))
    return out

# ═══════════════════════════════════════════════════════════════════
# YOLO HELPERS
# ═══════════════════════════════════════════════════════════════════

def _run_yolo(frame_640):
    results = yolo_model.track(
        source=frame_640, imgsz=YOLO_SIZE, conf=YOLO_CONF, iou=YOLO_IOU,
        classes=CLASSES, persist=True, tracker="bytetrack.yaml", verbose=False,
    )
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None, None

    xyxy = boxes.xyxy.cpu().numpy()
    cls  = boxes.cls.cpu().numpy().astype(np.int32)
    conf = boxes.conf.cpu().numpy()
    ids  = boxes.id.cpu().numpy().astype(np.int32) if boxes.id is not None \
           else np.full(len(cls), -1, dtype=np.int32)

    detections = (xyxy, cls, conf, ids)

    mask = cls == READABLE_CLASS
    if not mask.any():
        return detections, None

    r = xyxy[mask]
    union = np.array([r[:,0].min(), r[:,1].min(), r[:,2].max(), r[:,3].max()])
    return detections, union


def estimate_distance(class_id, y1, y2):
    h_px = float(y2 - y1)
    if h_px <= 0 or class_id not in REAL_HEIGHTS_M:
        return None
    return (REAL_HEIGHTS_M[class_id] * FOCAL_LENGTH_PX) / h_px

# ═══════════════════════════════════════════════════════════════════
# DANGER STATE TRACKING
# ═══════════════════════════════════════════════════════════════════

# Per-track zone state: None → "outer" → "inner"
_last_alerted_zone: dict = {}

# Per-track colour expiry: tid → (expire_time, zone_string)
DANGER_COLOR_LINGER_S = 2.0
_danger_color_until:  dict = {}


def _in_center_cell(cx, cy):
    """True when the object centre is in the center or bottom-center cell of the 3×3 grid.
    Both cells share the middle horizontal column; cy only needs to be below the top third.
    Bottom-center catches ground-level obstacles (stairs, kerbs) that sit low in frame.
    """
    lo = YOLO_SIZE / 3
    hi = 2 * YOLO_SIZE / 3
    return lo < cx < hi and cy > lo

# ═══════════════════════════════════════════════════════════════════
# DISTANCE-ONLY DANGER DETECTION
# ═══════════════════════════════════════════════════════════════════

def _check_danger(detections):
    """
    Distance-only danger detection — alert-fatigue hardened.

    Inner zone: dist ≤ DANGER_INNER_DIST_M[c]
      Fire ONCE per zone-entry per track.  Silent while object stays
      inside.  Re-fires only after it leaves and re-enters.
      Cooldown: CLASS_INNER_COOLDOWN_S per class.

    Outer zone: dist ≤ DANGER_DIST_M[c]
      OUTER_ZONE_CLASSES only (vehicles).
      Center-cell gate (middle+bottom-center of 3×3 grid).
      Once-per-entry.  CLASS_OUTER_COOLDOWN_S per class.
    """
    global _last_alerted_zone

    if detections is None:
        _last_alerted_zone.clear()
        return

    xyxy, cls, _, ids = detections
    seen_ids = set()
    now = time.time()

    for i in range(len(cls)):
        c   = int(cls[i])
        tid = int(ids[i])

        if c not in DANGER_CLASSES or tid == -1:
            continue

        x1, y1, x2, y2 = xyxy[i]
        h_px = float(y2 - y1)
        cx   = float((x1 + x2) / 2)
        cy   = float((y1 + y2) / 2)
        if h_px <= 0:
            continue

        seen_ids.add(tid)

        dist = estimate_distance(c, y1, y2)
        if dist is None:
            continue

        outer_dist = DANGER_DIST_M.get(c, 5.0)
        inner_dist = DANGER_INNER_DIST_M.get(c, 2.0)

        in_inner = dist <= inner_dist
        in_outer = (not in_inner) and dist <= outer_dist

        state = _last_alerted_zone.get(tid)

        if not in_inner and not in_outer:
            _last_alerted_zone.pop(tid, None)
            continue

        # ── Center-cell gate (applies to both zones) ─────────────
        if not _in_center_cell(cx, cy):
            continue

        # ── Inner zone ───────────────────────────────────────────
        if in_inner:
            _last_alerted_zone[tid] = "inner"
            _danger_color_until[tid] = (now + DANGER_COLOR_LINGER_S, "inner")
            if state == "inner":
                continue
            cooldown = CLASS_INNER_COOLDOWN_S.get(c, 1.5)
            with _class_last_spoke_lock:
                last = _class_last_spoke.get(c, 0.0)
            if now - last < cooldown or _danger_active.is_set():
                continue
            name     = COCO_NAMES.get(c, str(c))
            dist_str = f"{dist:.1f}m"
            print(f"[DANGER] #{tid} {name} | dist={dist_str} | INNER ENTRY")
            _trigger_danger(f"{name}_danger", dist, f"{name.capitalize()} Danger", c)

        # ── Outer zone ───────────────────────────────────────────
        elif in_outer:
            if c not in OUTER_ZONE_CLASSES:
                continue
            _last_alerted_zone[tid] = "outer"
            _danger_color_until[tid] = (now + DANGER_COLOR_LINGER_S, "outer")
            if state in ("outer", "inner"):
                continue
            cooldown = CLASS_OUTER_COOLDOWN_S.get(c, 5.0)
            with _class_last_spoke_lock:
                last = _class_last_spoke.get(c, 0.0)
            if now - last < cooldown or _danger_active.is_set():
                continue
            name     = COCO_NAMES.get(c, str(c))
            dist_str = f"{dist:.1f}m"
            print(f"[DANGER] #{tid} {name} | dist={dist_str} | OUTER ENTRY")
            _trigger_danger(f"{name}_outer", dist, name.capitalize(), c)

    # Evict tracks no longer visible
    for tid in list(_last_alerted_zone.keys()):
        if tid not in seen_ids:
            _last_alerted_zone.pop(tid, None)

# ═══════════════════════════════════════════════════════════════════
# TTS HELPERS
# ═══════════════════════════════════════════════════════════════════

def _detect_lang(text):
    arabic = len(re.findall(r'[؀-ۿ]', text))
    total  = len(re.findall(r'[a-zA-Z؀-ۿ]', text))
    return "ar" if total > 0 and arabic / total > 0.5 else "en"


def _generate_piper(text, model):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = f.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as f:
        f.write(text)
        txt_path = f.name
    cmd = [PIPER_EXE, "--model", model, "--output_file", wav_path,
           "--espeak_data", ESPEAK_DATA]
    with open(txt_path, "rb") as txt_file:
        proc = subprocess.Popen(cmd, stdin=txt_file,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        _, stderr = proc.communicate()
    os.remove(txt_path)
    if proc.returncode != 0 or not os.path.getsize(wav_path):
        print(f"[TTS ERROR] {stderr.decode('utf-8', errors='replace')}")
        try: os.remove(wav_path)
        except: pass
        return None, None
    with wave.open(wav_path, "rb") as wf:
        sr   = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    os.remove(wav_path)
    return data, sr


def _drain_tts_queue():
    while not _tts_queue.empty():
        try:
            _tts_queue.get_nowait()
            _tts_queue.task_done()
        except queue.Empty:
            break


def _pregenerate_danger_audio():
    print("[TTS] Pre-generating danger audio cache...")

    fast_classes = {0, 1, 2, 3, 5, 7}
    for cls_id in fast_classes:
        name = COCO_NAMES.get(cls_id, str(cls_id))
        data, sr = _generate_piper(name.capitalize(), ENGLISH_TTS_MODEL)
        if data is not None:
            _danger_audio_cache[f"name:{name}_outer"] = (data, sr)
        data, sr = _generate_piper(f"{name.capitalize()} Danger", ENGLISH_TTS_MODEL)
        if data is not None:
            _danger_audio_cache[f"name:{name}_danger"] = (data, sr)

    data, sr = _generate_piper("Danger", ENGLISH_TTS_MODEL)
    if data is not None:
        _danger_audio_cache["name:danger"] = (data, sr)

    data, sr = _generate_piper("Watch out, downstairs ahead", ENGLISH_TTS_MODEL)
    if data is not None:
        _danger_audio_cache["name:downstairs_danger"] = (data, sr)

    data, sr = _generate_piper("Watch out, upstairs ahead", ENGLISH_TTS_MODEL)
    if data is not None:
        _danger_audio_cache["name:upstairs_danger"] = (data, sr)

    print(f"[TTS] Danger cache ready — {len(_danger_audio_cache)} phrases.\n")


def _get_cached_danger_audio(name, _dist):
    entry = _danger_audio_cache.get(f"name:{name}")
    if entry is None:
        return None, None
    return entry


def _trigger_danger(name, dist, text, class_id):
    global _state, _latest_danger_text, _latest_danger_name, _latest_danger_dist, _latest_danger_class

    with _latest_danger_lock:
        _latest_danger_text  = text
        _latest_danger_name  = name
        _latest_danger_dist  = dist
        _latest_danger_class = class_id

    with _state_lock:
        was_reading = _state == State.READING
        _state = State.SCANNING

    if was_reading:
        sd.stop()
        _drain_tts_queue()
        _danger_active.clear()

    if _danger_active.is_set():
        return

    _danger_active.set()
    _tts_queue.put((1, None, None))


def _tts_worker():
    global _state
    while _running:
        try:
            priority, text, model = _tts_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        if priority == 1:
            with _latest_danger_lock:
                name = _latest_danger_name
                dist = _latest_danger_dist
                text = _latest_danger_text
            data, sr = _get_cached_danger_audio(name, dist)
            if data is None:
                data, sr = _generate_piper(text, ENGLISH_TTS_MODEL)
        else:
            data, sr = _generate_piper(text, model)

        if data is None:
            _tts_queue.task_done()
            if priority == 1:
                _danger_active.clear()
            continue

        play_sr = int(sr * DANGER_TTS_SPEED) if priority == 1 else sr
        if _record_start_time is not None:
            video_offset = frame_idx / fps
            with _audio_clips_lock:
                _audio_clips.append((video_offset, data.copy(), play_sr))
        sd.play(data, samplerate=play_sr)
        sd.wait()
        _tts_queue.task_done()

        if priority == 1:
            _danger_active.clear()
            with _class_last_spoke_lock:
                _class_last_spoke[_latest_danger_class] = time.time()

        if _tts_queue.empty():
            with _state_lock:
                _state = State.SCANNING

# ═══════════════════════════════════════════════════════════════════
# OCR HELPERS
# ═══════════════════════════════════════════════════════════════════

def _has_boxes(result):
    try:
        return result and result[0] and len(result[0]) > 0
    except Exception:
        return False

def _has_arabic(text):
    return any('؀' <= ch <= 'ۿ' for ch in text)

def _fix_arabic_rtl(text):
    if not _has_arabic(text):
        return text
    words = text.split()
    return ' '.join(reversed([''.join(reversed(w)) if _has_arabic(w) else w
                               for w in words]))

def _extract_scored(result):
    out = []
    if not _has_boxes(result):
        return out
    for item in result[0]:
        if len(item) == 2:
            info = item[1]
            if isinstance(info, (tuple, list)) and len(info) == 2:
                text, score = info
                if text.strip() and score >= MIN_CONFIDENCE:
                    out.append((text.strip(), float(score)))
    return out

def _apply_completion(text, score):
    return " ".join(_word_completer.complete(w, score) for w in text.split())

def crop_highres(hires_frame, yolo_box):
    h, w = hires_frame.shape[:2]
    sx, sy = w / YOLO_SIZE, h / YOLO_SIZE
    x1 = max(0, int(yolo_box[0] * sx) - CROP_PADDING)
    y1 = max(0, int(yolo_box[1] * sy) - CROP_PADDING)
    x2 = min(w, int(yolo_box[2] * sx) + CROP_PADDING)
    y2 = min(h, int(yolo_box[3] * sy) + CROP_PADDING)
    return hires_frame[y1:y2, x1:x2]

def _run_ocr(crop_bgr):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    texts, seen = [], set()
    try:
        for text, score in _extract_scored(ocr_en.ocr(crop_rgb, cls=False)):
            t = _apply_completion(text, score)
            if t not in seen:
                seen.add(t); texts.append(t)
    except Exception as e:
        print(f"[EN OCR ERROR] {e}")
    try:
        for text, score in _extract_scored(ocr_ar.ocr(crop_rgb, cls=False)):
            if not _has_arabic(text):
                continue
            t = _apply_completion(_fix_arabic_rtl(text), score)
            if t not in seen:
                seen.add(t); texts.append(t)
    except Exception as e:
        print(f"[AR OCR ERROR] {e}")
    return texts

# ═══════════════════════════════════════════════════════════════════
# DRAWING HELPERS
# ═══════════════════════════════════════════════════════════════════

DIRECTION_SPEECH = {
    "North":"above you","South":"below you","East":"to your right",
    "West":"to your left","North-East":"above to your right",
    "North-West":"above to your left","South-East":"below to your right",
    "South-West":"below to your left","Center":"ahead of you",
}

def get_direction(cx, cy, frame_w=YOLO_SIZE, frame_h=YOLO_SIZE):
    col = 0 if cx < frame_w/3 else (1 if cx < 2*frame_w/3 else 2)
    row = 0 if cy < frame_h/3 else (1 if cy < 2*frame_h/3 else 2)
    return {(0,0):"North-West",(1,0):"North",(2,0):"North-East",
            (0,1):"West",(1,1):"Center",(2,1):"East",
            (0,2):"South-West",(1,2):"South",(2,2):"South-East"}[(col,row)]

def draw_direction_grid(img):
    h, w = img.shape[:2]
    # Highlight center + bottom-center cells — the active alert zone
    cx1, cx2 = w // 3, 2 * w // 3
    cy1       = h // 3
    overlay = img.copy()
    cv2.rectangle(overlay, (cx1, cy1), (cx2, h), (0, 180, 255), -1)
    cv2.addWeighted(overlay, 0.25, img, 0.90, 0, img)
    cv2.rectangle(img, (cx1, cy1), (cx2, h), (0, 180, 255), 1)
    c, t = (55, 55, 55), 1
    cv2.line(img, (w//3, 0),   (w//3, h),   c, t)
    cv2.line(img, (2*w//3, 0), (2*w//3, h), c, t)
    cv2.line(img, (0, h//3),   (w, h//3),   c, t)
    cv2.line(img, (0, 2*h//3), (w, 2*h//3), c, t)

def _class_color(class_id):
    if class_id == READABLE_CLASS:
        return (0, 220, 0)
    hue = int((class_id * 137) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 210, 220]]]), cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

# Bounding-box colours for the three danger states
_COLOR_DANGER_IDLE  = (220, 100,   0)  # blue   — danger class, no active threat
_COLOR_DANGER_OUTER = (  0, 165, 255)  # orange — outer zone (early warning)
_COLOR_DANGER_INNER = (  0,   0, 255)  # red    — inner zone (imminent)

def draw_detections(img, detections):
    if detections is None:
        return
    xyxy, cls, conf, ids = detections
    font, fs, t = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2

    for i in range(len(cls)):
        x1, y1, x2, y2 = xyxy[i].astype(int)
        c   = int(cls[i])
        tid = int(ids[i])

        if c in DANGER_CLASSES:
            color = _COLOR_DANGER_IDLE
            if tid != -1:
                zone = _last_alerted_zone.get(tid)
                if zone is None:
                    entry = _danger_color_until.get(tid)
                    if entry and time.time() < entry[0]:
                        zone = entry[1]
                if zone == "inner":
                    color = _COLOR_DANGER_INNER
                elif zone == "outer":
                    color = _COLOR_DANGER_OUTER
        else:
            color = _class_color(c)

        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)

        id_tag = f"#{tid}" if tid != -1 else "?"

        if c in DANGER_CLASSES:
            dist  = estimate_distance(c, y1, y2)
            d_tag = f" {dist:.1f}m" if dist is not None else ""
            label = f"{id_tag} {COCO_NAMES.get(c,str(c))}{d_tag} {conf[i]:.2f}"
        else:
            label = f"{id_tag} {COCO_NAMES.get(c,str(c))} {conf[i]:.2f}"

        (tw, th), bl = cv2.getTextSize(label, font, fs, t)
        lx = x1
        ly = max(th+bl+4, y1-4)
        cv2.rectangle(img, (lx, ly-th-bl-2), (lx+tw+4, ly+2), color, -1)
        cv2.putText(img, label, (lx+2, ly-bl), font, fs, (255,255,255), t, cv2.LINE_AA)

# ═══════════════════════════════════════════════════════════════════
# THREAD 1 — YOLO LOOP
# ═══════════════════════════════════════════════════════════════════

def _yolo_thread_fn():
    global _last_detections, _readable_box, _hires_snapshot, _alerted, _text_spoke_time, _last_danger_active_time

    while _running:
        if _video_paused:
            time.sleep(0.05)
            continue

        with _latest_frame_lock:
            frame = _latest_frame
        if frame is None:
            time.sleep(0.01)
            continue

        yolo_frame = cv2.resize(frame, (YOLO_SIZE, YOLO_SIZE))
        if night_vision_enabled():
            yolo_frame = enhance_frame(yolo_frame)

        detections, box = _run_yolo(yolo_frame)

        with _detections_lock:
            _last_detections = detections
            if box is not None:
                _readable_box   = box
                _hires_snapshot = frame.copy()
                if not _alerted and time.time() - _text_spoke_time >= TEXT_ALERT_COOLDOWN_S \
                        and not _danger_active.is_set() \
                        and time.time() - _last_danger_active_time >= TEXT_AFTER_DANGER_DELAY_S:
                    _alerted = True
                    _text_spoke_time = time.time()
                    _tts_queue.put((2, "Readable text found.", ENGLISH_TTS_MODEL))
            else:
                _readable_box = None
                _alerted      = False

        # ── Readable-text buffer ──────────────────────────────────
        # Push every frame that has a readable box into the rolling buffer.
        # Score = max_conf × union_area so the closest, clearest frame wins.
        if box is not None and detections is not None:
            _, cls_d, conf_d, _ = detections
            rmask = cls_d == READABLE_CLASS
            if rmask.any():
                max_conf = float(conf_d[rmask].max())
                rx1, ry1, rx2, ry2 = box
                area  = float((rx2 - rx1) * (ry2 - ry1))
                score = max_conf * area
                now_t = time.time()
                with _readable_buffer_lock:
                    _readable_buffer.append((now_t, score, frame.copy(), box.copy()))
                    # evict stale entries
                    cutoff = now_t - READABLE_BUFFER_MAX_AGE_S
                    while _readable_buffer and _readable_buffer[0][0] < cutoff:
                        _readable_buffer.pop(0)
                    # hard cap — drop oldest if over limit
                    if len(_readable_buffer) > READABLE_BUFFER_MAX_SIZE:
                        del _readable_buffer[0]

        _check_danger(detections)
        if _danger_active.is_set():
            _last_danger_active_time = time.time()

# ═══════════════════════════════════════════════════════════════════
# THREAD 3 — OCR (spawned on demand)
# ═══════════════════════════════════════════════════════════════════

def _ocr_thread_fn(snapshot, box):
    global _state

    with _state_lock:
        if _state != State.SCANNING:
            return
        _state = State.READING

    print("\n>>> Reading text...")
    crop = crop_highres(snapshot, box)
    if night_vision_enabled():
        crop = enhance_frame(crop)

    texts = _run_ocr(crop)

    with _state_lock:
        if _state != State.READING:
            print("[OCR] Interrupted by danger — result discarded.")
            return

    print("─" * 45)
    if texts:
        for t in texts:
            print(f"  {t}")
        ar = " ".join(t for t in texts if _detect_lang(t) == "ar")
        en = " ".join(t for t in texts if _detect_lang(t) == "en")
        if ar: _tts_queue.put((2, ar, ARABIC_TTS_MODEL))
        if en: _tts_queue.put((2, en, ENGLISH_TTS_MODEL))
    else:
        print("  (no text extracted)")
        with _state_lock:
            _state = State.SCANNING
    print("─" * 45 + "\n")

# ═══════════════════════════════════════════════════════════════════
# START BACKGROUND THREADS
# ═══════════════════════════════════════════════════════════════════

_pregenerate_danger_audio()

threading.Thread(target=_yolo_thread_fn, daemon=True, name="YOLO").start()
threading.Thread(target=_tts_worker,     daemon=True, name="TTS").start()

# ═══════════════════════════════════════════════════════════════════
# OPEN VIDEO
# ═══════════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"[ERROR] Cannot open: {VIDEO_PATH}")
    sys.exit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
frame_delay  = 1.0 / fps

_out_path = VIDEO_PATH.rsplit(".", 1)[0] + "_distance_output.mp4"
_out = cv2.VideoWriter(
    _out_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (YOLO_SIZE, YOLO_SIZE),
)

print("=" * 58)
print(f"  Video : {os.path.basename(VIDEO_PATH)}")
print(f"  Frames: {total_frames}  |  FPS: {fps:.1f}")
print(f"  Mode  : Distance only")
print(f"  Night vision: {'FORCED ON' if NIGHT_VISION_FORCE else 'auto (Egypt 19:00-06:00)'}")
print("=" * 58 + "\n")

# ═══════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════

_WIN = f"Distance Only — {os.path.basename(VIDEO_PATH)}  |  SPACE=pause  Q=quit"

frame_idx = 0
_record_start_time = time.time()

while True:
    if not _video_paused:
        t0 = time.time()
        ret, hires_frame = cap.read()
        if not ret:
            print("[INFO] End of video.")
            break
        frame_idx += 1

        with _latest_frame_lock:
            _latest_frame = hires_frame

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord(' '):
        _video_paused = not _video_paused
        print("[PAUSED]" if _video_paused else "[RESUMED]")
        continue

    if _video_paused:
        time.sleep(0.03)
        continue

    if key in (ord('r'), ord('R')):
        with _state_lock:
            current_state = _state

        if current_state == State.READING:
            print("[INFO] Already reading — wait for it to finish.")
        elif current_state == State.SCANNING:
            # Pick the highest-scoring buffered crop (conf × area).
            # Falls back to the live snapshot if buffer is empty.
            with _readable_buffer_lock:
                now_t   = time.time()
                valid   = [(ts, sc, fr, bx) for ts, sc, fr, bx in _readable_buffer
                           if now_t - ts <= READABLE_BUFFER_MAX_AGE_S]
            if valid:
                best_ts, best_score, best_frame, best_box = max(valid, key=lambda x: x[1])
                age = time.time() - best_ts
                print(f"[OCR] Buffer pick — score={best_score:.0f}  age={age:.1f}s  "
                      f"({len(valid)} candidates)")
                threading.Thread(target=_ocr_thread_fn, args=(best_frame, best_box),
                                 daemon=True, name="OCR").start()
            else:
                with _detections_lock:
                    box      = _readable_box
                    snapshot = _hires_snapshot
                if box is not None and snapshot is not None:
                    print("[OCR] No buffer yet — using live frame.")
                    threading.Thread(target=_ocr_thread_fn, args=(snapshot, box),
                                     daemon=True, name="OCR").start()
                else:
                    print("[INFO] No readable region detected yet.")

    with _detections_lock:
        detections = _last_detections
        r_box      = _readable_box

    display = cv2.resize(hires_frame, (YOLO_SIZE, YOLO_SIZE))
    if night_vision_enabled():
        display = enhance_frame(display)

    draw_direction_grid(display)
    draw_detections(display, detections)

    if r_box is not None:
        x1, y1, x2, y2 = r_box.astype(int)
        cv2.rectangle(display, (x1,y1), (x2,y2), (0,220,0), 2)

    with _state_lock:
        state_now = _state

    nv_tag = " [NIGHT]" if night_vision_enabled() else ""

    with _readable_buffer_lock:
        buf_count = len(_readable_buffer)

    if state_now == State.READING:
        status, color = f"Reading...{nv_tag}", (0, 200, 255)
    elif not _tts_queue.empty():
        status, color = f"Speaking...{nv_tag}", (0, 200, 255)
    elif buf_count > 0:
        status, color = f"Text buffered ({buf_count}) — press R{nv_tag}", (0, 220, 0)
    elif r_box is not None:
        status, color = f"Text found — press R{nv_tag}", (0, 220, 0)
    else:
        status, color = f"Scanning...{nv_tag}", (100,100,100) if not night_vision_enabled() else (200,100,0)

    frame_info = f"  [{frame_idx}/{total_frames}]"
    cv2.rectangle(display, (0,0), (display.shape[1], 26), (0,0,0), -1)
    cv2.putText(display, status + frame_info, (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    cv2.imshow(_WIN, display)
    _out.write(display)

    elapsed = time.time() - t0
    wait = frame_delay - elapsed
    if wait > 0:
        time.sleep(wait)


def _save_output_audio():
    if not _audio_clips:
        print("[INFO] No TTS audio was recorded — skipping audio merge.")
        return

    TARGET_SR      = 22050
    video_duration = frame_idx / fps
    total_samples  = int(video_duration * TARGET_SR) + TARGET_SR
    mix = np.zeros(total_samples, dtype=np.float32)

    for offset_s, data, play_sr in _audio_clips:
        data_f    = data.astype(np.float32) / 32768.0
        n_out     = max(1, int(len(data_f) * TARGET_SR / play_sr))
        resampled = np.interp(
            np.linspace(0, len(data_f) - 1, n_out),
            np.arange(len(data_f)),
            data_f,
        )
        start = int(offset_s * TARGET_SR)
        end   = start + len(resampled)
        if end > len(mix):
            mix = np.pad(mix, (0, end - len(mix)))
        mix[start:end] += resampled

    audio_int16 = (np.clip(mix, -1.0, 1.0) * 32767).astype(np.int16)
    audio_path  = _out_path.replace("_distance_output.mp4", "_distance_audio.wav")

    with wave.open(audio_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(audio_int16.tobytes())

    final_path = _out_path.replace("_distance_output.mp4", "_distance_final.mp4")
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", _out_path, "-i", audio_path,
         "-c:v", "copy", "-c:a", "aac", "-shortest", final_path],
        capture_output=True,
    )
    if result.returncode == 0:
        print(f"[INFO] Final video with audio → {final_path}")
        try:
            os.remove(audio_path)
        except OSError:
            pass
    else:
        print(f"[WARN] ffmpeg merge failed — silent video at {_out_path}")
        print(f"       Audio track kept at {audio_path}")
        print(result.stderr.decode("utf-8", errors="replace"))


# ═══════════════════════════════════════════════════════════════════
# CLEANUP
# ═══════════════════════════════════════════════════════════════════

_running = False
sd.stop()
time.sleep(0.3)
cap.release()
_out.release()
_save_output_audio()
cv2.destroyAllWindows()
print("Done.")
