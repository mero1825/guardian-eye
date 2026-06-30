"""
╔══════════════════════════════════════════════════════════════════╗
║         ASSISTIVE NAVIGATION SYSTEM — CAMERA MODE               ║
║              Distance-only danger detection                     ║
╚══════════════════════════════════════════════════════════════════╝

HARDWARE TARGET
───────────────
  Raspberry Pi 5 + Sony IMX500 AI Camera
  On the Pi, YOLO runs ON the camera chip (IMX500 NPU) — not on the
  Pi CPU. On a laptop this script runs YOLO on the GPU/CPU instead,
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
  │  MAIN THREAD — Camera capture + Display + Key input         │
  │    • Reads camera frames → pushes to shared buffer          │
  │    • R pressed → spawns OCR thread (only if SCANNING + box) │
  │    • Draws detections and state HUD on display              │
  └────────────────────────┬─────────────────────────────────────┘
                           │ R pressed
                           ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  THREAD 3 — OCR  (spawned on demand, short-lived)           │
  │    • Sets state → READING                                   │
  │    • Crops high-res snapshot at detected text region        │
  │    • Runs EasyOCR (English + Arabic) — ARM64 compatible     │
  │    • Pushes result to TTS queue as P2                       │
  │    • If state changed to SCANNING mid-run (danger hit)      │
  │      → silently discards result, does NOT speak             │
  └──────────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────────────┐
  │  THREAD 4 — Wake-Word Listener  (always running)            │
  │    • sd.InputStream streams mic at 16 kHz / 80 ms chunks   │
  │    • openwakeword detects "hey_jarvis"                      │
  │    • On detection: beep → record 6 s → faster-whisper ASR  │
  │    • Bilingual parser ("read"/"اقرا", "describe"/"اوصف",   │
  │      "go to X"/"وديني X") → dispatches the right action    │
  └──────────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────────────┐
  │  THREAD 5 — Scene  (spawned on demand, short-lived)         │
  │    • Grabs current frame → JPEG → Gemini API                │
  │    • Pushes description to TTS queue as P3                  │
  └──────────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────────────┐
  │  THREAD 6 — Navigation  (spawned on demand, long-lived)     │
  │    • Google Maps Places → resolve destination               │
  │    • Loop: get walking directions → speak step as P3        │
  │      → _tts_queue.join() → simulate move → repeat          │
  │    • X key sets _nav_stop event to end the loop             │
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

Voice: "hey jarvis" → then say one of:
         "read" / "اقرا"               → OCR the detected text
         "describe" / "اوصف المشهد"    → Gemini scene description
         "go to X" / "وديني X"         → Google Maps navigation
Keys (fallback): R=read  D=describe  N=navigate  X=stop nav  Q=quit
"""

import cv2
import numpy as np
import time
import os
import re
import sys
import unicodedata
from pathlib import Path as _P
import queue
import wave
import tempfile
import threading
import subprocess
import ctypes
import sounddevice as sd
from enum import Enum
from datetime import datetime, timezone, timedelta

import base64

import torch
from ultralytics import YOLO
import easyocr

# Optional voice-feature dependencies — app still runs without them
try:
    from faster_whisper import WhisperModel as _WhisperModel
    _FASTER_WHISPER_OK = True
except ImportError:
    _WhisperModel = None
    _FASTER_WHISPER_OK = False

try:
    import googlemaps as _googlemaps
    _GOOGLEMAPS_OK = True
except ImportError:
    _googlemaps = None
    _GOOGLEMAPS_OK = False

try:
    import google.generativeai as _genai
    _GENAI_OK = True
except ImportError:
    _genai = None
    _GENAI_OK = False

try:
    from openwakeword.model import Model as _OWWModel
    _OWW_OK = True
except ImportError:
    _OWWModel = None
    _OWW_OK = False

# ═══════════════════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════════════════

# ── Camera ───────────────────────────────────────────────────────
CAMERA_INDEX = 0
CAM_W        = 1080
CAM_H        = 1920

# ── YOLO ─────────────────────────────────────────────────────────
YOLO_SIZE      = 640
READABLE_CLASS = 82
YOLO_CONF      = 0.25   # low global threshold; COCO classes filtered to 0.55 below
YOLO_CONF_COCO = 0.55   # applied post-predict to classes 0–79
YOLO_IOU       = 0.70
MIN_CONFIDENCE = 0.1   # match main.py — read more readily (word completer cleans up noise)
CROP_PADDING   = 10

# ── Night vision ─────────────────────────────────────────────────
ZERO_DCE_ENABLED   = False   # False → skip loading Zero-DCE++ entirely (lighter on Pi)
NIGHT_VISION_FORCE = True   # True  → always enhance; False → only between 19:00–06:00

# ── Danger TTS speed ─────────────────────────────────────────────
DANGER_TTS_SPEED = 1.4

# ── Distance estimation ──────────────────────────────────────────
# Calibrate: FOCAL_LENGTH_PX = current × (real_dist / reported_dist)
# focal length lel camrea 654 ha3ml hwar el calibration da ba3den
FOCAL_LENGTH_PX = 654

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

OUTER_ZONE_CLASSES = {2, 3, 5, 7}

# OUTER zone — distance threshold (metres).
DANGER_DIST_M = {
    0: 3.0,   # person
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
    0: 2.5,
    1: 4.0,
    2: 5.0,
    3: 4.0,
    5: 6.0,
    7: 6.0,
    81: 1.5,
    83: 1.5,
}

# Per-class cooldowns (seconds after alert finishes before same class alerts again).
CLASS_OUTER_COOLDOWN_S = {2: 5.0, 3: 3.0, 5: 5.0, 7: 5.0, 81: 4.0, 83: 4.0}
CLASS_INNER_COOLDOWN_S = {0: 1.5, 1: 1.5, 2: 1.5, 3: 1.5, 5: 1.5, 7: 1.5, 81: 2.0, 83: 2.0}

# ── OCR readable-text buffer ──────────────────────────────────────
READABLE_BUFFER_MAX_AGE_S = 18.0
READABLE_BUFFER_MAX_SIZE  = 20

# ═══════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════

_HERE  = _P(__file__).parent          # D:\guardian_eye  (self-contained layout)

YOLO_WEIGHTS      = str(_HERE / "models" / "merged_v2.onnx")
ZDCE_DIR          = str(_HERE / "zero_dce")
ZDCE_WEIGHTS      = str(_HERE / "models" / "zero_dce_Epoch99.pth")
ZDCE_SCALE        = 12

PIPER_EXE         = str(_HERE / "piper" / "piper.exe")
ESPEAK_DATA       = str(_HERE / "piper" / "espeak-ng-data")
ENGLISH_TTS_MODEL = str(_HERE / "models" / "voices" / "en_US-amy-medium.onnx")
ARABIC_TTS_MODEL  = str(_HERE / "models" / "voices" / "ar_JO-kareem-medium.onnx")
OCR_UPDATE_DIR    = str(_HERE)                  # word_completer.py lives at repo root

# ── Voice features ───────────────────────────────────────────────
# Cloud API keys are NOT stored in this public repo. Provide them as
# environment variables before running (the values are in keys.txt in
# the private OneDrive submission), e.g. on Windows:
#     set GEMINI_API_KEY=your_key_here
#     set MAPS_API_KEY=your_key_here
ASR_MODEL_PATH = os.environ.get("ASR_MODEL_PATH",
                                str(_HERE / "faster-whisper-model"))
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL   = os.environ.get("GEMINI_MODEL",   "gemini-2.0-flash")
MAPS_API_KEY   = os.environ.get("MAPS_API_KEY",   "")
ORIGIN_LAT     = float(os.environ.get("ORIGIN_LAT", "30.0444"))  # default: Cairo
ORIGIN_LON     = float(os.environ.get("ORIGIN_LON", "31.2357"))

# ═══════════════════════════════════════════════════════════════════
# CLASS DEFINITIONS
# ═══════════════════════════════════════════════════════════════════

COCO_NAMES = {
    0:'person',1:'bicycle',2:'car',3:'motorcycle',4:'airplane',5:'bus',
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

# Rolling buffer of readable-text crops for OCR best-frame selection.
# Each entry: (timestamp, score, hires_frame, union_box)
# score = yolo_conf × bbox_area — highest = closest + most confident detection.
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

_running = True

_voice_busy   = threading.Event()  # prevents concurrent voice commands
_nav_stop     = threading.Event()  # set by X key to abort active navigation
_voice_status = ""                 # HUD text updated by voice threads
_mic_queue    = queue.Queue(maxsize=200)  # audio chunks from wake-word InputStream

_class_last_spoke:      dict = {}   # c → timestamp when that class last finished speaking
_class_last_spoke_lock = threading.Lock()

_last_danger_active_time  = 0.0
TEXT_AFTER_DANGER_DELAY_S = 3.0

# ── Voice features ────────────────────────────────────────────────
# Maximum navigation update cycles before assuming arrival
NAV_MAX_STEPS    = 10
# Seconds to pause between navigation steps (simulated position update)
NAV_STEP_DELAY_S = 2.0

SCENE_PROMPT_EN = (
    "Describe this camera frame in 2-3 sentences for a visually impaired person. "
    "Mention obstacles, objects, and the spatial layout clearly."
)
SCENE_PROMPT_AR = (
    "صف هذا المشهد في 2-3 جمل لشخص كفيف. "
    "اذكر العوائق والأشياء والتخطيط المكاني بوضوح."
)

# ── Wake-word / microphone ─────────────────────────────────────────
WAKE_WORD      = os.environ.get("WAKE_WORD",      "hey_jarvis")
WAKE_THRESHOLD = float(os.environ.get("WAKE_THRESHOLD", "0.3"))
MIC_RATE       = 16000       # Hz — required by openwakeword and faster-whisper
MIC_CHUNK      = 1280        # samples per chunk (80 ms at 16 kHz)
CMD_RECORD_S   = 6           # seconds to record after wake word fires

# ═══════════════════════════════════════════════════════════════════
# LOAD MODELS
# ═══════════════════════════════════════════════════════════════════

print("[YOLO] Loading...")
yolo_model = YOLO(YOLO_WEIGHTS)
print("[YOLO] Ready.\n")

print("[OCR] Loading EasyOCR (en + ar)...")
_ocr_gpu = torch.cuda.is_available()
ocr_reader = easyocr.Reader(
    ['en', 'ar'],
    gpu=_ocr_gpu,
    verbose=True,
)
print(f"[OCR] Ready  (gpu={'yes' if _ocr_gpu else 'no — CPU mode'}).\n")

print("[WordCompleter] Loading...")
sys.path.insert(0, OCR_UPDATE_DIR)
from word_completer import WordCompleter
_word_completer = WordCompleter(min_prefix_len=2, min_confidence=MIN_CONFIDENCE)
print("[WordCompleter] Ready.\n")

print("[ASR] Loading fine-tuned Whisper model...")
_asr_model = None
if _FASTER_WHISPER_OK and os.path.isdir(ASR_MODEL_PATH):
    try:
        _asr_model = _WhisperModel(ASR_MODEL_PATH, device="cpu", compute_type="int8")
        print("[ASR] Ready.\n")
    except Exception as _asr_load_err:
        print(f"[ASR] WARNING: failed to load model: {_asr_load_err}\n")
elif not _FASTER_WHISPER_OK:
    print("[ASR] WARNING: faster-whisper not installed — voice nav disabled.\n")
else:
    print(f"[ASR] WARNING: model not found at {ASR_MODEL_PATH} — voice nav disabled.\n")

print(f"[WAKE] Loading wake-word model '{WAKE_WORD}'...")
_oww_model = None
if _OWW_OK:
    try:
        _oww_model = _OWWModel(wakeword_models=[WAKE_WORD], inference_framework="onnx")
        print(f"[WAKE] Ready — say '{WAKE_WORD}' to activate.\n")
    except Exception as _oww_load_err:
        print(f"[WAKE] WARNING: could not load wake-word model: {_oww_load_err}\n")
else:
    print("[WAKE] WARNING: openwakeword not installed — keyboard shortcuts only.\n")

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
    return ZERO_DCE_ENABLED and (NIGHT_VISION_FORCE or _is_night_egypt())

if ZERO_DCE_ENABLED:
    print("[Zero-DCE++] Loading...")
    sys.path.insert(0, ZDCE_DIR)
    import model as _zdce_model  # type: ignore  (path added above at runtime)
    _zdce_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _dce_net = _zdce_model.enhance_net_nopool(ZDCE_SCALE).to(_zdce_device)
    _dce_net.load_state_dict(torch.load(ZDCE_WEIGHTS, map_location=_zdce_device))
    _dce_net.eval()
    print(f"[Zero-DCE++] Ready on {_zdce_device}.\n")
else:
    print("[Zero-DCE++] Disabled (ZERO_DCE_ENABLED=False) — skipping load.\n")
    _dce_net     = None
    _zdce_device = None


def enhance_frame(frame_bgr):
    if not ZERO_DCE_ENABLED or _dce_net is None:
        return frame_bgr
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

    # Keep custom classes at low threshold; COCO classes require higher confidence
    keep = (cls >= 80) | (conf >= YOLO_CONF_COCO)
    xyxy, cls, conf, ids = xyxy[keep], cls[keep], conf[keep], ids[keep]

    if len(cls) == 0:
        return None, None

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

        # Center-cell gate — only alert when object is directly ahead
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

def _has_arabic(text):
    return any('؀' <= ch <= 'ۿ' for ch in text)

def _fix_arabic_rtl(text):
    if not _has_arabic(text):
        return text
    words = text.split()
    return ' '.join(reversed([''.join(reversed(w)) if _has_arabic(w) else w
                               for w in words]))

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
    """Run EasyOCR on the cropped text region. Returns list of recognised strings."""
    texts, seen = [], set()
    try:
        # EasyOCR accepts BGR numpy arrays directly (same format as OpenCV)
        results = ocr_reader.readtext(crop_bgr)
        for (_bbox, text, score) in results:
            if not text.strip() or score < MIN_CONFIDENCE:
                continue
            if _has_arabic(text):
                t = _apply_completion(_fix_arabic_rtl(text), score)
            else:
                t = _apply_completion(text, score)
            if t not in seen:
                seen.add(t)
                texts.append(t)
    except Exception as e:
        print(f"[OCR ERROR] {e}")
    return texts

# ═══════════════════════════════════════════════════════════════════
# VOICE FEATURES — Scene Description (Gemini) + Navigation (Maps)
# ═══════════════════════════════════════════════════════════════════
#
#  D key → grab current frame → send to Gemini → speak description
#  N key → speak "Say destination" → record mic → ASR → Maps → speak steps
#  X key → stop active navigation
#
#  TTS priority used: P3 (lower than danger P1 and OCR P2)
#  All API keys come from environment variables — no hardcoded secrets.
#  Pi deployment: set GEMINI_API_KEY, MAPS_API_KEY, ORIGIN_LAT/LON in the
#  shell environment before running main.py.

def _transcribe(audio_f32):
    """Run fine-tuned faster-whisper on a float32 audio array. Returns text."""
    if _asr_model is None:
        return ""
    try:
        segs, _ = _asr_model.transcribe(audio_f32, beam_size=1, vad_filter=True)
        return " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
    except Exception as e:
        print(f"[ASR] transcription error: {e}")
        return ""




def _record_voice(duration_s=5, rate=16000):
    """Record {duration_s}s from the default microphone. Returns float32 array."""
    frames = sd.rec(int(duration_s * rate), samplerate=rate, channels=1, dtype="float32")
    sd.wait()
    return frames.squeeze()


def _call_gemini(frame_bgr, prompt):
    """JPEG-encode frame and send to Gemini with prompt. Returns response text."""
    if not _GENAI_OK:
        return "Install google-generativeai to use scene description."
    if not GEMINI_API_KEY:
        return "Set GEMINI_API_KEY environment variable to enable scene description."
    try:
        _genai.configure(api_key=GEMINI_API_KEY)
        mdl = _genai.GenerativeModel(GEMINI_MODEL)
        _, buf = cv2.imencode(".jpg", frame_bgr)
        b64 = base64.b64encode(buf.tobytes()).decode()
        resp = mdl.generate_content([prompt, {"mime_type": "image/jpeg", "data": b64}])
        return resp.text.strip()
    except Exception as e:
        print(f"[GEMINI] error: {e}")
        return "Could not reach Gemini."


# ── Scene description thread ──────────────────────────────────────

def _scene_thread_fn(frame_bgr, lang="en"):
    global _voice_status
    _voice_status = "Describing scene..."
    print("[SCENE] Sending frame to Gemini...")
    prompt = SCENE_PROMPT_AR if lang == "ar" else SCENE_PROMPT_EN
    desc   = _call_gemini(frame_bgr, prompt)
    print(f"[SCENE] {desc}")
    tts_m  = ARABIC_TTS_MODEL if lang == "ar" else ENGLISH_TTS_MODEL
    _tts_queue.put((3, desc, tts_m))
    _voice_status = ""
    _voice_busy.clear()


def _trigger_scene():
    """Key D: grab the current camera frame and request a Gemini description."""
    if _voice_busy.is_set():
        print("[VOICE] Busy — wait for the current command to finish.")
        return
    with _latest_frame_lock:
        frame = _latest_frame
    if frame is None:
        print("[SCENE] No camera frame available yet.")
        return
    _voice_busy.set()
    threading.Thread(target=_scene_thread_fn, args=(frame.copy(),),
                     daemon=True, name="Scene").start()


# ── Navigation thread ─────────────────────────────────────────────

def _nav_thread_fn(destination, lang="en"):
    """Resolve destination via Google Maps, then speak each step as P3 TTS."""
    global _voice_status

    tts_m   = ARABIC_TTS_MODEL if lang == "ar" else ENGLISH_TTS_MODEL
    maps_ln = "ar" if lang == "ar" else "en"

    def _say(msg):
        _tts_queue.put((3, msg, tts_m))

    if not _GOOGLEMAPS_OK:
        _say("Install googlemaps to use navigation." if lang == "en"
             else "يرجى تثبيت googlemaps لتفعيل الملاحة.")
        _voice_busy.clear()
        return
    if not MAPS_API_KEY:
        _say("Navigation API key is not set." if lang == "en"
             else "مفتاح خرائط جوجل غير مضبوط.")
        _voice_busy.clear()
        return

    _voice_status = f"Navigating to {destination}..."
    print(f"[NAV] Searching for: {destination}")
    try:
        gmaps  = _googlemaps.Client(key=MAPS_API_KEY)
        origin = (ORIGIN_LAT, ORIGIN_LON)
        res    = gmaps.places(query=destination, location=origin, language=maps_ln)
        places = res.get("results", [])

        if not places:
            _say(f"Could not find {destination}." if lang == "en"
                 else f"لم أجد {destination}.")
            _voice_status = ""
            _voice_busy.clear()
            return

        place      = places[0]
        place_id   = place["place_id"]
        place_name = place.get("name", destination)
        dest_loc   = place.get("geometry", {}).get("location", {})
        print(f"[NAV] Found: {place_name}")

        _say(f"Starting navigation to {place_name}." if lang == "en"
             else f"بدء الملاحة إلى {place_name}.")

        cur = list(origin)
        for step_i in range(1, NAV_MAX_STEPS + 1):
            if not _running or _nav_stop.is_set():
                _say("Navigation stopped." if lang == "en" else "تم إيقاف الملاحة.")
                break

            directions = gmaps.directions(
                origin      = tuple(cur),
                destination = f"place_id:{place_id}",
                mode        = "walking",
                language    = maps_ln,
            )
            if not directions:
                _say("Could not get route update." if lang == "en"
                     else "تعذر الحصول على تحديث المسار.")
                break

            leg  = directions[0]["legs"][0]
            step = re.sub(r"<[^>]+>", "", leg["steps"][0]["html_instructions"]).strip()
            dist = leg["distance"]["text"]
            dur  = leg["duration"]["text"]
            if lang == "ar":
                msg = f"خطوة {step_i}: {step}. المتبقي: {dist}, حوالي {dur}."
            else:
                msg = f"Step {step_i}: {step}. Remaining: {dist}, about {dur}."
            _voice_status = f"Navigating — {dist} left"
            print(f"[NAV] {msg}")

            _say(msg)
            _tts_queue.join()   # wait for this step to finish speaking

            if not dest_loc:
                break
            dlat  = dest_loc["lat"]
            dlon  = dest_loc["lng"]
            dist_m = (((cur[0] - dlat) ** 2 + (cur[1] - dlon) ** 2) ** 0.5) * 111_000.0
            if dist_m <= 20.0:
                _say(f"You have arrived at {place_name}." if lang == "en"
                     else f"لقد وصلت إلى {place_name}.")
                break
            # Simulate moving 30 % of the way each step
            cur[0] += (dlat - cur[0]) * 0.30
            cur[1] += (dlon - cur[1]) * 0.30
            time.sleep(NAV_STEP_DELAY_S)

    except Exception as e:
        print(f"[NAV] error: {e}")
        _say("Navigation error." if lang == "en" else "حدث خطأ في الملاحة.")

    _voice_status = ""
    _nav_stop.clear()
    _voice_busy.clear()


def _trigger_navigation():
    """Key N: record destination via mic, then start navigation thread."""
    if _asr_model is None:
        print("[NAV] ASR model not loaded — cannot record destination.")
        _tts_queue.put((3, "ASR model not loaded.", ENGLISH_TTS_MODEL))
        return
    if _voice_busy.is_set():
        print("[VOICE] Busy — wait for the current command to finish.")
        return
    _voice_busy.set()

    def _ask_and_nav():
        global _voice_status
        try:
            _voice_status = "Listening for destination..."
            # Speak the prompt via the normal TTS queue, then wait for it to finish
            _tts_queue.put((2, "Say your destination.", ENGLISH_TTS_MODEL))
            _tts_queue.join()
            audio = _record_voice(duration_s=5)
            destination = _transcribe(audio)
            print(f"[NAV] Heard: '{destination}'")
            if not destination:
                _tts_queue.put((2, "I did not hear a destination. Please try again.",
                                ENGLISH_TTS_MODEL))
                _voice_status = ""
                _voice_busy.clear()
                return
            _nav_thread_fn(destination)
        except Exception as e:
            print(f"[NAV trigger] {e}")
            _voice_status = ""
            _voice_busy.clear()

    threading.Thread(target=_ask_and_nav, daemon=True, name="NavTrigger").start()


# ── Wake-word listener + bilingual command dispatcher ─────────────
#
#  Continuous flow:
#    mic audio → _mic_audio_callback → _mic_queue
#    _wake_word_thread_fn reads queue → openwakeword
#    on "hey_jarvis" → beep → _record_from_mic_queue (6 s)
#    → faster-whisper → _parse_voice_command → dispatch
#
#  Supported commands (English + Arabic):
#    "read"  / "اقرا"          → OCR the detected text region
#    "describe" / "اوصف"       → Gemini scene description
#    "go to X" / "وديني X"     → Google Maps navigation

def _mic_audio_callback(indata, _frames, _time_info, _status):
    """PortAudio callback — routes mic chunks into _mic_queue (drops if full)."""
    try:
        _mic_queue.put_nowait(indata.copy())
    except queue.Full:
        pass


def _play_wake_beep(freq=1040, duration=0.12, volume=0.25):
    """Short high-pitched tone to acknowledge wake-word detection."""
    t    = np.linspace(0, duration, int(MIC_RATE * duration), endpoint=False, dtype=np.float32)
    tone = (np.sin(2 * np.pi * freq * t) * volume * 32767).astype(np.int16)
    sd.play(tone, samplerate=MIC_RATE)
    sd.wait()


def _record_from_mic_queue(duration_s=CMD_RECORD_S):
    """Collect {duration_s}s of audio from _mic_queue. Returns float32 array."""
    total  = int(duration_s * MIC_RATE / MIC_CHUNK)
    chunks = []
    t0     = time.time()
    while len(chunks) < total:
        if time.time() - t0 > duration_s + 1.5:
            break
        try:
            chunk = _mic_queue.get(timeout=0.3)
            chunks.append(chunk.squeeze().astype(np.float32) / 32768.0)
        except queue.Empty:
            continue
    if not chunks:
        return np.zeros(1, dtype=np.float32)
    return np.concatenate(chunks)


_INTENT_PROMPT = """You are the intent classifier for a visually impaired person's assistive navigation app.
The user spoke freely after a wake word. Determine what they want.

Possible intents:
- "scene"    : they want to know what is in front of or around them
               (e.g. "what do you see?", "describe my surroundings", "ماذا يوجد أمامي", "في إيه قدامي")
- "navigate" : they want walking directions to a specific place
               (e.g. "take me to the pharmacy", "وديني المستشفى", "nearest café", "أقرب مستشفى")
- "read"     : they want visible text in front of them read aloud
               (e.g. "read that", "what does the sign say", "اقرا", "اقرأ النص")
- "unknown"  : none of the above

Speech (Arabic or English): "{text}"

Reply with ONLY valid JSON — no markdown, no explanation:
{{"action": "scene" | "navigate" | "read" | "unknown", "destination": "place name or null", "language": "ar" | "en"}}"""


def _ai_parse_intent(text):
    """Parse intent: keywords first (no API cost), Gemini only for ambiguous phrasing."""
    import json as _json

    # ── Keywords first — handles all common phrases with zero API calls ──
    result = _keyword_parse_intent(text)
    if result is not None:
        return result

    # ── Gemini only for genuinely ambiguous / free-form phrasing ────────
    ar_chars = sum(1 for c in text if '؀' <= c <= 'ۿ')
    lang_guess = "ar" if ar_chars > max(1, len(text)) * 0.2 else "en"

    if _GENAI_OK and GEMINI_API_KEY:
        try:
            _genai.configure(api_key=GEMINI_API_KEY)
            mdl  = _genai.GenerativeModel(GEMINI_MODEL)
            resp = mdl.generate_content(_INTENT_PROMPT.format(text=text))
            raw  = resp.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data   = _json.loads(raw)
            action = data.get("action", "unknown")
            lang   = data.get("language", lang_guess)
            dest   = data.get("destination") or ""

            if action == "read":
                return ("read", lang)
            if action == "scene":
                return ("scene", lang)
            if action == "navigate" and dest.strip():
                return ("navigate", dest.strip(), lang)
        except Exception as e:
            print(f"[CMD] Gemini intent error: {e}")

    return None


def _keyword_parse_intent(text):
    """Keyword-based bilingual fallback parser."""
    if not text:
        return None

    t = text.strip().lower()
    ar_chars = sum(1 for c in t if '؀' <= c <= 'ۿ')
    lang = "ar" if ar_chars > max(1, len(t)) * 0.2 else "en"

    READ_EN = {"read", "scan", "read text", "scan text", "what does it say", "read aloud"}
    READ_AR = {"اقرا", "اقرأ", "اقرى", "اقري", "قراءة", "اقرا النص", "اقرأ النص"}
    for kw in READ_EN | READ_AR:
        if kw in t:
            return ("read", lang)

    SCENE_EN = ["describe", "what do you see", "what's in front", "what is in front",
                "look around", "describe the scene", "what's around", "what is around",
                "tell me what", "scene"]
    SCENE_AR = ["اوصف", "صف", "ماذا ترى", "ما الذي ترى", "ما امامي", "ما قدامي",
                "صف المشهد", "وصف المشهد", "شايف ايه", "ايه قدامي", "انظر امامي",
                "وصف", "قولي ايه", "في ايه قدامي"]
    for kw in SCENE_EN + SCENE_AR:
        if kw in t:
            return ("scene", lang)

    NAV_EN = ["go to", "navigate to", "i want to go to", "take me to",
              "walk to", "directions to", "how do i get to", "i want to go"]
    NAV_AR = ["وديني", "ودّيني", "اذهب الى", "اذهب إلى", "خذني الى", "خذني إلى",
              "عايز اروح", "عاوز اروح", "عايزة اروح", "عاوزة اروح",
              "عايزة روح", "عاوزة روح", "عايز روح", "عاوز روح",
              "ملاحة الى", "وصلني", "ابي اروح", "روحي", "روح",
              "اريد الذهاب الى", "طريق الى", "هات", "قودني"]
    for kw in NAV_EN:
        if kw in t:
            dest = t[t.find(kw) + len(kw):].strip().lstrip("to").strip()
            if dest:
                return ("navigate", dest, lang)
    for kw in NAV_AR:
        if kw in t:
            dest = t[t.find(kw) + len(kw):].strip()
            if dest:
                return ("navigate", dest, lang)

    return None


def _voice_fail(msg_en, msg_ar, lang="en"):
    """Speak an error, clear voice_status and voice_busy."""
    global _voice_status
    msg  = msg_ar if lang == "ar" else msg_en
    ttsm = ARABIC_TTS_MODEL if lang == "ar" else ENGLISH_TTS_MODEL
    _tts_queue.put((2, msg, ttsm))
    _voice_status = ""
    _voice_busy.clear()


# ── Yes/No confirmation matching ────────────────────────────────────
# The fine-tuned Egyptian-Arabic Whisper model often transcribes Arabic
# answers in *Latin* script (e.g. نعم → "Nām", لا → "Lā", أيوه → "Aywa"),
# sometimes with macrons/diacritics and trailing punctuation. We normalise
# the heard text (lowercase, strip diacritics, drop punctuation) and match
# whole words against both Arabic-script and romanized keyword sets.

_YES_WORDS = {
    # English
    "yes", "yeah", "yep", "yup", "sure", "correct", "right", "ok", "okay",
    "confirm", "confirmed", "yup", "affirmative",
    # Arabic script
    "نعم", "ايوه", "أيوه", "آيوه", "ايوا", "صح", "تمام", "اكيد", "أكيد",
    "موافق", "اه", "أه", "ايون", "صحيح",
    # Romanized (after diacritic stripping: ā→a, ī→i, etc.)
    "naam", "naem", "nam", "na3am", "nem", "naaam",
    "aywa", "aiwa", "aywah", "aiwah",
    "sah", "sahh", "saheeh", "tamam", "tamaam",
    "akeed", "akid", "mwafe2", "mowafe2", "aah", "aha",
}
_NO_WORDS = {
    # English
    "no", "nope", "nah", "cancel", "stop", "wrong", "incorrect",
    # Arabic script
    "لا", "لأ", "لأه", "لاء", "إلغاء", "الغاء", "غلط", "خطأ", "خطا", "مش",
    # Romanized
    "la", "laa", "laaa", "ghalat", "ghalad", "khata", "khataa", "mish", "mesh",
}
# multi-word English phrases checked as substrings on the normalised text
_YES_PHRASES = ("go ahead", "thats right", "that is right", "go on")
_NO_PHRASES  = ("not that", "dont", "do not")


def _normalize_answer(s):
    """Lowercase, strip Latin/Arabic diacritics, turn punctuation into spaces."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))   # drop ā→a, etc.
    s = "".join(c if (c.isalnum() or '؀' <= c <= 'ۿ') else " " for c in s)
    return " ".join(s.split())


def _classify_yes_no(text):
    """Return True (confirm), False (cancel), or None (unclear)."""
    norm = _normalize_answer(text)
    if not norm:
        return None
    tokens = set(norm.split())
    if tokens & _YES_WORDS or any(p in norm for p in _YES_PHRASES):
        return True
    if tokens & _NO_WORDS or any(p in norm for p in _NO_PHRASES):
        return False
    return None


def _confirm_navigation(destination, lang):
    """Speak the extracted destination back to the user and wait for yes/no.
    Returns True if the user confirms, False if they cancel or are unclear.
    Runs inside the wake word thread with _voice_busy already set.
    """
    global _voice_status
    tts_m = ARABIC_TTS_MODEL if lang == "ar" else ENGLISH_TTS_MODEL

    if lang == "ar":
        prompt = f"هل تريد الذهاب إلى {destination}؟ قل نعم للتأكيد أو لا للإلغاء."
    else:
        prompt = f"Did you say {destination}? Say yes to confirm or no to cancel."

    _voice_status = "Confirming destination..."
    _tts_queue.put((2, prompt, tts_m))
    _tts_queue.join()   # wait for prompt to finish speaking

    # Short pause then beep — tells the user the mic is open for yes/no
    time.sleep(0.3)
    _play_wake_beep()

    # Flush audio captured during TTS playback and the pause
    while not _mic_queue.empty():
        try: _mic_queue.get_nowait()
        except queue.Empty: break

    _voice_status = "Listening for yes/no..."
    audio = _record_from_mic_queue(4)   # 4 s — enough for a one-word yes/no

    # Transcribe without VAD filter — "yes"/"no" are too short for VAD
    text = ""
    if _asr_model is not None:
        try:
            segs, _ = _asr_model.transcribe(audio, beam_size=1, vad_filter=False)
            text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        except Exception as e:
            print(f"[NAV-CONFIRM] ASR error: {e}")
    print(f"[NAV-CONFIRM] Heard: '{text}'")

    verdict = _classify_yes_no(text)
    if verdict is True:
        return True
    if verdict is False:
        return False

    # Unclear response — treat as cancel and tell the user
    _tts_queue.put((2,
        "لم أفهم. تم إلغاء الملاحة." if lang == "ar"
        else "I didn't catch that. Navigation cancelled.",
        tts_m))
    return False


def _handle_voice_command_from_mic():
    """Called from _wake_word_thread_fn with _voice_busy already set.
    Records a command, transcribes it, then dispatches the appropriate action.
    """
    global _voice_status
    _voice_status = "Listening..."
    _play_wake_beep()
    audio = _record_from_mic_queue()
    _voice_status = "Thinking..."

    text = _transcribe(audio)
    print(f"[CMD] Heard: '{text}'")

    # Detect language from transcript (for bilingual error messages)
    lang = "ar" if text and sum(1 for c in text if '؀' <= c <= 'ۿ') > len(text) * 0.2 else "en"

    if not text:
        _voice_fail("I didn't hear a command.", "لم أسمع أمراً.")
        return

    # Fast path — skip Gemini for simple read keywords (saves 1-3 s)
    _READ_KW = {"read", "scan", "اقرا", "اقرأ", "اقرى", "اقري", "قراءة"}
    cmd = ("read", lang) if text.strip().lower() in _READ_KW else _ai_parse_intent(text)

    if cmd is None:
        _voice_fail("I didn't understand. You can ask me to describe the scene, navigate somewhere, or read text.",
                    "لم أفهم. يمكنك أن تطلب مني وصف المشهد أو الذهاب لمكان أو قراءة نص.", lang)
        return

    action = cmd[0]

    # ── OCR ──────────────────────────────────────────────────────────
    if action == "read":
        lang_r = cmd[1]
        with _readable_buffer_lock:
            buf = list(_readable_buffer)
        if buf:
            _, _, best_frame, best_box = max(buf, key=lambda x: x[1])
        else:
            with _detections_lock:
                best_frame = _hires_snapshot
                best_box   = _readable_box

        _voice_status = ""
        _voice_busy.clear()   # OCR manages its own State.READING

        if best_frame is not None and best_box is not None:
            threading.Thread(target=_ocr_thread_fn, args=(best_frame, best_box),
                             daemon=True, name="OCR").start()
        else:
            msg  = "لا يوجد نص مرئي الآن." if lang_r == "ar" else "No readable text in view."
            ttsm = ARABIC_TTS_MODEL if lang_r == "ar" else ENGLISH_TTS_MODEL
            _tts_queue.put((2, msg, ttsm))

    # ── Scene description ─────────────────────────────────────────────
    elif action == "scene":
        with _latest_frame_lock:
            frame = _latest_frame
        if frame is None:
            _voice_fail("No camera frame yet.", "لا توجد صورة من الكاميرا.", lang)
            return
        # _voice_busy stays set; _scene_thread_fn will clear it when done
        threading.Thread(target=_scene_thread_fn, args=(frame.copy(), lang),
                         daemon=True, name="Scene").start()

    # ── Navigation ───────────────────────────────────────────────────
    elif action == "navigate":
        destination = cmd[1]
        if _confirm_navigation(destination, lang):
            # _voice_busy stays set; _nav_thread_fn will clear it when done
            threading.Thread(target=_nav_thread_fn, args=(destination, lang),
                             daemon=True, name="Nav").start()
        else:
            tts_m = ARABIC_TTS_MODEL if lang == "ar" else ENGLISH_TTS_MODEL
            _tts_queue.put((2,
                "تم إلغاء الملاحة." if lang == "ar" else "Navigation cancelled.",
                tts_m))
            _voice_status = ""
            _voice_busy.clear()


def _wake_word_thread_fn():
    """Background thread: mic stream → two parallel listeners:
    1. openwakeword 'hey_jarvis' → scene / navigation
    2. Energy-VAD + Whisper → 'read'/'اقرا' → OCR (only when text visible)
    """
    global _state
    if not _OWW_OK or _oww_model is None:
        print("[WAKE] Thread not started — openwakeword unavailable.")
        return

    _ENERGY_THRESH     = 0.008  # RMS to count as speech
    _SPEECH_MIN_CHUNKS = 4      # ~320 ms sustained speech required to trigger OCR
    _OCR_COOLDOWN_S    = 4.0   # seconds before OCR can be voice-triggered again
    _OWW_GRACE_S       = 0.35  # grace window: if OWW fires within this delay, cancel OCR

    speech_chunks:    int   = 0
    in_speech:        bool  = False
    last_ocr_time:    float = 0.0
    ocr_pending:      bool  = False
    ocr_pending_at:   float = 0.0

    def _dispatch_ocr():
        with _readable_buffer_lock:
            buf = list(_readable_buffer)
        if buf:
            _, _, best_frame, best_box = max(buf, key=lambda x: x[1])
        else:
            with _detections_lock:
                best_frame = _hires_snapshot
                best_box   = _readable_box
        if best_frame is not None and best_box is not None:
            print("[READ] Dispatching OCR from voice command.")
            threading.Thread(target=_ocr_thread_fn, args=(best_frame, best_box),
                             daemon=True, name="OCR").start()
        else:
            _tts_queue.put((2, "No readable text in view.", ENGLISH_TTS_MODEL))

    print("[WAKE] Listener active.")
    try:
        with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                            blocksize=MIC_CHUNK, callback=_mic_audio_callback):
            while _running:
                try:
                    chunk = _mic_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                if _voice_busy.is_set():
                    # Busy (wake word handling in progress) — reset VAD state
                    speech_chunks = 0; in_speech = False
                    ocr_pending   = False           # cancel any pending OCR
                    continue

                chunk_i16 = chunk.squeeze()

                # ── 1. Wake word (hey_jarvis) → scene / navigation ────────
                prediction = _oww_model.predict(chunk_i16)
                wake_fired = False
                for wakeword, conf in prediction.items():
                    if conf >= WAKE_THRESHOLD:
                        print(f"[WAKE] '{wakeword}' detected (conf={conf:.2f})")
                        _oww_model.reset()
                        ocr_pending   = False       # cancel OCR that may have been queued
                        _voice_busy.set()
                        speech_chunks = 0; in_speech = False
                        sd.stop()
                        _drain_tts_queue()
                        with _state_lock:
                            _state = State.SCANNING
                        while not _mic_queue.empty():
                            try: _mic_queue.get_nowait()
                            except queue.Empty: break
                        _handle_voice_command_from_mic()
                        while not _mic_queue.empty():
                            try: _mic_queue.get_nowait()
                            except queue.Empty: break
                        _oww_model.reset()
                        wake_fired = True
                        break

                if wake_fired:
                    continue

                # ── 1b. Delayed OCR dispatch (after OWW grace window) ─────
                # OCR is not dispatched immediately when speech ends.
                # Instead we wait _OWW_GRACE_S to let OWW fire first.
                # If OWW fires, it sets ocr_pending=False above — OCR cancelled.
                if ocr_pending and time.time() >= ocr_pending_at:
                    ocr_pending = False
                    last_ocr_time = time.time()
                    print("[READ-VAD] OCR dispatched (after OWW grace)")
                    _tts_queue.put((2, "Reading.", ENGLISH_TTS_MODEL))
                    _dispatch_ocr()

                # ── 2. Speech energy VAD — only when readable text visible ──
                # Prune stale buffer entries here (not just on YOLO detection)
                # so the buffer actually empties after READABLE_BUFFER_MAX_AGE_S
                # even when YOLO is no longer seeing the text.
                with _readable_buffer_lock:
                    _cutoff = time.time() - READABLE_BUFFER_MAX_AGE_S
                    while _readable_buffer and _readable_buffer[0][0] < _cutoff:
                        _readable_buffer.pop(0)
                    text_visible = bool(_readable_buffer)

                if not text_visible:
                    speech_chunks = 0; in_speech = False
                    ocr_pending   = False
                    continue

                chunk_f32 = chunk_i16.astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(chunk_f32 ** 2)))

                if rms >= _ENERGY_THRESH:
                    in_speech = True
                    speech_chunks += 1
                else:
                    if in_speech and speech_chunks >= _SPEECH_MIN_CHUNKS:
                        now = time.time()
                        if now - last_ocr_time >= _OCR_COOLDOWN_S and not ocr_pending:
                            print(f"[READ-VAD] Speech ended ({speech_chunks} chunks) — arming OCR in {_OWW_GRACE_S*1000:.0f} ms")
                            ocr_pending    = True
                            ocr_pending_at = now + _OWW_GRACE_S
                    in_speech = False; speech_chunks = 0

    except Exception as e:
        print(f"[WAKE] thread error: {e}")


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
    cv2.addWeighted(overlay, 0.10, img, 0.90, 0, img)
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
        with _latest_frame_lock:
            frame = _latest_frame
        if frame is None:
            time.sleep(0.01)
            continue

        yolo_frame = cv2.resize(frame, (YOLO_SIZE, YOLO_SIZE))
        if night_vision_enabled():
            yolo_frame = enhance_frame(yolo_frame)

        detections, box = _run_yolo(yolo_frame)

        # Check whether the detected text box is in the user's forward field of view.
        # Only text in the center or bottom-center cell of the 3×3 grid is considered —
        # text at the left/right/top edges is peripheral and not what the user is facing.
        box_in_view = False
        if box is not None:
            rx1, ry1, rx2, ry2 = box
            cx = (rx1 + rx2) / 2.0
            cy = (ry1 + ry2) / 2.0
            box_in_view = _in_center_cell(cx, cy)

        with _detections_lock:
            _last_detections = detections
            if box_in_view:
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

        # Push to readable buffer only when text is in the forward field of view
        if box_in_view and detections is not None:
            _, cls_d, conf_d, _ = detections
            rmask = cls_d == READABLE_CLASS
            if rmask.any():
                max_conf = float(conf_d[rmask].max())
                rx1, ry1, rx2, ry2 = box
                score = max_conf * float((rx2 - rx1) * (ry2 - ry1))
                now_t = time.time()
                with _readable_buffer_lock:
                    _readable_buffer.append((now_t, score, frame.copy(), box.copy()))
                    cutoff = now_t - READABLE_BUFFER_MAX_AGE_S
                    while _readable_buffer and _readable_buffer[0][0] < cutoff:
                        _readable_buffer.pop(0)
                    if len(_readable_buffer) > READABLE_BUFFER_MAX_SIZE:
                        del _readable_buffer[0]

        _check_danger(detections)
        if _danger_active.is_set():
            _last_danger_active_time = time.time()

# ═══════════════════════════════════════════════════════════════════
# THREAD 3 — OCR (spawned on demand, short-lived)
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
        if not ar and not en:
            # All text failed language detection — speak as English anyway
            _tts_queue.put((2, " ".join(texts), ENGLISH_TTS_MODEL))
    else:
        print("  (no text extracted)")
        _tts_queue.put((2, "Could not read the text.", ENGLISH_TTS_MODEL))
        with _state_lock:
            _state = State.SCANNING
    print("─" * 45 + "\n")

# ═══════════════════════════════════════════════════════════════════
# OPEN CAMERA
# ═══════════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("[ERROR] Cannot open camera.")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

print("=" * 58)
print(f"  Camera : index {CAMERA_INDEX}  ({CAM_W}x{CAM_H})")
print(f"  Mode   : Distance only")
print(f"  Night vision: {'FORCED ON' if NIGHT_VISION_FORCE else 'auto (Egypt 19:00-06:00)'}")
print(f"  Night now   : {'ON' if night_vision_enabled() else 'OFF'}")
print(f"  Wake word   : {'hey_jarvis — say it to activate' if _oww_model else 'NOT AVAILABLE (openwakeword missing)'}")
print(f"  ASR model   : {'OK' if _asr_model else 'NOT LOADED'}")
print(f"  Gemini key  : {'set' if GEMINI_API_KEY else 'NOT SET'}")
print(f"  Maps key    : {'set' if MAPS_API_KEY else 'NOT SET'}")
print("  Keyboard fallback: R=read  D=describe  N=navigate  X=stop  Q=quit")
print("=" * 58 + "\n")

# ═══════════════════════════════════════════════════════════════════
# START BACKGROUND THREADS
# ═══════════════════════════════════════════════════════════════════

_pregenerate_danger_audio()

threading.Thread(target=_yolo_thread_fn,     daemon=True, name="YOLO").start()
threading.Thread(target=_tts_worker,         daemon=True, name="TTS").start()
threading.Thread(target=_wake_word_thread_fn, daemon=True, name="WakeWord").start()

# ═══════════════════════════════════════════════════════════════════
# MAIN LOOP — Camera capture + display + key handling
# ═══════════════════════════════════════════════════════════════════

_screen_w = ctypes.windll.user32.GetSystemMetrics(0)
_screen_h = ctypes.windll.user32.GetSystemMetrics(1)

_WIN = "Assistive Navigation  |  say 'hey jarvis'  |  R D N X Q"
cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)
cv2.moveWindow(_WIN, 0, 0)
cv2.resizeWindow(_WIN, _screen_w, _screen_h)

hires_frame = None

while True:
    ret, frame = cap.read()
    if ret:
        hires_frame = frame
        with _latest_frame_lock:
            _latest_frame = hires_frame

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if hires_frame is None:
        continue

    # ── R: trigger OCR using best-scored buffered frame ──────────
    if key in (ord('r'), ord('R')):
        with _state_lock:
            current_state = _state

        if current_state == State.READING:
            print("[INFO] Already reading — wait for it to finish.")
        elif current_state == State.SCANNING:
            with _readable_buffer_lock:
                now_t = time.time()
                valid = [(ts, sc, fr, bx) for ts, sc, fr, bx in _readable_buffer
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

    # ── D: Gemini scene description ───────────────────────────────
    if key in (ord('d'), ord('D')):
        _trigger_scene()

    # ── N: voice navigation ───────────────────────────────────────
    if key in (ord('n'), ord('N')):
        _trigger_navigation()

    # ── X: stop active navigation ─────────────────────────────────
    if key in (ord('x'), ord('X')):
        if _voice_busy.is_set():
            print("[NAV] Stop requested.")
            _nav_stop.set()
        else:
            print("[NAV] No active navigation.")

    # ── Build display frame ───────────────────────────────────────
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

    # ── HUD ───────────────────────────────────────────────────────
    with _state_lock:
        state_now = _state

    with _readable_buffer_lock:
        buf_count = len(_readable_buffer)

    nv_tag     = " [NIGHT]" if night_vision_enabled() else ""
    voice_st   = _voice_status   # written by voice threads; no lock needed for HUD

    if voice_st:
        status, color = f"{voice_st}{nv_tag}", (0, 140, 255)
    elif state_now == State.READING:
        status, color = f"Reading...{nv_tag}", (0, 200, 255)
    elif not _tts_queue.empty():
        status, color = f"Speaking...{nv_tag}", (0, 200, 255)
    elif buf_count > 0:
        status, color = f"Text buffered ({buf_count}) — press R{nv_tag}", (0, 220, 0)
    elif r_box is not None:
        status, color = f"Text found — press R{nv_tag}", (0, 220, 0)
    else:
        status, color = f"Scanning...{nv_tag}", (100,100,100) if not night_vision_enabled() else (200,100,0)

    cv2.rectangle(display, (0,0), (display.shape[1], 26), (0,0,0), -1)
    cv2.putText(display, status, (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    cv2.imshow(_WIN, display)

# ═══════════════════════════════════════════════════════════════════
# CLEANUP
# ═══════════════════════════════════════════════════════════════════

_running = False
sd.stop()
cap.release()
cv2.destroyAllWindows()
print("Done.")
