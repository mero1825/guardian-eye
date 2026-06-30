# Assistive Navigation System — Full Technical Documentation

**Project:** AI-Powered Assistive Navigation for Visually Impaired People  
**Target Hardware:** Raspberry Pi 5 + Sony IMX500 AI Camera  
**Primary File:** `main.py`  

---

## 1. System Purpose

This system is a wearable assistive device for visually impaired people. It uses a camera worn by the user to continuously analyze their surroundings and communicate information through spoken audio (text-to-speech). The user can also speak commands to trigger specific features. All processing is designed to run offline on a Raspberry Pi 5, with optional cloud API calls for scene description and navigation.

The system operates entirely through audio output — the user wears an earpiece and hears all information spoken to them. There is no screen interaction required. The keyboard shortcuts shown in the code are for development/testing only.

---

## 2. Hardware Target

| Component | Specification |
|-----------|---------------|
| Main board | Raspberry Pi 5 |
| Camera | Sony IMX500 AI Camera |
| Microphone | USB microphone or headset mic |
| Speaker/Earpiece | 3.5 mm audio output |
| GPS (planned) | USB GPS module via `/dev/ttyUSB0` |

**IMX500 NPU Note:** On the Raspberry Pi, the Sony IMX500 camera contains its own Neural Processing Unit (NPU). YOLO object detection runs directly on the camera chip, not on the Pi CPU. This reduces latency and CPU load significantly. On a laptop (development), YOLO runs on the GPU or CPU instead, but the threading architecture is identical.

---

## 3. AI Models Used

| Model | Purpose | Where It Runs |
|-------|---------|---------------|
| YOLOv8n (merged_v2.pt) | Object detection + tracking | Local (GPU/CPU or IMX500 NPU) |
| Zero-DCE++ (Epoch99.pth) | Night vision / low-light enhancement | Local (GPU/CPU) |
| EasyOCR (en + ar) | Text recognition — English + Arabic | Local (GPU/CPU) |
| faster-whisper (fine-tuned) | Speech-to-text / voice command recognition | Local (CPU, int8) |
| openwakeword | Wake word detection ("hey jarvis") | Local (CPU, ONNX) |
| Piper TTS | Text-to-speech — English + Arabic | Local (CPU) |
| Google Gemini 2.0 Flash | Scene description from camera frame | Cloud API |
| Google Maps API | Walking directions to destination | Cloud API |

### 3.1 YOLO Model — Custom Dual-Head Architecture

The YOLO model (`merged_v2.pt`) is a custom-built YOLOv8n with **84 output classes**:

- **Classes 0–79:** Standard COCO dataset objects (person, car, bicycle, bus, truck, chair, etc.)
- **Classes 80–83:** Four custom-trained classes added specifically for this project:

| Class ID | Name | Purpose |
|----------|------|---------|
| 80 | door | Detect doorways for navigation |
| 81 | downstairs | Danger — descending stairs |
| 82 | readable_text | Text the user may want read aloud |
| 83 | upstairs | Danger — ascending stairs |

**Dual confidence threshold:** Custom classes (80–83) use a low detection threshold of 0.25 because the training dataset for these classes is smaller. Standard COCO classes (0–79) use a higher threshold of 0.55 to reduce false positives on common objects. This is implemented as a post-prediction filter:

```
YOLO_CONF      = 0.25   ← global inference threshold (catches everything)
YOLO_CONF_COCO = 0.55   ← applied post-predict to classes 0–79 only
```

### 3.2 EasyOCR — English + Arabic

A single EasyOCR reader handles both languages on each text crop:

- `ocr_reader = easyocr.Reader(['en', 'ar'])` — one detector + recognizer covering Latin and Arabic script
- Uses the GPU when available (`torch.cuda.is_available()`), otherwise CPU
- Detected strings below `MIN_CONFIDENCE` (0.3) are discarded; Arabic results are RTL-reshaped before TTS

EasyOCR replaced PaddleOCR because Paddle has no prebuilt ARM64 wheel for the Raspberry Pi, whereas EasyOCR runs on the same PyTorch stack already used by YOLO and Zero-DCE++.

### 3.3 faster-whisper — Fine-Tuned ASR

The Automatic Speech Recognition model is a fine-tuned version of OpenAI Whisper, optimized for Egyptian Arabic and English. It runs in int8 compute mode on CPU. It is used only after the wake word fires — not for continuous listening.

### 3.4 Piper TTS — Offline Speech Synthesis

All spoken output is generated locally using Piper, a fast neural TTS engine. Two voice models are used:

- `en_US-amy-medium.onnx` — English female voice
- `ar_JO-kareem-medium.onnx` — Arabic male voice

Language is auto-detected from the content being spoken and the appropriate model is selected automatically.

---

## 4. Thread Architecture

The system runs **six concurrent threads** plus the main thread. Each has a specific responsibility and they communicate through shared memory with thread-safe locks.

```
┌─────────────────────────────────────────────────────────────────┐
│  MAIN THREAD — Camera Capture + Display + Keyboard Input        │
│  • Reads frames from camera → pushes to _latest_frame buffer   │
│  • Scales frame to 640×640 for YOLO                            │
│  • R key → triggers OCR   D key → triggers scene description  │
│  • N key → triggers navigation   X key → stops navigation      │
│  • Draws bounding boxes and HUD overlay on display             │
└──────────────────────────┬──────────────────────────────────────┘
                           │ frame every ~33 ms
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  THREAD 1 — YOLO Detection  (always running, no sleep)          │
│  • Reads latest frame → runs YOLO track (ByteTrack)            │
│  • Estimates distance per object (pinhole camera model)         │
│  • Updates _readable_box + _readable_buffer (text frames)      │
│  • Calls _check_danger() → fires _trigger_danger() if needed   │
└──────────────────────────┬──────────────────────────────────────┘
                           │ P1 danger event
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  PRIORITY TTS QUEUE  (_tts_queue — PriorityQueue)               │
│  P1 = DANGER  → interrupts everything, plays at 1.4× speed    │
│  P2 = OCR / voice feedback → plays after danger clears         │
│  P3 = Scene description / navigation steps → lowest priority   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────────────┐
│  THREAD 2 — TTS Worker  (always running)                        │
│  • Blocks on _tts_queue.get()                                  │
│  • Calls Piper TTS → generates WAV → plays via sounddevice     │
│  • P1: sd.stop() first (interrupt current audio), then play    │
│  • Resets system state to SCANNING when queue empties          │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  THREAD 3 — OCR  (spawned on demand, short-lived)               │
│  • Crops the best buffered text frame to the YOLO bounding box │
│  • Optionally enhances crop with Zero-DCE++ (if night vision)  │
│  • Runs EasyOCR (English + Arabic) on the crop                 │
│  • Word completer fixes partial OCR words                      │
│  • Speaks result via P2 TTS (English or Arabic model)          │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  THREAD 4 — Wake-Word Listener  (always running)                │
│  • sd.InputStream streams mic at 16 kHz, 80 ms chunks          │
│  • Each chunk → openwakeword model → confidence score           │
│  • DUAL role:                                                   │
│    (A) Wake word "hey jarvis" → beep → record 6 s → ASR       │
│        → intent parser → dispatch scene / navigate / read      │
│    (B) Energy VAD — when text visible in buffer:               │
│        sustained speech ≥ 320 ms → trigger OCR (no wake word) │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  THREAD 5 — Scene Description  (spawned on demand, short-lived) │
│  • JPEG-encodes current camera frame                           │
│  • Sends frame + prompt to Google Gemini API                   │
│  • Speaks Gemini's description via P3 TTS                      │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  THREAD 6 — Navigation  (spawned on demand, long-lived)         │
│  • Calls Google Maps Places API to resolve destination          │
│  • Loops up to NAV_MAX_STEPS times:                            │
│      Get walking directions → speak step → wait for TTS →     │
│      Simulate position update → check arrival → sleep          │
│  • _nav_stop event (X key) exits the loop early               │
└─────────────────────────────────────────────────────────────────┘
```

### 4.1 Shared State and Locks

All data shared between threads is protected by threading locks to prevent race conditions:

| Shared Variable | Lock | Purpose |
|-----------------|------|---------|
| `_latest_frame` | `_latest_frame_lock` | Current camera frame for scene description |
| `_last_detections` | `_detections_lock` | YOLO detection results for display |
| `_readable_box` | `_detections_lock` | Bounding box of detected text |
| `_hires_snapshot` | `_detections_lock` | Full-resolution frame at detection time |
| `_readable_buffer` | `_readable_buffer_lock` | Rolling buffer of text frames |
| `_state` | `_state_lock` | System state (SCANNING / READING) |
| `_class_last_spoke` | `_class_last_spoke_lock` | Per-class danger alert timestamps |
| `_latest_danger_*` | `_latest_danger_lock` | Most recent danger event data |

---

## 5. State Machine

The system has two states:

```
SCANNING ──(text detected + user speaks)──────► READING
SCANNING ──(text detected + R key pressed)────► READING
READING  ──(TTS queue empties)────────────────► SCANNING
READING  ──(danger detected)──────────────────► SCANNING  (OCR result discarded)
```

**SCANNING:** Default state. YOLO runs, danger detection runs, wake word listens.  
**READING:** OCR is in progress or TTS is speaking the OCR result. System waits for completion.

---

## 6. Feature 1 — Danger Detection (Always Active)

### How It Works

Every YOLO frame, each detected object is evaluated against two distance zones using the pinhole camera model:

**Distance formula:**
```
distance (metres) = (real_height_m × focal_length_px) / bounding_box_height_px
```

Where `focal_length_px = 654` (calibrated for the IMX500 camera).

**Two alert zones:**

**Inner Zone** — Object is very close and physically dangerous:
- Triggers for all `DANGER_CLASSES`: person, bicycle, car, motorcycle, bus, truck, downstairs, upstairs
- Fires once per zone entry per tracked object ID (ByteTrack ID)
- Silent while the object remains inside — fires again only when it leaves and re-enters
- Per-class cooldown: `CLASS_INNER_COOLDOWN_S`

**Outer Zone** — Early warning for approaching vehicles:
- Only triggers for `OUTER_ZONE_CLASSES`: car, motorcycle, bus, truck (not pedestrians — too common in Egypt)
- Additional filter: object must be in the center or bottom-center cell of a 3×3 grid overlaid on the frame (i.e., directly ahead of the user)
- Per-class cooldown: `CLASS_OUTER_COOLDOWN_S`

### Alert Behavior

When danger fires:
1. `_trigger_danger()` is called
2. System state forced to `SCANNING` (cancels any ongoing OCR)
3. Any current TTS audio is interrupted (`sd.stop()`)
4. TTS queue is drained (clears pending P2/P3 messages)
5. P1 danger message plays at `DANGER_TTS_SPEED = 1.4×` normal speed
6. Common danger phrases (car, person, bus, truck, stairs) are pre-generated at startup and cached in memory for instant playback

### Tunable Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `DANGER_CLASSES` | {0,1,2,3,5,7,81,83} | Which YOLO classes trigger danger |
| `OUTER_ZONE_CLASSES` | {2,3,5,7} | Which classes get outer-zone alerts |
| `DANGER_DIST_M` | per-class dict | Outer zone trigger distance (metres) |
| `DANGER_INNER_DIST_M` | per-class dict | Inner zone trigger distance (metres) |
| `CLASS_OUTER_COOLDOWN_S` | per-class dict | Seconds between outer alerts per class |
| `CLASS_INNER_COOLDOWN_S` | per-class dict | Seconds between inner alerts per class |
| `FOCAL_LENGTH_PX` | 654 | Camera focal length for distance formula |
| `REAL_HEIGHTS_M` | per-class dict | Real-world object height used in formula |
| `DANGER_TTS_SPEED` | 1.4 | Playback speed multiplier for danger alerts |

---

## 7. Feature 2 — Night Vision / Low-Light Enhancement (Auto)

### How It Works

The system automatically detects whether it is night-time in Egypt (19:00–06:00 Cairo time, UTC+2). When night vision is active, every camera frame is passed through the **Zero-DCE++** deep learning model before being sent to YOLO or OCR.

Zero-DCE++ is a lightweight enhancement network that adjusts pixel brightness curves to make dark images visually clear without overexposing bright areas. It uses no paired training data — it learns enhancement from unpaired dark images.

**Enhancement pipeline:**
```
Raw dark frame (BGR)
  → convert to RGB float32
  → crop to multiple of ZDCE_SCALE (12)
  → pass through Zero-DCE++ network
  → clip and convert back to BGR uint8
  → resize to original dimensions if needed
  → use this enhanced frame for YOLO + OCR
```

### Night Vision Control

`NIGHT_VISION_FORCE = True` forces night vision on at all times (current setting for testing).  
Set to `False` to switch to automatic (Egypt 19:00–06:00 only).

### Tunable Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `NIGHT_VISION_FORCE` | True | Force night vision always on |
| `ZDCE_SCALE` | 12 | Spatial scale factor for Zero-DCE++ network |
| `ZDCE_WEIGHTS` | path | Path to `Epoch99.pth` checkpoint |

---

## 8. Feature 3 — OCR: Reading Visible Text

### Complete Flow

```
YOLO detects readable_text (class 82) in a frame
  → compute bounding box centre (cx, cy)
  → spatial gate: is cx/cy in the centre or bottom-centre cell of the 3×3 grid?
      NO  → discard (peripheral text, user is not facing it)
      YES → compute score = confidence × bounding_box_area
          → store (timestamp, score, full_res_frame, box) in _readable_buffer
          → announce "Readable text found." once per TEXT_ALERT_COOLDOWN_S

User speaks (any words, ≥ 320 ms loud audio) while text is in buffer
  → Wake-word thread energy VAD detects sustained speech
  → 350 ms grace window: wait to see if "hey jarvis" fires instead
  → If no wake word: OCR dispatched

OCR Thread (_ocr_thread_fn):
  → pick best buffered frame (highest confidence × area score)
  → crop_highres(): scale YOLO bounding box to full camera resolution
  → add CROP_PADDING pixels of padding around the text box
  → optionally enhance crop with Zero-DCE++ if night vision active
  → ocr_en.ocr() → extract English words + confidence scores
  → ocr_ar.ocr() → extract Arabic words (filter non-Arabic results)
  → WordCompleter: fix incomplete/partial words using dictionary
  → fix Arabic RTL: reverse word order for correct right-to-left reading
  → speak English text with English TTS model
  → speak Arabic text with Arabic TTS model
  → if no text found → speak "Could not read the text."
```

### Rolling Text Buffer

The `_readable_buffer` stores up to `READABLE_BUFFER_MAX_SIZE = 20` frames. Each entry expires after `READABLE_BUFFER_MAX_AGE_S = 18.0` seconds. This buffer solves two problems:

1. **YOLO flickering:** YOLO may miss the text class on individual frames — the buffer keeps the frame valid for 18 seconds even if detection is intermittent
2. **Best-frame selection:** OCR runs on the frame with the highest `confidence × area` score, not simply the most recent frame — this gives the clearest, closest view of the text

**Spatial gate:** Only text whose bounding box centre falls in the centre or bottom-centre cell of the 3×3 grid is added to the buffer. Text detected at the left, right, or top edges is discarded — the user is assumed to be looking forward, so peripheral text is not relevant.

**Buffer pruning:** Pruning runs every 80 ms (each mic chunk) in the wake-word thread, not only when a new detection arrives. This ensures entries correctly expire after `READABLE_BUFFER_MAX_AGE_S` even when YOLO has stopped detecting the sign (e.g. user walked away).

### Energy VAD — How Voice Triggering Works

The wake-word thread continuously processes 80 ms audio chunks (1280 samples at 16 kHz). For each chunk, it computes the RMS (root mean square) energy level:

```
rms = sqrt(mean(chunk² ))
```

If `rms ≥ _ENERGY_THRESH (0.008)` for at least `_SPEECH_MIN_CHUNKS (4)` consecutive chunks (≥ 320 ms), sustained speech is detected. When the speech ends (energy drops below threshold), a 350 ms grace window starts. If the wake word does not fire during that window, OCR is dispatched.

This approach requires no ASR — any sustained speech while text is visible triggers OCR, because the context (text on screen) already implies the user's intent.

### OWW Grace Window (Anti-Collision)

When the user says "hey jarvis" while text is in the buffer:

1. The user's voice is loud → energy VAD counts speech chunks
2. "Hey jarvis" ends → energy drops → OCR would normally fire here
3. But: the 350 ms grace window delays OCR dispatch
4. During those 350 ms, the openwakeword model accumulates audio and fires
5. Wake word fires → `ocr_pending = False` → OCR is cancelled
6. Command recording begins instead

Without this grace window, OCR would fire on the "hey jarvis" audio and say "Reading." before the wake word handler could take control.

### Tunable Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `READABLE_CLASS` | 82 | YOLO class ID for readable text |
| `YOLO_CONF` | 0.25 | Global YOLO threshold (keep low for custom classes) |
| `YOLO_CONF_COCO` | 0.55 | Post-filter for COCO classes 0–79 |
| `READABLE_BUFFER_MAX_AGE_S` | 18.0 | Seconds before a buffered frame expires |
| `READABLE_BUFFER_MAX_SIZE` | 20 | Max frames kept in rolling buffer |
| `CROP_PADDING` | 10 | Extra pixels around text box when cropping |
| `TEXT_ALERT_COOLDOWN_S` | 10.0 | Minimum seconds between "Readable text found" announcements |
| `TEXT_AFTER_DANGER_DELAY_S` | 3.0 | Seconds after danger before text alerts resume |
| `MIN_CONFIDENCE` | 0.1 | Minimum OCR word confidence to accept |
| `_ENERGY_THRESH` | 0.008 | Mic RMS threshold to count as speech |
| `_SPEECH_MIN_CHUNKS` | 4 | Consecutive loud chunks needed (~320 ms) |
| `_OCR_COOLDOWN_S` | 4.0 | Seconds before another voice-triggered OCR |
| `_OWW_GRACE_S` | 0.35 | Grace window (seconds) before OCR dispatches |

---

## 9. Feature 4 — Wake Word + Voice Commands

### Wake Word Detection

The system uses **openwakeword** with the pre-trained `hey_jarvis` model. The model runs on every 80 ms audio chunk and returns a confidence score between 0 and 1. When the score exceeds `WAKE_THRESHOLD = 0.3`, the wake word is considered detected.

On detection:
1. A short beep tone plays (1040 Hz, 120 ms) to acknowledge
2. Any current TTS audio is interrupted (`sd.stop()`)
3. The TTS queue is drained (clears pending messages)
4. System state resets to SCANNING
5. Microphone queue is flushed (discards audio from before the wake word)
6. `_record_from_mic_queue(6 seconds)` collects 6 seconds of audio
7. faster-whisper ASR transcribes the audio to text
8. Intent parser routes the command

### Intent Parsing — Two-Stage

Intent parsing uses a **keyword-first, Gemini-fallback** approach:

**Stage 1 — Keyword parser** (zero API cost, always runs first):

```
Read keywords:    "read", "scan", "اقرا", "اقرأ", "اقرى", "اقري", "قراءة"
Scene keywords:   "describe", "what do you see", "look around", "اوصف", "ماذا ترى",
                  "شايف ايه", "في ايه قدامي", ...
Navigate English: "go to", "take me to", "navigate to", "i want to go to", ...
Navigate Arabic:  "وديني", "ودّيني", "خذني الى", "خذني إلى",
                  "عايز اروح", "عاوز اروح",
                  "عايزة اروح", "عاوزة اروح",   ← feminine forms
                  "عايزة روح", "عاوزة روح",
                  "عايز روح", "عاوز روح",
                  "روح", "روحي", "قودني", "هات",
                  "ملاحة الى", "وصلني", "طريق الى", ...
```

The parser detects language from the ratio of Arabic characters to total characters. If more than 20% of characters are Arabic, the command is treated as Arabic.

For navigation keywords, the text after the keyword is extracted as the destination:
- "take me to the pharmacy" → destination = "the pharmacy"
- "وديني المستشفى" → destination = "المستشفى"

**Stage 2 — Gemini fallback** (only if keywords return no match):

The transcribed text is sent to Gemini 2.0 Flash (text-only, no image) with a structured prompt. Gemini returns JSON:
```json
{"action": "scene" | "navigate" | "read" | "unknown", "destination": "...", "language": "ar" | "en"}
```

Gemini handles unusual phrasing that keywords cannot catch (e.g., "I need directions", "ممكن توصلني").

### Command Dispatch

| Intent | Action |
|--------|--------|
| `read` | Pick best buffered frame → run OCR thread |
| `scene` | Grab current frame → run scene thread (Gemini) |
| `navigate` | Confirm destination with user → run navigation thread |
| `unknown` / None | Speak "I didn't understand" message |

### Navigation Confirmation

Before starting navigation, the system confirms the destination was understood correctly:

1. Speaks: "Did you say [destination]? Say yes to confirm or no to cancel."
2. Records 3 seconds of audio
3. Transcribes response (without VAD filter — "yes"/"no" are too short)
4. Checks against yes/no keyword lists in English and Arabic
5. If confirmed → starts navigation thread
6. If cancelled or unclear → speaks cancellation message

This step ensures the ASR captured the correct location name before making Maps API calls.

### Tunable Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `WAKE_WORD` | "hey_jarvis" | Wake word model name |
| `WAKE_THRESHOLD` | 0.3 | Confidence score to fire (0–1) |
| `CMD_RECORD_S` | 6 | Seconds recorded after wake word |
| `MIC_RATE` | 16000 | Microphone sample rate (Hz) |
| `MIC_CHUNK` | 1280 | Samples per audio chunk (80 ms) |
| `GEMINI_MODEL` | "gemini-2.0-flash" | Gemini model for intent fallback |

---

## 10. Feature 5 — Scene Description (Gemini AI)

### How It Works

```
Wake word fires → user says "describe" / "what do you see" / "اوصف" / etc.
  → Intent parser returns ("scene", "en") or ("scene", "ar")
  → Grab current camera frame (_latest_frame)
  → Thread 5 (_scene_thread_fn):
      Select prompt based on language:
        English: "Describe this camera frame in 2-3 sentences for a visually
                  impaired person. Mention obstacles, objects, and the spatial
                  layout clearly."
        Arabic:  "صف هذا المشهد في 2-3 جمل لشخص كفيف. اذكر العوائق والأشياء
                  والتخطيط المكاني بوضوح."
      JPEG-encode frame → base64 encode
      Send [prompt + image] to Gemini API
      Receive description text
      Speak via P3 TTS (English or Arabic model)
```

The scene thread keeps `_voice_busy` set until the description finishes playing, preventing the user from accidentally triggering another command while the description is being spoken.

### Tunable Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `GEMINI_API_KEY` | env var | Google AI Studio API key |
| `GEMINI_MODEL` | "gemini-2.0-flash" | Gemini model name |
| `SCENE_PROMPT_EN` | string | English scene description prompt |
| `SCENE_PROMPT_AR` | string | Arabic scene description prompt |

---

## 11. Feature 6 — Navigation (Google Maps)

### How It Works

```
Wake word fires → user says destination ("take me to the pharmacy" / "وديني الصيدلية")
  → Navigation confirmation (yes/no)
  → Thread 6 (_nav_thread_fn):

      Google Maps Places API:
        query = destination text
        location = (ORIGIN_LAT, ORIGIN_LON)  ← current position
        → returns list of matching places
        → use first result (place_id, place_name, coordinates)

      Speak: "Starting navigation to [place_name]."

      Loop up to NAV_MAX_STEPS times:
        Google Maps Directions API:
          origin = current simulated position
          destination = place_id
          mode = "walking"
          language = "ar" or "en"
        → get first step instruction (strip HTML tags)
        → speak: "Step N: [instruction]. Remaining: [distance], about [time]."
        → _tts_queue.join() ← wait for step to finish speaking
        → check distance to destination (≤ 20 m → "You have arrived")
        → simulate moving 30% closer each step
        → sleep NAV_STEP_DELAY_S seconds

      X key → _nav_stop event → "Navigation stopped."
```

### Current Limitation — Fixed Origin

Navigation always starts from `ORIGIN_LAT = 30.0444, ORIGIN_LON = 31.2357` (Cairo city centre). A GPS module (USB NMEA device) would replace this with live coordinates on the Raspberry Pi.

### Tunable Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `MAPS_API_KEY` | env var | Google Maps API key |
| `ORIGIN_LAT` | 30.0444 | Starting latitude (Cairo default) |
| `ORIGIN_LON` | 31.2357 | Starting longitude (Cairo default) |
| `NAV_MAX_STEPS` | 10 | Maximum navigation steps before stopping |
| `NAV_STEP_DELAY_S` | 2.0 | Seconds between navigation updates |

---

## 12. TTS Priority Queue — How Audio Is Managed

All audio output goes through a single `PriorityQueue`. This ensures only one thing is spoken at a time and that urgent messages always interrupt lower-priority ones.

| Priority | Source | Behavior |
|----------|--------|----------|
| **P1 — Danger** | `_check_danger()` | Interrupts current audio (`sd.stop()`), drains queue, plays at 1.4× speed |
| **P2 — OCR / Feedback** | OCR results, voice responses | Plays when P1 is not active |
| **P3 — Scene / Navigation** | Gemini description, Maps steps | Plays last, can be pre-empted by P1 or P2 |

The TTS worker thread (Thread 2) processes one item at a time:
1. Calls Piper TTS to generate WAV audio
2. Plays the audio via `sounddevice`
3. `sd.wait()` blocks until playback completes
4. If a P1 danger fires during `sd.wait()`, `sd.stop()` is called from the YOLO thread, which unblocks `sd.wait()` immediately
5. The P1 item is then processed next

### Audio Cache for Danger Alerts

Common danger phrases are pre-generated at startup and stored in memory (`_danger_audio_cache`):
- "Car", "Car Danger"
- "Person", "Person Danger"
- "Bus", "Bus Danger"
- "Truck", "Truck Danger"
- "Motorcycle", "Motorcycle Danger"
- "Watch out, downstairs ahead"
- "Watch out, upstairs ahead"

Pre-caching eliminates the Piper TTS generation delay (~200–400 ms) for the most critical alerts.

---

## 13. Data Flow — Complete Picture

```
Camera Frame
     │
     ▼
[Zero-DCE++ if night] ──► Enhanced Frame
                                │
              ┌─────────────────┼──────────────────┐
              ▼                 ▼                  ▼
         YOLO Track        _latest_frame      _readable_buffer
              │            (for Gemini)       (rolling OCR frames)
              │                 │                  │
    ┌─────────┴──────┐          │                  │
    ▼                ▼          │                  │
 Danger         readable_text   │                  │
 detected       detected        │                  │
    │                │          │                  │
    ▼                ▼          │                  │
 P1 TTS       update buffer     │                  │
 alert        + announce         │                  │
                                │                  │
                         Mic Audio Stream          │
                                │                  │
                   ┌────────────┼──────────────┐   │
                   ▼            ▼              │   │
              openwakeword   Energy VAD        │   │
                   │              │            │   │
                   ▼              ▼            │   │
             "hey jarvis"    speech ≥320ms     │   │
                   │         + text visible    │   │
                   │              │            │   │
                   ▼              ▼            │   │
             [drain queue]  350ms grace window │   │
             [record 6s]         │             │   │
                   │         OWW fires? ───────┘   │
                   ▼         No → dispatch OCR ────┘
              faster-whisper            │
                   │                    ▼
                   ▼              OCR Thread
              Intent Parser       crop → enhance
                   │              → EasyOCR
              ┌────┴────┐         →  (en + ar)
              ▼    ▼    ▼         → WordCompleter
           read scene navigate    → P2 TTS
              │    │    │
              │    │    ▼
              │    │  confirm?
              │    │    │
              │    │    ▼
              │    │  Maps API
              │    │    │
              ▼    ▼    ▼
           P2 TTS  P3 TTS  P3 TTS
           (OCR)  (Gemini) (steps)
                   │
              TTS Worker
                   │
              Piper TTS
                   │
              Audio Output
```

---

## 14. Bilingual Support

The system is fully bilingual in **English and Arabic** throughout every feature:

| Component | Bilingual Handling |
|-----------|-------------------|
| Wake word commands | Same wake word for both languages |
| Intent parsing | Language detected from Arabic character ratio (>20% → Arabic) |
| OCR | English and Arabic models run in parallel on each crop |
| TTS | `en_US-amy-medium.onnx` or `ar_JO-kareem-medium.onnx` selected per output |
| Scene description | Separate English and Arabic Gemini prompts |
| Navigation | Google Maps API language parameter set to "ar" or "en" |
| Navigation confirmation | Yes/no keyword lists in both languages |
| Error messages | All system messages have English and Arabic versions |

---

## 15. File and Folder Structure

```
d:\graduation project\
├── clean_integration\
│   ├── main.py                    ← Primary system file (this codebase)
│   └── DOCUMENTATION.md           ← This document
│
├── merged_v2.pt                   ← Custom dual-head YOLOv8n (84 classes)
│
├── Zero-DCE_extension\
│   └── Zero-DCE++\
│       ├── model.py               ← Zero-DCE++ network definition
│       └── snapshots_Zero_DCE++\
│           └── Epoch99.pth        ← Trained weights
│
├── piper-bin\piper\
│   ├── piper.exe                  ← Piper TTS executable
│   └── espeak-ng-data\            ← Phoneme data for Piper
│
├── piper-voices\
│   ├── en_US-amy-medium.onnx      ← English TTS model
│   └── ar_JO-kareem-medium.onnx   ← Arabic TTS model
│
├── OCR_update\
│   ├── word_completer.py          ← Dictionary-based word completion
│   └── OCR_model\quantized_models\
│       ├── en_det_int8\           ← English text detector (quantized)
│       ├── en_rec_int8\           ← English text recognizer (quantized)
│       └── ar_rec_int8\           ← Arabic text recognizer (quantized)
│
└── faster-whisper-model\          ← Fine-tuned Whisper ASR model
    ├── config.json
    ├── model.bin
    └── tokenizer.json
```

---

## 16. Configuration — All Settings at a Glance

```python
# Camera
CAMERA_INDEX = 0          # Camera device index
CAM_W        = 1080       # Capture width
CAM_H        = 1920       # Capture height

# YOLO
YOLO_SIZE      = 640      # Inference resolution
YOLO_CONF      = 0.25     # Global detection threshold (low for custom classes)
YOLO_CONF_COCO = 0.55     # Post-filter for COCO classes 0–79
YOLO_IOU       = 0.70     # NMS IoU threshold
FOCAL_LENGTH_PX = 654     # Calibrated focal length for distance estimation

# Night Vision
NIGHT_VISION_FORCE = True # True = always on; False = auto by Egypt time
ZDCE_SCALE = 12           # Zero-DCE++ spatial scale

# OCR
READABLE_CLASS         = 82    # YOLO class for readable text
READABLE_BUFFER_MAX_AGE_S = 18.0  # Frame expiry in seconds
READABLE_BUFFER_MAX_SIZE  = 20    # Max buffered frames
CROP_PADDING           = 10    # Padding pixels around text box
MIN_CONFIDENCE         = 0.1   # Minimum OCR word confidence
TEXT_ALERT_COOLDOWN_S  = 10.0  # Seconds between "text found" announcements
TEXT_AFTER_DANGER_DELAY_S = 3.0  # Delay after danger before text alerts

# Voice / Wake Word
WAKE_WORD      = "hey_jarvis"  # Wake word model name
WAKE_THRESHOLD = 0.3           # Wake word fire threshold
MIC_RATE       = 16000         # Mic sample rate (Hz)
MIC_CHUNK      = 1280          # Samples per chunk (80 ms)
CMD_RECORD_S   = 6             # Seconds recorded after wake word

# Energy VAD (OCR trigger)
_ENERGY_THRESH     = 0.008    # RMS level to count as speech
_SPEECH_MIN_CHUNKS = 4        # Consecutive loud chunks for valid speech (~320 ms)
_OCR_COOLDOWN_S    = 4.0     # Seconds before next OCR trigger
_OWW_GRACE_S       = 0.35    # Seconds to wait before dispatching OCR

# Danger
DANGER_TTS_SPEED = 1.4        # Playback speed for danger alerts

# Navigation
NAV_MAX_STEPS    = 10         # Max navigation update cycles
NAV_STEP_DELAY_S = 2.0        # Seconds between navigation steps
ORIGIN_LAT       = 30.0444    # Starting latitude (Cairo default)
ORIGIN_LON       = 31.2357    # Starting longitude (Cairo default)
GEMINI_MODEL     = "gemini-2.0-flash"  # Gemini model for scene + intent
```

---

## 17. API Keys and Environment Variables

```bat
set GEMINI_API_KEY=your_google_ai_studio_key
set MAPS_API_KEY=your_google_maps_platform_key
set ORIGIN_LAT=30.0444
set ORIGIN_LON=31.2357
set ASR_MODEL_PATH=path\to\faster-whisper-model
```

Optional:
```bat
set WAKE_WORD=hey_jarvis
set WAKE_THRESHOLD=0.3
set GEMINI_MODEL=gemini-2.0-flash
```

---

## 18. Running the System

```bat
cd d:\guardian_eye
guaard_venv\Scripts\activate
python "d:\graduation project\clean_integration\main.py"
```

**Expected startup output:**
```
[YOLO] Loading...
[YOLO] Ready.

[OCR] Loading...
[OCR] Ready.

[WordCompleter] Loading...
[WordCompleter] Ready.

[ASR] Loading fine-tuned Whisper model...
[ASR] Ready.

[WAKE] Loading wake-word model 'hey_jarvis'...
[WAKE] Ready — say 'hey_jarvis' to activate.

[Zero-DCE++] Loading...
[Zero-DCE++] Ready on cuda.

[TTS] Pre-generating danger audio cache...
[TTS] Danger cache ready — 12 phrases.
```

---

## 19. Keyboard Shortcuts (Development / Testing)

| Key | Action |
|-----|--------|
| `R` | Trigger OCR on detected text immediately |
| `D` | Trigger Gemini scene description immediately |
| `N` | Start navigation (records destination by voice) |
| `X` | Stop active navigation |
| `Q` | Quit the application |

---

## 20. Dependency List

| Library | Purpose |
|---------|---------|
| `opencv-python` | Camera capture, frame resize, image encoding |
| `ultralytics` | YOLOv8 model loading and inference |
| `easyocr` | OCR for English and Arabic text |
| `torch` | YOLO, Zero-DCE++ and EasyOCR inference |
| `faster-whisper` | Offline speech recognition |
| `openwakeword` | Wake word detection |
| `sounddevice` | Microphone input and audio playback |
| `numpy` | Audio and image array operations |
| `google-generativeai` | Gemini API for scene description |
| `googlemaps` | Google Maps Places and Directions APIs |
| `piper` (binary) | Neural text-to-speech synthesis |
