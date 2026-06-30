# Guardian Eye — Assistive Navigation System

Real-time navigation assistant for visually impaired people.  
Hardware target: **Raspberry Pi 5 + Sony IMX500 AI Camera**

Detects 84 classes (80 COCO + door / downstairs / readable_text / upstairs),  
estimates distances, speaks warnings via TTS, and reads signs via OCR.

---

## Project Structure

```
guardian_eye/
├── training/                        ← How merged_v2.onnx was built (run once)
│   ├── step1_setup_ultralytics.py
│   ├── step2_train_custom_head.py
│   ├── step3_build_merged_model.py
│   ├── step4_export_onnx.py
│   └── training_notebook_original.ipynb
│
├── architecture/                    ← The custom dual-head design
│   ├── yolov8n-2xhead.yaml          ← Model architecture config
│   ├── conv.py                      ← Patched ultralytics conv.py (ConcatHead)
│   └── concat_head.py               ← Standalone documented ConcatHead class
│
├── models/
│   ├── merged_v2.onnx               ← 84-class YOLO model (ready to use)
│   ├── merged_v2.pt                 ← 84-class YOLO PyTorch weights
│   ├── zero_dce_Epoch99.pth         ← Night vision model
│   └── voices/                      ← Piper TTS voices
│
├── faster-whisper-model/            ← Voice-command ASR — NOT in repo, download separately (see below)
├── zero_dce/model.py                ← Night vision inference code
├── word_completer.py                ← OCR spell correction (EasyOCR post-processing)
├── freq_dict_en.txt                 ← English frequency dictionary for word completion
├── piper/                           ← TTS binary (Windows)
├── main.py                          ← Main application (camera mode)
├── test_video_distance_only.py      ← Legacy test harness (uses PaddleOCR)
└── data.yaml                        ← 84-class names
```

> **OCR:** the app uses **EasyOCR** (English + Arabic), which downloads its own
> detection/recognition models to `~/.EasyOCR` on first run — nothing to commit.

---

## Two Paths

### Path A — Just run the app (models already built)

`merged_v2.onnx` is included.  Skip directly to **[Running the App](#running-the-app)**.

### Path B — Rebuild everything from scratch

Follow the training steps below to reproduce `merged_v2.onnx` from scratch.

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11 | Other 3.x versions may work |
| git | any | Must be on PATH |
| CUDA | 12.x (optional) | GPU speeds up training; CPU works too |
| Windows | 10/11 | Linux works for training; Piper TTS binary is Windows |

---

## Environments Overview

Two separate Python environments are used — **do not mix them**:

| Environment | Created by | Used for |
|---|---|---|
| `train_venv` | `create_train_env.bat` | Training steps 1–4 (needs patched ultralytics) |
| `guaard_venv` | `create_run_env.bat` | Running the app (standard ultralytics, ONNX) |

---

## Training Pipeline (Path B)

### Create the training environment

Double-click **`create_train_env.bat`** (or run it in a terminal).  
It will ask whether you have an NVIDIA GPU, then install everything automatically.

```
create_train_env.bat
```

> **Keep `train_venv` active for all 4 steps below.**
>
> ```
> train_venv\Scripts\activate
> ```

---

### Step 1 — Set up patched ultralytics

```bash
python training/step1_setup_ultralytics.py
```

**What it does:**
- Clones the ultralytics repo at the exact tested commit (`6806f15`)
- Replaces `conv.py` with our patched version that contains `ConcatHead`
- Copies `yolov8n-2xhead.yaml` (dual-head architecture) into the repo
- Installs ultralytics in editable mode (`pip install -e .`)

**Output:** patched ultralytics installed in `train_venv`

---

### Step 2 — Train the custom 4-class head

```bash
python training/step2_train_custom_head.py
```

**What it does:**
- Downloads the custom dataset from Roboflow (door / downstairs / readable_text / upstairs)
- Loads pretrained `yolov8n.pt` (80 COCO classes)
- Freezes layers 0–21 (backbone + neck) — COCO weights are never touched
- Trains only layer 22 (the new custom Detect head) for 100 epochs
- Renames trained weights: layer 22 → layer 23 (its slot in the merged model)
- Saves weights to `training/yolov8n_lp.pth`

**Output:** `training/yolov8n_lp.pth`  
**Time:** ~2 hours on GPU, ~10 hours on CPU

> To use your own dataset instead of Roboflow, set `USE_ROBOFLOW = False`  
> and point `DATASET_YAML` at your `data.yaml` inside the script.

---

### Step 3 — Build the merged dual-head model

```bash
python training/step3_build_merged_model.py
```

**What it does:**
- Creates the dual-head architecture from `yolov8n-2xhead.yaml`
- Loads `yolov8n.pt` → fills backbone + neck + layer 22 (COCO Detect head)
- Loads `yolov8n_lp.pth` → fills layer 23 (custom Detect head)
- Layer 24 is `ConcatHead` — no weights, pure logic
- Saves the complete merged model

**Output:** `models/merged_v2.pt`

---

### Step 4 — Export to ONNX

```bash
python training/step4_export_onnx.py
```

**What it does:**
- Loads `merged_v2.pt`
- Runs `torch.onnx.export` — the fixed `ConcatHead.forward()` produces a traceable
  graph with standard `Concat` + `Slice` ops (no Python control flow in the graph)
- Verifies output shape is `[1, 88, 8400]` — standard single-head format
- Saves to `models/merged_v2.onnx`

**Output:** `models/merged_v2.onnx` (≈15 MB)

> After this step you can **deactivate `train_venv`**.  
> The ONNX file runs without the patched ultralytics.

---

## Running the App

### Step 0 — Download the voice-command model (one-time)

The fine-tuned **faster-whisper** model is ~235 MB (too large for GitHub), so it is
hosted separately. Download it and extract so the folder lives at the repo root:
drive link:https://drive.google.com/drive/folders/1owUhVRSPIEkyRCvos3jSXYfpKxtbyMO-?usp=sharing

```
guardian_eye/
└── faster-whisper-model/
    ├── model.bin
    ├── config.json
    ├── tokenizer.json
    ├── vocabulary.json
    └── preprocessor_config.json
```

**Download:** <!-- TODO: paste your OneDrive/Google-Drive share link here -->
`PASTE_YOUR_SHARE_LINK_HERE`

> Skipping this only disables the **voice-command** feature (wake word + spoken
> navigation). Object detection, distance, OCR and TTS all still work without it.

### Step 1 — Create the runtime environment

First time only:

```
create_run_env.bat
```

Then activate it:

```
guaard_venv\Scripts\activate
```

### (Optional) Cloud features — Gemini scene description & Maps navigation

These two features call cloud APIs. For security the keys are **not** stored in
this repo — set them as environment variables before running. The project's keys
are provided in `keys.txt` in the private OneDrive submission:
drive link :https://drive.google.com/drive/folders/1owUhVRSPIEkyRCvos3jSXYfpKxtbyMO-?usp=sharing

```
set GEMINI_API_KEY=your_key_here
set MAPS_API_KEY=your_key_here
```

If you skip this, scene description and navigation are disabled; everything else
(detection, OCR, TTS, depth) runs fully offline.

### Run with live camera

```bash
python main.py
```

**Keys:**
- `R` — read the text currently detected on screen (OCR + TTS)
- `Q` — quit

### Test with a video file

Open `test_video_distance_only.py` and set `VIDEO_PATH` at the top to any `.mp4` file:

```python
VIDEO_PATH = r"C:\path\to\your\video.mp4"
```

Then run:

```bash
python test_video_distance_only.py
```

---

## How the Dual-Head Architecture Works

Standard YOLOv8 has one Detect head.  We kept the pretrained COCO head intact  
and added a second head trained on 4 custom classes.

```
Image
  │
  ▼
Backbone + Neck  (shared, frozen — layers 0-21)
  │
  ├──► Detect Head 1  [COCO, 80 classes]   Layer 22
  │
  └──► Detect Head 2  [Custom, 4 classes]  Layer 23
             │
             ▼
        ConcatHead                          Layer 24
             │
             ▼
    [N, 88, 8400]  ← standard output, identical to a native 84-class model
    (4 bbox + 80 COCO scores + 4 custom scores)
```

See `architecture/concat_head.py` for the full explanation of the fix.

---

## Model Output Classes

| Index | Class |
|---|---|
| 0–79 | COCO classes (person, car, bicycle, ...) |
| 80 | door |
| 81 | downstairs |
| 82 | readable_text |
| 83 | upstairs |

---

## Raspberry Pi Deployment (CPU via ONNX)

The ONNX model runs on the Pi 5 CPU using `onnxruntime` — no special setup needed.  
Just copy the guardian_eye folder to the Pi and run `python main.py`.

---

## IMX500 On-Sensor Deployment (NPU)

To run YOLO **on the camera chip itself** (freeing the Pi CPU completely),  
the model must be converted to Sony's RPK format.  Three steps:

```
imx500/
├── step1_quantize_mct.py     ← run on laptop (Windows/Linux)
├── step2_package_rpk.sh      ← run on Raspberry Pi
├── step3_test_on_pi.py       ← run on Raspberry Pi
└── calibration_images/       ← put 100-300 real-world images here before step 1
```

### Step 1 — INT8 Quantization (laptop)

Add 100-300 images to `imx500/calibration_images/` — use images that match
what the camera will actually see (corridors, doors, streets, signs).  
You can copy from `training/dataset/train/images/` if you ran the training pipeline.

Activate `train_venv`, then:

```
pip install -r imx500/requirements_imx500.txt
python imx500/step1_quantize_mct.py
```

Output: `imx500/merged_v2_int8.onnx` (~4 MB)

### Step 2 — Package to RPK (Raspberry Pi)

Copy `merged_v2_int8.onnx` to the Pi, then:

```bash
scp imx500/merged_v2_int8.onnx  pi@raspberrypi.local:~/guardian_eye/imx500/
ssh pi@raspberrypi.local
cd ~/guardian_eye
bash imx500/step2_package_rpk.sh
```

Installs `imx500-all` automatically if not present.  
Output: `imx500/network.rpk`

### Step 3 — Test on camera (Raspberry Pi)

```bash
python imx500/step3_test_on_pi.py
```

Shows a live window with bounding boxes drawn by the Pi CPU  
while detection runs entirely on the IMX500 NPU.

> **Note:** The first run flashes the model to the camera's NOR flash (~30 seconds).  
> Subsequent runs start instantly.
