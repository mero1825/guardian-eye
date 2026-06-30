"""
ConcatHead — Custom Dual-Head Merger for YOLOv8
================================================

PROBLEM
-------
Standard YOLOv8 supports a single Detect head with a fixed number of classes.
This project needs to detect:
  - 80 COCO classes  (pretrained, general objects: person, car, bicycle, ...)
  - 4 custom classes (door, upstairs, downstairs, readable_text)

Training a single 84-class head from scratch would lose the pretrained COCO
weights.  Instead, we kept the original COCO Detect head (layer 22) frozen and
added a second Detect head (layer 23) trained only on the 4 custom classes.

ARCHITECTURE
------------

  Backbone + Neck (shared, frozen)
      │
      ├──► Detect Head 1  [COCO, nc=80]   → [N, 84, 8400]  (4 bbox + 80 cls)
      │
      └──► Detect Head 2  [Custom, nc=4]  → [N,  8, 8400]  (4 bbox +  4 cls)
                │
                ▼
           ConcatHead  (this file)
                │
                ▼
        [N, 88, 8400]  — standard single-head output
        (4 bbox + 80 COCO cls + 4 custom cls)

THE BUG (original implementation)
----------------------------------
The original ConcatHead concatenated along dim=2 (the anchor axis):

    torch.cat((x[0], x[1]), dim=2)
    # [N, 84, 8400] + [N, 8, 8400] → ERROR: different channel counts
    # Even if sizes matched it would double anchors: 8400 → 16800
    # ONNX export fails — non-standard output shape

THE FIX
-------
Concatenate along dim=1 (the channel/class axis) and discard head 2's
redundant bbox channels, keeping only its class scores:

    merged = torch.cat([
        preds1[:, :4, :],   # bbox  (4)  — from COCO head (better regressor)
        preds1[:, 4:, :],   # COCO class scores (80)
        preds2[:, 4:, :],   # custom class scores (4)  ← skip preds2 bbox
    ], dim=1)
    # Result: [N, 88, 8400]  — identical format to a native 84-class head

WHY USE HEAD 1's BBOX FOR CUSTOM CLASSES?
-----------------------------------------
Both heads read the SAME backbone feature maps.  The bbox branch (cv2) learns
to regress to object boundaries based on spatial features — it generalises to
unseen classes because boundary detection is class-agnostic.  Head 1's bbox
branch was trained on 80 diverse COCO classes, making it a stronger general
regressor than head 2's which saw only 4 custom classes.

RESULT
------
- Output shape: [N, 88, 8400] — fully standard, no custom post-processing
- ONNX export: works with torch.onnx.export() — all ops are plain Concat/Slice
- Standard ultralytics NMS/decode pipeline works unchanged
- Both COCO and custom classes detected in a single forward pass
- No retraining required — existing weights preserved
"""

import torch
import torch.nn as nn


class ConcatHead(nn.Module):
    """Merger layer for two YOLOv8 Detect heads with different class counts."""

    def __init__(self, nc1=80, nc2=1, ch=()):
        super().__init__()
        self.nc1 = nc1   # classes in head 1 (COCO)
        self.nc2 = nc2   # classes in head 2 (custom)

    def forward(self, x):
        """
        Merge two Detect head outputs into standard [N, 4+nc1+nc2, na] format.

        x[0]: output of Detect head 1  —  [N, 4+nc1, na]
        x[1]: output of Detect head 2  —  [N, 4+nc2, na]

        Three calling conventions are handled:
          tuple  — training mode (preds, anchor_grid)
          list   — stride computation pass inside ultralytics tasks.py
          tensor — ONNX export / standard inference
        """
        if isinstance(x[0], tuple):
            preds1 = x[0][0]
            preds2 = x[1][0]
        elif isinstance(x[0], list):
            # Stride computation: concatenate class channels so anchor count
            # stays the same as a single-head model.
            return [torch.cat((x0, x1), dim=1) for x0, x1 in zip(x[0], x[1])]
        else:
            preds1 = x[0]   # [N, 4+nc1, na]  — tensor path (export / inference)
            preds2 = x[1]   # [N, 4+nc2, na]

        # Merge: bbox from head 1, class scores from both heads.
        # preds2[:, :4, :] is discarded — head 1's bbox generalises better.
        merged = torch.cat([
            preds1[:, :4, :],   # bbox coords        (4 channels)
            preds1[:, 4:, :],   # COCO class scores  (nc1 channels)
            preds2[:, 4:, :],   # custom cls scores  (nc2 channels)
        ], dim=1)               # → [N, 4+nc1+nc2, na]

        if isinstance(x[0], tuple):
            return (merged, x[0][1])
        return merged
