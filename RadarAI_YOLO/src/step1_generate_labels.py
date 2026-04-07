"""
============================================================
STEP 1: Auto-Label Generator
File: src/step1_generate_labels.py

PURPOSE:
  Your dataset has images only (no .txt label files).
  YOLO needs labels in this format per image:
    <class_id> <x_center> <y_center> <width> <height>
  All values normalized to [0, 1].

  This script uses basic image processing to detect the
  brightest region (radar return) in each image and
  auto-generates a label treating it as an airplane.

  ⚠️ For a real project: manually label using LabelImg/Roboflow.
  This auto-labeler gives a working baseline to train from.

HOW TO RUN:
  cd RadarAI_YOLO
  python src/step1_generate_labels.py
============================================================
"""

import os
import cv2
import numpy as np
from pathlib import Path

# ─── CONFIG ──────────────────────────────────────────────
SPLITS        = ['train', 'valid', 'test']
DATASET_ROOT  = Path(__file__).parent.parent / 'dataset'
CLASS_ID      = 0          # 0 = airplane
BLUR_KERNEL   = 15         # Gaussian blur before thresholding
THRESHOLD_PCT = 90         # Use top N% pixels as target region
MIN_AREA      = 100        # Minimum contour area in pixels
# ─────────────────────────────────────────────────────────


def find_target_bbox(gray_img):
    """
    Finds bounding box of the brightest region in a grayscale image.
    Returns (x_center, y_center, width, height) normalized to [0,1],
    or None if no suitable target found.
    """
    h, w = gray_img.shape

    # Blur to reduce noise speckle
    blurred = cv2.GaussianBlur(gray_img, (BLUR_KERNEL, BLUR_KERNEL), 0)

    # Threshold at top THRESHOLD_PCT percentile brightness
    thresh_val = np.percentile(blurred, THRESHOLD_PCT)
    _, binary  = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
    binary     = binary.astype(np.uint8)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Pick largest contour
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_AREA:
        return None

    # Get bounding box
    x, y, bw, bh = cv2.boundingRect(largest)

    # Normalize to [0,1] for YOLO format
    x_center = (x + bw / 2) / w
    y_center = (y + bh / 2) / h
    norm_w   = bw / w
    norm_h   = bh / h

    return x_center, y_center, norm_w, norm_h


def process_split(split):
    img_dir   = DATASET_ROOT / split / 'images'
    label_dir = DATASET_ROOT / split / 'labels'
    label_dir.mkdir(parents=True, exist_ok=True)

    # Supported extensions
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    img_files  = [f for f in img_dir.iterdir()
                  if f.suffix.lower() in extensions]

    print(f"\n[{split.upper()}] Found {len(img_files)} images")

    success = 0
    skipped = 0

    for img_path in img_files:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  ⚠️  Could not read: {img_path.name}")
            skipped += 1
            continue

        bbox = find_target_bbox(img)
        if bbox is None:
            print(f"  ⚠️  No target found in: {img_path.name} — skipping")
            skipped += 1
            continue

        x_center, y_center, norm_w, norm_h = bbox

        # Write YOLO label file
        label_path = label_dir / (img_path.stem + '.txt')
        with open(label_path, 'w') as f:
            f.write(f"{CLASS_ID} {x_center:.6f} {y_center:.6f} "
                    f"{norm_w:.6f} {norm_h:.6f}\n")

        success += 1

    print(f"  ✅ Labels written : {success}")
    print(f"  ⚠️  Skipped        : {skipped}")
    return success, skipped


def main():
    print("=" * 55)
    print("  STEP 1: Auto-Label Generator for Radar Images")
    print("=" * 55)

    total_success = 0
    total_skipped = 0

    for split in SPLITS:
        img_dir = DATASET_ROOT / split / 'images'
        if not img_dir.exists():
            print(f"\n[{split.upper()}] ❌ Folder not found: {img_dir}")
            continue
        s, k = process_split(split)
        total_success += s
        total_skipped += k

    print("\n" + "=" * 55)
    print(f"  DONE — Total labels created : {total_success}")
    print(f"         Total skipped        : {total_skipped}")
    print("=" * 55)
    print("\n✅ Labels saved in dataset/[split]/labels/")
    print("➡️  Now run: python src/step2_train_yolo.py\n")


if __name__ == '__main__':
    main()
