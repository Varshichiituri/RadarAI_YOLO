"""
============================================================
STEP 2: YOLOv8 Training Script
File: src/step2_train_yolo.py

UPDATED VERSION:
- GPU enabled (CUDA)
- Fixed Windows pin_memory crash
- Optimized for GTX 1650 (4GB VRAM)
- Auto resume training support ✅
============================================================
"""

from ultralytics import YOLO
from pathlib import Path
import torch
import os

# ─── CONFIG ──────────────────────────────────────────────
YAML_PATH   = Path(__file__).parent.parent / 'dataset' / 'radar_airplane.yaml'
MODEL       = 'yolov8n.pt'
EPOCHS      = 50
IMG_SIZE    = 640
BATCH_SIZE  = 4
PROJECT     = Path(__file__).parent.parent / 'runs'
RUN_NAME    = 'radar_airplane_v1'
# ─────────────────────────────────────────────────────────


def main():
    print("=" * 55)
    print("  STEP 2: YOLOv8 Training — Radar Airplane Detection")
    print("=" * 55)

    # ─── DEVICE SETUP ────────────────────────────────────
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Stability + performance
    torch.backends.cudnn.benchmark = True

    print(f"\n[INFO] Using device : {device}")
    if device == "cuda":
        print(f"[INFO] GPU Name     : {torch.cuda.get_device_name(0)}")
        print(f"[INFO] GPU Memory   : {round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)} GB")

    print(f"[INFO] Dataset YAML : {YAML_PATH}")
    print(f"[INFO] Base model   : {MODEL}")
    print(f"[INFO] Epochs       : {EPOCHS}")
    print(f"[INFO] Image size   : {IMG_SIZE}")
    print(f"[INFO] Batch size   : {BATCH_SIZE}\n")

    # ─── CHECK FOR RESUME ────────────────────────────────
    last_model_path = PROJECT / RUN_NAME / 'weights' / 'last.pt'

    if last_model_path.exists():
        print("🔁 Resuming training from last checkpoint...\n")
        model = YOLO(last_model_path)

        results = model.train(
            resume=True,
            device=device
        )

    else:
        print("🆕 Starting fresh training...\n")
        model = YOLO(MODEL)

        try:
            results = model.train(
                data       = str(YAML_PATH),
                epochs     = EPOCHS,
                imgsz      = IMG_SIZE,

                # 🔥 CORE FIXES
                batch      = BATCH_SIZE,
                device     = device,
                workers    = 2,

                project    = str(PROJECT),
                name       = RUN_NAME,
                patience   = 15,
                save       = True,
                plots      = True,
                verbose    = True,

                # ─── AUGMENTATION ─────────
                hsv_h      = 0.0,
                hsv_s      = 0.0,
                hsv_v      = 0.4,
                flipud     = 0.5,
                fliplr     = 0.5,
                mosaic     = 0.5,
                degrees    = 15,
            )

        except RuntimeError as e:
            print("\n⚠️ Training crashed! Retrying with safer settings...\n")

            results = model.train(
                data       = str(YAML_PATH),
                epochs     = EPOCHS,
                imgsz      = IMG_SIZE,
                batch      = 2,
                device     = device,
                workers    = 0,

                project    = str(PROJECT),
                name       = RUN_NAME + "_safe",
                patience   = 15,
                save       = True,
                plots      = True,
                verbose    = True,
            )

    # ─── OUTPUT ──────────────────────────────────────────
    best_model = PROJECT / RUN_NAME / 'weights' / 'best.pt'

    print("\n" + "=" * 55)
    print("  TRAINING COMPLETE!")
    print("=" * 55)
    print(f"\n✅ Best model saved : {best_model}")
    print(f"📊 Training results : {PROJECT / RUN_NAME}")
    print("\n➡️  Next step: python src/step3_detect_and_enhance.py\n")


if __name__ == '__main__':
    main()