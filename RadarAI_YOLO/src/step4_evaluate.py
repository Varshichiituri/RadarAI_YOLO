"""
============================================================
STEP 4: Model Evaluation & Metrics
File: src/step4_evaluate.py

PURPOSE:
  Evaluates the trained YOLOv8 model on the test set and
  prints / saves:
    - mAP@0.5 and mAP@0.5:0.95
    - Precision, Recall, F1
    - Confusion matrix
    - Per-class results

HOW TO RUN:
  cd RadarAI_YOLO
  python src/step4_evaluate.py
============================================================
"""

from ultralytics import YOLO
from pathlib import Path
import json

# ─── CONFIG ──────────────────────────────────────────────
BEST_MODEL = Path(__file__).parent.parent / 'runs' / 'radar_airplane_v17' / 'weights' / 'best.pt'
YAML_PATH  = Path(__file__).parent.parent / 'dataset' / 'radar_airplane.yaml'
OUTPUT_DIR = Path(__file__).parent.parent / 'output'
# ─────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 55)
    print("  STEP 4: YOLOv8 Model Evaluation")
    print("=" * 55)

    if not BEST_MODEL.exists():
        print(f"\n❌ Model not found: {BEST_MODEL}")
        print("   Run step2_train_yolo.py first!\n")
        return

    print(f"\n[INFO] Model : {BEST_MODEL}")
    print(f"[INFO] Data  : {YAML_PATH}\n")

    model   = YOLO(str(BEST_MODEL))
    metrics = model.val(
        data    = str(YAML_PATH),
        split   = 'test',
        plots   = True,
        save_json = True,
        project = str(Path(__file__).parent.parent / 'runs'),
        name    = 'eval_results',
    )

    # Extract key metrics
    map50     = metrics.box.map50
    map50_95  = metrics.box.map
    precision = metrics.box.mp
    recall    = metrics.box.mr
    f1        = 2 * (precision * recall) / (precision + recall + 1e-9)

    print("\n" + "=" * 55)
    print("  EVALUATION RESULTS")
    print("=" * 55)
    print(f"  mAP@0.5       : {map50:.4f}  ({map50*100:.1f}%)")
    print(f"  mAP@0.5:0.95  : {map50_95:.4f}  ({map50_95*100:.1f}%)")
    print(f"  Precision     : {precision:.4f}  ({precision*100:.1f}%)")
    print(f"  Recall        : {recall:.4f}  ({recall*100:.1f}%)")
    print(f"  F1 Score      : {f1:.4f}  ({f1*100:.1f}%)")
    print("=" * 55)

    # Interpretation
    print("\n📊 INTERPRETATION:")
    if map50 >= 0.8:
        print("  ✅ Excellent detection performance (mAP > 80%)")
    elif map50 >= 0.5:
        print("  🟡 Decent performance — more epochs or data may help")
    else:
        print("  🔴 Low mAP — check labels, try more epochs (100+)")

    # Save summary
    summary = {
        "model"      : str(BEST_MODEL),
        "mAP50"      : round(float(map50), 4),
        "mAP50_95"   : round(float(map50_95), 4),
        "precision"  : round(float(precision), 4),
        "recall"     : round(float(recall), 4),
        "f1"         : round(float(f1), 4),
    }
    with open(OUTPUT_DIR / 'evaluation_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n✅ Summary saved to output/evaluation_summary.json")
    print(f"📁 Plots saved in runs/eval_results/\n")


if __name__ == '__main__':
    main()
