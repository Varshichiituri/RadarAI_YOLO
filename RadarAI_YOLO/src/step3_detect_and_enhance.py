"""
============================================================
STEP 3 (UPGRADED): Real Radar SAR Enhancement + YOLO Detection
File: src/step3_detect_and_enhance.py

RADAR TOOLKIT USED:
  - Lee Filter       : MMSE-based speckle reduction (standard SAR)
  - Frost Filter     : Distance-weighted adaptive speckle filter
  - Kuan Filter      : Preserves edges better than Lee
  - GammaMAP Filter  : Best for distributed targets (airplanes)
  - Log-ratio dB     : Converts to dB scale (real radar display)
  - CLAHE            : Final contrast stretch after filtering
  - Bilateral Filter : Edge-preserving smoothing

These are the ACTUAL filters used in:
  ESA SNAP, Orfeo Toolbox, PyRAT, pyradar-tools
  Reference: Lee (1980), Frost (1982), Kuan (1985), Lopes (1990)

HOW TO RUN:
  cd RadarAI_YOLO
  python src/step3_detect_and_enhance.py
============================================================
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.ndimage import uniform_filter, generic_filter
from ultralytics import YOLO

# ─── CONFIG ──────────────────────────────────────────────
BEST_MODEL  = Path(__file__).parent.parent / 'runs' / 'radar_airplane_v17' / 'weights' / 'best.pt'
TEST_DIR    = Path(__file__).parent.parent / 'dataset' / 'test' / 'images'
OUTPUT_DIR  = Path(__file__).parent.parent / 'output'
CONF_THRESH = 0.25
MAX_IMAGES  = 10
WIN_SIZE    = 7       # Filter window (increase for stronger smoothing)
LOOKS       = 1.0    # Number of looks in SAR image (1 = single-look)
# ─────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════
#  RADAR FILTER TOOLKIT
#  Based on: Lee (1980), Frost (1982), Kuan (1985)
# ════════════════════════════════════════════════════════

def lee_filter(img, win_size=7):
    """
    Lee Adaptive Speckle Filter (Lee, 1980)
    Standard speckle filter for SAR images.
    Uses local mean & variance to estimate noise-free signal.
    Preserves radiometric accuracy.

    Reference:
      J.S. Lee, "Digital Image Enhancement and Noise Filtering
      by Use of Local Statistics," IEEE Trans. PAMI, 1980.
    """
    img = img.astype(np.float64)
    img_mean    = uniform_filter(img, win_size)
    img_sqrmean = uniform_filter(img ** 2, win_size)
    img_var     = img_sqrmean - img_mean ** 2

    # Overall noise variance estimate
    overall_var = np.var(img)

    # MMSE weight
    W = img_var / (img_var + overall_var + 1e-10)

    filtered = img_mean + W * (img - img_mean)
    return np.clip(filtered, 0, None)


def frost_filter(img, win_size=7, damping=2.0):
    """
    Frost Adaptive Speckle Filter (Frost et al., 1982)
    Weighted average: pixels closer to center get more weight.
    Better than Lee for heterogeneous areas.
    damping: higher = more edge-preserving, less smoothing.

    Reference:
      V.S. Frost et al., "A Model for Radar Images and Its
      Application to Adaptive Digital Filtering of Multiplicative
      Noise," IEEE Trans. PAMI, 1982.
    """
    img = img.astype(np.float64)
    half = win_size // 2
    rows, cols = img.shape
    filtered = np.zeros_like(img)

    # Precompute distance weights template
    y_idx, x_idx = np.mgrid[-half:half+1, -half:half+1]
    dist = np.sqrt(x_idx**2 + y_idx**2)

    for i in range(half, rows - half):
        for j in range(half, cols - half):
            patch = img[i-half:i+half+1, j-half:j+half+1]
            mean  = np.mean(patch)
            var   = np.var(patch)
            if mean < 1e-10:
                filtered[i, j] = mean
                continue
            # Coefficient of variation (speckle index)
            cv = np.sqrt(var) / (mean + 1e-10)
            # Frost weight: exponential decay with distance
            weights = np.exp(-damping * cv * dist)
            weights /= (weights.sum() + 1e-10)
            filtered[i, j] = np.sum(weights * patch)

    # Fill borders with original
    filtered[:half, :]   = img[:half, :]
    filtered[-half:, :]  = img[-half:, :]
    filtered[:, :half]   = img[:, :half]
    filtered[:, -half:]  = img[:, -half:]
    return np.clip(filtered, 0, None)


def kuan_filter(img, win_size=7, looks=1.0):
    """
    Kuan Adaptive Speckle Filter (Kuan et al., 1985)
    Improved Lee: handles non-stationary mean correctly.
    Better edge preservation than standard Lee filter.
    Ideal for airplane targets in SAR.

    Reference:
      D.T. Kuan et al., "Adaptive Restoration of Images with
      Speckle," IEEE Trans. Acoustics, 1985.
    """
    img = img.astype(np.float64)
    img_mean    = uniform_filter(img, win_size)
    img_sqrmean = uniform_filter(img ** 2, win_size)
    img_var     = img_sqrmean - img_mean ** 2

    # Equivalent number of looks noise variance
    cu2 = 1.0 / looks
    # Local coefficient of variation squared
    ci2 = (img_var / (img_mean ** 2 + 1e-10)) - cu2

    # Kuan weight
    W = (1.0 - cu2 / (ci2 + cu2 + 1e-10))
    W = np.clip(W, 0, 1)

    filtered = img_mean + W * (img - img_mean)
    return np.clip(filtered, 0, None)


def gammamap_filter(img, win_size=7, looks=1.0):
    """
    GammaMAP Speckle Filter (Lopes et al., 1990)
    Maximum A Posteriori filter assuming Gamma-distributed
    speckle. Best for bright point targets (airplanes, ships).
    Used in ESA SNAP and Orfeo ToolBox.

    Reference:
      A. Lopes et al., "Maximum A Posteriori Speckle Filtering
      and First Order Texture Models in SAR Images," IGARSS 1990.
    """
    img = img.astype(np.float64) + 1e-10
    img_mean    = uniform_filter(img, win_size)
    img_sqrmean = uniform_filter(img ** 2, win_size)
    img_var     = img_sqrmean - img_mean ** 2

    # Noise coefficient of variation
    cu = 1.0 / np.sqrt(looks)
    cu2 = cu ** 2

    # Local coefficient of variation
    ci = np.sqrt(np.maximum(img_var, 0)) / (img_mean + 1e-10)

    # GammaMAP formula
    alpha = (1.0 + cu2) / (ci ** 2 - cu2 + 1e-10)
    alpha = np.clip(alpha, 0, 100)

    filtered = np.where(
        ci <= cu,
        img_mean,                                       # Homogeneous
        np.where(
            ci < np.sqrt(1 + 2 * cu2),
            (alpha * img_mean + img) / (alpha + 1),    # Transition
            img                                         # Point target — preserve!
        )
    )
    return np.clip(filtered, 0, None)


def to_db(img, eps=1e-10):
    """
    Convert radar intensity to dB scale.
    Standard radar image display: 10*log10(intensity).
    Makes dark background darker and bright targets sharper.
    """
    img = np.maximum(img.astype(np.float64), eps)
    return 10.0 * np.log10(img)


def normalize_display(img):
    """Normalize image to uint8 [0, 255] for display/saving."""
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-10:
        return np.zeros_like(img, dtype=np.uint8)
    norm = (img - mn) / (mx - mn)
    return (norm * 255).astype(np.uint8)


# ════════════════════════════════════════════════════════
#  FULL ENHANCEMENT PIPELINE
# ════════════════════════════════════════════════════════

def enhance_radar_image(img_gray):
    """
    Full radar-grade enhancement pipeline:
      1. Normalize to float [0,1]
      2. GammaMAP filter  — best for point targets (airplanes)
      3. Kuan filter      — edge-preserving secondary pass
      4. Convert to dB    — real radar display scale
      5. CLAHE            — adaptive contrast stretch
      6. Bilateral filter — final edge-preserving smoothing
    Returns: enhanced uint8 grayscale image
    """
    img = img_gray.astype(np.float64) / 255.0

    # Stage 1: GammaMAP (handles airplane point targets best)
    img_gamma = gammamap_filter(img, win_size=WIN_SIZE, looks=LOOKS)

    # Stage 2: Kuan (edge-preserving secondary pass)
    img_kuan  = kuan_filter(img_gamma, win_size=WIN_SIZE, looks=LOOKS)

    # Stage 3: Convert to dB scale (standard radar display)
    img_db    = to_db(img_kuan)

    # Stage 4: CLAHE on dB image
    img_norm  = normalize_display(img_db)
    clahe     = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_norm)

    # Stage 5: Bilateral filter (preserves target boundaries)
    img_final = cv2.bilateralFilter(img_clahe, d=9,
                                    sigmaColor=75, sigmaSpace=75)

    return img_final


def get_all_filter_stages(img_gray):
    """
    Returns all intermediate filter outputs for comparison panel.
    """
    img = img_gray.astype(np.float64) / 255.0

    lee     = normalize_display(lee_filter(img, WIN_SIZE))
    frost   = normalize_display(frost_filter(img, WIN_SIZE))
    kuan    = normalize_display(kuan_filter(img, WIN_SIZE, LOOKS))
    gamma   = normalize_display(gammamap_filter(img, WIN_SIZE, LOOKS))
    db_img  = normalize_display(to_db(gamma))

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    final = clahe.apply(db_img)
    final = cv2.bilateralFilter(final, 9, 75, 75)

    return {
        'Lee Filter'      : lee,
        'Frost Filter'    : frost,
        'Kuan Filter'     : kuan,
        'GammaMAP Filter' : gamma,
        'dB Scale'        : db_img,
        'Final Enhanced'  : final,
    }


# ════════════════════════════════════════════════════════
#  ANNOTATION
# ════════════════════════════════════════════════════════

def draw_boxes(img_bgr, boxes, confidences):
    annotated = img_bgr.copy()
    for box, conf in zip(boxes, confidences):
        x1, y1, x2, y2 = map(int, box)
        label = f"AIRPLANE  {conf:.0%}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 80), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1),
                      (0, 255, 80), -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return annotated


# ════════════════════════════════════════════════════════
#  SAVE OUTPUT FIGURES
# ════════════════════════════════════════════════════════

def save_full_pipeline(original, stages, annotated, save_path, img_name):
    """
    Saves a 3-row figure:
      Row 1: Original
      Row 2: All radar filter stages (Lee, Frost, Kuan, GammaMAP, dB, Final)
      Row 3: Final enhanced + YOLO detection
    """
    BG = '#0a0e1a'
    ACCENT = '#00e5ff'

    fig = plt.figure(figsize=(22, 12), facecolor=BG)
    gs  = gridspec.GridSpec(2, 4, figure=fig,
                            hspace=0.45, wspace=0.08)

    # ── Row 1: Pipeline stages ──
    stage_items = list(stages.items())
    for idx, (title, stage_img) in enumerate(stage_items):
        row, col = divmod(idx, 4)
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor(BG)
        ax.imshow(stage_img, cmap='inferno' if 'dB' in title or 'Final' in title
                  else 'gray', vmin=0, vmax=255)
        ax.set_title(title, color=ACCENT, fontsize=9,
                     fontweight='bold', pad=5)
        ax.axis('off')

    # ── Bottom row: Original vs Final Detection ──
    ax_orig = fig.add_subplot(gs[1, 2])
    ax_orig.set_facecolor(BG)
    ax_orig.imshow(original, cmap='gray')
    ax_orig.set_title('Original SAR Image', color='#aaaaaa',
                      fontsize=9, pad=5)
    ax_orig.axis('off')

    ax_det = fig.add_subplot(gs[1, 3])
    ax_det.set_facecolor(BG)
    ax_det.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    ax_det.set_title('YOLO Detection Result', color='#00ff88',
                     fontsize=9, fontweight='bold', pad=5)
    ax_det.axis('off')

    fig.suptitle(f'Radar SAR Enhancement Pipeline  —  {img_name}',
                 color='white', fontsize=14, fontweight='bold', y=1.01)

    # Legend
    filter_note = ('Filters: Lee (1980)  |  Frost (1982)  |  '
                   'Kuan (1985)  |  GammaMAP (1990)  |  dB Scale  |  CLAHE+Bilateral')
    fig.text(0.5, -0.01, filter_note, ha='center', color='#555577',
             fontsize=8, style='italic')

    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()


# ════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  STEP 3: Real Radar SAR Enhancement + YOLO Detection")
    print("  Filters: Lee | Frost | Kuan | GammaMAP | dB | CLAHE")
    print("=" * 60)

    if not BEST_MODEL.exists():
        print(f"\n❌ Model not found: {BEST_MODEL}")
        print("   Run step2_train_yolo.py first!\n")
        return

    model = YOLO(str(BEST_MODEL))
    print(f"\n[INFO] Model loaded: {BEST_MODEL.name}")

    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif']
    test_imgs  = [f for f in TEST_DIR.iterdir()
                  if f.suffix.lower() in extensions][:MAX_IMAGES]

    if not test_imgs:
        print(f"\n❌ No images in: {TEST_DIR}")
        return

    print(f"[INFO] Processing {len(test_imgs)} images...\n")
    total_det = 0

    for i, img_path in enumerate(test_imgs):
        print(f"[{i+1}/{len(test_imgs)}] {img_path.name}")

        img_bgr  = cv2.imread(str(img_path))
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        print(f"   → Running radar filter pipeline...")

        # Get all filter stages for display
        stages = get_all_filter_stages(img_gray)

        # Final enhanced image for YOLO detection
        enhanced      = stages['Final Enhanced']
        enhanced_bgr  = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        # YOLO detection
        results     = model(enhanced_bgr, conf=CONF_THRESH, verbose=False)[0]
        boxes       = results.boxes.xyxy.cpu().numpy() if results.boxes else []
        confidences = results.boxes.conf.cpu().numpy() if results.boxes else []
        n_det       = len(boxes)
        total_det  += n_det
        print(f"   → Detections: {n_det} airplane(s)")

        # Draw boxes
        annotated = draw_boxes(enhanced_bgr, boxes, confidences)

        # Save full pipeline figure
        out_path = OUTPUT_DIR / f"radar_pipeline_{img_path.stem}.png"
        save_full_pipeline(img_gray, stages, annotated,
                           str(out_path), img_path.name)
        print(f"   ✅ Saved: output/radar_pipeline_{img_path.stem}.png")

        # Also save just the enhanced+detected image separately
        det_path = OUTPUT_DIR / f"detection_{img_path.stem}.png"
        cv2.imwrite(str(det_path), annotated)

    print("\n" + "=" * 60)
    print(f"  DONE!")
    print(f"  Images processed : {len(test_imgs)}")
    print(f"  Total detections : {total_det}")
    print(f"  Results in       : output/")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()
