# Fire and Smoke Detection System — Complete Project Guide

This document provides a complete technical reference for the **Fire and Smoke Detection System** in `/Users/harshvardhansingh/cse471`, covering every stage implemented, all configuration & training parameters, model architectures, evaluation results, web UI architecture, and usage commands.

---

## 1. End-to-End Architecture & Steps Completed

The system integrates classical computer vision (OpenCV), interpretable handcrafted feature extraction, deep learning classification/fusion, bounding-box localization, automated evaluation, and a dynamic Flask web dashboard.

### Step 1 — Environment & Project Setup
- Created an isolated virtual environment at `.venv/` inheriting system PyTorch (`torch 2.15.0`, `torchvision 0.29.2`) and installed `opencv-python`, `scikit-learn`, `matplotlib`, `seaborn`, and `Flask`.
- Defined centralized configuration dataclasses (`PreprocessConfig`, `TrainConfig`, `DetectionConfig`) and class mappings (`CLASSES = ("normal", "fire", "smoke")`) in [src/config.py](file:///Users/harshvardhansingh/cse471/src/config.py).

### Step 2 — Dataset Generation, Discovery & Stratified Splitting ([src/dataset.py](file:///Users/harshvardhansingh/cse471/src/dataset.py))
- Built `discover_dataset()` to load any folder dataset structured as `data/raw/{normal,fire,smoke}/`.
- Built `generate_synthetic_dataset()` to create a 300-image benchmark (`100` per class across `forest`, `urban_night`, `indoor`, and `industrial` scenes) with fractal-turbulence flames, semi-transparent smoke plumes, hard-negative distractors in `normal` scenes (warm orbs/lights, red/orange signs, white clouds), and ground-truth bounding boxes saved to `data/raw/annotations.json`.
- Performed stratified splitting (`split_records`) into:
  - **Train**: 70% (`210` images)
  - **Validation**: 15% (`45` images)
  - **Test**: 15% (`45` images)
  - Split assignments are persisted in `outputs/split_manifest.json` so every model is trained and evaluated on the exact same partitions.

### Step 3 — OpenCV Preprocessing & ROI Proposals ([src/preprocessing.py](file:///Users/harshvardhansingh/cse471/src/preprocessing.py))
Every image passes through `preprocess_image()`:
1. **Letterbox Resizing** (`resize_with_padding`): Resizes to `224x224` while preserving aspect ratio via zero-padding and records `(scale, pad_left, pad_top)` for exact bounding-box reverse mapping.
2. **Noise Reduction** (`denoise_image`): Bilateral filtering (`d=5`, `sigmaColor=35`, `sigmaSpace=35`) by default to suppress sensor noise while preserving flame/smoke edges (also supports `gaussian`, `median`, `none`).
3. **Illumination & Contrast Normalization**:
   - `apply_gray_world_white_balance`: Gray-World channel scaling clipped to `[0.75, 1.35]` to avoid over-correcting fire-dominated frames.
   - `apply_clahe`: Contrast Limited Adaptive Histogram Equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`) on the `L` channel in `LAB` color space.
4. **Color-Space Conversions & ROI Segmentation**:
   - `extract_fire_mask`: Combines dual-range HSV flame masks (`[0..28]` and `[165..179]` Hue, `S >= 85`, `V >= 135`) with YCrCb rules (`Cr >= 140`, `Cb <= 128`, `Cr > Cb + 15`, `Y >= Cb`, `Cr >= max(140, mean(Cr))`), followed by elliptical morphological opening (1 iter) and closing (2 iters).
   - `extract_smoke_mask`: Segments low-saturation, mid-to-high brightness neutral pixels (`S <= 65`, `85 <= V <= 242`, `max(R,G,B) - min(R,G,B) <= 38`), excludes flame pixels, and applies morphological cleanup.
5. **Contour Region Proposals** (`propose_regions`): Extracts external contours with area >= `0.5%` of image area (`min_region_area_ratio=0.005`) and dimensions >= `8x8` px.
6. **Training Augmentation** (`augment_image_bgr`): Random horizontal flip (`p=0.5`), random rotation (`[-12 deg, +12 deg]`, `p=0.6`), contrast/brightness jitter (`alpha in [0.85, 1.15]`, `beta in [-18, +18]`, `p=0.6`), and `3x3` Gaussian blur (`p=0.25`).

### Step 4 — Handcrafted OpenCV Feature Extraction ([src/features.py](file:///Users/harshvardhansingh/cse471/src/features.py))
`extract_feature_vector()` produces a **74-dimensional (`FEATURE_DIM = 74`)** feature vector per image:
- **Color Histograms (48 dims)**: Normalized HSV (`16 H + 8 S + 8 V` bins) and YCrCb (`8 Cr + 8 Cb` bins).
- **Color & ROI Ratios (9 dims)**: `fire_mask_ratio`, `smoke_mask_ratio`, `mean_cr_minus_cb`, `warm_hue_ratio`, `gray_neutral_ratio`, `mean_saturation`, `std_saturation`, `mean_value`, `std_value`.
- **Gradient, Sharpness & Edges (4 dims)**: `sobel_grad_mean`, `sobel_grad_std`, `laplacian_var`, `canny_edge_density` (`Canny(80, 180)`).
- **Shape / Contour Geometry (5 dims)**: `fire_contour_count`, `fire_max_area_ratio`, `fire_max_circularity`, `smoke_contour_count`, `smoke_max_area_ratio`.
- **Texture — Local Binary Patterns (8 dims)**: Vectorized 8-neighbor LBP 8-bin normalized histogram (`_compute_lbp_hist`).

Feature standardization statistics (`feat_mean`, `feat_std`) are computed **exclusively on the training split** and saved to `outputs/extracted_features.npz` and `outputs/train_features.csv`.

### Step 5 — Models & Architectures ([src/models.py](file:///Users/harshvardhansingh/cse471/src/models.py))
1. **Classical ML Baseline (`rf_baseline`)**: `StandardScaler` + `RandomForestClassifier` (`n_estimators=250`, `max_depth=16`, `class_weight="balanced"`, `random_state=42`) trained on the 74 OpenCV features.
2. **`FireSmokeCNN` (`cnn`)**: Custom residual CNN with stem (`3 -> 32`, stride 2) + 4 `ConvBlock` stages (`32 -> 48 -> 96 -> 160 -> 192`), each equipped with `SEBlock` (Squeeze-and-Excitation channel attention, `reduction=8`), `AdaptiveAvgPool2d(1)` (`192-d` embedding), and a 2-layer MLP head (`192 -> 96 -> 3`) with dropout.
3. **`HybridFusionNet` (`hybrid`)**: Dual-branch deep network combining:
   - Visual branch: `FireSmokeCNN.encode()` (`192-d`)
   - Feature branch: `Linear(74 -> 96) + LayerNorm + ReLU + Dropout + Linear(96 -> 64) + LayerNorm + ReLU` (`64-d`)
   - Gated Fusion: Concatenated `256-d` vector modulated by a learned sigmoid gate (`Linear(256 -> 256) -> Sigmoid`) and classified via `256 -> 128 -> 3`.
4. **`TransferResNet18` (`resnet18`)**: `torchvision.models.resnet18` wrapper with customizable dropout head.

### Step 6 — Bounding-Box Detection & Localization ([src/detect.py](file:///Users/harshvardhansingh/cse471/src/detect.py))
`FireSmokeDetector.detect_image()` performs:
1. Full-frame classification (`normal`, `fire`, `smoke` probabilities).
2. Crop scoring over each OpenCV `RegionProposal` (padded by `18%` context, minimum `8px`).
3. Multi-scale sliding-window fallback (`window_sizes=(96, 144)`, `window_stride=48`) if the frame predicts a hazard (`fire`/`smoke`) and proposals yield no detections.
4. Class-aware Non-Maximum Suppression (`non_max_suppression`, `iou_threshold=0.35`) and coordinate reverse-mapping back to original image pixels.
5. Video frame-by-frame processing via `detect_video()`.

### Step 7 — Training, Evaluation & Plotting ([src/train.py](file:///Users/harshvardhansingh/cse471/src/train.py), [src/evaluate.py](file:///Users/harshvardhansingh/cse471/src/evaluate.py))
- Trained all models using class-weighted Cross-Entropy, `AdamW`, `CosineAnnealingLR`, gradient clipping (`max_norm=2.0`), and early stopping (`patience=6`).
- Evaluated on the held-out 45-image test set and generated 7 diagnostic plots in `outputs/plots/`, plus `outputs/evaluation_report.json` and `outputs/evaluation_summary.md`.

### Step 8 — Dynamic Web Interface ([app.py](file:///Users/harshvardhansingh/cse471/app.py), [templates/index.html](file:///Users/harshvardhansingh/cse471/templates/index.html), [static/css/styles.css](file:///Users/harshvardhansingh/cse471/static/css/styles.css), [static/js/app.js](file:///Users/harshvardhansingh/cse471/static/js/app.js))
- Built a Flask REST backend + dark-mode responsive HTML/CSS/JS frontend with:
  - **Detection Lab**: Drag-and-drop image upload, sample gallery filtering, live OpenCV parameter sliders, interactive `<canvas>` bounding-box overlays, 6-panel OpenCV stage viewer, and handcrafted feature telemetry.
  - **Live Camera**: WebRTC `getUserMedia` frame streaming to `/api/detect-frame` with real-time box overlays and an incident log.
  - **Model Evaluation**: Live benchmark comparison table and full-screen plot lightbox.

### Step 9 — Verification & Testing ([tests/test_pipeline.py](file:///Users/harshvardhansingh/cse471/tests/test_pipeline.py))
Verified 5 unit and integration tests covering OpenCV preprocessing & 74-dim feature extraction, forward passes for all 3 PyTorch architectures, IoU/NMS logic, synthetic dataset generation, and all Flask API endpoints.

---

## 2. All Configuration & Training Parameters

### `PreprocessConfig` (`src/config.py`)
| Parameter | Default Value | Purpose |
|---|---:|---|
| `image_size` | `(224, 224)` | Target `(width, height)` after letterbox padding |
| `denoise_method` | `"bilateral"` | Filter type (`bilateral`, `gaussian`, `median`, `none`) |
| `clahe_clip_limit` | `2.0` | CLAHE contrast clip limit on LAB `L` channel |
| `clahe_tile_grid` | `(8, 8)` | CLAHE grid size |
| `apply_white_balance` | `True` | Gray-World color normalization toggle |
| `fire_hsv_lower1` / `upper1` | `(0, 85, 135)` / `(28, 255, 255)` | Lower red-orange-yellow HSV flame band |
| `fire_hsv_lower2` / `upper2` | `(165, 85, 135)` / `(179, 255, 255)` | Upper wrap-around red HSV flame band |
| `ycrcb_cr_min` / `cb_max` | `140` / `128` | YCrCb flame chrominance thresholds |
| `smoke_sat_max` | `65` | Max HSV saturation for smoke pixels |
| `smoke_val_min` / `val_max` | `85` / `242` | HSV brightness range for smoke |
| `smoke_rgb_spread_max` | `38` | Max `max(R,G,B) - min(R,G,B)` channel spread |
| `morph_kernel_size` | `5` | Elliptical structuring element kernel (`5x5`) |
| `min_region_area_ratio` | `0.005` | Minimum contour area (`0.5%` of image area) |

### `TrainConfig` (`src/config.py`) & Optimizer Settings (`src/train.py`)
| Parameter | Default Value | Details |
|---|---:|---|
| `seed` | `42` | Reproducibility seed (Python, NumPy, PyTorch, splits) |
| `batch_size` | `32` | Mini-batch size for train/val `DataLoader` |
| `epochs` | `18` | Default max epochs (CLI `--epochs` overrides) |
| `learning_rate` | `1e-3` (`0.001`) | Initial `AdamW` learning rate |
| `weight_decay` | `1e-4` (`0.0001`) | `AdamW` L2 weight decay |
| `scheduler` | `CosineAnnealingLR` | `T_max = epochs` |
| `loss_function` | `CrossEntropyLoss` | Inverse-frequency class weights |
| `grad_clip_norm` | `2.0` | `clip_grad_norm_` max L2 norm |
| `dropout` | `0.3` | Dropout probability in classifier & fusion heads |
| `early_stopping_patience` | `6` | Stop if validation accuracy & loss stop improving |
| `val_split` / `test_split` | `0.15` / `0.15` | Stratified 70% / 15% / 15% dataset split |
| `image_normalization` | ImageNet mean/std | Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]` |
| `rf_baseline` | `n_estimators=250`, `max_depth=16` | Balanced `RandomForestClassifier` + `StandardScaler` |

### `DetectionConfig` (`src/config.py`)
| Parameter | Default Value | Purpose |
|---|---:|---|
| `conf_threshold` | `0.45` | Minimum class probability to emit a bounding box |
| `nms_iou_threshold` | `0.35` | IoU suppression threshold per class |
| `min_box_size` | `18` | Minimum proposal width/height in `224x224` space |
| `use_sliding_window_fallback` | `True` | Scan windows when hazardous frames have 0 proposal boxes |
| `window_sizes` | `(96, 144)` | Sliding window sizes (`px`) |
| `window_stride` | `48` | Sliding window stride (`px`) |

---

## 3. Observed Training & Evaluation Results

From the recorded artifacts in [training_history.json](file:///Users/harshvardhansingh/cse471/outputs/training_history.json) and [evaluation_report.json](file:///Users/harshvardhansingh/cse471/outputs/evaluation_report.json) (210 train / 45 val / 45 test images, CPU):

### Training Summary
- **`rf_baseline`**: `val_accuracy = 1.0000`, `val_macro_f1 = 1.0000`, `train_seconds = 0.17 s`
- **`cnn` (`FireSmokeCNN`)**: Ran 20 epochs (`train_seconds = 88.18 s`), `best_val_acc = 0.8444`, `best_val_loss = 0.3231`
- **`hybrid` (`HybridFusionNet`)**: Early-stopped at 15 epochs (`train_seconds = 64.78 s`), `best_val_acc = 0.9556`, `best_val_loss = 0.1287`

### Held-Out Test Set Performance (`45` samples)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro ROC-AUC | PR-AUC | Latency (ms/img) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rf_baseline` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.90 | 1108.1 |
| `cnn` | 0.8667 | 0.8820 | 0.8667 | 0.8643 | 0.9763 | 0.9510 | 13.60 | 73.5 |
| `hybrid` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10.99 | 91.0 |

### Localization Performance (`hybrid_best.pt`, `30` hazard test images, `IoU >= 0.5`)
- **Overall `mAP@0.5`**: `0.4039`
- **Mean Matched IoU**: `0.7109`
- **Fire**: Precision `0.5385`, Recall `0.9333`, Mean IoU `0.6820`, `AP@0.5 = 0.7259`
- **Smoke**: Precision `0.2727`, Recall `0.3000`, Mean IoU `0.7783`, `AP@0.5 = 0.0818`

---

## 4. Essential Commands

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Run full pipeline (data generation if empty -> feature extraction -> train -> evaluate)
python main.py run-all --epochs 20 --samples-per-class 100

# 3. Train specific models only
python main.py train --models cnn hybrid resnet18 --epochs 20 --batch-size 32 --lr 0.001

# 4. Evaluate saved checkpoints & regenerate plots
python main.py evaluate

# 5. Run inference on a single image or video
python main.py detect --input data/raw/fire/fire_0000.jpg --output outputs/detected.jpg

# 6. Launch the dynamic Flask + HTML/CSS/JS web UI (http://127.0.0.1:5000)
python app.py
```

---

## 5. Generated Output Artifacts

- **Checkpoints**: `outputs/checkpoints/rf_baseline.joblib`, `cnn_best.pt`, `hybrid_best.pt`
- **Reports & Splits**: `outputs/evaluation_report.json`, `outputs/evaluation_summary.md`, `outputs/training_history.json`, `outputs/split_manifest.json`, `outputs/extracted_features.npz`, `outputs/train_features.csv`
- **Diagnostic Plots (`outputs/plots/`)**:
  - `preprocessing_showcase.png`
  - `feature_importance.png`
  - `training_curves.png`
  - `confusion_matrices.png`
  - `roc_curves.png`
  - `model_comparison.png`
  - `detection_samples.png`
