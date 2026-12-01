# Fire and Smoke Detection System

An end-to-end computer vision and deep-learning pipeline for **Fire and Smoke Classification & Localization**, built with OpenCV, scikit-learn, and PyTorch.

## Architecture Overview

1. **OpenCV Preprocessing (`src/preprocessing.py`)**
   - Aspect-preserving letterbox resizing (`224x224`)
   - Edge-preserving denoising (Bilateral / Gaussian / Median filtering)
   - Gray-World white balance + LAB-space CLAHE contrast normalization
   - Multi-color-space transformation (`HSV`, `YCrCb`, `LAB`)
   - Joint HSV + YCrCb flame segmentation & low-saturation neutral-RGB smoke segmentation with morphological cleanup and contour region proposals

2. **Handcrafted Feature Extraction (`src/features.py`)**
   - 74-dimensional interpretable OpenCV feature vector:
     - Normalized HSV (`16 H + 8 S + 8 V`) and YCrCb (`8 Cr + 8 Cb`) color histograms
     - Fire/smoke ROI area ratios, `Cr - Cb` differential, warm-hue ratio, neutral-RGB ratio
     - Texture & sharpness features: 8-neighbor Local Binary Pattern (LBP) histogram, Sobel gradient magnitude statistics, Laplacian blur variance, Canny edge density
     - Morphological contour counts, largest region area ratios, and circularity

3. **Deep Learning Classification & Detection (`src/models.py`, `src/detect.py`)**
   - **Classical Baseline**: `StandardScaler` + balanced `RandomForestClassifier` trained on OpenCV handcrafted features
   - **`FireSmokeCNN`**: Custom multi-stage residual CNN with Squeeze-and-Excitation (SE) channel attention
   - **`HybridFusionNet`**: Dual-branch network fusing spatial CNN embeddings with normalized OpenCV handcrafted features via a gated fusion layer
   - **`TransferResNet18`**: ResNet-18 backbone wrapper (`--models resnet18`)
   - **`FireSmokeDetector`**: Scores OpenCV color/morphology ROI proposals (with sliding-window fallback) + class-aware Non-Maximum Suppression (NMS) for bounding-box localization on images and video

4. **Model Evaluation & Visualization (`src/evaluate.py`)**
   - Classification: Accuracy, Macro/Weighted Precision, Recall, F1, Multi-class ROC-AUC, PR-AUC, Confusion Matrices, Inference Latency (ms/image & FPS)
   - Localization: Bounding-box Precision, Recall, Mean Matched IoU, and `mAP@0.5`
   - Generates plots in `outputs/plots/` and reports in `outputs/evaluation_summary.md` & `outputs/evaluation_report.json`

## Quick Start

```bash
# Activate project environment
source .venv/bin/activate

# Run full pipeline (generates benchmark dataset if data/raw is empty, trains RF + CNN + Hybrid, evaluates & plots)
python3 main.py run-all --epochs 18 --samples-per-class 120

# Run inference on an image or video
python3 main.py detect --input path/to/image.jpg --output outputs/detected.jpg

# Launch interactive Flask + HTML/CSS/JS web dashboard
python3 app.py
# Open http://127.0.0.1:5000 in your browser
```

## Using Your Own Real Dataset

Place images into class subdirectories under `data/raw/`:

```text
data/raw/
├── normal/
├── fire/
└── smoke/
```

Then run `python3 main.py run-all` (the generator skips creation automatically when `data/raw` already contains data).
