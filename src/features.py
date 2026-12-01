"""OpenCV handcrafted feature extraction and deep feature utilities."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.preprocessing import PreprocessedResult


FEATURE_NAMES: List[str] = (
    [f"hsv_h_bin_{i}" for i in range(16)]
    + [f"hsv_s_bin_{i}" for i in range(8)]
    + [f"hsv_v_bin_{i}" for i in range(8)]
    + [f"ycrcb_cr_bin_{i}" for i in range(8)]
    + [f"ycrcb_cb_bin_{i}" for i in range(8)]
    + [
        "fire_mask_ratio",
        "smoke_mask_ratio",
        "mean_cr_minus_cb",
        "warm_hue_ratio",
        "gray_neutral_ratio",
        "mean_saturation",
        "std_saturation",
        "mean_value",
        "std_value",
        "sobel_grad_mean",
        "sobel_grad_std",
        "laplacian_var",
        "canny_edge_density",
        "fire_contour_count",
        "fire_max_area_ratio",
        "fire_max_circularity",
        "smoke_contour_count",
        "smoke_max_area_ratio",
    ]
    + [f"lbp_bin_{i}" for i in range(8)]
)

FEATURE_DIM: int = len(FEATURE_NAMES)


def _normalized_hist_1d(channel: np.ndarray, bins: int, value_range: Tuple[int, int]) -> np.ndarray:
    hist = cv2.calcHist([channel], [0], None, [bins], list(value_range)).flatten()
    total = float(np.sum(hist))
    return (hist / total).astype(np.float32) if total > 0 else np.zeros(bins, dtype=np.float32)


def _compute_lbp_hist(gray: np.ndarray) -> np.ndarray:
    """Compute a fast vectorized 8-neighbor Local Binary Pattern 8-bin histogram."""
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]
    h, w = center.shape
    lbp = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = g[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)

    hist, _ = np.histogram(lbp, bins=8, range=(0, 256))
    hist = hist.astype(np.float32)
    total = float(np.sum(hist))
    return hist / total if total > 0 else np.zeros(8, dtype=np.float32)


def _contour_stats(mask: np.ndarray) -> Tuple[float, float, float]:
    """Return (contour_count_norm, max_area_ratio, max_circularity) for a binary mask."""
    h, w = mask.shape[:2]
    img_area = float(max(1, h * w))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= 16.0]
    if not valid:
        return 0.0, 0.0, 0.0

    largest = max(valid, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, True))
    circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 1e-5 else 0.0
    return min(len(valid) / 10.0, 1.0), area / img_area, float(np.clip(circularity, 0.0, 1.0))


def extract_feature_vector(res: PreprocessedResult) -> np.ndarray:
    """Extract a fixed-length OpenCV handcrafted feature vector from preprocessed data."""
    h_ch, s_ch, v_ch = cv2.split(res.hsv)
    _, cr_ch, cb_ch = cv2.split(res.ycrcb)
    b_ch, g_ch, r_ch = cv2.split(res.denoised_bgr)
    gray = cv2.cvtColor(res.enhanced_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Color histograms (48 dims)
    h_hist = _normalized_hist_1d(h_ch, 16, (0, 180))
    s_hist = _normalized_hist_1d(s_ch, 8, (0, 256))
    v_hist = _normalized_hist_1d(v_ch, 8, (0, 256))
    cr_hist = _normalized_hist_1d(cr_ch, 8, (0, 256))
    cb_hist = _normalized_hist_1d(cb_ch, 8, (0, 256))

    # 2. Color & ROI ratios (9 dims)
    fire_ratio = float(np.mean(res.fire_mask > 0))
    smoke_ratio = float(np.mean(res.smoke_mask > 0))
    mean_cr_minus_cb = float(np.mean(cr_ch.astype(np.float32) - cb_ch.astype(np.float32))) / 255.0
    warm_hue_ratio = float(np.mean((h_ch <= 28) | (h_ch >= 165)))
    rgb_spread = np.maximum(np.maximum(r_ch, g_ch), b_ch).astype(np.int16) - np.minimum(
        np.minimum(r_ch, g_ch), b_ch
    ).astype(np.int16)
    gray_neutral_ratio = float(np.mean(rgb_spread <= 35))
    mean_sat = float(np.mean(s_ch)) / 255.0
    std_sat = float(np.std(s_ch)) / 255.0
    mean_val = float(np.mean(v_ch)) / 255.0
    std_val = float(np.std(v_ch)) / 255.0

    # 3. Gradient, sharpness, and edge texture features (4 dims)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    sobel_mean = float(np.mean(grad_mag)) / 255.0
    sobel_std = float(np.std(grad_mag)) / 255.0
    lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_32F))) / (255.0 ** 2)
    edges = cv2.Canny(gray, 80, 180)
    canny_density = float(np.mean(edges > 0))

    # 4. Shape / contour features (5 dims)
    fire_cnt, fire_max_area, fire_circ = _contour_stats(res.fire_mask)
    smoke_cnt, smoke_max_area, _ = _contour_stats(res.smoke_mask)

    # 5. Local Binary Pattern histogram (8 dims)
    lbp_hist = _compute_lbp_hist(gray)

    scalar_feats = np.array(
        [
            fire_ratio,
            smoke_ratio,
            mean_cr_minus_cb,
            warm_hue_ratio,
            gray_neutral_ratio,
            mean_sat,
            std_sat,
            mean_val,
            std_val,
            sobel_mean,
            sobel_std,
            lap_var,
            canny_density,
            fire_cnt,
            fire_max_area,
            fire_circ,
            smoke_cnt,
            smoke_max_area,
        ],
        dtype=np.float32,
    )

    vec = np.concatenate([h_hist, s_hist, v_hist, cr_hist, cb_hist, scalar_feats, lbp_hist])
    return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def extract_feature_dict(res: PreprocessedResult) -> Dict[str, float]:
    """Return a name-mapped dictionary of handcrafted OpenCV features."""
    vec = extract_feature_vector(res)
    return {name: float(val) for name, val in zip(FEATURE_NAMES, vec)}


def features_to_dataframe(features: np.ndarray, labels: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Convert feature matrix to a labeled pandas DataFrame for inspection or export."""
    df = pd.DataFrame(features, columns=FEATURE_NAMES)
    if labels is not None:
        df["label"] = labels
    return df
