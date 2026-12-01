"""OpenCV preprocessing, color-space analysis, and ROI proposal pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import PreprocessConfig


@dataclass
class RegionProposal:
    """Candidate bounding box proposed by OpenCV segmentation."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in resized image coordinates
    candidate_type: str  # 'fire' or 'smoke'
    area: float


@dataclass
class PreprocessedResult:
    """Structured outputs from the OpenCV preprocessing pipeline."""

    original_bgr: np.ndarray
    resized_bgr: np.ndarray
    denoised_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    enhanced_rgb: np.ndarray
    hsv: np.ndarray
    ycrcb: np.ndarray
    lab: np.ndarray
    fire_mask: np.ndarray
    smoke_mask: np.ndarray
    proposals: List[RegionProposal]
    scale_info: Tuple[float, int, int]  # (scale, pad_left, pad_top)


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """Load an image in BGR format using OpenCV."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Unable to read image at: {image_path}")
    return img


def resize_with_padding(
    image: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    pad_color: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[np.ndarray, Tuple[float, int, int]]:
    """Letterbox-resize an image while preserving aspect ratio."""
    target_w, target_h = target_size
    h, w = image.shape[:2]
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )
    return padded, (scale, left, top)


def denoise_image(image: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Suppress sensor noise while preserving flame/smoke edges."""
    if method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), sigmaX=0)
    if method == "median":
        return cv2.medianBlur(image, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=5, sigmaColor=35, sigmaSpace=35)
    return image.copy()


def apply_gray_world_white_balance(image: np.ndarray) -> np.ndarray:
    """Normalize color cast using the Gray-World illumination assumption."""
    img_f = image.astype(np.float32)
    means = np.mean(img_f, axis=(0, 1))
    gray_mean = float(np.mean(means))
    scale = gray_mean / np.maximum(means, 1e-5)
    # Limit extreme color shifts on strongly fire-dominated scenes
    scale = np.clip(scale, 0.75, 1.35)
    balanced = np.clip(img_f * scale, 0, 255).astype(np.uint8)
    return balanced


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE contrast enhancement on the L channel of LAB color space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def extract_fire_mask(
    hsv: np.ndarray,
    ycrcb: np.ndarray,
    cfg: PreprocessConfig,
) -> np.ndarray:
    """Segment candidate flame pixels via joint HSV and YCrCb color rules."""
    mask_hsv1 = cv2.inRange(hsv, np.array(cfg.fire_hsv_lower1), np.array(cfg.fire_hsv_upper1))
    mask_hsv2 = cv2.inRange(hsv, np.array(cfg.fire_hsv_lower2), np.array(cfg.fire_hsv_upper2))
    mask_hsv = cv2.bitwise_or(mask_hsv1, mask_hsv2)

    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    cr_mean = float(np.mean(cr_ch))
    ycrcb_rule = (
        (cr_ch >= cfg.ycrcb_cr_min)
        & (cb_ch <= cfg.ycrcb_cb_max)
        & (cr_ch > cb_ch + 15)
        & (y_ch >= cb_ch)
        & (cr_ch >= max(cfg.ycrcb_cr_min, cr_mean))
    )
    mask_ycrcb = (ycrcb_rule.astype(np.uint8)) * 255

    combined = cv2.bitwise_and(mask_hsv, mask_ycrcb)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.morph_kernel_size, cfg.morph_kernel_size)
    )
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cleaned


def extract_smoke_mask(
    bgr: np.ndarray,
    hsv: np.ndarray,
    fire_mask: np.ndarray,
    cfg: PreprocessConfig,
) -> np.ndarray:
    """Segment candidate smoke pixels using low-saturation & neutral RGB spread rules."""
    _, sat, val = cv2.split(hsv)
    b_ch, g_ch, r_ch = cv2.split(bgr)

    rgb_max = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    rgb_min = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    rgb_spread = rgb_max.astype(np.int16) - rgb_min.astype(np.int16)

    smoke_rule = (
        (sat <= cfg.smoke_sat_max)
        & (val >= cfg.smoke_val_min)
        & (val <= cfg.smoke_val_max)
        & (rgb_spread <= cfg.smoke_rgb_spread_max)
    )
    mask = (smoke_rule.astype(np.uint8)) * 255
    # Exclude pixels already confidently labeled as flame
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(fire_mask))

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.morph_kernel_size, cfg.morph_kernel_size)
    )
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cleaned


def propose_regions(
    fire_mask: np.ndarray,
    smoke_mask: np.ndarray,
    min_area_ratio: float = 0.005,
) -> List[RegionProposal]:
    """Extract bounding-box region proposals from binary fire and smoke masks."""
    h, w = fire_mask.shape[:2]
    min_area = max(16.0, h * w * min_area_ratio)
    proposals: List[RegionProposal] = []

    for label, mask in (("fire", fire_mask), ("smoke", smoke_mask)):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 8 or bh < 8:
                continue
            proposals.append(
                RegionProposal(
                    bbox=(int(x), int(y), int(x + bw), int(y + bh)),
                    candidate_type=label,
                    area=area,
                )
            )
    proposals.sort(key=lambda p: p.area, reverse=True)
    return proposals


def preprocess_image(
    image_bgr: np.ndarray,
    cfg: Optional[PreprocessConfig] = None,
) -> PreprocessedResult:
    """Run the complete OpenCV preprocessing pipeline on a BGR image."""
    cfg = cfg or PreprocessConfig()
    resized, scale_info = resize_with_padding(image_bgr, cfg.image_size)
    denoised = denoise_image(resized, method=cfg.denoise_method)

    balanced = apply_gray_world_white_balance(denoised) if cfg.apply_white_balance else denoised
    enhanced_bgr = apply_clahe(
        balanced, clip_limit=cfg.clahe_clip_limit, tile_grid=cfg.clahe_tile_grid
    )
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

    # Color masks are computed on denoised BGR before white-balance distortion
    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(denoised, cv2.COLOR_BGR2YCrCb)
    lab = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2LAB)

    fire_mask = extract_fire_mask(hsv, ycrcb, cfg)
    smoke_mask = extract_smoke_mask(denoised, hsv, fire_mask, cfg)
    proposals = propose_regions(fire_mask, smoke_mask, cfg.min_region_area_ratio)

    return PreprocessedResult(
        original_bgr=image_bgr,
        resized_bgr=resized,
        denoised_bgr=denoised,
        enhanced_bgr=enhanced_bgr,
        enhanced_rgb=enhanced_rgb,
        hsv=hsv,
        ycrcb=ycrcb,
        lab=lab,
        fire_mask=fire_mask,
        smoke_mask=smoke_mask,
        proposals=proposals,
        scale_info=scale_info,
    )


def augment_image_bgr(image_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply lightweight OpenCV data augmentation for training robustness."""
    aug = image_bgr.copy()
    h, w = aug.shape[:2]

    if rng.random() < 0.5:
        aug = cv2.flip(aug, 1)

    if rng.random() < 0.6:
        angle = float(rng.uniform(-12.0, 12.0))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        aug = cv2.warpAffine(aug, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    if rng.random() < 0.6:
        alpha = float(rng.uniform(0.85, 1.15))  # contrast
        beta = float(rng.uniform(-18.0, 18.0))  # brightness
        aug = np.clip(aug.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if rng.random() < 0.25:
        aug = cv2.GaussianBlur(aug, (3, 3), sigmaX=0)

    return aug


def render_preprocessing_panel(res: PreprocessedResult) -> Dict[str, np.ndarray]:
    """Create RGB visual panels for inspection and report figures."""
    proposal_vis = res.enhanced_bgr.copy()
    for prop in res.proposals:
        x1, y1, x2, y2 = prop.bbox
        color = (0, 60, 255) if prop.candidate_type == "fire" else (230, 210, 60)
        cv2.rectangle(proposal_vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            proposal_vis,
            prop.candidate_type.upper(),
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    fire_overlay = res.resized_bgr.copy()
    fire_overlay[res.fire_mask > 0] = (0, 80, 255)
    fire_blend = cv2.addWeighted(res.resized_bgr, 0.55, fire_overlay, 0.45, 0)

    smoke_overlay = res.resized_bgr.copy()
    smoke_overlay[res.smoke_mask > 0] = (235, 220, 90)
    smoke_blend = cv2.addWeighted(res.resized_bgr, 0.55, smoke_overlay, 0.45, 0)

    return {
        "Original (Resized)": cv2.cvtColor(res.resized_bgr, cv2.COLOR_BGR2RGB),
        "Denoised + CLAHE": res.enhanced_rgb,
        "YCrCb Color Space": cv2.cvtColor(res.ycrcb, cv2.COLOR_YCrCb2RGB),
        "Fire ROI Mask": cv2.cvtColor(fire_blend, cv2.COLOR_BGR2RGB),
        "Smoke ROI Mask": cv2.cvtColor(smoke_blend, cv2.COLOR_BGR2RGB),
        "Region Proposals": cv2.cvtColor(proposal_vis, cv2.COLOR_BGR2RGB),
    }
