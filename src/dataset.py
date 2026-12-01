"""Dataset loading, stratified splitting, and realistic synthetic Fire/Smoke generator."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src.config import CLASSES, CLASS_TO_IDX, PreprocessConfig, RAW_DATA_DIR
from src.features import extract_feature_vector
from src.preprocessing import augment_image_bgr, load_image, preprocess_image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SampleRecord:
    """Metadata for a single image sample."""

    path: Path
    label_name: str
    label_idx: int
    boxes: List[Tuple[int, int, int, int, str]]  # (x1, y1, x2, y2, class_name) in original image coords


def _smooth_noise(h: int, w: int, scale: int, rng: np.random.Generator) -> np.ndarray:
    small_h = max(2, h // scale)
    small_w = max(2, w // scale)
    grid = rng.uniform(0.0, 1.0, size=(small_h, small_w)).astype(np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def _fractal_noise(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 0.5
    for scale in (32, 16, 8, 4):
        acc += weight * _smooth_noise(h, w, scale, rng)
        weight *= 0.5
    acc = (acc - acc.min()) / max(1e-5, float(acc.max() - acc.min()))
    return acc


def _create_scene_background(h: int, w: int, scene_type: str, rng: np.random.Generator) -> np.ndarray:
    """Render diverse indoor, forest, industrial, and sunset/street backgrounds."""
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    y_grad = np.linspace(0, 1, h, dtype=np.float32)[:, None]

    if scene_type == "forest":
        sky_top = np.array([210, 160, 110], dtype=np.float32)
        sky_bot = np.array([235, 220, 195], dtype=np.float32)
        sky = sky_top * (1 - y_grad) + sky_bot * y_grad
        bg[:] = np.clip(sky[:, None, :] if sky.ndim == 2 else sky, 0, 255).astype(np.uint8)
        bg = np.broadcast_to(sky[:, None, :], (h, w, 3)).astype(np.uint8).copy()
        horizon = int(h * rng.uniform(0.48, 0.62))
        bg[horizon:, :] = (35, 78, 34)
        for _ in range(18):
            tx = int(rng.integers(0, w))
            tw = int(rng.integers(10, 28))
            th = int(rng.integers(40, 110))
            green = int(rng.integers(55, 115))
            cv2.rectangle(bg, (tx - 3, horizon - th // 3), (tx + 3, horizon + 20), (32, 46, 65), -1)
            cv2.circle(bg, (tx, horizon - th // 2), tw, (25, green, 28), -1)
    elif scene_type == "urban_night":
        top = np.array([42, 26, 20], dtype=np.float32)
        bot = np.array([75, 58, 52], dtype=np.float32)
        sky = top * (1 - y_grad) + bot * y_grad
        bg = np.broadcast_to(sky[:, None, :], (h, w, 3)).astype(np.uint8).copy()
        ground_y = int(h * 0.68)
        bg[ground_y:, :] = (50, 50, 56)
        for bx in range(10, w - 25, 38):
            bh = int(rng.integers(55, 135))
            bw = int(rng.integers(24, 36))
            shade = int(rng.integers(38, 72))
            cv2.rectangle(bg, (bx, ground_y - bh), (bx + bw, ground_y), (shade, shade, shade + 6), -1)
            for wy in range(ground_y - bh + 8, ground_y - 10, 14):
                for wx in range(bx + 5, bx + bw - 6, 10):
                    if rng.random() < 0.45:
                        cv2.rectangle(bg, (wx, wy), (wx + 5, wy + 7), (140, 200, 240), -1)
    elif scene_type == "indoor":
        wall_tone = rng.integers(135, 195)
        bg[:] = (wall_tone - 10, wall_tone, wall_tone + 8)
        floor_y = int(h * 0.72)
        bg[floor_y:, :] = (78, 92, 115)
        cv2.line(bg, (0, floor_y), (w, floor_y), (55, 60, 72), 2)
        # Window or shelf geometry
        wx1, wy1 = int(w * 0.12), int(h * 0.14)
        cv2.rectangle(bg, (wx1, wy1), (wx1 + 68, wy1 + 78), (220, 210, 185), -1)
        cv2.rectangle(bg, (wx1, wy1), (wx1 + 68, wy1 + 78), (90, 90, 95), 3)
    else:  # industrial / sunset distractor
        top = np.array([150, 115, 130], dtype=np.float32)
        bot = np.array([195, 175, 185], dtype=np.float32)
        sky = top * (1 - y_grad) + bot * y_grad
        bg = np.broadcast_to(sky[:, None, :], (h, w, 3)).astype(np.uint8).copy()
        bg[int(h * 0.65) :, :] = (82, 82, 86)
        cv2.rectangle(bg, (24, int(h * 0.35)), (92, int(h * 0.65)), (108, 102, 98), -1)
        cv2.rectangle(bg, (140, int(h * 0.42)), (225, int(h * 0.65)), (96, 92, 90), -1)

    # Subtle sensor texture
    noise = rng.normal(0, 3.5, size=(h, w, 3)).astype(np.float32)
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return bg


def _add_hard_distractors(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add fire/smoke-colored non-hazard objects (warm lights, orange signs, white clouds) to normal scenes."""
    out = img.copy()
    h, w = out.shape[:2]
    choice = int(rng.integers(0, 3))
    if choice == 0:
        # Warm sunset orb / streetlight with clean smooth boundary (unlike turbulent fire)
        cx, cy = int(rng.integers(45, w - 45)), int(rng.integers(30, int(h * 0.45)))
        r = int(rng.integers(14, 24))
        cv2.circle(out, (cx, cy), r, (40, 155, 245), -1)
    elif choice == 1:
        # Solid orange/red safety sign or vehicle
        x1 = int(rng.integers(30, w - 80))
        y1 = int(rng.integers(int(h * 0.5), h - 45))
        cv2.rectangle(out, (x1, y1), (x1 + 44, y1 + 28), (30, 85, 225), -1)
    else:
        # Crisp bright white cloud band
        cx, cy = int(rng.integers(55, w - 55)), int(rng.integers(25, 70))
        cv2.ellipse(out, (cx, cy), (42, 16), 0, 0, 360, (242, 242, 244), -1)
    return out


def _render_fire(
    img: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Render turbulent multi-layered flames and return bounding box (x1, y1, x2, y2)."""
    h, w = img.shape[:2]
    cx = int(rng.integers(int(w * 0.25), int(w * 0.75)))
    base_y = int(rng.integers(int(h * 0.55), int(h * 0.88)))
    flame_w = int(rng.integers(46, 86))
    flame_h = int(rng.integers(68, 120))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = _fractal_noise(h, w, rng)

    # Tapered teardrop flame envelope perturbed by fractal turbulence
    dy = (base_y - yy) / max(1.0, float(flame_h))
    taper = np.clip(1.0 - 0.65 * np.clip(dy, 0.0, 1.2), 0.15, 1.0)
    dx = (xx - cx) / (max(1.0, float(flame_w) * 0.55) * taper)

    dist = np.sqrt(dx ** 2 + ((dy - 0.38) / 0.58) ** 2)
    turbulence = (noise - 0.5) * 0.58
    intensity = np.clip(1.05 - (dist + turbulence), 0.0, 1.0)
    intensity *= (dy >= -0.12) & (dy <= 1.15)

    # Flame color gradient: dark red -> bright orange -> yellow-white core
    flame_bgr = np.zeros((h, w, 3), dtype=np.float32)
    flame_bgr[..., 2] = np.clip(intensity * 1.9, 0.0, 1.0) * 255.0  # R
    flame_bgr[..., 1] = np.clip((intensity - 0.18) * 1.45, 0.0, 1.0) * 245.0  # G
    flame_bgr[..., 0] = np.clip((intensity - 0.62) * 2.1, 0.0, 1.0) * 210.0  # B

    # Soft orange glow halo around the flame
    glow = cv2.GaussianBlur(intensity, (25, 25), 0) * 0.35
    alpha = np.clip(np.maximum(intensity * 1.35, glow), 0.0, 0.96)[..., None]

    blended = img.astype(np.float32) * (1.0 - alpha) + flame_bgr * alpha
    out = np.clip(blended, 0, 255).astype(np.uint8)

    mask = (intensity > 0.22).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return out, (max(0, cx - 25), max(0, base_y - 60), min(w - 1, cx + 25), base_y)
    return out, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _render_smoke(
    img: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Render billowing translucent grayish-white smoke plume and return bounding box."""
    h, w = img.shape[:2]
    cx = int(rng.integers(int(w * 0.25), int(w * 0.75)))
    base_y = int(rng.integers(int(h * 0.55), int(h * 0.85)))
    plume_w = int(rng.integers(58, 105))
    plume_h = int(rng.integers(85, 145))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = _fractal_noise(h, w, rng)

    dy = (base_y - yy) / max(1.0, float(plume_h))
    spread = 0.45 + 0.75 * np.clip(dy, 0.0, 1.2)
    dx = (xx - (cx + np.sin(dy * 4.0) * 10.0)) / (max(1.0, float(plume_w) * 0.55) * spread)

    dist = np.sqrt(dx ** 2 + ((dy - 0.45) / 0.62) ** 2)
    density = np.clip(0.92 - (dist + (noise - 0.5) * 0.65), 0.0, 0.85)
    density *= (dy >= -0.05) & (dy <= 1.25)
    density = cv2.GaussianBlur(density, (11, 11), 0)

    # Smoke shade varies from charcoal gray to bright light-gray
    base_shade = float(rng.uniform(130.0, 215.0))
    smoke_layer = np.zeros((h, w, 3), dtype=np.float32)
    shade_map = base_shade + (noise - 0.5) * 45.0
    smoke_layer[..., 0] = np.clip(shade_map + 4.0, 90, 238)
    smoke_layer[..., 1] = np.clip(shade_map + 2.0, 90, 238)
    smoke_layer[..., 2] = np.clip(shade_map, 90, 238)

    alpha = np.clip(density * 1.15, 0.0, 0.88)[..., None]
    blended = img.astype(np.float32) * (1.0 - alpha) + smoke_layer * alpha
    out = np.clip(blended, 0, 255).astype(np.uint8)

    mask = (density > 0.22).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return out, (max(0, cx - 35), max(0, base_y - 80), min(w - 1, cx + 35), base_y)
    return out, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def generate_synthetic_dataset(
    output_dir: Path = RAW_DATA_DIR,
    samples_per_class: int = 120,
    image_size: Tuple[int, int] = (256, 256),
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    """Generate a synthetic Fire, Smoke, and Normal benchmark dataset with bounding boxes."""
    output_dir = Path(output_dir)
    ann_path = output_dir / "annotations.json"
    if ann_path.exists() and not overwrite:
        return output_dir

    rng = np.random.default_rng(seed)
    scenes = ("forest", "urban_night", "indoor", "industrial")
    annotations: Dict[str, List[Dict[str, object]]] = {}

    w, h = image_size
    for cls_name in CLASSES:
        cls_dir = output_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(samples_per_class):
            scene = scenes[idx % len(scenes)]
            img = _create_scene_background(h, w, scene, rng)
            boxes: List[Dict[str, object]] = []

            if cls_name == "normal":
                if rng.random() < 0.55:
                    img = _add_hard_distractors(img, rng)
            elif cls_name == "fire":
                # 35% of fire scenes also include subtle rising smoke
                if rng.random() < 0.35:
                    img, sbox = _render_smoke(img, rng)
                    boxes.append({"bbox": list(sbox), "class": "smoke"})
                img, fbox = _render_fire(img, rng)
                boxes.append({"bbox": list(fbox), "class": "fire"})
            elif cls_name == "smoke":
                img, sbox = _render_smoke(img, rng)
                boxes.append({"bbox": list(sbox), "class": "smoke"})

            filename = f"{cls_name}_{idx:04d}.jpg"
            save_path = cls_dir / filename
            cv2.imwrite(str(save_path), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
            annotations[f"{cls_name}/{filename}"] = boxes

    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2)
    return output_dir


def discover_dataset(data_dir: Path = RAW_DATA_DIR) -> List[SampleRecord]:
    """Discover images organized under class subdirectories (normal/, fire/, smoke/)."""
    data_dir = Path(data_dir)
    ann_path = data_dir / "annotations.json"
    ann_map: Dict[str, List[Dict[str, object]]] = {}
    if ann_path.exists():
        with open(ann_path, "r", encoding="utf-8") as f:
            ann_map = json.load(f)

    records: List[SampleRecord] = []
    for cls_name in CLASSES:
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel_key = f"{cls_name}/{img_path.name}"
            raw_boxes = ann_map.get(rel_key, [])
            boxes = [
                (int(b["bbox"][0]), int(b["bbox"][1]), int(b["bbox"][2]), int(b["bbox"][3]), str(b["class"]))
                for b in raw_boxes
            ]
            records.append(
                SampleRecord(
                    path=img_path,
                    label_name=cls_name,
                    label_idx=CLASS_TO_IDX[cls_name],
                    boxes=boxes,
                )
            )
    if not records:
        raise RuntimeError(f"No labeled images found under {data_dir}. Expected subfolders: {CLASSES}")
    return records


def split_records(
    records: Sequence[SampleRecord],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """Create stratified train / validation / test splits."""
    labels = [r.label_idx for r in records]
    train_val, test_recs = train_test_split(
        list(records), test_size=test_ratio, stratify=labels, random_state=seed
    )
    train_val_labels = [r.label_idx for r in train_val]
    relative_val = val_ratio / (1.0 - test_ratio)
    train_recs, val_recs = train_test_split(
        train_val, test_size=relative_val, stratify=train_val_labels, random_state=seed
    )
    return train_recs, val_recs, test_recs


class FireSmokeTorchDataset(Dataset):
    """PyTorch Dataset returning preprocessed RGB tensor, OpenCV feature vector, and class label."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        preprocess_cfg: Optional[PreprocessConfig] = None,
        augment: bool = False,
        feature_mean: Optional[np.ndarray] = None,
        feature_std: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.cfg = preprocess_cfg or PreprocessConfig()
        self.augment = augment
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        rec = self.records[idx]
        img = load_image(rec.path)
        if self.augment:
            img = augment_image_bgr(img, self.rng)

        prep = preprocess_image(img, self.cfg)
        rgb = prep.enhanced_rgb.astype(np.float32) / 255.0
        # ImageNet-style normalization for stable gradient flow
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb = (rgb - mean) / std
        img_tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).float()

        feat = extract_feature_vector(prep)
        if self.feature_mean is not None and self.feature_std is not None:
            feat = (feat - self.feature_mean) / np.maximum(self.feature_std, 1e-5)
        feat_tensor = torch.from_numpy(feat).float()

        return img_tensor, feat_tensor, rec.label_idx
