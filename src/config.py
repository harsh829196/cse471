"""Central configuration for the Fire and Smoke Detection System."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PLOT_DIR = OUTPUT_DIR / "plots"

CLASSES: Tuple[str, ...] = ("normal", "fire", "smoke")
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}


@dataclass
class PreprocessConfig:
    """Parameters for OpenCV preprocessing and ROI segmentation."""

    image_size: Tuple[int, int] = (224, 224)
    denoise_method: str = "bilateral"  # 'gaussian', 'bilateral', 'median', or 'none'
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    apply_white_balance: bool = True

    # HSV thresholds for fire/flame detection (OpenCV Hue range: 0..179)
    fire_hsv_lower1: Tuple[int, int, int] = (0, 85, 135)
    fire_hsv_upper1: Tuple[int, int, int] = (28, 255, 255)
    fire_hsv_lower2: Tuple[int, int, int] = (165, 85, 135)
    fire_hsv_upper2: Tuple[int, int, int] = (179, 255, 255)

    # YCrCb fire rule thresholds (Celik et al. inspired)
    ycrcb_cr_min: int = 140
    ycrcb_cb_max: int = 128

    # HSV + RGB rules for smoke detection (low saturation, mid-to-high value, neutral RGB spread)
    smoke_sat_max: int = 65
    smoke_val_min: int = 85
    smoke_val_max: int = 242
    smoke_rgb_spread_max: int = 38

    # Morphology and region proposal filtering
    morph_kernel_size: int = 5
    min_region_area_ratio: float = 0.005


@dataclass
class TrainConfig:
    """Parameters for deep-learning and baseline model training."""

    seed: int = 42
    batch_size: int = 32
    epochs: int = 18
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.15
    test_split: float = 0.15
    num_workers: int = 0
    dropout: float = 0.3
    early_stopping_patience: int = 6
    device: str = "auto"


@dataclass
class DetectionConfig:
    """Parameters for bounding-box detection and inference."""

    conf_threshold: float = 0.45
    nms_iou_threshold: float = 0.35
    min_box_size: int = 18
    use_sliding_window_fallback: bool = True
    window_sizes: Tuple[int, ...] = field(default_factory=lambda: (96, 144))
    window_stride: int = 48
