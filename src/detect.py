"""Fire and Smoke bounding-box detection & inference engine."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from src.config import (
    CLASSES,
    DetectionConfig,
    IDX_TO_CLASS,
    PreprocessConfig,
)
from src.features import extract_feature_vector
from src.models import build_model
from src.preprocessing import PreprocessedResult, preprocess_image


@dataclass
class DetectionBox:
    """Single detected fire or smoke bounding box in original image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float
    source: str  # 'proposal' or 'sliding_window'


@dataclass
class InferenceOutput:
    """Frame-level classification probabilities and localized bounding boxes."""

    predicted_label: str
    probabilities: Dict[str, float]
    detections: List[DetectionBox]
    preprocessed: PreprocessedResult
    inference_ms: float


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def non_max_suppression(
    boxes: Sequence[DetectionBox],
    iou_threshold: float = 0.35,
) -> List[DetectionBox]:
    """Class-aware Non-Maximum Suppression."""
    kept: List[DetectionBox] = []
    for cls_name in ("fire", "smoke"):
        cls_boxes = sorted(
            [b for b in boxes if b.label == cls_name],
            key=lambda b: b.confidence,
            reverse=True,
        )
        while cls_boxes:
            best = cls_boxes.pop(0)
            kept.append(best)
            cls_boxes = [
                other
                for other in cls_boxes
                if compute_iou(
                    (best.x1, best.y1, best.x2, best.y2),
                    (other.x1, other.y1, other.x2, other.y2),
                )
                < iou_threshold
            ]
    kept.sort(key=lambda b: b.confidence, reverse=True)
    return kept


def _map_box_to_original(
    box: Tuple[int, int, int, int],
    scale_info: Tuple[float, int, int],
    orig_shape: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Convert letterbox-resized coordinates back to original image pixels."""
    scale, pad_left, pad_top = scale_info
    orig_h, orig_w = orig_shape
    x1, y1, x2, y2 = box
    ox1 = int(np.clip(round((x1 - pad_left) / max(scale, 1e-6)), 0, orig_w - 1))
    oy1 = int(np.clip(round((y1 - pad_top) / max(scale, 1e-6)), 0, orig_h - 1))
    ox2 = int(np.clip(round((x2 - pad_left) / max(scale, 1e-6)), 0, orig_w - 1))
    oy2 = int(np.clip(round((y2 - pad_top) / max(scale, 1e-6)), 0, orig_h - 1))
    return ox1, oy1, max(ox1 + 1, ox2), max(oy1 + 1, oy2)


def _to_model_inputs(
    prep: PreprocessedResult,
    feature_mean: Optional[np.ndarray],
    feature_std: Optional[np.ndarray],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rgb = prep.enhanced_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    img_t = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0).float().to(device)

    feat = extract_feature_vector(prep)
    if feature_mean is not None and feature_std is not None:
        feat = (feat - feature_mean) / np.maximum(feature_std, 1e-5)
    feat_t = torch.from_numpy(feat).unsqueeze(0).float().to(device)
    return img_t, feat_t


class FireSmokeDetector:
    """Combines OpenCV ROI proposals and deep-learning scoring for fire/smoke detection."""

    def __init__(
        self,
        model: torch.nn.Module,
        model_name: str = "hybrid",
        feature_mean: Optional[np.ndarray] = None,
        feature_std: Optional[np.ndarray] = None,
        preprocess_cfg: Optional[PreprocessConfig] = None,
        detection_cfg: Optional[DetectionConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.prep_cfg = preprocess_cfg or PreprocessConfig()
        self.det_cfg = detection_cfg or DetectionConfig()
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        device: Optional[torch.device] = None,
    ) -> "FireSmokeDetector":
        """Load a saved PyTorch checkpoint and return a ready FireSmokeDetector."""
        dev = device or torch.device("cpu")
        ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        model_name = ckpt["model_name"]
        model = build_model(model_name=model_name, dropout=ckpt.get("dropout", 0.3))
        model.load_state_dict(ckpt["model_state_dict"])
        feat_mean = ckpt.get("feature_mean")
        feat_std = ckpt.get("feature_std")
        return cls(
            model=model,
            model_name=model_name,
            feature_mean=np.array(feat_mean, dtype=np.float32) if feat_mean is not None else None,
            feature_std=np.array(feat_std, dtype=np.float32) if feat_std is not None else None,
            device=dev,
        )

    @torch.no_grad()
    def _score_crop(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        prep = preprocess_image(crop_bgr, self.prep_cfg)
        img_t, feat_t = _to_model_inputs(prep, self.feature_mean, self.feature_std, self.device)
        logits = self.model(img_t, feat_t)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

    @torch.no_grad()
    def detect_image(self, image_bgr: np.ndarray) -> InferenceOutput:
        """Run full-frame classification and localized bounding-box detection."""
        import time

        t0 = time.perf_counter()
        prep = preprocess_image(image_bgr, self.prep_cfg)
        img_t, feat_t = _to_model_inputs(prep, self.feature_mean, self.feature_std, self.device)
        logits = self.model(img_t, feat_t)
        probs_arr = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        probabilities = {CLASSES[i]: float(probs_arr[i]) for i in range(len(CLASSES))}
        pred_idx = int(np.argmax(probs_arr))
        predicted_label = IDX_TO_CLASS[pred_idx]

        h_r, w_r = prep.resized_bgr.shape[:2]
        orig_h, orig_w = image_bgr.shape[:2]
        raw_boxes: List[DetectionBox] = []

        # 1. Score OpenCV color/morphology ROI proposals
        for prop in prep.proposals:
            x1, y1, x2, y2 = prop.bbox
            if (x2 - x1) < self.det_cfg.min_box_size or (y2 - y1) < self.det_cfg.min_box_size:
                continue
            pad_x = max(8, int(0.18 * (x2 - x1)))
            pad_y = max(8, int(0.18 * (y2 - y1)))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w_r, x2 + pad_x)
            cy2 = min(h_r, y2 + pad_y)
            crop = prep.resized_bgr[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            crop_probs = self._score_crop(crop)
            # Evaluate fire and smoke confidence independently
            for hazard_cls in ("fire", "smoke"):
                conf = crop_probs[hazard_cls]
                if conf >= self.det_cfg.conf_threshold:
                    ox1, oy1, ox2, oy2 = _map_box_to_original(
                        (x1, y1, x2, y2), prep.scale_info, (orig_h, orig_w)
                    )
                    raw_boxes.append(
                        DetectionBox(
                            x1=ox1,
                            y1=oy1,
                            x2=ox2,
                            y2=oy2,
                            label=hazard_cls,
                            confidence=conf,
                            source="proposal",
                        )
                    )

        # 2. Sliding-window fallback when frame is hazardous but proposals missed
        if (
            self.det_cfg.use_sliding_window_fallback
            and predicted_label in ("fire", "smoke")
            and not raw_boxes
        ):
            stride = self.det_cfg.window_stride
            for win in self.det_cfg.window_sizes:
                if win > min(h_r, w_r):
                    continue
                for y in range(0, h_r - win + 1, stride):
                    for x in range(0, w_r - win + 1, stride):
                        crop = prep.resized_bgr[y : y + win, x : x + win]
                        crop_probs = self._score_crop(crop)
                        conf = crop_probs[predicted_label]
                        if conf >= self.det_cfg.conf_threshold:
                            ox1, oy1, ox2, oy2 = _map_box_to_original(
                                (x, y, x + win, y + win), prep.scale_info, (orig_h, orig_w)
                            )
                            raw_boxes.append(
                                DetectionBox(
                                    x1=ox1,
                                    y1=oy1,
                                    x2=ox2,
                                    y2=oy2,
                                    label=predicted_label,
                                    confidence=conf,
                                    source="sliding_window",
                                )
                            )

        final_boxes = non_max_suppression(raw_boxes, self.det_cfg.nms_iou_threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return InferenceOutput(
            predicted_label=predicted_label,
            probabilities=probabilities,
            detections=final_boxes,
            preprocessed=prep,
            inference_ms=elapsed_ms,
        )


def draw_detections(image_bgr: np.ndarray, output: InferenceOutput) -> np.ndarray:
    """Overlay predicted class banner and localized fire/smoke bounding boxes."""
    canvas = image_bgr.copy()
    colors = {"fire": (0, 65, 255), "smoke": (235, 200, 50), "normal": (60, 190, 75)}

    for box in output.detections:
        col = colors.get(box.label, (255, 255, 255))
        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), col, 2)
        text = f"{box.label.upper()} {box.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty1 = max(0, box.y1 - th - 8)
        cv2.rectangle(canvas, (box.x1, ty1), (box.x1 + tw + 8, ty1 + th + 6), col, -1)
        cv2.putText(
            canvas,
            text,
            (box.x1 + 4, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    banner_col = colors.get(output.predicted_label, (200, 200, 200))
    top_prob = output.probabilities[output.predicted_label]
    status = f"STATUS: {output.predicted_label.upper()} ({top_prob * 100:.1f}%) | {output.inference_ms:.1f}ms"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        canvas, status, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, banner_col, 1, cv2.LINE_AA
    )
    return canvas


def detect_video(
    detector: FireSmokeDetector,
    video_path: Path,
    output_path: Optional[Path] = None,
    max_frames: Optional[int] = None,
) -> Dict[str, object]:
    """Process a video file frame-by-frame with optional annotated video output."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_counts = {"normal": 0, "fire": 0, "smoke": 0}
    total_frames = 0
    total_ms = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out = detector.detect_image(frame)
            frame_counts[out.predicted_label] += 1
            total_frames += 1
            total_ms += out.inference_ms

            if writer is not None:
                writer.write(draw_detections(frame, out))
            if max_frames is not None and total_frames >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return {
        "total_frames": total_frames,
        "class_counts": frame_counts,
        "avg_inference_ms": total_ms / max(1, total_frames),
        "output_video": str(output_path) if output_path else None,
    }
