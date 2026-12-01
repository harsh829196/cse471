"""Flask web application for the Fire & Smoke Detection System."""

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.config import (
    CHECKPOINT_DIR,
    CLASSES,
    DetectionConfig,
    OUTPUT_DIR,
    PLOT_DIR,
    PreprocessConfig,
    RAW_DATA_DIR,
)
from src.detect import FireSmokeDetector, InferenceOutput
from src.features import extract_feature_dict
from src.preprocessing import render_preprocessing_panel
from src.train import resolve_device

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB max upload

_DEVICE = resolve_device("auto")
_DETECTOR_CACHE: Dict[str, FireSmokeDetector] = {}


def _list_checkpoints() -> List[str]:
    if not CHECKPOINT_DIR.exists():
        return []
    return sorted(p.name for p in CHECKPOINT_DIR.glob("*_best.pt"))


def _get_detector(
    checkpoint_name: Optional[str],
    prep_cfg: PreprocessConfig,
    det_cfg: DetectionConfig,
) -> FireSmokeDetector:
    available = _list_checkpoints()
    if not available:
        raise FileNotFoundError(
            "No trained PyTorch checkpoints found in outputs/checkpoints/. Run `python3 main.py run-all` first."
        )
    chosen = checkpoint_name if checkpoint_name in available else (
        "hybrid_best.pt" if "hybrid_best.pt" in available else available[0]
    )
    ckpt_path = (CHECKPOINT_DIR / chosen).resolve()
    key = str(ckpt_path)
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = FireSmokeDetector.from_checkpoint(ckpt_path, device=_DEVICE)

    detector = _DETECTOR_CACHE[key]
    detector.prep_cfg = prep_cfg
    detector.det_cfg = det_cfg
    return detector


def _encode_bgr(img_bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Failed to encode image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _encode_rgb(img_rgb: np.ndarray, quality: int = 90) -> str:
    return _encode_bgr(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), quality=quality)


def _decode_data_url(data_url: str) -> np.ndarray:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image payload.")
    return img


def _parse_configs(source: Dict[str, object]) -> tuple[PreprocessConfig, DetectionConfig, Optional[str]]:
    denoise = str(source.get("denoise_method", "bilateral"))
    if denoise not in {"bilateral", "gaussian", "median", "none"}:
        denoise = "bilateral"

    clahe_clip = float(np.clip(float(source.get("clahe_clip_limit", 2.0)), 0.5, 6.0))
    wb_raw = source.get("apply_white_balance", True)
    apply_wb = wb_raw if isinstance(wb_raw, bool) else str(wb_raw).lower() in {"true", "1", "yes", "on"}

    conf_thresh = float(np.clip(float(source.get("conf_threshold", 0.45)), 0.15, 0.95))
    nms_thresh = float(np.clip(float(source.get("nms_threshold", 0.35)), 0.10, 0.85))
    checkpoint = source.get("checkpoint")
    checkpoint_str = str(checkpoint) if checkpoint else None

    prep_cfg = PreprocessConfig(
        denoise_method=denoise,
        clahe_clip_limit=clahe_clip,
        apply_white_balance=apply_wb,
    )
    det_cfg = DetectionConfig(conf_threshold=conf_thresh, nms_iou_threshold=nms_thresh)
    return prep_cfg, det_cfg, checkpoint_str


def _serialize_inference(
    img_bgr: np.ndarray,
    out: InferenceOutput,
    include_panels: bool = True,
) -> Dict[str, object]:
    h, w = img_bgr.shape[:2]
    alert_map = {
        "fire": {"level": "FIRE ALERT", "severity": "danger"},
        "smoke": {"level": "SMOKE WARNING", "severity": "warning"},
        "normal": {"level": "ALL CLEAR", "severity": "safe"},
    }
    alert = alert_map.get(out.predicted_label, {"level": "UNKNOWN", "severity": "safe"})

    feat_dict = extract_feature_dict(out.preprocessed)
    key_feature_keys = [
        "fire_mask_ratio",
        "smoke_mask_ratio",
        "mean_cr_minus_cb",
        "warm_hue_ratio",
        "gray_neutral_ratio",
        "mean_saturation",
        "mean_value",
        "sobel_grad_mean",
        "laplacian_var",
        "canny_edge_density",
        "fire_contour_count",
        "fire_max_area_ratio",
        "smoke_contour_count",
        "smoke_max_area_ratio",
    ]
    key_features = [
        {"name": k, "value": round(float(feat_dict[k]), 5)}
        for k in key_feature_keys
        if k in feat_dict
    ]

    payload: Dict[str, object] = {
        "predicted_label": out.predicted_label,
        "probabilities": {k: round(v, 5) for k, v in out.probabilities.items()},
        "alert": alert,
        "inference_ms": round(out.inference_ms, 2),
        "image_size": {"width": int(w), "height": int(h)},
        "detections": [
            {
                "x1": d.x1,
                "y1": d.y1,
                "x2": d.x2,
                "y2": d.y2,
                "label": d.label,
                "confidence": round(float(d.confidence), 4),
                "source": d.source,
            }
            for d in out.detections
        ],
        "proposals_count": len(out.preprocessed.proposals),
        "key_features": key_features,
    }

    if include_panels:
        panels = render_preprocessing_panel(out.preprocessed)
        payload["original_image"] = _encode_bgr(img_bgr)
        payload["preprocessing_panels"] = [
            {"title": title, "image": _encode_rgb(rgb)} for title, rgb in panels.items()
        ]
    return payload


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    eval_report = None
    report_path = OUTPUT_DIR / "evaluation_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            eval_report = json.load(f)

    plots = sorted(p.name for p in PLOT_DIR.glob("*.png")) if PLOT_DIR.exists() else []
    return jsonify(
        {
            "device": str(_DEVICE),
            "classes": list(CLASSES),
            "checkpoints": _list_checkpoints(),
            "evaluation_report": eval_report,
            "plots": plots,
        }
    )


@app.route("/api/samples", methods=["GET"])
def api_samples():
    samples: List[Dict[str, str]] = []
    if RAW_DATA_DIR.exists():
        for cls_name in ("fire", "smoke", "normal"):
            cls_dir = RAW_DATA_DIR / cls_name
            if not cls_dir.exists():
                continue
            files = sorted(
                p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            # Pick a few spread across the class
            for p in files[:6]:
                samples.append(
                    {
                        "class": cls_name,
                        "filename": p.name,
                        "rel_path": f"{cls_name}/{p.name}",
                        "url": f"/api/sample-image/{cls_name}/{p.name}",
                    }
                )
    return jsonify({"samples": samples})


@app.route("/api/sample-image/<cls_name>/<filename>", methods=["GET"])
def api_sample_image(cls_name: str, filename: str):
    if cls_name not in CLASSES:
        return jsonify({"error": "Invalid class name"}), 404
    target_dir = (RAW_DATA_DIR / cls_name).resolve()
    target_file = (target_dir / filename).resolve()
    if not target_file.is_relative_to(target_dir) or not target_file.is_file():
        return jsonify({"error": "Sample not found"}), 404
    return send_from_directory(target_dir, target_file.name)


@app.route("/api/plot/<filename>", methods=["GET"])
def api_plot(filename: str):
    plot_dir = PLOT_DIR.resolve()
    target_file = (plot_dir / filename).resolve()
    if not target_file.is_relative_to(plot_dir) or not target_file.is_file():
        return jsonify({"error": "Plot not found"}), 404
    return send_from_directory(plot_dir, target_file.name)


@app.route("/api/detect", methods=["POST"])
def api_detect():
    try:
        form_data: Dict[str, object] = dict(request.form)
        if request.is_json:
            form_data.update(request.get_json(silent=True) or {})

        prep_cfg, det_cfg, ckpt_name = _parse_configs(form_data)
        detector = _get_detector(ckpt_name, prep_cfg, det_cfg)

        img_bgr: Optional[np.ndarray] = None
        if "file" in request.files and request.files["file"].filename:
            raw_bytes = np.frombuffer(request.files["file"].read(), dtype=np.uint8)
            img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        elif form_data.get("sample_rel"):
            rel = str(form_data["sample_rel"])
            candidate = (RAW_DATA_DIR / rel).resolve()
            if not candidate.is_relative_to(RAW_DATA_DIR.resolve()) or not candidate.is_file():
                return jsonify({"error": "Selected sample image not found."}), 404
            img_bgr = cv2.imread(str(candidate), cv2.IMREAD_COLOR)

        if img_bgr is None:
            return jsonify({"error": "Please upload an image or pick a sample image."}), 400

        out = detector.detect_image(img_bgr)
        return jsonify(_serialize_inference(img_bgr, out, include_panels=True))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Detection failed: {exc}"}), 500


@app.route("/api/detect-frame", methods=["POST"])
def api_detect_frame():
    try:
        body = request.get_json(silent=True) or {}
        if "image" not in body:
            return jsonify({"error": "Missing image payload."}), 400

        prep_cfg, det_cfg, ckpt_name = _parse_configs(body)
        detector = _get_detector(ckpt_name, prep_cfg, det_cfg)
        img_bgr = _decode_data_url(str(body["image"]))
        out = detector.detect_image(img_bgr)
        return jsonify(_serialize_inference(img_bgr, out, include_panels=False))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
