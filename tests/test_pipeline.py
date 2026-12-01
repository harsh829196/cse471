"""Unit and integration tests for the Fire and Smoke Detection System."""

from pathlib import Path

import numpy as np
import torch

from src.config import CLASSES, PreprocessConfig
from src.dataset import generate_synthetic_dataset
from src.detect import DetectionBox, FireSmokeDetector, compute_iou, non_max_suppression
from src.features import FEATURE_DIM, extract_feature_vector
from src.models import build_model
from src.preprocessing import preprocess_image


def test_preprocessing_and_feature_extraction() -> None:
    rng = np.random.default_rng(7)
    dummy_bgr = rng.integers(0, 255, size=(180, 240, 3), dtype=np.uint8)
    # Paint a bright flame-like region
    dummy_bgr[60:130, 80:150] = (10, 130, 245)

    prep = preprocess_image(dummy_bgr, PreprocessConfig())
    assert prep.enhanced_rgb.shape == (224, 224, 3)
    assert prep.fire_mask.shape == (224, 224)
    assert prep.smoke_mask.shape == (224, 224)
    assert np.any(prep.fire_mask > 0)

    vec = extract_feature_vector(prep)
    assert vec.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(vec))


def test_deep_models_forward_and_detector() -> None:
    x = torch.randn(2, 3, 224, 224)
    f = torch.randn(2, FEATURE_DIM)

    for model_name in ("cnn", "hybrid", "resnet18"):
        model = build_model(model_name, num_classes=len(CLASSES), feature_dim=FEATURE_DIM)
        logits = model(x, f)
        assert logits.shape == (2, len(CLASSES))

    hybrid = build_model("hybrid", num_classes=len(CLASSES), feature_dim=FEATURE_DIM)
    detector = FireSmokeDetector(model=hybrid, model_name="hybrid")
    img = np.full((256, 256, 3), 120, dtype=np.uint8)
    out = detector.detect_image(img)
    assert out.predicted_label in CLASSES
    assert abs(sum(out.probabilities.values()) - 1.0) < 1e-4


def test_iou_and_nms() -> None:
    assert abs(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    boxes = [
        DetectionBox(10, 10, 60, 60, "fire", 0.92, "proposal"),
        DetectionBox(12, 12, 58, 58, "fire", 0.75, "proposal"),
        DetectionBox(120, 120, 180, 180, "smoke", 0.81, "proposal"),
    ]
    kept = non_max_suppression(boxes, iou_threshold=0.35)
    assert len(kept) == 2
    assert kept[0].confidence == 0.92


def test_synthetic_dataset_generation(tmp_path: Path) -> None:
    out_dir = generate_synthetic_dataset(
        output_dir=tmp_path / "synth", samples_per_class=4, overwrite=True
    )
    assert (out_dir / "annotations.json").exists()
    for cls_name in CLASSES:
        imgs = list((out_dir / cls_name).glob("*.jpg"))
        assert len(imgs) == 4


def test_flask_web_endpoints() -> None:
    import base64
    import io
    import cv2
    from app import app

    client = app.test_client()

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert b"PyroSight CV" in res_index.data

    res_status = client.get("/api/status")
    assert res_status.status_code == 200
    status_json = res_status.get_json()
    assert "checkpoints" in status_json

    res_samples = client.get("/api/samples")
    assert res_samples.status_code == 200
    samples = res_samples.get_json()["samples"]

    if status_json["checkpoints"]:
        # Test /api/detect with an uploaded synthetic image
        img = np.full((128, 128, 3), 120, dtype=np.uint8)
        img[30:90, 40:90] = (15, 130, 245)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        res_det = client.post(
            "/api/detect",
            data={
                "file": (io.BytesIO(buf.tobytes()), "test_fire.jpg"),
                "checkpoint": status_json["checkpoints"][0],
                "conf_threshold": "0.45",
            },
            content_type="multipart/form-data",
        )
        assert res_det.status_code == 200
        det_json = res_det.get_json()
        assert det_json["predicted_label"] in CLASSES
        assert len(det_json["preprocessing_panels"]) == 6
        assert len(det_json["key_features"]) > 0

        # Test /api/detect-frame for live camera endpoint
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        res_frame = client.post(
            "/api/detect-frame",
            json={"image": f"data:image/jpeg;base64,{b64}", "checkpoint": status_json["checkpoints"][0]},
        )
        assert res_frame.status_code == 200
        assert res_frame.get_json()["predicted_label"] in CLASSES

    if samples:
        res_sample_img = client.get(samples[0]["url"])
        assert res_sample_img.status_code == 200

