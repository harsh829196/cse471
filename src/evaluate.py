"""Model evaluation, localization mAP/IoU metrics, and report plotting suite."""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import joblib
import matplotlib
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import CLASSES, OUTPUT_DIR, PreprocessConfig
from src.dataset import FireSmokeTorchDataset, SampleRecord
from src.detect import FireSmokeDetector, compute_iou, draw_detections
from src.features import FEATURE_NAMES
from src.models import build_model
from src.preprocessing import load_image, preprocess_image, render_preprocessing_panel
from src.train import resolve_device


def _load_manifest_split(manifest_path: Path, split_name: str) -> List[SampleRecord]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        raw = json.load(f)[split_name]
    return [
        SampleRecord(
            path=Path(item["path"]),
            label_name=str(item["label_name"]),
            label_idx=int(item["label_idx"]),
            boxes=[
                (int(b[0]), int(b[1]), int(b[2]), int(b[3]), str(b[4]))
                for b in item.get("boxes", [])
            ],
        )
        for item in raw
    ]


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    latency_ms: float,
) -> Dict[str, object]:
    y_pred = np.argmax(y_probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    report = classification_report(
        y_true, y_pred, target_names=list(CLASSES), output_dict=True, zero_division=0
    )

    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    try:
        roc_auc_macro = float(roc_auc_score(y_bin, y_probs, average="macro", multi_class="ovr"))
    except ValueError:
        roc_auc_macro = 0.0
    try:
        pr_auc_macro = float(average_precision_score(y_bin, y_probs, average="macro"))
    except ValueError:
        pr_auc_macro = 0.0

    return {
        "accuracy": acc,
        "precision_macro": float(prec_m),
        "recall_macro": float(rec_m),
        "f1_macro": float(f1_m),
        "precision_weighted": float(prec_w),
        "recall_weighted": float(rec_w),
        "f1_weighted": float(f1_w),
        "roc_auc_macro": roc_auc_macro,
        "pr_auc_macro": pr_auc_macro,
        "latency_ms_per_image": latency_ms,
        "fps": 1000.0 / max(latency_ms, 1e-4),
        "confusion_matrix": cm.tolist(),
        "per_class": {cls: report[cls] for cls in CLASSES if cls in report},
    }


def _evaluate_pytorch_model(
    ckpt_path: Path,
    test_recs: Sequence[SampleRecord],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    prep_cfg: PreprocessConfig,
    device: torch.device,
) -> Tuple[Dict[str, object], np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    model = build_model(model_name=model_name, dropout=ckpt.get("dropout", 0.3)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = FireSmokeTorchDataset(
        test_recs,
        preprocess_cfg=prep_cfg,
        augment=False,
        feature_mean=feat_mean,
        feature_std=feat_std,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for imgs, feats, labels in loader:
            logits = model(imgs.to(device), feats.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_recs))

    y_probs = np.vstack(all_probs)
    y_true = np.concatenate(all_labels)
    metrics = _compute_classification_metrics(y_true, y_probs, elapsed_ms)
    return metrics, y_probs


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_localization(
    detector: FireSmokeDetector,
    test_recs: Sequence[SampleRecord],
    iou_threshold: float = 0.5,
) -> Dict[str, object]:
    """Evaluate bounding-box localization (Precision, Recall, Mean IoU, AP@0.5)."""
    annotated = [r for r in test_recs if r.boxes]
    if not annotated:
        return {"evaluated_images": 0, "note": "No bounding-box annotations found in test split."}

    preds_by_cls: Dict[str, List[Tuple[int, float, Tuple[int, int, int, int]]]] = {
        "fire": [],
        "smoke": [],
    }
    gts_by_cls: Dict[str, Dict[int, List[Tuple[int, int, int, int]]]] = {"fire": {}, "smoke": {}}

    for img_idx, rec in enumerate(test_recs):
        for bx1, by1, bx2, by2, bcls in rec.boxes:
            if bcls in gts_by_cls:
                gts_by_cls[bcls].setdefault(img_idx, []).append((bx1, by1, bx2, by2))

        img = load_image(rec.path)
        out = detector.detect_image(img)
        for box in out.detections:
            if box.label in preds_by_cls:
                preds_by_cls[box.label].append(
                    (img_idx, box.confidence, (box.x1, box.y1, box.x2, box.y2))
                )

    per_class_det: Dict[str, Dict[str, float]] = {}
    aps: List[float] = []
    all_ious: List[float] = []

    for cls_name in ("fire", "smoke"):
        preds = sorted(preds_by_cls[cls_name], key=lambda x: x[1], reverse=True)
        gt_dict = gts_by_cls[cls_name]
        total_gt = sum(len(v) for v in gt_dict.values())
        if total_gt == 0:
            continue

        matched = {img_i: np.zeros(len(boxes), dtype=bool) for img_i, boxes in gt_dict.items()}
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        cls_ious: List[float] = []

        for idx, (img_i, _conf, pbox) in enumerate(preds):
            gt_boxes = gt_dict.get(img_i, [])
            best_iou = 0.0
            best_gt = -1
            for g_idx, gbox in enumerate(gt_boxes):
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g_idx
            if best_iou >= iou_threshold and best_gt >= 0 and not matched[img_i][best_gt]:
                tp[idx] = 1.0
                matched[img_i][best_gt] = True
                cls_ious.append(best_iou)
                all_ious.append(best_iou)
            else:
                fp[idx] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(1, total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)
        ap = _compute_ap(recalls, precisions) if len(preds) > 0 else 0.0
        aps.append(ap)

        per_class_det[cls_name] = {
            "gt_count": float(total_gt),
            "pred_count": float(len(preds)),
            "tp": float(tp.sum()),
            "precision": float(tp.sum() / max(1, len(preds))),
            "recall": float(tp.sum() / max(1, total_gt)),
            "mean_iou": float(np.mean(cls_ious)) if cls_ious else 0.0,
            "ap_50": ap,
        }

    return {
        "iou_threshold": iou_threshold,
        "evaluated_hazard_images": len(annotated),
        "mAP_50": float(np.mean(aps)) if aps else 0.0,
        "mean_matched_iou": float(np.mean(all_ious)) if all_ious else 0.0,
        "per_class": per_class_det,
    }


def _plot_preprocessing_showcase(
    test_recs: Sequence[SampleRecord],
    prep_cfg: PreprocessConfig,
    plot_dir: Path,
) -> None:
    chosen: List[SampleRecord] = []
    for cls_name in ("fire", "smoke", "normal"):
        match = next((r for r in test_recs if r.label_name == cls_name), None)
        if match is not None:
            chosen.append(match)
    if not chosen:
        return

    cols = 6
    fig, axes = plt.subplots(len(chosen), cols, figsize=(18, 3.3 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, rec in enumerate(chosen):
        img = load_image(rec.path)
        prep = preprocess_image(img, prep_cfg)
        panels = render_preprocessing_panel(prep)
        for col_idx, (title, rgb_img) in enumerate(panels.items()):
            ax = axes[row_idx, col_idx]
            ax.imshow(rgb_img)
            if row_idx == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(rec.label_name.upper(), fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("OpenCV Preprocessing & ROI Segmentation Stages", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "preprocessing_showcase.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(history_path: Path, plot_dir: Path) -> None:
    if not history_path.exists():
        return
    with open(history_path, "r", encoding="utf-8") as f:
        histories = json.load(f)

    deep_keys = [k for k in histories if k != "rf_baseline" and "history" in histories[k]]
    if not deep_keys:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for k in deep_keys:
        h = histories[k]["history"]
        epochs = range(1, len(h["train_loss"]) + 1)
        ax1.plot(epochs, h["train_loss"], linestyle="--", label=f"{k.upper()} Train")
        ax1.plot(epochs, h["val_loss"], linewidth=2, label=f"{k.upper()} Val")
        ax2.plot(epochs, h["train_acc"], linestyle="--", label=f"{k.upper()} Train")
        ax2.plot(epochs, h["val_acc"], linewidth=2, label=f"{k.upper()} Val")

    ax1.set_title("Cross-Entropy Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.set_title("Classification Accuracy", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.suptitle("Deep-Learning Training & Validation Curves", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(metrics_by_model: Dict[str, Dict[str, object]], plot_dir: Path) -> None:
    names = list(metrics_by_model.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.4))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        cm = np.array(metrics_by_model[name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlOrRd",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            cbar=False,
            ax=ax,
        )
        acc = metrics_by_model[name]["accuracy"]
        ax.set_title(f"{name.upper()} (Acc: {acc:.3f})", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Test Set Confusion Matrices", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(
    y_true: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    plot_dir: Path,
) -> None:
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(15, 4.4))

    for cls_idx, cls_name in enumerate(CLASSES):
        ax = axes[cls_idx]
        for model_name, probs in probs_by_model.items():
            fpr, tpr, _ = roc_curve(y_bin[:, cls_idx], probs[:, cls_idx])
            auc_val = roc_auc_score(y_bin[:, cls_idx], probs[:, cls_idx])
            ax.plot(fpr, tpr, linewidth=2, label=f"{model_name.upper()} (AUC={auc_val:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_title(f"ROC: {cls_name.upper()}", fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    plt.suptitle("One-vs-Rest ROC Curves Across Models", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(metrics_by_model: Dict[str, Dict[str, object]], plot_dir: Path) -> None:
    models = list(metrics_by_model.keys())
    metric_keys = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("roc_auc_macro", "Macro ROC-AUC")]

    x = np.arange(len(models))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (m_key, m_label) in enumerate(metric_keys):
        vals = [metrics_by_model[m][m_key] for m in models]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=m_label)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in models], fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Evaluation Comparison (Test Set)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(rf_path: Path, plot_dir: Path, top_k: int = 15) -> None:
    if not rf_path.exists():
        return
    pipe = joblib.load(rf_path)
    rf = pipe.named_steps["rf"]
    importances = rf.feature_importances_
    top_idx = np.argsort(importances)[-top_k:]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh([FEATURE_NAMES[i] for i in top_idx], importances[top_idx], color="#e66101")
    ax.set_title(f"Top {top_k} OpenCV Handcrafted Features (Random Forest Importance)", fontweight="bold")
    ax.set_xlabel("Gini Importance")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_detection_samples(
    detector: FireSmokeDetector,
    test_recs: Sequence[SampleRecord],
    plot_dir: Path,
) -> None:
    samples: List[SampleRecord] = []
    for cls_name in ("fire", "smoke", "normal"):
        cls_matches = [r for r in test_recs if r.label_name == cls_name]
        samples.extend(cls_matches[:2])
    if not samples:
        return

    cols = 3
    rows = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        if idx >= len(samples):
            ax.axis("off")
            continue
        rec = samples[idx]
        img = load_image(rec.path)
        out = detector.detect_image(img)
        vis = draw_detections(img, out)
        # Draw dashed green ground-truth boxes for visual comparison
        for gx1, gy1, gx2, gy2, gcls in rec.boxes:
            cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 220, 80), 1)
            cv2.putText(
                vis,
                f"GT:{gcls}",
                (gx1, min(vis.shape[0] - 6, gy2 + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 220, 80),
                1,
            )
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"GT: {rec.label_name.upper()} | Pred: {out.predicted_label.upper()}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle("Localized Fire & Smoke Detections vs Ground Truth (Green)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "detection_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_evaluation_pipeline(
    output_dir: Path = OUTPUT_DIR,
    prep_cfg: Optional[PreprocessConfig] = None,
) -> Dict[str, object]:
    """Evaluate all trained models on the test split and generate metrics & plots."""
    prep_cfg = prep_cfg or PreprocessConfig()
    manifest_path = output_dir / "split_manifest.json"
    feats_path = output_dir / "extracted_features.npz"
    checkpoint_dir = output_dir / "checkpoints"
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    test_recs = _load_manifest_split(manifest_path, "test")
    npz = np.load(feats_path)
    X_test, y_test = npz["X_test"], npz["y_test"]
    feat_mean, feat_std = npz["feat_mean"], npz["feat_std"]
    device = resolve_device("auto")

    metrics_by_model: Dict[str, Dict[str, object]] = {}
    probs_by_model: Dict[str, np.ndarray] = {}

    rf_path = checkpoint_dir / "rf_baseline.joblib"
    if rf_path.exists():
        rf_pipe = joblib.load(rf_path)
        t0 = time.perf_counter()
        rf_probs = rf_pipe.predict_proba(X_test)
        rf_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))
        metrics_by_model["rf_baseline"] = _compute_classification_metrics(y_test, rf_probs, rf_ms)
        probs_by_model["rf_baseline"] = rf_probs

    best_deep_ckpt: Optional[Path] = None
    best_deep_f1 = -1.0
    for model_name in ("cnn", "hybrid", "resnet18"):
        ckpt_path = checkpoint_dir / f"{model_name}_best.pt"
        if not ckpt_path.exists():
            continue
        m_metrics, m_probs = _evaluate_pytorch_model(
            ckpt_path, test_recs, feat_mean, feat_std, prep_cfg, device
        )
        metrics_by_model[model_name] = m_metrics
        probs_by_model[model_name] = m_probs
        if m_metrics["f1_macro"] >= best_deep_f1:
            best_deep_f1 = float(m_metrics["f1_macro"])
            best_deep_ckpt = ckpt_path

    localization_metrics: Dict[str, object] = {}
    if best_deep_ckpt is not None:
        detector = FireSmokeDetector.from_checkpoint(best_deep_ckpt, device=device)
        localization_metrics = evaluate_localization(detector, test_recs, iou_threshold=0.5)
        _plot_detection_samples(detector, test_recs, plot_dir)

    _plot_preprocessing_showcase(test_recs, prep_cfg, plot_dir)
    _plot_training_curves(output_dir / "training_history.json", plot_dir)
    _plot_confusion_matrices(metrics_by_model, plot_dir)
    _plot_roc_curves(y_test, probs_by_model, plot_dir)
    _plot_model_comparison(metrics_by_model, plot_dir)
    _plot_feature_importance(rf_path, plot_dir)

    report = {
        "test_samples": len(test_recs),
        "classification_models": metrics_by_model,
        "localization": localization_metrics,
        "best_detector_checkpoint": str(best_deep_ckpt) if best_deep_ckpt else None,
        "plots_dir": str(plot_dir),
    }

    with open(output_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Fire & Smoke Detection System — Evaluation Summary",
        "",
        f"- **Test Samples**: {len(test_recs)}",
        "",
        "## Classification Performance",
        "",
        "| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro ROC-AUC | Latency (ms/img) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, m in metrics_by_model.items():
        lines.append(
            f"| {m_name} | {m['accuracy']:.4f} | {m['precision_macro']:.4f} | "
            f"{m['recall_macro']:.4f} | {m['f1_macro']:.4f} | {m['roc_auc_macro']:.4f} | "
            f"{m['latency_ms_per_image']:.2f} |"
        )
    if localization_metrics and "mAP_50" in localization_metrics:
        lines.extend(
            [
                "",
                "## Bounding-Box Localization (Best Detector)",
                "",
                f"- **Checkpoint**: `{Path(str(best_deep_ckpt)).name}`",
                f"- **mAP@0.5**: {localization_metrics['mAP_50']:.4f}",
                f"- **Mean Matched IoU**: {localization_metrics['mean_matched_iou']:.4f}",
            ]
        )
    with open(output_dir / "evaluation_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return report
