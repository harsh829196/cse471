"""CLI entry point for the Fire and Smoke Detection System."""

import argparse
import json
from pathlib import Path

from src.config import CHECKPOINT_DIR, OUTPUT_DIR, RAW_DATA_DIR, TrainConfig
from src.dataset import generate_synthetic_dataset
from src.detect import FireSmokeDetector, detect_video, draw_detections
from src.evaluate import run_evaluation_pipeline
from src.preprocessing import load_image
from src.train import resolve_device, run_training_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fire & Smoke Detection System (OpenCV + Feature Extraction + Deep Learning + Evaluation)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen_p = sub.add_parser("generate-data", help="Generate synthetic Fire/Smoke/Normal benchmark dataset.")
    gen_p.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    gen_p.add_argument("--samples-per-class", type=int, default=120)
    gen_p.add_argument("--overwrite", action="store_true")

    train_p = sub.add_parser("train", help="Run OpenCV feature extraction and train models.")
    train_p.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    train_p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    train_p.add_argument("--epochs", type=int, default=18)
    train_p.add_argument("--batch-size", type=int, default=32)
    train_p.add_argument("--lr", type=float, default=1e-3)
    train_p.add_argument("--models", nargs="+", default=["cnn", "hybrid"], choices=["cnn", "hybrid", "resnet18"])
    train_p.add_argument("--samples-per-class", type=int, default=120)

    eval_p = sub.add_parser("evaluate", help="Evaluate trained models and generate plots/reports.")
    eval_p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)

    det_p = sub.add_parser("detect", help="Run inference on an image or video file.")
    det_p.add_argument("--input", type=Path, required=True, help="Path to image or video.")
    det_p.add_argument("--output", type=Path, default=OUTPUT_DIR / "detected_output.jpg")
    det_p.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "hybrid_best.pt")

    all_p = sub.add_parser("run-all", help="Generate data (if missing), train all models, and evaluate.")
    all_p.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    all_p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    all_p.add_argument("--epochs", type=int, default=18)
    all_p.add_argument("--batch-size", type=int, default=32)
    all_p.add_argument("--samples-per-class", type=int, default=120)
    all_p.add_argument("--models", nargs="+", default=["cnn", "hybrid"], choices=["cnn", "hybrid", "resnet18"])

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "generate-data":
        out = generate_synthetic_dataset(
            output_dir=args.data_dir,
            samples_per_class=args.samples_per_class,
            overwrite=args.overwrite,
        )
        print(f"Dataset ready at: {out}")

    elif args.command == "train":
        cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
        run_training_pipeline(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            train_cfg=cfg,
            models_to_train=args.models,
            samples_per_class=args.samples_per_class,
        )

    elif args.command == "evaluate":
        report = run_evaluation_pipeline(output_dir=args.output_dir)
        print(json.dumps(report["classification_models"], indent=2))

    elif args.command == "detect":
        import cv2

        device = resolve_device("auto")
        detector = FireSmokeDetector.from_checkpoint(args.checkpoint, device=device)
        suffix = args.input.suffix.lower()
        if suffix in {".mp4", ".avi", ".mov", ".mkv"}:
            res = detect_video(detector, args.input, args.output)
            print(json.dumps(res, indent=2))
        else:
            img = load_image(args.input)
            out = detector.detect_image(img)
            annotated = draw_detections(img, out)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.output), annotated)
            print(
                json.dumps(
                    {
                        "predicted_label": out.predicted_label,
                        "probabilities": out.probabilities,
                        "detections": [vars(d) for d in out.detections],
                        "inference_ms": out.inference_ms,
                        "saved_to": str(args.output),
                    },
                    indent=2,
                )
            )

    elif args.command == "run-all":
        cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
        run_training_pipeline(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            train_cfg=cfg,
            models_to_train=args.models,
            samples_per_class=args.samples_per_class,
        )
        report = run_evaluation_pipeline(output_dir=args.output_dir)
        print("\n=== EVALUATION SUMMARY ===")
        for name, metrics in report["classification_models"].items():
            print(
                f"{name:12s} | Acc={metrics['accuracy']:.4f} | "
                f"Macro-F1={metrics['f1_macro']:.4f} | ROC-AUC={metrics['roc_auc_macro']:.4f}"
            )
        if "mAP_50" in report["localization"]:
            print(
                f"Localization | mAP@0.5={report['localization']['mAP_50']:.4f} | "
                f"Mean IoU={report['localization']['mean_matched_iou']:.4f}"
            )


if __name__ == "__main__":
    main()
