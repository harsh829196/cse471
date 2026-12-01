"""End-to-end training pipeline for Classical ML, CNN, and Hybrid Fusion models."""

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.config import (
    CHECKPOINT_DIR,
    CLASSES,
    OUTPUT_DIR,
    PreprocessConfig,
    RAW_DATA_DIR,
    TrainConfig,
)
from src.dataset import (
    FireSmokeTorchDataset,
    SampleRecord,
    discover_dataset,
    generate_synthetic_dataset,
    split_records,
)
from src.features import FEATURE_DIM, extract_feature_vector, features_to_dataframe
from src.models import build_model
from src.preprocessing import load_image, preprocess_image


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_split_features(
    records: Sequence[SampleRecord],
    prep_cfg: PreprocessConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract OpenCV handcrafted feature matrix (N, D) and label vector (N,)."""
    feats: List[np.ndarray] = []
    labels: List[int] = []
    for rec in records:
        img = load_image(rec.path)
        prep = preprocess_image(img, prep_cfg)
        feats.append(extract_feature_vector(prep))
        labels.append(rec.label_idx)
    return np.vstack(feats).astype(np.float32), np.array(labels, dtype=np.int64)


def train_classical_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    checkpoint_dir: Path,
    seed: int = 42,
) -> Dict[str, float]:
    """Train a Random Forest classifier on OpenCV handcrafted features."""
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=16,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_secs = time.perf_counter() - t0

    val_preds = clf.predict(X_val)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_f1 = float(f1_score(y_val, val_preds, average="macro"))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, checkpoint_dir / "rf_baseline.joblib")
    return {"val_accuracy": val_acc, "val_macro_f1": val_f1, "train_seconds": train_secs}


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for imgs, feats, labels in loader:
        imgs = imgs.to(device)
        feats = feats.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            logits = model(imgs, feats)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        preds = torch.argmax(logits, dim=1)
        bsz = labels.size(0)
        total_loss += float(loss.item()) * bsz
        total_correct += int((preds == labels).sum().item())
        total_samples += bsz

    return total_loss / max(1, total_samples), total_correct / max(1, total_samples)


def train_deep_model(
    model_name: str,
    train_ds: FireSmokeTorchDataset,
    val_ds: FireSmokeTorchDataset,
    y_train: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    cfg: TrainConfig,
    checkpoint_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    """Train a PyTorch classification model with early stopping and best-checkpoint saving."""
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    model = build_model(
        model_name=model_name,
        num_classes=len(CLASSES),
        feature_dim=FEATURE_DIM,
        dropout=cfg.dropout,
    ).to(device)

    # Inverse-frequency class weights for imbalanced datasets
    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(np.float32)
    weights = len(y_train) / (len(CLASSES) * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_val_loss = float("inf")
    patience_counter = 0
    ckpt_path = checkpoint_dir / f"{model_name}_best.pt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc = _run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        print(
            f"[{model_name.upper()}] Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.3f}"
        )

        improved = (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss)
        if improved:
            best_val_acc = va_acc
            best_val_loss = va_loss
            patience_counter = 0
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "dropout": cfg.dropout,
                    "feature_mean": feature_mean.tolist(),
                    "feature_std": feature_std.tolist(),
                    "best_val_acc": best_val_acc,
                    "epoch": epoch,
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= cfg.early_stopping_patience:
                print(f"[{model_name.upper()}] Early stopping triggered at epoch {epoch}.")
                break

    train_secs = time.perf_counter() - t0
    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "train_seconds": train_secs,
        "checkpoint": str(ckpt_path),
    }


def _serialize_records(records: Sequence[SampleRecord]) -> List[Dict[str, object]]:
    return [
        {
            "path": str(r.path),
            "label_name": r.label_name,
            "label_idx": r.label_idx,
            "boxes": [list(b) for b in r.boxes],
        }
        for r in records
    ]


def run_training_pipeline(
    data_dir: Path = RAW_DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    train_cfg: Optional[TrainConfig] = None,
    prep_cfg: Optional[PreprocessConfig] = None,
    models_to_train: Sequence[str] = ("cnn", "hybrid"),
    generate_if_missing: bool = True,
    samples_per_class: int = 120,
) -> Dict[str, object]:
    """Run feature extraction, dataset splitting, classical baseline, and deep training."""
    train_cfg = train_cfg or TrainConfig()
    prep_cfg = prep_cfg or PreprocessConfig()
    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    print(f"Using training device: {device}")

    if generate_if_missing and (not data_dir.exists() or not any(data_dir.iterdir())):
        print(f"Generating synthetic Fire/Smoke benchmark dataset at {data_dir}...")
        generate_synthetic_dataset(
            output_dir=data_dir, samples_per_class=samples_per_class, seed=train_cfg.seed
        )

    records = discover_dataset(data_dir)
    train_recs, val_recs, test_recs = split_records(
        records, val_ratio=train_cfg.val_split, test_ratio=train_cfg.test_split, seed=train_cfg.seed
    )
    print(
        f"Dataset splits -> train: {len(train_recs)}, val: {len(val_recs)}, test: {len(test_recs)}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"

    manifest = {
        "train": _serialize_records(train_recs),
        "val": _serialize_records(val_recs),
        "test": _serialize_records(test_recs),
    }
    with open(output_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Extracting OpenCV handcrafted features across splits...")
    X_train, y_train = extract_split_features(train_recs, prep_cfg)
    X_val, y_val = extract_split_features(val_recs, prep_cfg)
    X_test, y_test = extract_split_features(test_recs, prep_cfg)

    feat_mean = X_train.mean(axis=0)
    feat_std = np.maximum(X_train.std(axis=0), 1e-5)

    np.savez(
        output_dir / "extracted_features.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feat_mean=feat_mean,
        feat_std=feat_std,
    )
    features_to_dataframe(X_train, y_train).to_csv(output_dir / "train_features.csv", index=False)

    print("Training Classical Baseline (Random Forest on OpenCV features)...")
    rf_summary = train_classical_baseline(
        X_train, y_train, X_val, y_val, checkpoint_dir, seed=train_cfg.seed
    )
    print(
        f"[RF_BASELINE] val_acc={rf_summary['val_accuracy']:.3f} "
        f"val_macro_f1={rf_summary['val_macro_f1']:.3f}"
    )

    train_ds = FireSmokeTorchDataset(
        train_recs,
        preprocess_cfg=prep_cfg,
        augment=True,
        feature_mean=feat_mean,
        feature_std=feat_std,
        seed=train_cfg.seed,
    )
    val_ds = FireSmokeTorchDataset(
        val_recs,
        preprocess_cfg=prep_cfg,
        augment=False,
        feature_mean=feat_mean,
        feature_std=feat_std,
        seed=train_cfg.seed,
    )

    histories: Dict[str, object] = {"rf_baseline": rf_summary}
    for m_name in models_to_train:
        res = train_deep_model(
            model_name=m_name,
            train_ds=train_ds,
            val_ds=val_ds,
            y_train=y_train,
            feature_mean=feat_mean,
            feature_std=feat_std,
            cfg=train_cfg,
            checkpoint_dir=checkpoint_dir,
            device=device,
        )
        histories[m_name] = res

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    return histories
