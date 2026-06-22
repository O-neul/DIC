#!/usr/bin/env python
"""
Train a first CNN baseline on the preprocessed QUB pH dataset.

Inputs
------
- data/processed/qub/qub_preprocess_manifest.csv
- a split CSV under data/splits/, e.g. qub_indomain_seed42.csv

Outputs
-------
- outputs/qub_cnn_baseline/<run_name>/best_model.pt
- outputs/qub_cnn_baseline/<run_name>/train_log.csv
- outputs/qub_cnn_baseline/<run_name>/metrics_summary.csv
- outputs/qub_cnn_baseline/<run_name>/predictions_test.csv
- outputs/qub_cnn_baseline/<run_name>/confusion_matrix_test.csv
- outputs/qub_cnn_baseline/<run_name>/label_mapping.json

This script intentionally defaults to weights=None so it can run without downloading
pretrained weights. After the pipeline works, you can add --pretrained if your
machine can download torchvision weights or has them cached.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    import torchvision.models as tv_models
except Exception as exc:  # pragma: no cover
    print("ERROR: PyTorch/torchvision import failed.")
    print("Install torch and torchvision in this Python environment, then rerun.")
    print(f"Original error: {exc}")
    raise

try:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        confusion_matrix,
        classification_report,
    )
    from sklearn.model_selection import StratifiedShuffleSplit
except Exception as exc:  # pragma: no cover
    print("ERROR: scikit-learn import failed. Install scikit-learn, then rerun.")
    print(f"Original error: {exc}")
    raise


LABEL_ORDER = ["acidic", "neutral", "alkaline"]


@dataclass
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train QUB CNN baseline")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/processed/qub/qub_preprocess_manifest.csv",
        help="Preprocessing manifest path, relative to project root unless absolute.",
    )
    parser.add_argument(
        "--split-file",
        type=str,
        required=True,
        help="Split CSV path, relative to project root unless absolute.",
    )
    parser.add_argument(
        "--input-type",
        type=str,
        default="raw_rgb",
        choices=["raw_rgb", "bg_subtracted_rgb", "lab"],
    )
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=["resnet18", "mobilenet_v3_small"],
    )
    parser.add_argument("--pretrained", action="store_true", help="Use torchvision pretrained weights if available.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0, help="Use 0 on Windows first.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--limit-train", type=int, default=0, help="Debug only: limit train rows.")
    parser.add_argument("--limit-val", type=int, default=0, help="Debug only: limit val rows.")
    parser.add_argument("--limit-test", type=int, default=0, help="Debug only: limit test rows.")
    return parser.parse_args()


def resolve_path(project_root: Path, path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return project_root / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def ensure_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == "object" or col.endswith("_path") or col in ["image_id", "label_class", "split"]:
            df[col] = df[col].fillna("").astype(str)
    return df


def load_manifest_and_split(project_root: Path, manifest_path: Path, split_path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path, dtype=object, keep_default_na=False)
    split_df = pd.read_csv(split_path, dtype=object, keep_default_na=False)
    manifest = ensure_string_columns(manifest)
    split_df = ensure_string_columns(split_df)

    if "image_id" not in manifest.columns:
        raise ValueError(f"manifest lacks image_id column: {manifest_path}")
    if "image_id" not in split_df.columns:
        raise ValueError(f"split file lacks image_id column: {split_path}")
    if "split" not in split_df.columns:
        raise ValueError(f"split file lacks split column: {split_path}")

    split_keep = split_df[["image_id", "split"]].copy()
    split_keep = split_keep.drop_duplicates(subset=["image_id"], keep="first")

    df = manifest.merge(split_keep, on="image_id", how="inner")

    if len(df) == 0:
        raise ValueError("No rows matched between preprocess manifest and split file. Check image_id values.")

    # Keep train/val/test only.
    df = df[df["split"].isin(["train", "val", "test"])].copy()

    if "preprocess_status" in df.columns:
        df = df[df["preprocess_status"].eq("ok")].copy()

    if "exclude" in df.columns:
        exclude_num = pd.to_numeric(df["exclude"], errors="coerce").fillna(0).astype(int)
        df = df[exclude_num.eq(0)].copy()

    df["label_pH"] = pd.to_numeric(df.get("label_pH", np.nan), errors="coerce")
    df["label_class"] = df["label_class"].fillna("").astype(str).str.strip()
    df = df[df["label_class"].isin(LABEL_ORDER)].copy()

    if len(df) == 0:
        raise ValueError("No usable supervised rows after filtering.")

    # If a split lacks validation rows, create a small validation split from train.
    if "val" not in set(df["split"]):
        train_idx = df.index[df["split"].eq("train")].to_numpy()
        train_labels = df.loc[train_idx, "label_class"].to_numpy()
        if len(train_idx) >= 10 and len(np.unique(train_labels)) > 1:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_local, val_local = next(sss.split(np.zeros(len(train_idx)), train_labels))
            val_idx = train_idx[val_local]
            df.loc[val_idx, "split"] = "val"
        else:
            raise ValueError("Split lacks val rows and train set is too small to create validation rows.")

    return df.reset_index(drop=True)


def path_for_input(row: pd.Series, input_type: str) -> str:
    if input_type == "raw_rgb":
        return row.get("raw_rgb_path", "")
    if input_type == "bg_subtracted_rgb":
        return row.get("bg_subtracted_rgb_path", "")
    if input_type == "lab":
        return row.get("lab_path", "")
    raise ValueError(input_type)


def read_input_array(project_root: Path, path_str: str, input_type: str) -> np.ndarray:
    p = resolve_path(project_root, path_str)
    if not p.exists():
        raise FileNotFoundError(str(p))

    if input_type in ["raw_rgb", "bg_subtracted_rgb"]:
        img = Image.open(p).convert("RGB")
        arr = np.asarray(img).astype(np.float32) / 255.0
        return arr

    if input_type == "lab":
        arr = np.load(p).astype(np.float32)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"LAB array should be HxWx3, got {arr.shape}: {p}")
        return arr

    raise ValueError(input_type)


def compute_train_stats(project_root: Path, train_df: pd.DataFrame, input_type: str) -> NormalizationStats:
    sums = np.zeros(3, dtype=np.float64)
    sq_sums = np.zeros(3, dtype=np.float64)
    n_pixels = 0

    for _, row in train_df.iterrows():
        path_str = path_for_input(row, input_type)
        arr = read_input_array(project_root, path_str, input_type)
        flat = arr.reshape(-1, 3).astype(np.float64)
        sums += flat.sum(axis=0)
        sq_sums += (flat * flat).sum(axis=0)
        n_pixels += flat.shape[0]

    mean = sums / max(n_pixels, 1)
    var = sq_sums / max(n_pixels, 1) - mean * mean
    var = np.maximum(var, 1e-12)
    std = np.sqrt(var)

    # Avoid extremely tiny std values.
    std = np.maximum(std, 1e-6)
    return NormalizationStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


class QUBDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        project_root: Path,
        input_type: str,
        label_to_idx: Dict[str, int],
        stats: NormalizationStats,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.project_root = project_root
        self.input_type = input_type
        self.label_to_idx = label_to_idx
        self.stats = stats

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path_str = path_for_input(row, self.input_type)
        arr = read_input_array(self.project_root, path_str, self.input_type)
        arr = (arr - self.stats.mean.reshape(1, 1, 3)) / self.stats.std.reshape(1, 1, 3)
        arr = np.transpose(arr, (2, 0, 1)).astype(np.float32)
        x = torch.from_numpy(arr)
        y = torch.tensor(self.label_to_idx[row["label_class"]], dtype=torch.long)
        return x, y, row["image_id"]


def make_model(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
    if model_name == "resnet18":
        if pretrained:
            try:
                weights = tv_models.ResNet18_Weights.DEFAULT
                model = tv_models.resnet18(weights=weights)
            except Exception:
                model = tv_models.resnet18(pretrained=True)
        else:
            try:
                model = tv_models.resnet18(weights=None)
            except Exception:
                model = tv_models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_small":
        if pretrained:
            try:
                weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT
                model = tv_models.mobilenet_v3_small(weights=weights)
            except Exception:
                model = tv_models.mobilenet_v3_small(pretrained=True)
        else:
            try:
                model = tv_models.mobilenet_v3_small(weights=None)
            except Exception:
                model = tv_models.mobilenet_v3_small(pretrained=False)
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        return model

    raise ValueError(model_name)


def class_weights_from_df(train_df: pd.DataFrame, label_to_idx: Dict[str, int]) -> torch.Tensor:
    counts = train_df["label_class"].value_counts().to_dict()
    weights = []
    for label in LABEL_ORDER:
        c = counts.get(label, 0)
        weights.append(0.0 if c == 0 else 1.0 / c)
    arr = np.asarray(weights, dtype=np.float32)
    arr = arr / arr.sum() * len(arr)
    return torch.tensor(arr, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray, List[str]]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    n_samples = 0
    all_y: List[int] = []
    all_pred: List[int] = []
    all_image_ids: List[str] = []

    for x, y, image_ids in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()

        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        n_samples += bs
        pred = torch.argmax(logits, dim=1)
        all_y.extend(y.detach().cpu().numpy().tolist())
        all_pred.extend(pred.detach().cpu().numpy().tolist())
        all_image_ids.extend(list(image_ids))

    avg_loss = total_loss / max(n_samples, 1)
    return avg_loss, np.asarray(all_y), np.asarray(all_pred), all_image_ids


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        f"{prefix}_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_predictions(
    out_dir: Path,
    split_name: str,
    df_split: pd.DataFrame,
    image_ids: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    idx_to_label: Dict[int, str],
) -> None:
    pred_df = pd.DataFrame({
        "image_id": image_ids,
        "y_true_idx": y_true,
        "y_pred_idx": y_pred,
        "y_true_label": [idx_to_label[int(v)] for v in y_true],
        "y_pred_label": [idx_to_label[int(v)] for v in y_pred],
    })
    meta_cols = [c for c in ["image_id", "image_path", "phone_id", "subset", "source_folder", "label_pH", "label_class"] if c in df_split.columns]
    pred_df = pred_df.merge(df_split[meta_cols].drop_duplicates("image_id"), on="image_id", how="left")
    pred_df.to_csv(out_dir / f"predictions_{split_name}.csv", index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y_true, y_pred, labels=list(idx_to_label.keys()))
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{idx_to_label[i]}" for i in idx_to_label.keys()],
        columns=[f"pred_{idx_to_label[i]}" for i in idx_to_label.keys()],
    )
    cm_df.to_csv(out_dir / f"confusion_matrix_{split_name}.csv", encoding="utf-8-sig")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(idx_to_label.keys()),
        target_names=[idx_to_label[i] for i in idx_to_label.keys()],
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report).T.to_csv(out_dir / f"classification_report_{split_name}.csv", encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    manifest_path = resolve_path(project_root, args.manifest)
    split_path = resolve_path(project_root, args.split_file)

    set_seed(args.seed)

    df = load_manifest_and_split(project_root, manifest_path, split_path)

    train_df = df[df["split"].eq("train")].copy()
    val_df = df[df["split"].eq("val")].copy()
    test_df = df[df["split"].eq("test")].copy()

    if args.limit_train > 0:
        train_df = train_df.head(args.limit_train).copy()
    if args.limit_val > 0:
        val_df = val_df.head(args.limit_val).copy()
    if args.limit_test > 0:
        test_df = test_df.head(args.limit_test).copy()

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(f"Need non-empty train/val/test. Got train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    label_to_idx = {label: i for i, label in enumerate(LABEL_ORDER)}
    idx_to_label = {i: label for label, i in label_to_idx.items()}

    split_stem = split_path.stem
    run_name = args.run_name or f"{split_stem}_{args.input_type}_{args.model}_seed{args.seed}"
    out_dir = project_root / "outputs" / "qub_cnn_baseline" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Input manifest:", manifest_path)
    print("Split file:", split_path)
    print("Output dir:", out_dir)
    print("Input type:", args.input_type)
    print("Model:", args.model)
    print("Pretrained:", args.pretrained)
    print("Rows:", {"train": len(train_df), "val": len(val_df), "test": len(test_df)})
    print("Label counts train:")
    print(train_df["label_class"].value_counts().reindex(LABEL_ORDER).fillna(0).astype(int))

    stats = compute_train_stats(project_root, train_df, args.input_type)
    print("Normalization mean:", stats.mean.tolist())
    print("Normalization std:", stats.std.tolist())

    with open(out_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump({"label_to_idx": label_to_idx, "idx_to_label": idx_to_label}, f, ensure_ascii=False, indent=2)
    with open(out_dir / "normalization_stats.json", "w", encoding="utf-8") as f:
        json.dump({"mean": stats.mean.tolist(), "std": stats.std.tolist()}, f, ensure_ascii=False, indent=2)

    train_ds = QUBDataset(train_df, project_root, args.input_type, label_to_idx, stats)
    val_ds = QUBDataset(val_df, project_root, args.input_type, label_to_idx, stats)
    test_ds = QUBDataset(test_df, project_root, args.input_type, label_to_idx, stats)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = make_model(args.model, num_classes=len(LABEL_ORDER), pretrained=args.pretrained)
    model = model.to(device)

    if args.use_class_weights:
        weights = class_weights_from_df(train_df, label_to_idx).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print("Class weights:", weights.detach().cpu().numpy().tolist())
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_f1 = -math.inf
    best_epoch = -1
    no_improve = 0
    logs: List[Dict[str, object]] = []
    best_path = out_dir / "best_model.pt"

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, y_train, p_train, _ = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, y_val, p_val, _ = run_epoch(model, val_loader, criterion, None, device)

        train_metrics = metrics_dict(y_train, p_train, "train")
        val_metrics = metrics_dict(y_val, p_val, "val")
        val_f1 = val_metrics["val_macro_f1"]
        scheduler.step(val_f1)

        log_row: Dict[str, object] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": optimizer.param_groups[0]["lr"],
            **train_metrics,
            **val_metrics,
        }
        logs.append(log_row)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"train_f1={train_metrics['train_macro_f1']:.3f} "
            f"val_f1={val_f1:.3f} val_acc={val_metrics['val_accuracy']:.3f}"
        )

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model,
                    "input_type": args.input_type,
                    "label_to_idx": label_to_idx,
                    "normalization_mean": stats.mean.tolist(),
                    "normalization_std": stats.std.tolist(),
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "args": vars(args),
                },
                best_path,
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}, best val macro-F1: {best_val_f1:.4f}")
                break

    train_log = pd.DataFrame(logs)
    train_log.to_csv(out_dir / "train_log.csv", index=False, encoding="utf-8-sig")

    # Load best model and evaluate train/val/test.
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics_rows = []
    for split_name, split_loader, split_df in [
        ("train", train_loader, train_df),
        ("val", val_loader, val_df),
        ("test", test_loader, test_df),
    ]:
        loss, y_true, y_pred, image_ids = run_epoch(model, split_loader, criterion, None, device)
        row = {"split": split_name, "loss": loss, **metrics_dict(y_true, y_pred, split_name)}
        # Make common metric names too.
        row["accuracy"] = row[f"{split_name}_accuracy"]
        row["balanced_accuracy"] = row[f"{split_name}_balanced_accuracy"]
        row["macro_f1"] = row[f"{split_name}_macro_f1"]
        metrics_rows.append(row)
        save_predictions(out_dir, split_name, split_df, image_ids, y_true, y_pred, idx_to_label)

    metrics_summary = pd.DataFrame(metrics_rows)
    metrics_summary.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    config = {
        "created_at_unix": time.time(),
        "elapsed_seconds": time.time() - start_time,
        "project_root": str(project_root),
        "manifest": str(manifest_path),
        "split_file": str(split_path),
        "run_name": run_name,
        "args": vars(args),
        "rows": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
    }
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print("Best epoch:", best_epoch)
    print("Best val macro-F1:", round(best_val_f1, 4))
    print("Metrics summary:")
    print(metrics_summary[["split", "accuracy", "balanced_accuracy", "macro_f1"]].to_string(index=False))
    print("\nSaved outputs to:")
    print(out_dir)


if __name__ == "__main__":
    main()
