#!/usr/bin/env python
"""
Create leakage-safe in-domain splits for QUB three_smartphones only.

This is separate from scripts/03_make_qub_splits.py because the original
qub_indomain_seed*.csv files are made over all QUB subsets. For a fair comparison
with leave-one-phone-out (LOPO), it is useful to also have an in-domain split over
only the three-smartphone subset.

Input
-----
- data/processed/manifests/manifest_qub_three_smartphones_supervised.csv

Output
------
- data/splits/qub_three_smartphones_indomain_seed42.csv
- data/splits/qub_three_smartphones_indomain_seed123.csv
- ...
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create QUB three-smartphone in-domain splits.")
    parser.add_argument("--project-root", default=".", help="Project root directory")
    parser.add_argument(
        "--manifest",
        default="data/processed/manifests/manifest_qub_three_smartphones_supervised.csv",
        help="Three-smartphone supervised manifest path",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 2025, 2026])
    parser.add_argument("--train-size", type=float, default=0.70)
    return parser.parse_args()


def resolve_path(root: Path, value: str | Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return root / p


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna("").astype(str)
    if "exclude" in df.columns:
        df["exclude"] = pd.to_numeric(df["exclude"], errors="coerce").fillna(0).astype(int)
    if "label_pH" in df.columns:
        df["label_pH"] = pd.to_numeric(df["label_pH"], errors="coerce")
    return df


def check_split(split_df: pd.DataFrame) -> None:
    # Ensure no split_group leakage across train/val/test.
    groups_by_split = {
        split: set(split_df.loc[split_df["split"].eq(split), "split_group"].astype(str))
        for split in ["train", "val", "test"]
    }
    overlaps = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        inter = groups_by_split[a] & groups_by_split[b]
        if inter:
            overlaps.append((a, b, len(inter)))
    if overlaps:
        raise RuntimeError(f"split_group leakage detected: {overlaps}")


def make_split(df: pd.DataFrame, out_dir: Path, seed: int, train_size: float) -> None:
    df = df.copy().reset_index(drop=True)

    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, y=df["label_class"], groups=df["split_group"]))

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy().reset_index(drop=True)

    # Split remaining 30% into val/test equally.
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed + 1)
    val_idx, test_idx = next(gss2.split(temp_df, y=temp_df["label_class"], groups=temp_df["split_group"]))

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    split_df = split_df.sort_values(["split", "phone_id", "image_id"]).reset_index(drop=True)
    check_split(split_df)

    out_path = out_dir / f"qub_three_smartphones_indomain_seed{seed}.csv"
    split_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"Saved {out_path}")
    print("By split/phone:")
    print(split_df.groupby(["split", "phone_id"]).size().unstack(fill_value=0))
    print("By split/label:")
    print(split_df.groupby(["split", "label_class"]).size().unstack(fill_value=0))
    print()


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    manifest_path = resolve_path(root, args.manifest)
    out_dir = root / "data" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype=object, keep_default_na=False)
    df = normalize_columns(df)

    required = ["image_id", "subset", "phone_id", "label_class", "label_pH", "split_group", "image_role"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[df["exclude"].eq(0)].copy() if "exclude" in df.columns else df.copy()
    df = df[df["image_role"].eq("assay_image")].copy()
    df = df[df["subset"].eq("three_smartphones")].copy()
    df = df[df["label_pH"].notna()].copy()
    df = df[df["label_class"].isin(["acidic", "neutral", "alkaline"])].copy()
    df = df[df["phone_id"].isin(["iphone6p", "samsung_j5", "samsung_s7"])].copy()

    if len(df) == 0:
        raise ValueError("No usable rows after filtering.")

    print(f"Input rows: {len(df)}")
    print("Phone counts:")
    print(df["phone_id"].value_counts())
    print("Label counts:")
    print(df["label_class"].value_counts())
    print()

    for seed in args.seeds:
        make_split(df, out_dir, seed, args.train_size)

    print("Done.")


if __name__ == "__main__":
    main()
