from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create QUB pH dataset split files.")
    parser.add_argument("--project-root", default=".", help="Project root directory. Default: current directory")
    parser.add_argument(
        "--manifest",
        default="data/processed/manifests/manifest_qub_supervised.csv",
        help="Input QUB supervised manifest path.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 2025, 2026])
    return parser.parse_args()


def resolve_path(root: Path, value: str | Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return root / p


def make_indomain_splits(df: pd.DataFrame, out_dir: Path, seed: int) -> None:
    """Create a 70/15/15 leakage-safe in-domain split over all QUB supervised rows."""
    df = df.copy().reset_index(drop=True)

    # First split: 70% train, 30% temp.
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, y=df["label_class"], groups=df["split_group"]))

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy().reset_index(drop=True)

    # Second split: temp -> 50% val, 50% test, giving 15/15 overall.
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed + 1)
    val_idx, test_idx = next(gss2.split(temp_df, y=temp_df["label_class"], groups=temp_df["split_group"]))

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    out_path = out_dir / f"qub_indomain_seed{seed}.csv"
    split_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"Saved {out_path}")
    print(split_df.groupby(["split", "label_class"]).size().unstack(fill_value=0))


def make_original_split_files(df: pd.DataFrame, out_dir: Path) -> None:
    """Use the original train/test naming from the downloaded QUB folders."""
    df = df.copy()
    df["split"] = df["original_split"].map({"train": "train", "test": "test"}).fillna("unused")
    out_path = out_dir / "qub_original_train_test_split.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path}")
    print(df.groupby(["split", "subset"]).size().unstack(fill_value=0))


def make_leave_one_phone_out(df: pd.DataFrame, out_dir: Path, seed: int) -> None:
    """Create LOPO splits for QUB three_smartphones only."""
    three = df[df["subset"].eq("three_smartphones")].copy().reset_index(drop=True)
    phones = sorted([p for p in three["phone_id"].dropna().unique().tolist() if p != "unknown"])

    if len(phones) < 2:
        print("Skipping LOPO: fewer than two known phone_id values.")
        return

    for holdout_phone in phones:
        split_df = three.copy()
        split_df["split"] = "train"
        split_df.loc[split_df["phone_id"].eq(holdout_phone), "split"] = "test"

        # Create a validation subset from training phones only, group-safe.
        train_part = split_df[split_df["split"].eq("train")].copy().reset_index(drop=True)
        if train_part["split_group"].nunique() >= 5:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
            train_idx, val_idx = next(
                gss.split(train_part, y=train_part["label_class"], groups=train_part["split_group"])
            )
            val_image_ids = set(train_part.iloc[val_idx]["image_id"])
            split_df.loc[split_df["image_id"].isin(val_image_ids), "split"] = "val"

        safe_phone = holdout_phone.replace(" ", "_")
        out_path = out_dir / f"qub_lopo_holdout_{safe_phone}_seed{seed}.csv"
        split_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Saved {out_path}")
        print(split_df.groupby(["split", "phone_id"]).size().unstack(fill_value=0))


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    manifest_path = resolve_path(root, args.manifest)
    out_dir = root / "data" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    df = df[df["exclude"].fillna(0).astype(int).eq(0)].copy()
    df = df[df["label_pH"].notna()].copy()
    df = df[df["image_role"].eq("assay_image")].copy()

    required = ["image_id", "label_class", "split_group", "subset", "phone_id", "original_split"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    make_original_split_files(df, out_dir)

    for seed in args.seeds:
        make_indomain_splits(df, out_dir, seed)
        make_leave_one_phone_out(df, out_dir, seed)

    print("\nDone. Split files are in:")
    print(out_dir)


if __name__ == "__main__":
    main()
