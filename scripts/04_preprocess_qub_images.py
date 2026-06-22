#!/usr/bin/env python
"""
04_preprocess_qub_images.py

Create first-pass processed image variants for the QUB pH dataset.

Inputs
------
Default input manifest:
    data/processed/manifests/manifest_qub_supervised.csv

Expected useful columns:
    image_id, image_path, bg_image_path, label_pH, label_class, exclude

Outputs
-------
Default output root:
    data/processed/qub/

Generated folders:
    images_raw_rgb/              224x224 raw RGB PNG files
    images_bg_subtracted_rgb/    224x224 background-subtracted RGB PNG files
    images_lab/                  224x224 CIELAB arrays as .npy, float32
    images_lab_preview/          displayable LAB preview PNG files

Generated manifest:
    data/processed/qub/qub_preprocess_manifest.csv

Recommended first run:
    python scripts/04_preprocess_qub_images.py --project-root . --limit 20 --overwrite

Full run:
    python scripts/04_preprocess_qub_images.py --project-root . --overwrite
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont


# -----------------------------
# Path / text helpers
# -----------------------------

TEXT_COLUMNS = [
    "image_id",
    "image_path",
    "bg_image_path",
    "dataset",
    "subset",
    "source_folder",
    "image_role",
    "sample_id",
    "split_group",
    "label_raw",
    "label_class",
    "phone_id",
    "condition_id",
    "exclude_reason",
    "memo",
]


def sanitize_filename(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"[^A-Za-z0-9가-힣_.-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_") or "unnamed"


def to_project_relative(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def resolve_path(project_root: Path, value: object) -> Optional[Path]:
    """Resolve a manifest path value. Empty values return None."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    p = Path(text)
    if p.is_absolute():
        return p
    return project_root / p


# -----------------------------
# Image helpers
# -----------------------------


def load_rgb_image(path: Path) -> Image.Image:
    """Open image, apply EXIF orientation, convert to RGB."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def resize_image(im: Image.Image, size: int) -> Image.Image:
    return im.resize((size, size), Image.Resampling.LANCZOS)


def pil_to_float_array(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.float32)


def float_array_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def background_correct(
    main_im: Image.Image,
    bg_im: Image.Image,
    method: str = "subtraction",
) -> Image.Image:
    """
    Create a displayable background-corrected RGB image.

    method='subtraction':
        corrected = main - background + 127.5
        This preserves signed difference around middle gray.

    method='absolute_difference':
        corrected = abs(main - background)
        This emphasizes changed pixels but loses direction of color shift.

    method='division':
        corrected = main / background * median(background)
        This approximates illumination normalization.
    """
    if bg_im.size != main_im.size:
        bg_im = bg_im.resize(main_im.size, Image.Resampling.LANCZOS)

    main = pil_to_float_array(main_im)
    bg = pil_to_float_array(bg_im)

    if method == "subtraction":
        corrected = main - bg + 127.5
    elif method == "absolute_difference":
        corrected = np.abs(main - bg)
    elif method == "division":
        eps = 1.0
        bg_median = np.median(bg.reshape(-1, 3), axis=0)
        corrected = main / (bg + eps) * bg_median.reshape(1, 1, 3)
    else:
        raise ValueError(f"Unknown background correction method: {method}")

    return float_array_to_pil(corrected)


# -----------------------------
# RGB -> CIELAB conversion
# -----------------------------


def rgb_to_lab(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Convert sRGB uint8/float array in 0..255 to CIELAB D65.

    Returns float32 array with channels:
        L in approximately [0, 100]
        a in approximately [-128, 127]
        b in approximately [-128, 127]

    Implemented directly to avoid requiring scikit-image at preprocessing time.
    """
    rgb = np.asarray(rgb_uint8, dtype=np.float32) / 255.0

    # sRGB inverse gamma correction
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )

    # Linear RGB to XYZ, D65 illuminant
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ matrix.T

    # Normalize by D65 white point
    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz_scaled = xyz / white.reshape(1, 1, 3)

    delta = 6.0 / 29.0
    delta3 = delta ** 3

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > delta3, np.cbrt(t), t / (3 * delta ** 2) + 4.0 / 29.0)

    fxyz = f(xyz_scaled)
    fx = fxyz[..., 0]
    fy = fxyz[..., 1]
    fz = fxyz[..., 2]

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)

    lab = np.stack([L, a, b], axis=-1).astype(np.float32)
    return lab


def lab_to_preview_png(lab: np.ndarray) -> Image.Image:
    """Create a simple displayable preview of LAB channels."""
    L = lab[..., 0] / 100.0 * 255.0
    a = lab[..., 1] + 128.0
    b = lab[..., 2] + 128.0
    preview = np.stack([L, a, b], axis=-1)
    preview = np.clip(preview, 0, 255).astype(np.uint8)
    return Image.fromarray(preview, mode="RGB")


# -----------------------------
# Optional montage helper
# -----------------------------


def make_montage(
    rows: list[dict],
    out_path: Path,
    project_root: Path,
    n: int = 24,
    tile_size: int = 160,
) -> None:
    """Create a small montage for quick visual QC."""
    valid_rows = [r for r in rows if r.get("preprocess_status") in {"ok", "partial"}]
    valid_rows = valid_rows[:n]
    if not valid_rows:
        return

    cols = 3
    cell_w = tile_size
    cell_h = tile_size + 38
    grid_cols = cols
    grid_rows = int(math.ceil(len(valid_rows) / grid_cols))
    canvas = Image.new("RGB", (grid_cols * cell_w, grid_rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)

    for i, row in enumerate(valid_rows):
        r = i // grid_cols
        c = i % grid_cols
        x0 = c * cell_w
        y0 = r * cell_h

        raw_path = resolve_path(project_root, row.get("raw_rgb_path", ""))
        if raw_path is None or not raw_path.exists():
            continue
        im = load_rgb_image(raw_path).resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0))

        label = f"{row.get('image_id', '')}\npH={row.get('label_pH', '')} {row.get('label_class', '')}"
        draw.text((x0 + 4, y0 + tile_size + 2), label[:70], fill=(0, 0, 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


# -----------------------------
# Main preprocessing
# -----------------------------


@dataclass
class OutputPaths:
    raw_dir: Path
    bg_dir: Path
    lab_dir: Path
    lab_preview_dir: Path
    out_manifest: Path
    qc_dir: Path


def ensure_output_dirs(output_root: Path) -> OutputPaths:
    paths = OutputPaths(
        raw_dir=output_root / "images_raw_rgb",
        bg_dir=output_root / "images_bg_subtracted_rgb",
        lab_dir=output_root / "images_lab",
        lab_preview_dir=output_root / "images_lab_preview",
        out_manifest=output_root / "qub_preprocess_manifest.csv",
        qc_dir=output_root / "qc",
    )
    for p in [paths.raw_dir, paths.bg_dir, paths.lab_dir, paths.lab_preview_dir, paths.qc_dir]:
        p.mkdir(parents=True, exist_ok=True)
    return paths


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    if "exclude" not in df.columns:
        df["exclude"] = 0
    df["exclude"] = pd.to_numeric(df["exclude"], errors="coerce").fillna(0).astype(int)
    if "label_pH" in df.columns:
        df["label_pH"] = pd.to_numeric(df["label_pH"], errors="coerce")
    else:
        df["label_pH"] = np.nan
    return df


def filter_qub_supervised(df: pd.DataFrame) -> pd.DataFrame:
    keep = pd.Series(True, index=df.index)
    if "dataset" in df.columns:
        keep &= df["dataset"].astype(str).eq("qub_ph")
    if "image_role" in df.columns:
        keep &= df["image_role"].astype(str).eq("assay_image")
    keep &= df["exclude"].eq(0)
    keep &= df["label_pH"].notna()
    return df.loc[keep].copy()


def process_one_row(
    row: pd.Series,
    project_root: Path,
    paths: OutputPaths,
    image_size: int,
    bg_method: str,
    lab_source: str,
    overwrite: bool,
    save_lab_preview: bool,
) -> dict:
    out = row.to_dict()

    image_id = sanitize_filename(out.get("image_id", ""))
    if not image_id:
        image_id = sanitize_filename(Path(str(out.get("image_path", "image"))).stem)

    main_path = resolve_path(project_root, out.get("image_path", ""))
    bg_path = resolve_path(project_root, out.get("bg_image_path", ""))

    raw_out = paths.raw_dir / f"{image_id}.png"
    bg_out = paths.bg_dir / f"{image_id}.png"
    lab_out = paths.lab_dir / f"{image_id}.npy"
    lab_preview_out = paths.lab_preview_dir / f"{image_id}.png"

    out.update({
        "raw_rgb_path": to_project_relative(raw_out, project_root),
        "bg_subtracted_rgb_path": "",
        "lab_path": to_project_relative(lab_out, project_root),
        "lab_preview_path": to_project_relative(lab_preview_out, project_root) if save_lab_preview else "",
        "preprocess_status": "",
        "preprocess_note": "",
        "original_width": "",
        "original_height": "",
        "output_size": image_size,
        "bg_available": 0,
        "bg_used": 0,
        "bg_correction_method": bg_method,
        "lab_source": lab_source,
    })

    notes: list[str] = []

    if main_path is None or not main_path.exists():
        out["preprocess_status"] = "error"
        out["preprocess_note"] = "missing_main_image"
        return out

    try:
        main_im = load_rgb_image(main_path)
        out["original_width"], out["original_height"] = main_im.size
        raw_resized = resize_image(main_im, image_size)

        if overwrite or not raw_out.exists():
            raw_resized.save(raw_out)

        bg_resized_for_lab: Optional[Image.Image] = None
        if bg_path is not None and bg_path.exists():
            out["bg_available"] = 1
            try:
                bg_im = load_rgb_image(bg_path)
                corrected = background_correct(main_im, bg_im, method=bg_method)
                bg_resized_for_lab = resize_image(corrected, image_size)
                if overwrite or not bg_out.exists():
                    bg_resized_for_lab.save(bg_out)
                out["bg_subtracted_rgb_path"] = to_project_relative(bg_out, project_root)
                out["bg_used"] = 1
            except Exception as exc:  # keep raw/lab processing even if bg fails
                notes.append(f"bg_correction_failed:{type(exc).__name__}:{exc}")
        else:
            if bg_path is None:
                notes.append("empty_bg_image_path")
            else:
                notes.append("missing_bg_image")

        if lab_source == "bg_subtracted" and bg_resized_for_lab is not None:
            lab_input = bg_resized_for_lab
        elif lab_source == "bg_subtracted" and bg_resized_for_lab is None:
            lab_input = raw_resized
            notes.append("lab_source_fell_back_to_raw")
        else:
            lab_input = raw_resized

        lab = rgb_to_lab(np.asarray(lab_input, dtype=np.uint8))
        if overwrite or not lab_out.exists():
            np.save(lab_out, lab)

        if save_lab_preview and (overwrite or not lab_preview_out.exists()):
            lab_to_preview_png(lab).save(lab_preview_out)

        out["preprocess_status"] = "ok" if out["bg_used"] == 1 else "partial"
        out["preprocess_note"] = ";".join(notes)
        return out

    except Exception as exc:
        out["preprocess_status"] = "error"
        out["preprocess_note"] = f"{type(exc).__name__}:{exc}"
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess QUB pH images into raw RGB, background-subtracted RGB, and LAB arrays."
    )
    parser.add_argument("--project-root", default=".", help="Project root directory. Default: current directory")
    parser.add_argument(
        "--manifest",
        default="data/processed/manifests/manifest_qub_supervised.csv",
        help="Input QUB supervised manifest CSV, relative to project root unless absolute.",
    )
    parser.add_argument(
        "--output-root",
        default="data/processed/qub",
        help="Output root directory, relative to project root unless absolute.",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Output square image size. Default: 224")
    parser.add_argument(
        "--bg-method",
        choices=["subtraction", "absolute_difference", "division"],
        default="subtraction",
        help="Background correction method for images_bg_subtracted_rgb. Default: subtraction",
    )
    parser.add_argument(
        "--lab-source",
        choices=["raw", "bg_subtracted"],
        default="raw",
        help="Which image version to convert to LAB. Default: raw",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N rows for debugging.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing processed files.")
    parser.add_argument("--no-lab-preview", action="store_true", help="Do not save LAB preview PNG files.")
    parser.add_argument("--no-montage", action="store_true", help="Do not create QC montage.")
    parser.add_argument("--montage-n", type=int, default=24, help="Number of images in QC montage. Default: 24")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(args.project_root).resolve()
    manifest_path = resolve_path(project_root, args.manifest)
    output_root = resolve_path(project_root, args.output_root)

    if manifest_path is None or not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if output_root is None:
        raise ValueError("Invalid output root")

    paths = ensure_output_dirs(output_root)

    df = pd.read_csv(manifest_path, dtype=object, keep_default_na=False)
    df = normalize_dataframe(df)
    df = filter_qub_supervised(df)

    if args.limit is not None:
        df = df.head(args.limit).copy()

    if len(df) == 0:
        raise ValueError("No QUB supervised rows found after filtering.")

    print("Input manifest:", manifest_path)
    print("Rows to process:", len(df))
    print("Output root:", output_root)
    print("Image size:", args.image_size)
    print("Background method:", args.bg_method)
    print("LAB source:", args.lab_source)

    processed_rows: list[dict] = []
    total = len(df)
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        result = process_one_row(
            row=row,
            project_root=project_root,
            paths=paths,
            image_size=args.image_size,
            bg_method=args.bg_method,
            lab_source=args.lab_source,
            overwrite=args.overwrite,
            save_lab_preview=not args.no_lab_preview,
        )
        processed_rows.append(result)

        if i == 1 or i % 50 == 0 or i == total:
            status_counts = pd.Series([r.get("preprocess_status", "") for r in processed_rows]).value_counts().to_dict()
            print(f"Processed {i}/{total} | {status_counts}")

    out_df = pd.DataFrame(processed_rows)

    # Keep a stable order: original columns first, then preprocessing columns.
    preprocess_cols = [
        "raw_rgb_path",
        "bg_subtracted_rgb_path",
        "lab_path",
        "lab_preview_path",
        "preprocess_status",
        "preprocess_note",
        "original_width",
        "original_height",
        "output_size",
        "bg_available",
        "bg_used",
        "bg_correction_method",
        "lab_source",
    ]
    original_cols = [c for c in df.columns if c in out_df.columns and c not in preprocess_cols]
    final_cols = original_cols + [c for c in preprocess_cols if c in out_df.columns]
    extra_cols = [c for c in out_df.columns if c not in final_cols]
    out_df = out_df[final_cols + extra_cols]

    out_df.to_csv(paths.out_manifest, index=False, encoding="utf-8-sig")

    summary = out_df.groupby("preprocess_status", dropna=False).size().reset_index(name="n")
    summary_path = paths.qc_dir / "qub_preprocess_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    errors = out_df[out_df["preprocess_status"].eq("error")].copy()
    errors_path = paths.qc_dir / "qub_preprocess_errors.csv"
    errors.to_csv(errors_path, index=False, encoding="utf-8-sig")

    if not args.no_montage:
        montage_path = paths.qc_dir / "qub_preprocess_montage.png"
        make_montage(
            rows=processed_rows,
            out_path=montage_path,
            project_root=project_root,
            n=args.montage_n,
        )
    else:
        montage_path = None

    print("\nSaved preprocessing manifest:")
    print("-", paths.out_manifest)
    print("Saved QC summary:")
    print("-", summary_path)
    print("Saved error table:")
    print("-", errors_path)
    if montage_path is not None:
        print("Saved montage:")
        print("-", montage_path)

    print("\nSummary")
    print(summary.to_string(index=False))

    if len(errors) > 0:
        print("\nWARNING: Some rows failed. Check:")
        print(errors_path)


if __name__ == "__main__":
    main()
