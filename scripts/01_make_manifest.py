#!/usr/bin/env python3
"""
Build base manifests for the QUB pH dataset and the Materials Cloud colorimetric dataset.

Expected project layout after extraction:

PROJECT_ROOT/
  data/raw/qub_ph/
    benchmark/...
    three_smartphones/...
    color_subtraction_validation/...
    special_ph_strip/...

  data/raw/materialscloud/
    all_original_figures/...
    calibration_images/...
    calibration_data/...
    FieldTestAllData_external_byID_postProcessed.csv   # optional

This script is intentionally conservative:
- QUB labels are read from each folder's tags.json.
- QUB *_bg.jpg files are not separate main rows; they are linked through bg_image_path.
- Materials "All Original Figures" images do not contain pH labels in filenames, so label_pH stays blank
  unless you pass a metadata CSV and column names.
- Materials calibration BMP filenames such as [I]BcP-BcG_[A]pH_[S]44_[C]5p9_0000.bmp are parsed.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

MANIFEST_COLUMNS = [
    # Core columns used by downstream scripts
    "image_id",
    "image_path",
    "dataset",
    "subset",
    "source_folder",
    "image_role",
    "original_split",
    "sample_id",
    "label_raw",
    "label_pH",
    "label_class",
    "label_source",
    "condition_id",
    "phone_id",
    "illumination_id",
    "split_group",
    "has_reference",
    "reference_info",
    "bg_image_path",
    # ROI columns. For QUB these can be initialized from tags.json.
    "roi_x",
    "roi_y",
    "roi_w",
    "roi_h",
    "roi_center_x_norm",
    "roi_center_y_norm",
    "roi_rect_w",
    "roi_rect_h",
    "mask_path",
    # Materials Cloud specific parsed fields
    "materials_sample_code",
    "materials_timestamp",
    "materials_date_utc",
    "materials_device_id",
    "indicator",
    "analyte",
    "calibration_sample",
    "calibration_concentration",
    "calibration_frame",
    # QC/editing columns
    "exclude",
    "exclude_reason",
    "memo",
]


def blank_row() -> dict[str, Any]:
    return {c: "" for c in MANIFEST_COLUMNS}


def safe_id(text: Any) -> str:
    text = str(text).strip()
    text = re.sub(r"[^A-Za-z0-9가-힣_.-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_") or "unknown"


def rel_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    s = s.replace(",", ".")
    # Materials filenames use 5p9 to mean 5.9.
    if re.fullmatch(r"\d+p\d+", s, flags=re.IGNORECASE):
        s = s.lower().replace("p", ".")
    try:
        return float(s)
    except ValueError:
        m = re.search(r"[-+]?\d+(?:[.,p]\d+)?", s, flags=re.IGNORECASE)
        if not m:
            return None
        s2 = m.group(0).replace(",", ".").lower().replace("p", ".")
        try:
            return float(s2)
        except ValueError:
            return None


def ph_to_class(ph: Any) -> str:
    ph_f = parse_float(ph)
    if ph_f is None:
        return ""
    if ph_f < 6.5:
        return "acidic"
    if ph_f <= 7.5:
        return "neutral"
    return "alkaline"


def normalize_original_split(text: str) -> str:
    t = text.lower().replace("\\", "/")
    parts = re.split(r"[/_\-]+", t)
    parts = [p for p in parts if p]
    if any(p in {"test", "testing"} for p in parts):
        return "test"
    if any(p in {"train", "training"} for p in parts):
        return "train"
    if any(p in {"validation", "val", "blue", "red"} for p in parts):
        return "validation"
    return "unknown"


# -----------------------------------------------------------------------------
# QUB pH dataset
# -----------------------------------------------------------------------------


def infer_qub_subset(folder_rel: str) -> str:
    parts = Path(folder_rel).parts
    first = parts[0] if parts else folder_rel

    if first in {"benchmark", "three_smartphones", "color_subtraction_validation", "special_ph_strip"}:
        return first

    t = folder_rel.lower()
    if "benchmark" in t:
        return "benchmark"
    if any(k in t for k in ["iphone6p", "samsung_j5", "samsung_s7"]):
        return "three_smartphones"
    if any(k in t for k in ["milk", "wine"]):
        return "special_ph_strip"
    if any(k in t for k in ["blue", "red", "training"]):
        return "color_subtraction_validation"
    return "unknown"


def infer_qub_phone(folder_rel: str) -> str:
    t = folder_rel.lower()
    for phone in ["iphone6p", "samsung_j5", "samsung_s7"]:
        if phone in t:
            return phone
    return "unknown"


def find_qub_ph_item(entry: dict[str, Any]) -> tuple[Optional[float], str, Optional[dict[str, Any]], str]:
    """Return pH, raw label, ROI item, and label source from one QUB tags.json entry."""
    for source_name in ["annotations", "references"]:
        for item in entry.get(source_name, []) or []:
            result = str(item.get("result", "")).strip()
            if str(item.get("type", "")) == "0" and result:
                ph = parse_float(result)
                if ph is not None:
                    return ph, result, item, f"tags.json:{source_name}:type0"

    # Fallback: any numeric result in annotations/references.
    for source_name in ["annotations", "references"]:
        for item in entry.get(source_name, []) or []:
            result = str(item.get("result", "")).strip()
            ph = parse_float(result)
            if ph is not None:
                return ph, result, item, f"tags.json:{source_name}:any_numeric"

    return None, "", None, ""


def scan_qub_dataset(raw_qub: Path, project_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not raw_qub.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    tag_files = sorted(raw_qub.rglob("tags.json"))

    if tag_files:
        for tag_path in tag_files:
            folder = tag_path.parent
            folder_rel = folder.relative_to(raw_qub).as_posix()
            subset = infer_qub_subset(folder_rel)
            source_folder = folder_rel
            original_split = normalize_original_split(folder_rel)
            phone_id = infer_qub_phone(folder_rel)

            try:
                entries = json.loads(tag_path.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                entries = json.loads(tag_path.read_text(encoding="utf-8-sig"))

            if not isinstance(entries, list):
                continue

            for entry in entries:
                image_name = entry.get("imagePath", "")
                if not image_name:
                    continue

                img_path = folder / image_name
                if img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                if img_path.name.lower().endswith("_bg.jpg"):
                    continue

                bg_name = entry.get("bgImageInfoId", "") or ""
                bg_path = folder / bg_name if bg_name else None
                bg_rel = rel_path(bg_path, project_root) if bg_path and bg_path.exists() else ""

                ph, label_raw, roi_item, label_source = find_qub_ph_item(entry)

                roi_cx = roi_cy = roi_rw = roi_rh = ""
                if roi_item:
                    pos = roi_item.get("position", {}) or {}
                    rect = roi_item.get("rect", {}) or {}
                    roi_cx = pos.get("x", "")
                    roi_cy = pos.get("y", "")
                    roi_rw = rect.get("x", "")
                    roi_rh = rect.get("y", "")

                # For leave-one-phone-out, images with the same index/pH across phones should share split_group.
                image_stem = Path(image_name).stem
                if subset == "three_smartphones":
                    sample_id = f"qub_{subset}_{original_split}_{image_stem}_pH{label_raw or 'unknown'}"
                else:
                    sample_id = f"qub_{safe_id(source_folder)}_{image_stem}"

                image_id = f"qub_{safe_id(source_folder)}_{safe_id(image_stem)}"

                row = blank_row()
                row.update({
                    "image_id": image_id,
                    "image_path": rel_path(img_path, project_root),
                    "dataset": "qub_ph",
                    "subset": subset,
                    "source_folder": source_folder,
                    "image_role": "assay_image",
                    "original_split": original_split,
                    "sample_id": sample_id,
                    "label_raw": label_raw,
                    "label_pH": "" if ph is None else ph,
                    "label_class": ph_to_class(ph),
                    "label_source": label_source,
                    "condition_id": f"qub_{subset}_{safe_id(source_folder)}_{phone_id}",
                    "phone_id": phone_id,
                    "illumination_id": "unknown",
                    "split_group": sample_id,
                    "has_reference": 1 if (entry.get("references") or entry.get("background") or bg_rel) else 0,
                    "reference_info": "tags.json references/background/bgImageInfoId",
                    "bg_image_path": bg_rel,
                    "roi_center_x_norm": roi_cx,
                    "roi_center_y_norm": roi_cy,
                    "roi_rect_w": roi_rw,
                    "roi_rect_h": roi_rh,
                    "exclude": 0,
                    "memo": "QUB label/ROI initialized from tags.json",
                })
                rows.append(row)

    else:
        # Fallback for an untagged QUB folder: scan images, but labels will be blank.
        for img_path in sorted(p for p in raw_qub.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            if img_path.name.lower().endswith("_bg.jpg"):
                continue
            folder_rel = img_path.parent.relative_to(raw_qub).as_posix()
            subset = infer_qub_subset(folder_rel)
            source_folder = folder_rel
            original_split = normalize_original_split(folder_rel)
            phone_id = infer_qub_phone(folder_rel)
            image_stem = img_path.stem
            image_id = f"qub_{safe_id(source_folder)}_{safe_id(image_stem)}"

            bg_candidate = img_path.with_name(f"{image_stem}_bg.jpg")
            bg_rel = rel_path(bg_candidate, project_root) if bg_candidate.exists() else ""

            row = blank_row()
            row.update({
                "image_id": image_id,
                "image_path": rel_path(img_path, project_root),
                "dataset": "qub_ph",
                "subset": subset,
                "source_folder": source_folder,
                "image_role": "assay_image",
                "original_split": original_split,
                "sample_id": f"qub_{safe_id(source_folder)}_{image_stem}",
                "condition_id": f"qub_{subset}_{safe_id(source_folder)}_{phone_id}",
                "phone_id": phone_id,
                "illumination_id": "unknown",
                "split_group": f"qub_{safe_id(source_folder)}_{image_stem}",
                "has_reference": 1 if bg_rel else 0,
                "bg_image_path": bg_rel,
                "exclude": 0,
                "memo": "No tags.json found; label/ROI must be filled manually",
            })
            rows.append(row)

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# -----------------------------------------------------------------------------
# Materials Cloud dataset
# -----------------------------------------------------------------------------

MATERIALS_ORIGINAL_PATTERNS = [
    re.compile(r"^Original_sample_(?P<sample>.+?)_timestamp_(?P<timestamp>\d+)_ID_(?P<id>\d+)\.[^.]+$", re.IGNORECASE),
    re.compile(r"^Original_sample_(?P<sample>.+?)_timestap_(?P<timestamp>\d+)_ID_(?P<id>\d+)\.[^.]+$", re.IGNORECASE),
    re.compile(r"^Original_sample_(?P<sample>.+?)_timesttamp_(?P<timestamp>\d+)_ID_(?P<id>\d+)\.[^.]+$", re.IGNORECASE),
    re.compile(r"^Original_sample_(?P<sample>.+?)_timestamp_(?P<timestamp>\d+)_(?P<id>\d+)\.[^.]+$", re.IGNORECASE),
]

MATERIALS_CALIB_PATTERN = re.compile(
    r"^\[I\](?P<indicator>.+?)_\[A\](?P<analyte>.+?)_\[S\](?P<sample>.+?)_\[C\](?P<conc>.+?)_(?P<frame>\d+)\.[^.]+$",
    re.IGNORECASE,
)


def parse_materials_original_filename(name: str) -> Optional[dict[str, str]]:
    for pat in MATERIALS_ORIGINAL_PATTERNS:
        m = pat.match(name)
        if m:
            return m.groupdict()
    return None


def parse_materials_calibration_filename(name: str) -> Optional[dict[str, str]]:
    m = MATERIALS_CALIB_PATTERN.match(name)
    if not m:
        return None
    return m.groupdict()


def timestamp_to_utc_date(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()
    except Exception:
        return ""


def scan_materials_dataset(raw_materials: Path, project_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not raw_materials.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    image_files = sorted(p for p in raw_materials.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    for img_path in image_files:
        name = img_path.name
        rel_parent = img_path.parent.relative_to(raw_materials).as_posix()
        lower_path = img_path.as_posix().lower()

        original_info = parse_materials_original_filename(name)
        calib_info = parse_materials_calibration_filename(name)

        row = blank_row()

        if calib_info or "calibration" in lower_path:
            info = calib_info or {}
            indicator = info.get("indicator", "")
            analyte = info.get("analyte", "")
            calib_sample = info.get("sample", "")
            conc_token = info.get("conc", "")
            frame = info.get("frame", "")
            ph = parse_float(conc_token) if analyte.lower() == "ph" or "ph" in name.lower() else ""

            sample_id = f"materials_calib_{safe_id(indicator)}_{safe_id(analyte)}_S{safe_id(calib_sample)}_C{safe_id(conc_token)}"
            image_id = f"materials_calib_{safe_id(indicator)}_{safe_id(analyte)}_S{safe_id(calib_sample)}_C{safe_id(conc_token)}_{safe_id(frame or img_path.stem)}"

            row.update({
                "image_id": image_id,
                "image_path": rel_path(img_path, project_root),
                "dataset": "materialscloud",
                "subset": "calibration_images",
                "source_folder": rel_parent,
                "image_role": "calibration_image",
                "original_split": "calibration",
                "sample_id": sample_id,
                "label_raw": conc_token,
                "label_pH": ph,
                "label_class": ph_to_class(ph),
                "label_source": "filename:[C] token",
                "condition_id": f"materials_calibration_{safe_id(indicator)}",
                "phone_id": "fixed_calibration_camera",
                "illumination_id": "controlled_calibration",
                "split_group": sample_id,
                "has_reference": 1,
                "reference_info": "calibration image includes color/white reference patches",
                "indicator": indicator,
                "analyte": analyte,
                "calibration_sample": calib_sample,
                "calibration_concentration": conc_token,
                "calibration_frame": frame,
                "exclude": 0,
                "memo": "Use for calibration/pretraining/nuisance analysis; do not mix with field images unless explicitly intended",
            })
            rows.append(row)
            continue

        if original_info:
            sample_code = original_info.get("sample", "")
            timestamp = original_info.get("timestamp", "")
            device_id = original_info.get("id", "")
            date_utc = timestamp_to_utc_date(timestamp)

            image_id = f"materials_original_{safe_id(sample_code)}_{safe_id(timestamp)}_{safe_id(device_id or 'noid')}"
            sample_id = f"materials_sample_{safe_id(sample_code)}"

            row.update({
                "image_id": image_id,
                "image_path": rel_path(img_path, project_root),
                "dataset": "materialscloud",
                "subset": "all_original_figures",
                "source_folder": rel_parent,
                "image_role": "field_image",
                "original_split": "unknown",
                "sample_id": sample_id,
                "label_source": "",
                "condition_id": f"materials_field_{date_utc or 'unknown_date'}",
                "phone_id": "unknown",
                "illumination_id": "field_unknown",
                "split_group": sample_id,
                "has_reference": 1,
                "reference_info": "paper device has printed reference/color areas; ROI not yet annotated",
                "materials_sample_code": sample_code,
                "materials_timestamp": timestamp,
                "materials_date_utc": date_utc,
                "materials_device_id": device_id,
                "exclude": 0,
                "memo": "pH label is not in filename; merge FieldTestAllData CSV or fill manually",
            })
            rows.append(row)
            continue

        # Other image files in Materials folder. Keep them visible but mark as unknown role.
        image_id = f"materials_other_{safe_id(img_path.stem)}"
        row.update({
            "image_id": image_id,
            "image_path": rel_path(img_path, project_root),
            "dataset": "materialscloud",
            "subset": "other_images",
            "source_folder": rel_parent,
            "image_role": "unknown_image",
            "sample_id": image_id,
            "condition_id": "materials_other_unknown",
            "phone_id": "unknown",
            "illumination_id": "unknown",
            "split_group": image_id,
            "has_reference": 0,
            "exclude": 1,
            "exclude_reason": "unknown_materials_image_role",
            "memo": "Review manually",
        })
        rows.append(row)

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def merge_materials_metadata(
    df: pd.DataFrame,
    metadata_csv: Optional[Path],
    id_col: str,
    ph_col: str,
    sample_col: str = "",
) -> pd.DataFrame:
    if metadata_csv is None:
        return df
    if not metadata_csv.exists():
        raise FileNotFoundError(metadata_csv)
    meta = pd.read_csv(metadata_csv)
    missing = [c for c in [id_col, ph_col] if c and c not in meta.columns]
    if missing:
        raise ValueError(f"Metadata CSV is missing columns: {missing}. Available columns: {list(meta.columns)}")

    meta2 = meta.copy()
    meta2["__merge_id"] = meta2[id_col].astype(str).str.strip()
    meta2["__ph"] = meta2[ph_col].apply(parse_float)
    if sample_col and sample_col in meta2.columns:
        meta2["__sample"] = meta2[sample_col].astype(str).str.strip()
    else:
        meta2["__sample"] = ""

    # Deduplicate conservatively.
    meta2 = meta2.dropna(subset=["__ph"])
    meta2 = meta2.drop_duplicates("__merge_id", keep="first")
    label_map = meta2.set_index("__merge_id")[["__ph", "__sample"]].to_dict("index")

    mask = (df["dataset"] == "materialscloud") & (df["image_role"] == "field_image")
    filled = 0
    for idx, row in df[mask].iterrows():
        mid = str(row.get("materials_device_id", "")).strip()
        if mid in label_map:
            ph = label_map[mid]["__ph"]
            df.at[idx, "label_pH"] = ph
            df.at[idx, "label_raw"] = ph
            df.at[idx, "label_class"] = ph_to_class(ph)
            df.at[idx, "label_source"] = f"metadata:{metadata_csv.name}:{ph_col}"
            if sample_col and label_map[mid]["__sample"]:
                sample_id = f"materials_sample_{safe_id(label_map[mid]['__sample'])}"
                df.at[idx, "sample_id"] = sample_id
                df.at[idx, "split_group"] = sample_id
            filled += 1

    print(f"Materials metadata merge: filled label_pH for {filled} field images using {metadata_csv.name}")
    return df


def write_calibration_feature_tables(raw_materials: Path, project_root: Path, out_dir: Path) -> None:
    """Copy/standardize CalibrationData_*.csv into processed feature tables, if present."""
    if not raw_materials.exists():
        return
    csv_files = sorted(raw_materials.rglob("CalibrationData_*.csv"))
    if not csv_files:
        return

    feature_rows = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"Warning: could not read {csv_path}: {e}")
            continue
        indicator = csv_path.stem.replace("CalibrationData_", "")
        df = df.copy()
        df.insert(0, "feature_table_id", f"materials_calibration_features_{safe_id(indicator)}")
        df.insert(1, "dataset", "materialscloud")
        df.insert(2, "subset", "calibration_data")
        df.insert(3, "indicator", indicator)
        df.insert(4, "source_csv", rel_path(csv_path, project_root))
        out_csv = out_dir / f"materials_calibration_features_{safe_id(indicator)}.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        feature_rows.append({
            "feature_table_id": f"materials_calibration_features_{safe_id(indicator)}",
            "source_csv": rel_path(csv_path, project_root),
            "rows": len(df),
            "columns": ";".join(map(str, df.columns)),
        })

    if feature_rows:
        pd.DataFrame(feature_rows).to_csv(out_dir / "manifest_materials_calibration_feature_tables.csv", index=False, encoding="utf-8-sig")
        print(f"Saved calibration feature table manifest with {len(feature_rows)} tables")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--materials-metadata-csv", type=Path, default=None,
                        help="Optional FieldTestAllData CSV for merging pH labels into All Original Figures rows")
    parser.add_argument("--materials-id-col", default="",
                        help="Column in metadata CSV matching filename ID_####, for example ID or image_id")
    parser.add_argument("--materials-ph-col", default="",
                        help="Column in metadata CSV containing numeric pH")
    parser.add_argument("--materials-sample-col", default="",
                        help="Optional metadata column to use as sample_id/split_group")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    raw_materials = project_root / "data" / "raw" / "materialscloud"
    raw_qub = project_root / "data" / "raw" / "qub_ph"
    out_dir = project_root / "data" / "interim" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    materials_df = scan_materials_dataset(raw_materials, project_root)
    qub_df = scan_qub_dataset(raw_qub, project_root)

    if args.materials_metadata_csv is not None:
        if not args.materials_id_col or not args.materials_ph_col:
            raise ValueError("When using --materials-metadata-csv, also provide --materials-id-col and --materials-ph-col")
        materials_df = merge_materials_metadata(
            materials_df,
            args.materials_metadata_csv,
            args.materials_id_col,
            args.materials_ph_col,
            args.materials_sample_col,
        )

    all_df = pd.concat([materials_df, qub_df], ignore_index=True)

    # Safety: enforce column order and uniqueness of image_id.
    for df in [materials_df, qub_df, all_df]:
        for c in MANIFEST_COLUMNS:
            if c not in df.columns:
                df[c] = ""

    duplicated = all_df[all_df["image_id"].duplicated(keep=False)].copy()
    if len(duplicated):
        dup_path = out_dir / "duplicated_image_id_v2.csv"
        duplicated.to_csv(dup_path, index=False, encoding="utf-8-sig")
        raise ValueError(f"Duplicated image_id values found. Check {dup_path}")

    materials_path = out_dir / "manifest_materials_base_v2.csv"
    qub_path = out_dir / "manifest_qub_base_v2.csv"
    all_path = out_dir / "manifest_all_base_v2.csv"

    materials_df[MANIFEST_COLUMNS].to_csv(materials_path, index=False, encoding="utf-8-sig")
    qub_df[MANIFEST_COLUMNS].to_csv(qub_path, index=False, encoding="utf-8-sig")
    all_df[MANIFEST_COLUMNS].to_csv(all_path, index=False, encoding="utf-8-sig")

    write_calibration_feature_tables(raw_materials, project_root, out_dir)

    print("\nSaved manifests")
    print(f"- {materials_path}")
    print(f"- {qub_path}")
    print(f"- {all_path}")

    print("\nRow counts by dataset/subset/image_role")
    if len(all_df):
        print(all_df.groupby(["dataset", "subset", "image_role"]).size().to_string())

    print("\nRows with numeric pH label")
    if len(all_df):
        tmp = all_df.copy()
        tmp["has_label_pH"] = tmp["label_pH"].astype(str).str.len() > 0
        print(tmp.groupby(["dataset", "subset", "image_role"])["has_label_pH"].sum().to_string())

    print("\nQUB phone_id counts")
    if len(qub_df):
        print(qub_df["phone_id"].value_counts(dropna=False).to_string())

    print("\nNext step")
    print("Review *_base_v2.csv, then copy edited versions to data/processed/manifests/.")


if __name__ == "__main__":
    main()
