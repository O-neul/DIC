#!/usr/bin/env python
"""
Collect QUB CNN baseline results and compute LOPO robustness gaps.

Important behavior:
- For LOPO robustness gaps, the in-domain reference is chosen from the
  three-smartphones in-domain run, not the full QUB in-domain run.
- If a three-smartphones in-domain reference is not available for the same
  input_type/model/pretrained/seed, the script falls back to the best available
  in-domain run and marks this in `reference_note`.

Expected input directory:
  outputs/qub_cnn_baseline/<run_name>/metrics_summary.csv

Outputs:
  outputs/tables/qub_cnn_results_summary.csv
  outputs/tables/qub_cnn_robustness_gap.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


PHONE_NAMES = ["iphone6p", "samsung_j5", "samsung_s7"]
INPUT_TYPES = ["bg_subtracted_rgb", "raw_rgb", "lab"]
MODELS = ["mobilenet_v3_small", "mobilenet_v3", "resnet18", "resnet34", "resnet50"]


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def parse_seed(text: str, config: Dict[str, Any]) -> Optional[int]:
    for key in ["seed", "random_seed"]:
        if key in config and config[key] not in [None, ""]:
            try:
                return int(config[key])
            except Exception:
                pass
    m = re.search(r"seed[_-]?(\d+)", text, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def parse_input_type(text: str, config: Dict[str, Any]) -> str:
    value = str(config.get("input_type", "") or "").strip()
    if value:
        return value

    low = text.lower()
    if "bg_subtracted_rgb" in low or "bgsub" in low or "background" in low:
        return "bg_subtracted_rgb"
    if "raw_rgb" in low or "raw" in low:
        return "raw_rgb"
    if re.search(r"(^|[_-])lab([_-]|$)", low):
        return "lab"
    return "unknown"


def parse_model(text: str, config: Dict[str, Any]) -> str:
    value = str(config.get("model", "") or "").strip()
    if value:
        return value

    low = text.lower()
    for model in MODELS:
        if model in low:
            return model
    return "unknown"


def parse_pretrained(text: str, config: Dict[str, Any]) -> bool:
    if "pretrained" in config:
        val = config["pretrained"]
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ["true", "1", "yes", "y"]
    low = text.lower()
    # Treat explicit pretrained in the run name as True. Current baseline names do not include it.
    return "pretrained" in low and "no_pretrained" not in low and "nopretrained" not in low


def parse_split_type(text: str, config: Dict[str, Any]) -> str:
    split_file = str(config.get("split_file", "") or "")
    combined = f"{text} {split_file}".lower()
    if "lopo" in combined or "holdout" in combined:
        return "lopo"
    if "indomain" in combined or "in_domain" in combined:
        return "indomain"
    if "original_train_test" in combined:
        return "original"
    return "unknown"


def parse_holdout_phone(text: str, config: Dict[str, Any]) -> str:
    for key in ["holdout_phone", "holdout", "test_phone"]:
        if key in config and config[key]:
            return str(config[key])
    combined = f"{text} {config.get('split_file', '')}".lower()
    for phone in PHONE_NAMES:
        if phone in combined:
            return phone
    return ""


def parse_indomain_scope(text: str, config: Dict[str, Any], split_type: str) -> str:
    split_file = str(config.get("split_file", "") or "")
    combined = f"{text} {split_file}".lower()

    if split_type == "lopo":
        return "three_smartphones"
    if "threephone" in combined or "three_smartphones" in combined or "three-smartphones" in combined:
        return "three_smartphones"
    if "qub_indomain" in combined or "indomain_seed" in combined:
        return "all_qub"
    return "unknown"


def get_metric_row(metrics: pd.DataFrame, split_name: str) -> Dict[str, Any]:
    if "split" not in metrics.columns:
        return {}
    sub = metrics[metrics["split"].astype(str).str.lower() == split_name.lower()]
    if sub.empty:
        return {}
    return sub.iloc[0].to_dict()


def as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def collect_run(run_dir: Path) -> Optional[Dict[str, Any]]:
    metrics_path = run_dir / "metrics_summary.csv"
    if not metrics_path.exists():
        return None

    try:
        metrics = pd.read_csv(metrics_path)
    except Exception as exc:
        return {
            "run_name": run_dir.name,
            "error": f"failed_to_read_metrics_summary: {exc}",
        }

    config = load_json(run_dir / "run_config.json")
    run_name = run_dir.name
    text_for_parse = run_name

    split_type = parse_split_type(text_for_parse, config)
    holdout_phone = parse_holdout_phone(text_for_parse, config)
    indomain_scope = parse_indomain_scope(text_for_parse, config, split_type)
    input_type = parse_input_type(text_for_parse, config)
    model = parse_model(text_for_parse, config)
    pretrained = parse_pretrained(text_for_parse, config)
    seed = parse_seed(text_for_parse, config)

    train_row = get_metric_row(metrics, "train")
    val_row = get_metric_row(metrics, "val")
    test_row = get_metric_row(metrics, "test")

    row = {
        "run_name": run_name,
        "run_dir": run_dir.as_posix(),
        "split_type": split_type,
        "indomain_scope": indomain_scope,
        "holdout_phone": holdout_phone,
        "input_type": input_type,
        "model": model,
        "pretrained": pretrained,
        "seed": seed,
        "train_loss": as_float(train_row.get("loss")),
        "train_accuracy": as_float(train_row.get("accuracy", train_row.get("train_accuracy"))),
        "train_balanced_accuracy": as_float(train_row.get("balanced_accuracy", train_row.get("train_balanced_accuracy"))),
        "train_macro_f1": as_float(train_row.get("macro_f1", train_row.get("train_macro_f1"))),
        "val_loss": as_float(val_row.get("loss")),
        "val_accuracy": as_float(val_row.get("accuracy")),
        "val_balanced_accuracy": as_float(val_row.get("balanced_accuracy")),
        "val_macro_f1": as_float(val_row.get("macro_f1")),
        "test_loss": as_float(test_row.get("loss")),
        "test_accuracy": as_float(test_row.get("accuracy")),
        "test_balanced_accuracy": as_float(test_row.get("balanced_accuracy")),
        "test_macro_f1": as_float(test_row.get("macro_f1")),
        "error": "",
    }
    return row


def choose_indomain_reference(lopo_row: pd.Series, results: pd.DataFrame) -> tuple[Optional[pd.Series], str]:
    """Choose the correct in-domain baseline for a LOPO run.

    Priority:
      1. Same input/model/pretrained/seed and three_smartphones in-domain.
      2. Same input/model/pretrained and three_smartphones in-domain, any seed.
      3. Same input/model/pretrained/seed and any in-domain.
      4. Same input/model/pretrained and any in-domain.
    """
    indomain = results[results["split_type"] == "indomain"].copy()
    base = indomain[
        (indomain["input_type"] == lopo_row["input_type"])
        & (indomain["model"] == lopo_row["model"])
        & (indomain["pretrained"] == lopo_row["pretrained"])
    ].copy()

    if base.empty:
        return None, "no_matching_indomain_reference"

    same_seed = base[base["seed"] == lopo_row["seed"]]
    preferred = same_seed[same_seed["indomain_scope"] == "three_smartphones"]
    if not preferred.empty:
        return preferred.sort_values("test_macro_f1", ascending=False).iloc[0], "matched_three_smartphones_same_seed"

    preferred = base[base["indomain_scope"] == "three_smartphones"]
    if not preferred.empty:
        return preferred.sort_values("test_macro_f1", ascending=False).iloc[0], "matched_three_smartphones_any_seed"

    if not same_seed.empty:
        return same_seed.sort_values("test_macro_f1", ascending=False).iloc[0], "fallback_any_scope_same_seed"

    return base.sort_values("test_macro_f1", ascending=False).iloc[0], "fallback_any_scope_any_seed"


def compute_robustness_gaps(results: pd.DataFrame) -> pd.DataFrame:
    lopo = results[results["split_type"] == "lopo"].copy()
    rows = []
    for _, lrow in lopo.iterrows():
        ref, note = choose_indomain_reference(lrow, results)
        if ref is None:
            rows.append({
                "input_type": lrow.get("input_type"),
                "model": lrow.get("model"),
                "pretrained": lrow.get("pretrained"),
                "seed": lrow.get("seed"),
                "holdout_phone": lrow.get("holdout_phone"),
                "reference_note": note,
            })
            continue

        ind_f1 = as_float(ref.get("test_macro_f1"))
        lopo_f1 = as_float(lrow.get("test_macro_f1"))
        ind_acc = as_float(ref.get("test_accuracy"))
        lopo_acc = as_float(lrow.get("test_accuracy"))
        ind_bacc = as_float(ref.get("test_balanced_accuracy"))
        lopo_bacc = as_float(lrow.get("test_balanced_accuracy"))

        rows.append({
            "input_type": lrow.get("input_type"),
            "model": lrow.get("model"),
            "pretrained": lrow.get("pretrained"),
            "seed": lrow.get("seed"),
            "holdout_phone": lrow.get("holdout_phone"),
            "indomain_scope": ref.get("indomain_scope"),
            "indomain_run_name": ref.get("run_name"),
            "lopo_run_name": lrow.get("run_name"),
            "indomain_test_accuracy": ind_acc,
            "lopo_test_accuracy": lopo_acc,
            "robustness_gap_accuracy": None if ind_acc is None or lopo_acc is None else ind_acc - lopo_acc,
            "retention_ratio_accuracy": None if ind_acc in [None, 0] or lopo_acc is None else lopo_acc / ind_acc,
            "indomain_test_balanced_accuracy": ind_bacc,
            "lopo_test_balanced_accuracy": lopo_bacc,
            "robustness_gap_balanced_accuracy": None if ind_bacc is None or lopo_bacc is None else ind_bacc - lopo_bacc,
            "retention_ratio_balanced_accuracy": None if ind_bacc in [None, 0] or lopo_bacc is None else lopo_bacc / ind_bacc,
            "indomain_test_macro_f1": ind_f1,
            "lopo_test_macro_f1": lopo_f1,
            "robustness_gap_macro_f1": None if ind_f1 is None or lopo_f1 is None else ind_f1 - lopo_f1,
            "retention_ratio_macro_f1": None if ind_f1 in [None, 0] or lopo_f1 is None else lopo_f1 / ind_f1,
            "reference_note": note,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--results-root", type=str, default="outputs/qub_cnn_baseline")
    parser.add_argument("--out-dir", type=str, default="outputs/tables")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_root = (project_root / args.results_root).resolve()
    out_dir = (project_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not results_root.exists():
        raise FileNotFoundError(f"Results root not found: {results_root}")

    rows = []
    for run_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        row = collect_run(run_dir)
        if row is not None:
            rows.append(row)

    results = pd.DataFrame(rows)
    if results.empty:
        raise RuntimeError(f"No runs found under: {results_root}")

    preferred_cols = [
        "run_name", "split_type", "indomain_scope", "holdout_phone",
        "input_type", "model", "pretrained", "seed",
        "test_loss", "test_accuracy", "test_balanced_accuracy", "test_macro_f1",
        "val_loss", "val_accuracy", "val_balanced_accuracy", "val_macro_f1",
        "train_loss", "train_accuracy", "train_balanced_accuracy", "train_macro_f1",
        "run_dir", "error",
    ]
    for col in preferred_cols:
        if col not in results.columns:
            results[col] = None
    results = results[preferred_cols]

    # Stable, readable ordering.
    results = results.sort_values(
        ["input_type", "split_type", "indomain_scope", "holdout_phone", "run_name"],
        na_position="last",
    )

    gaps = compute_robustness_gaps(results)
    if not gaps.empty:
        gaps = gaps.sort_values(["input_type", "holdout_phone", "model", "seed"], na_position="last")

    results_path = out_dir / "qub_cnn_results_summary.csv"
    gaps_path = out_dir / "qub_cnn_robustness_gap.csv"
    results.to_csv(results_path, index=False, encoding="utf-8-sig")
    gaps.to_csv(gaps_path, index=False, encoding="utf-8-sig")

    print("Saved:")
    print(f"- {results_path}")
    print(f"- {gaps_path}")

    print("\nTest metrics summary:")
    display_cols = [
        "run_name", "split_type", "indomain_scope", "holdout_phone",
        "input_type", "model", "pretrained", "seed",
        "test_accuracy", "test_balanced_accuracy", "test_macro_f1",
    ]
    print(results[display_cols].to_string(index=False))

    print("\nRobustness gaps:")
    if gaps.empty:
        print("No LOPO runs found.")
    else:
        gap_cols = [
            "input_type", "model", "pretrained", "seed", "holdout_phone",
            "indomain_scope", "indomain_test_macro_f1", "lopo_test_macro_f1",
            "robustness_gap_macro_f1", "retention_ratio_macro_f1", "reference_note",
        ]
        for col in gap_cols:
            if col not in gaps.columns:
                gaps[col] = None
        print(gaps[gap_cols].to_string(index=False))


if __name__ == "__main__":
    main()
