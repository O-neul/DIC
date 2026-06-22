"""
Create result tables and figures for the QUB baseline experiments.

This file is for reporting/record keeping. It does not train models.
It reads outputs created by scripts/05_train_qub_cnn_baseline.py and the
collector/summarizer scripts, then writes clean tables and figures under outputs/.

Example:
  python experiments/make_qub_result_tables_and_figures.py --project-root .

Optional:
  python experiments/make_qub_result_tables_and_figures.py --project-root . --skip-refresh
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLASS_ORDER = ["acidic", "neutral", "alkaline"]


def run_script(project_root: Path, script: str) -> None:
    script_path = project_root / script
    if not script_path.exists():
        print(f"[WARN] Missing script, skipped refresh step: {script_path}")
        return
    cmd = [sys.executable, str(script_path), "--project-root", str(project_root)]
    print("[REFRESH]", " ".join(cmd))
    subprocess.check_call(cmd, cwd=project_root)


def ensure_dirs(project_root: Path) -> Dict[str, Path]:
    dirs = {
        "tables": project_root / "outputs" / "tables",
        "figures": project_root / "outputs" / "figures",
        "reports": project_root / "outputs" / "reports",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    return pd.read_csv(path)


def fmt_mean_std(mean: float, std: float | None) -> str:
    if pd.isna(mean):
        return ""
    if std is None or pd.isna(std):
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def make_seed42_lopo_table(results: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows = results[
        (results["split_type"] == "lopo")
        & (results["seed"] == 42)
        & (results["input_type"].isin(["raw_rgb", "bg_subtracted_rgb", "lab"]))
    ].copy()
    keep = [
        "input_type",
        "holdout_phone",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_f1",
    ]
    rows = rows[keep].sort_values(["holdout_phone", "input_type"])
    rows.to_csv(out_path, index=False, encoding="utf-8-sig")
    return rows


def make_indomain_table(results: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows = results[
        (results["split_type"] == "indomain")
        & (results["indomain_scope"] == "three_smartphones")
        & (results["input_type"].isin(["raw_rgb", "bg_subtracted_rgb", "lab"]))
    ].copy()
    keep = [
        "input_type",
        "seed",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_f1",
    ]
    rows = rows[keep].sort_values(["input_type", "seed"])
    rows.to_csv(out_path, index=False, encoding="utf-8-sig")
    return rows


def make_robustness_paper_table(gap_summary: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows = gap_summary.copy()
    rows["lopo_macro_f1_mean_std"] = [
        fmt_mean_std(m, s)
        for m, s in zip(rows["lopo_test_macro_f1_mean"], rows["lopo_test_macro_f1_std"])
    ]
    rows["retention_mean"] = rows["retention_ratio_macro_f1_mean"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
    rows["gap_mean"] = rows["robustness_gap_macro_f1_mean"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
    keep = [
        "input_type",
        "holdout_phone",
        "n_seeds",
        "seeds",
        "indomain_test_macro_f1_mean",
        "lopo_macro_f1_mean_std",
        "gap_mean",
        "retention_mean",
    ]
    paper = rows[keep].sort_values(["holdout_phone", "input_type"])
    paper.to_csv(out_path, index=False, encoding="utf-8-sig")
    return paper


def plot_seed42_lopo(results: pd.DataFrame, out_path: Path) -> None:
    rows = results[
        (results["split_type"] == "lopo")
        & (results["seed"] == 42)
        & (results["input_type"].isin(["raw_rgb", "bg_subtracted_rgb", "lab"]))
    ].copy()
    if rows.empty:
        print("[WARN] No seed42 LOPO rows found; skipped", out_path)
        return
    pivot = rows.pivot(index="holdout_phone", columns="input_type", values="test_macro_f1")
    pivot = pivot.reindex(index=["iphone6p", "samsung_j5", "samsung_s7"])
    pivot = pivot[[c for c in ["raw_rgb", "bg_subtracted_rgb", "lab"] if c in pivot.columns]]

    ax = pivot.plot(kind="bar", figsize=(8, 4))
    ax.set_xlabel("Holdout phone")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Seed42 LOPO performance by input type")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Input type")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_indomain_vs_lopo_gap(gap: pd.DataFrame, out_path: Path) -> None:
    rows = gap[
        (gap["seed"] == 42)
        & (gap["input_type"].isin(["raw_rgb", "bg_subtracted_rgb", "lab"]))
    ].copy()
    if rows.empty:
        print("[WARN] No seed42 robustness gap rows found; skipped", out_path)
        return
    rows["condition"] = rows["input_type"] + "\n" + rows["holdout_phone"]
    x = np.arange(len(rows))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - width / 2, rows["indomain_test_macro_f1"], width, label="In-domain F1")
    ax.bar(x + width / 2, rows["lopo_test_macro_f1"], width, label="LOPO F1")
    ax.set_xticks(x)
    ax.set_xticklabels(rows["condition"], rotation=45, ha="right")
    ax.set_ylabel("Macro-F1")
    ax.set_title("In-domain vs LOPO macro-F1, seed42")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_lab_s7_seed_variability(gap: pd.DataFrame, out_path: Path) -> None:
    rows = gap[
        (gap["input_type"] == "lab")
        & (gap["holdout_phone"] == "samsung_s7")
    ].copy()
    if rows.empty:
        print("[WARN] No Lab + S7 rows found; skipped", out_path)
        return
    rows = rows.sort_values("seed")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rows["seed"].astype(str), rows["indomain_test_macro_f1"], marker="o", label="In-domain F1")
    ax.plot(rows["seed"].astype(str), rows["lopo_test_macro_f1"], marker="o", label="S7 LOPO F1")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Lab + Samsung S7 LOPO seed variability")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_confusion_matrix(path: Path) -> Tuple[pd.DataFrame, List[str], List[str]]:
    # CSV files were saved with an empty first column header. Read robustly.
    df = pd.read_csv(path, index_col=0)
    true_labels = [idx.replace("true_", "") for idx in df.index.astype(str).tolist()]
    pred_labels = [col.replace("pred_", "") for col in df.columns.astype(str).tolist()]
    df.index = true_labels
    df.columns = pred_labels
    return df, true_labels, pred_labels


def make_failure_mode_table(project_root: Path, results: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    records = []
    base = project_root / "outputs" / "qub_cnn_baseline"
    lopo = results[results["split_type"] == "lopo"].copy()
    for _, row in lopo.iterrows():
        run_name = row["run_name"]
        cm_path = base / run_name / "confusion_matrix_test.csv"
        if not cm_path.exists():
            continue
        cm, true_labels, pred_labels = parse_confusion_matrix(cm_path)
        recalls = {}
        for cls in CLASS_ORDER:
            if cls in cm.index:
                denom = cm.loc[cls, :].sum()
                recalls[f"recall_{cls}"] = cm.loc[cls, cls] / denom if denom else np.nan
            else:
                recalls[f"recall_{cls}"] = np.nan
        pred_counts = cm.sum(axis=0).sort_values(ascending=False)
        top_pred = pred_counts.index[0] if len(pred_counts) else ""
        top_pred_count = int(pred_counts.iloc[0]) if len(pred_counts) else 0
        records.append(
            {
                "run_name": run_name,
                "input_type": row.get("input_type", ""),
                "holdout_phone": row.get("holdout_phone", ""),
                "seed": row.get("seed", ""),
                "test_macro_f1": row.get("test_macro_f1", np.nan),
                **recalls,
                "top_predicted_class": top_pred,
                "top_predicted_count": top_pred_count,
                "n_test": int(cm.values.sum()),
            }
        )
    out = pd.DataFrame(records)
    if not out.empty:
        out = out.sort_values(["holdout_phone", "input_type", "seed"])
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out


def write_markdown_report(
    out_path: Path,
    indomain: pd.DataFrame,
    seed42_lopo: pd.DataFrame,
    robustness_paper: pd.DataFrame,
    failure_modes: pd.DataFrame,
) -> None:
    lines: List[str] = []
    lines.append("# QUB CNN baseline result summary")
    lines.append("")
    lines.append("This report is generated by `experiments/make_qub_result_tables_and_figures.py`.")
    lines.append("")

    lines.append("## Three-smartphone in-domain performance")
    lines.append("")
    lines.append(indomain.to_markdown(index=False) if not indomain.empty else "No rows.")
    lines.append("")

    lines.append("## Seed42 LOPO performance")
    lines.append("")
    lines.append(seed42_lopo.to_markdown(index=False) if not seed42_lopo.empty else "No rows.")
    lines.append("")

    lines.append("## Robustness gap summary")
    lines.append("")
    lines.append(robustness_paper.to_markdown(index=False) if not robustness_paper.empty else "No rows.")
    lines.append("")

    lines.append("## Confusion-matrix failure mode summary")
    lines.append("")
    if not failure_modes.empty:
        cols = [
            "input_type",
            "holdout_phone",
            "seed",
            "test_macro_f1",
            "recall_acidic",
            "recall_neutral",
            "recall_alkaline",
            "top_predicted_class",
            "top_predicted_count",
            "n_test",
        ]
        lines.append(failure_modes[cols].to_markdown(index=False))
    else:
        lines.append("No rows.")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--skip-refresh", action="store_true", help="Do not rerun collector/summarizer scripts")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    dirs = ensure_dirs(project_root)

    if not args.skip_refresh:
        run_script(project_root, "scripts/06_collect_qub_cnn_results.py")
        run_script(project_root, "scripts/07_summarize_qub_results.py")

    results = read_required_csv(dirs["tables"] / "qub_cnn_results_summary.csv")
    gap = read_required_csv(dirs["tables"] / "qub_cnn_robustness_gap.csv")
    gap_summary = read_required_csv(dirs["tables"] / "qub_cnn_robustness_gap_summary_by_condition.csv")

    indomain_table = make_indomain_table(
        results,
        dirs["tables"] / "qub_paper_table_threephone_indomain.csv",
    )
    seed42_lopo_table = make_seed42_lopo_table(
        results,
        dirs["tables"] / "qub_paper_table_seed42_lopo.csv",
    )
    robustness_paper = make_robustness_paper_table(
        gap_summary,
        dirs["tables"] / "qub_paper_table_robustness_summary.csv",
    )
    failure_modes = make_failure_mode_table(
        project_root,
        results,
        dirs["tables"] / "qub_confusion_failure_modes.csv",
    )

    plot_seed42_lopo(results, dirs["figures"] / "qub_seed42_lopo_macro_f1_by_input.png")
    plot_indomain_vs_lopo_gap(gap, dirs["figures"] / "qub_seed42_indomain_vs_lopo_macro_f1.png")
    plot_lab_s7_seed_variability(gap, dirs["figures"] / "qub_lab_s7_seed_variability.png")

    write_markdown_report(
        dirs["reports"] / "qub_cnn_baseline_summary.md",
        indomain_table,
        seed42_lopo_table,
        robustness_paper,
        failure_modes,
    )

    print("Saved report tables:")
    print("-", dirs["tables"] / "qub_paper_table_threephone_indomain.csv")
    print("-", dirs["tables"] / "qub_paper_table_seed42_lopo.csv")
    print("-", dirs["tables"] / "qub_paper_table_robustness_summary.csv")
    print("-", dirs["tables"] / "qub_confusion_failure_modes.csv")
    print("Saved figures:")
    print("-", dirs["figures"] / "qub_seed42_lopo_macro_f1_by_input.png")
    print("-", dirs["figures"] / "qub_seed42_indomain_vs_lopo_macro_f1.png")
    print("-", dirs["figures"] / "qub_lab_s7_seed_variability.png")
    print("Saved markdown report:")
    print("-", dirs["reports"] / "qub_cnn_baseline_summary.md")


if __name__ == "__main__":
    main()
