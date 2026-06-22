from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


METRIC_COLS = [
    "test_accuracy",
    "test_balanced_accuracy",
    "test_macro_f1",
]

GAP_METRIC_COLS = [
    "indomain_test_macro_f1",
    "lopo_test_macro_f1",
    "robustness_gap_macro_f1",
    "retention_ratio_macro_f1",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    flat_cols = []
    for col in df.columns:
        if isinstance(col, tuple):
            name = "_".join(str(x) for x in col if str(x) != "")
        else:
            name = str(col)
        flat_cols.append(name)
    df.columns = flat_cols
    return df


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    df = results.copy()

    for col in ["holdout_phone", "indomain_scope", "input_type", "model", "split_type"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    if "pretrained" in df.columns:
        df["pretrained"] = df["pretrained"].astype(str)
    else:
        df["pretrained"] = ""

    if "seed" in df.columns:
        df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
    else:
        df["seed"] = pd.NA

    for col in METRIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    group_cols = [
        "split_type",
        "indomain_scope",
        "holdout_phone",
        "input_type",
        "model",
        "pretrained",
    ]

    summary = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_runs=("run_name", "count"),
            n_seeds=("seed", lambda x: x.dropna().nunique()),
            seeds=("seed", lambda x: ",".join(str(int(v)) for v in sorted(x.dropna().unique()))),
            test_accuracy_mean=("test_accuracy", "mean"),
            test_accuracy_std=("test_accuracy", "std"),
            test_balanced_accuracy_mean=("test_balanced_accuracy", "mean"),
            test_balanced_accuracy_std=("test_balanced_accuracy", "std"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            test_macro_f1_min=("test_macro_f1", "min"),
            test_macro_f1_max=("test_macro_f1", "max"),
        )
        .reset_index()
    )

    return summary.sort_values(
        ["split_type", "indomain_scope", "holdout_phone", "input_type", "model", "pretrained"]
    )


def summarize_gaps(gaps: pd.DataFrame) -> pd.DataFrame:
    df = gaps.copy()

    for col in ["holdout_phone", "indomain_scope", "input_type", "model", "reference_note"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    if "pretrained" in df.columns:
        df["pretrained"] = df["pretrained"].astype(str)
    else:
        df["pretrained"] = ""

    if "seed" in df.columns:
        df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
    else:
        df["seed"] = pd.NA

    for col in GAP_METRIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    group_cols = [
        "input_type",
        "model",
        "pretrained",
        "holdout_phone",
        "indomain_scope",
        "reference_note",
    ]

    summary = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_seeds=("seed", lambda x: x.dropna().nunique()),
            seeds=("seed", lambda x: ",".join(str(int(v)) for v in sorted(x.dropna().unique()))),
            indomain_test_macro_f1_mean=("indomain_test_macro_f1", "mean"),
            indomain_test_macro_f1_std=("indomain_test_macro_f1", "std"),
            lopo_test_macro_f1_mean=("lopo_test_macro_f1", "mean"),
            lopo_test_macro_f1_std=("lopo_test_macro_f1", "std"),
            lopo_test_macro_f1_min=("lopo_test_macro_f1", "min"),
            lopo_test_macro_f1_max=("lopo_test_macro_f1", "max"),
            robustness_gap_macro_f1_mean=("robustness_gap_macro_f1", "mean"),
            robustness_gap_macro_f1_std=("robustness_gap_macro_f1", "std"),
            retention_ratio_macro_f1_mean=("retention_ratio_macro_f1", "mean"),
            retention_ratio_macro_f1_std=("retention_ratio_macro_f1", "std"),
        )
        .reset_index()
    )

    return summary.sort_values(["input_type", "holdout_phone", "model", "pretrained"])


def make_gap_seed_table(gaps: pd.DataFrame) -> pd.DataFrame:
    df = gaps.copy()
    for col in ["input_type", "model", "pretrained", "holdout_phone", "indomain_scope"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")
    df["lopo_test_macro_f1"] = pd.to_numeric(df["lopo_test_macro_f1"], errors="coerce")
    df["robustness_gap_macro_f1"] = pd.to_numeric(df["robustness_gap_macro_f1"], errors="coerce")
    df["retention_ratio_macro_f1"] = pd.to_numeric(df["retention_ratio_macro_f1"], errors="coerce")

    id_cols = ["input_type", "model", "pretrained", "holdout_phone", "indomain_scope"]
    value_cols = ["lopo_test_macro_f1", "robustness_gap_macro_f1", "retention_ratio_macro_f1"]

    tables = []
    for metric in value_cols:
        wide = df.pivot_table(index=id_cols, columns="seed", values=metric, aggfunc="first").reset_index()
        wide.columns = [str(c) if not isinstance(c, int) else f"seed{c}_{metric}" for c in wide.columns]
        rename = {}
        for c in wide.columns:
            if c.isdigit():
                rename[c] = f"seed{c}_{metric}"
        wide = wide.rename(columns=rename)
        tables.append(wide)

    out = tables[0]
    for t in tables[1:]:
        out = out.merge(t, on=id_cols, how="outer")
    return out.sort_values(id_cols)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".", help="Project root directory")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    table_dir = project_root / "outputs" / "tables"

    results_path = table_dir / "qub_cnn_results_summary.csv"
    gaps_path = table_dir / "qub_cnn_robustness_gap.csv"

    results = read_csv(results_path)
    gaps = read_csv(gaps_path)

    metric_summary = summarize_results(results)
    gap_summary = summarize_gaps(gaps)
    gap_seed_table = make_gap_seed_table(gaps)

    metric_summary_path = table_dir / "qub_cnn_metric_summary_by_condition.csv"
    gap_summary_path = table_dir / "qub_cnn_robustness_gap_summary_by_condition.csv"
    gap_seed_table_path = table_dir / "qub_cnn_robustness_gap_seed_table.csv"

    metric_summary.to_csv(metric_summary_path, index=False, encoding="utf-8-sig")
    gap_summary.to_csv(gap_summary_path, index=False, encoding="utf-8-sig")
    gap_seed_table.to_csv(gap_seed_table_path, index=False, encoding="utf-8-sig")

    print("Saved:")
    print(f"- {metric_summary_path}")
    print(f"- {gap_summary_path}")
    print(f"- {gap_seed_table_path}")

    print("\nRobustness gap summary:")
    display_cols = [
        "input_type",
        "holdout_phone",
        "n_seeds",
        "seeds",
        "indomain_test_macro_f1_mean",
        "lopo_test_macro_f1_mean",
        "lopo_test_macro_f1_std",
        "lopo_test_macro_f1_min",
        "lopo_test_macro_f1_max",
        "robustness_gap_macro_f1_mean",
        "retention_ratio_macro_f1_mean",
    ]
    print(gap_summary[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
