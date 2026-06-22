"""
Run recorded QUB experiments from a CSV manifest.

This file is intentionally placed outside scripts/ because it is an experiment
record / execution wrapper, not a reusable preprocessing or modeling function.

Example commands from project root:

  python experiments/run_from_manifest.py --project-root . --stage seed42_baseline --dry-run
  python experiments/run_from_manifest.py --project-root . --stage seed42_baseline
  python experiments/run_from_manifest.py --project-root . --stage lab_s7_multiseed
  python experiments/run_from_manifest.py --project-root . --run-name qub_lopo_samsung_s7_seed123_lab_resnet18_full

By default, completed runs are skipped when the expected metrics_summary.csv exists.
Use --force to rerun.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List


DEFAULT_MANIFEST = Path("experiments") / "qub_run_manifest.csv"


def str_to_bool(value: object) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def read_manifest(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {
        "enabled",
        "stage",
        "run_name",
        "script",
        "split_file",
        "input_type",
        "model",
        "epochs",
        "batch_size",
        "use_class_weights",
    }
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    return rows


def filter_rows(
    rows: Iterable[Dict[str, str]],
    stage: str,
    run_name: str | None,
    include_disabled: bool,
) -> List[Dict[str, str]]:
    selected: List[Dict[str, str]] = []
    for row in rows:
        if not include_disabled and not str_to_bool(row.get("enabled")):
            continue
        if stage != "all" and row.get("stage") != stage:
            continue
        if run_name and row.get("run_name") != run_name:
            continue
        selected.append(row)
    return selected


def expected_output_dir(project_root: Path, run_name: str) -> Path:
    return project_root / "outputs" / "qub_cnn_baseline" / run_name


def build_command(project_root: Path, row: Dict[str, str]) -> List[str]:
    cmd = [
        sys.executable,
        str(project_root / row["script"]),
        "--project-root",
        str(project_root),
        "--split-file",
        row["split_file"],
        "--input-type",
        row["input_type"],
        "--model",
        row["model"],
        "--epochs",
        str(row["epochs"]),
        "--batch-size",
        str(row["batch_size"]),
        "--run-name",
        row["run_name"],
    ]
    if str_to_bool(row.get("use_class_weights")):
        cmd.append("--use-class-weights")
    extra_args = (row.get("extra_args") or "").strip()
    if extra_args:
        cmd.extend(shlex.split(extra_args))
    return cmd


def run_one(project_root: Path, row: Dict[str, str], dry_run: bool, force: bool) -> int:
    run_name = row["run_name"]
    out_dir = expected_output_dir(project_root, run_name)
    metrics = out_dir / "metrics_summary.csv"
    if metrics.exists() and not force:
        print(f"[SKIP] {run_name} already has metrics_summary.csv")
        return 0

    cmd = build_command(project_root, row)
    print("\n[RUN]", run_name)
    print(" ".join(shlex.quote(c) for c in cmd))

    if dry_run:
        return 0

    log_dir = project_root / "outputs" / "experiment_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{run_name}_{timestamp}.log"

    with log_path.open("w", encoding="utf-8") as log:
        log.write("Command:\n")
        log.write(" ".join(shlex.quote(c) for c in cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(
            cmd,
            cwd=project_root,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    print(f"[LOG] {log_path}")
    if proc.returncode != 0:
        print(f"[FAIL] {run_name} returned {proc.returncode}")
    else:
        print(f"[DONE] {run_name}")
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".", help="Project root, e.g. .")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--stage",
        default="all",
        help="Stage to run: sanity_check, seed42_baseline, lab_s7_multiseed, raw_s7_seed_check, or all",
    )
    parser.add_argument("--run-name", default=None, help="Run exactly one run_name from manifest")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--force", action="store_true", help="Rerun even if metrics_summary.csv exists")
    parser.add_argument("--include-disabled", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = project_root / manifest_path

    rows = read_manifest(manifest_path)
    selected = filter_rows(rows, args.stage, args.run_name, args.include_disabled)
    if not selected:
        print("No experiments selected.")
        return

    print(f"Project root: {project_root}")
    print(f"Manifest: {manifest_path}")
    print(f"Selected runs: {len(selected)}")

    failures = []
    for row in selected:
        code = run_one(project_root, row, dry_run=args.dry_run, force=args.force)
        if code != 0:
            failures.append((row["run_name"], code))
            break

    if failures:
        print("\nFailures:")
        for name, code in failures:
            print(f"- {name}: {code}")
        raise SystemExit(1)

    print("\nAll selected runs finished or were skipped.")


if __name__ == "__main__":
    main()
