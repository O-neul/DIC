"""Convenience wrapper: run the seed42 raw/bg-subtracted/Lab baseline block."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cmd = [
        sys.executable,
        str(root / "experiments" / "run_from_manifest.py"),
        "--project-root",
        str(root),
        "--stage",
        "seed42_baseline",
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    if args.force:
        cmd.append("--force")
    raise SystemExit(subprocess.call(cmd, cwd=root))


if __name__ == "__main__":
    main()
