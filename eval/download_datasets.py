"""CLI for downloading raw downstream benchmark datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import download_task_dataset
from .tasks import canonical_task_name, list_supported_tasks


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download raw benchmark datasets for SparseAtt evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list_supported_tasks(),
        help="Tasks to download.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./eval_data",
        help="Directory where raw evaluation datasets are cached.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload datasets even if they already exist locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    task_names = [canonical_task_name(name) for name in args.tasks]
    results = []
    for task_name in task_names:
        cache_dir = download_task_dataset(task_name, args.data_dir, force=args.force)
        results.append({"task": task_name, "cache_dir": str(cache_dir)})

    output_path = Path(args.data_dir) / "download_manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("Downloaded tasks:")
    for row in results:
        print(f"  - {row['task']}: {row['cache_dir']}")
    print(f"Manifest written to {output_path}")


if __name__ == "__main__":
    main()