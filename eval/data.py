"""Dataset download and cache helpers for downstream evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from datasets import load_dataset, load_from_disk

from .tasks import get_task_spec


def task_cache_dir(data_dir: str | Path, task_name: str) -> Path:
    """Return the on-disk cache directory for one task."""
    return Path(data_dir) / task_name


def download_task_dataset(task_name: str, data_dir: str | Path, force: bool = False) -> Path:
    """Download a task dataset from Hugging Face and cache it locally."""
    spec = get_task_spec(task_name)
    target_dir = task_cache_dir(data_dir, spec.name)
    if target_dir.exists():
        if not force:
            print(f"[download] Reusing existing dataset at {target_dir}")
            return target_dir
        shutil.rmtree(target_dir)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    load_kwargs = {"path": spec.dataset_name}
    if spec.dataset_config is not None:
        load_kwargs["name"] = spec.dataset_config
    print(f"[download] Loading {spec.dataset_name} ({spec.dataset_config or 'default'})")
    dataset = load_dataset(**load_kwargs)
    dataset.save_to_disk(str(target_dir))

    manifest = {
        "task": spec.name,
        "dataset_name": spec.dataset_name,
        "dataset_config": spec.dataset_config,
        "splits": sorted(dataset.keys()),
    }
    with open(target_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return target_dir


def load_task_dataset(task_name: str, data_dir: str | Path):
    """Load a cached task dataset from disk."""
    target_dir = task_cache_dir(data_dir, get_task_spec(task_name).name)
    if not target_dir.exists():
        raise FileNotFoundError(
            f"Dataset cache not found for task '{task_name}': {target_dir}"
        )
    return load_from_disk(str(target_dir))


def ensure_task_dataset(task_name: str, data_dir: str | Path, download_missing: bool = False):
    """Load a cached dataset, optionally downloading it first if missing."""
    target_dir = task_cache_dir(data_dir, get_task_spec(task_name).name)
    if not target_dir.exists():
        if not download_missing:
            raise FileNotFoundError(
                f"Dataset cache not found for task '{task_name}': {target_dir}. "
                "Run the downloader first or pass --download-missing."
            )
        download_task_dataset(task_name, data_dir, force=False)
    return load_from_disk(str(target_dir))