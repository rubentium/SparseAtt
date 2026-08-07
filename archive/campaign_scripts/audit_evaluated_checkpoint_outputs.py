#!/usr/bin/env python3
import re
from collections import defaultdict
from pathlib import Path


RESULTS = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results")
CHECKPOINT = re.compile(
    r"/mloscratch/homes/navasard/sparse/checkpoints/[^\s\t\"']+/checkpoint-\d+"
)


def main():
    files_by_checkpoint = defaultdict(set)
    for path in RESULTS.rglob("*"):
        if not path.is_file():
            continue
        text_path = str(path)
        if "INVALID_DENSE" in text_path or "/logs/" in text_path:
            continue
        if path.name.startswith("jobs") or path.suffix not in {
            ".tsv",
            ".csv",
            ".json",
            ".jsonl",
        }:
            continue
        try:
            if path.stat().st_size > 5_000_000:
                continue
            content = path.read_text(errors="replace")
        except OSError:
            continue
        for checkpoint in CHECKPOINT.findall(content):
            files_by_checkpoint[checkpoint].add(str(path.relative_to(RESULTS)))

    for checkpoint, files in sorted(files_by_checkpoint.items()):
        if any(
            marker in checkpoint
            for marker in (
                "365m",
                "1_2b",
                "3b",
                "run_20260523_215035",
                "run_20260527_053212",
            )
        ):
            print(f"{len(files)}\t{checkpoint}")


if __name__ == "__main__":
    main()
