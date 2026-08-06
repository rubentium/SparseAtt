#!/usr/bin/env python3
"""Build nested 30k/60k/90k natural-corpus evaluation windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset, Features, Sequence, Value


LENGTHS = (30_720, 61_440, 92_160)
SOURCES = {
    "pg19": "pg19_000.parquet",
    "gutenberg": "gutenberg_000.parquet",
}


def load_groups(path: Path, count: int) -> list[list[int]]:
    rows: list[list[int]] = []
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=32, columns=["input_ids"]):
        rows.extend(batch.column("input_ids").to_pylist())
        if len(rows) >= count * 3:
            break
    if len(rows) < count * 3:
        raise ValueError(f"{path} has only {len(rows)} usable rows")

    groups = []
    for index in range(count):
        start = index * 3
        group = rows[start] + rows[start + 1] + rows[start + 2]
        if len(group) != LENGTHS[-1]:
            raise ValueError(
                f"{path} group {index} has {len(group)} tokens, "
                f"expected {LENGTHS[-1]}"
            )
        groups.append(group)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts-root",
        default="/mloscratch/homes/navasard/data/longctx30k/parts",
    )
    parser.add_argument(
        "--output-root",
        default="/mloscratch/homes/navasard/data/context_extension_30k_90k",
    )
    parser.add_argument("--windows", type=int, default=8)
    args = parser.parse_args()

    if args.windows <= 0:
        raise ValueError("--windows must be positive")

    parts_root = Path(args.parts_root)
    output_root = Path(args.output_root)
    features = Features({"input_ids": Sequence(Value("int32"))})

    for corpus, filename in SOURCES.items():
        groups = load_groups(parts_root / filename, args.windows)
        for length in LENGTHS:
            output = output_root / corpus / str(length)
            if output.exists():
                raise FileExistsError(output)
            dataset = Dataset.from_dict(
                {"input_ids": [group[:length] for group in groups]},
                features=features,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            dataset.save_to_disk(output)
            print(
                f"saved corpus={corpus} length={length} "
                f"windows={len(dataset)} output={output}",
                flush=True,
            )


if __name__ == "__main__":
    main()
