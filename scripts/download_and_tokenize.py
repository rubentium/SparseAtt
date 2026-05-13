import argparse
import json
import multiprocessing
import os
import shutil
from pathlib import Path

# Redirect HuggingFace dataset cache to a user-writable location before
# any datasets import triggers cache directory creation.
os.environ.setdefault(
    "HF_DATASETS_CACHE",
    "/mloscratch/homes/navasard/hf_cache/datasets",
)
import numpy as np
import pyarrow.compute as pc
from datasets import load_dataset, Dataset, concatenate_datasets
from transformers import AutoTokenizer


# Module-level reference to the tokenized dataset so worker processes can
# inherit it via fork without pickling the entire Arrow table over IPC.
_GLOBAL_DS = None


def _pack_shard_worker(args):
    """Pack one shard of the tokenized dataset into fixed-length chunks.

    Runs in a forked worker process. Reads _GLOBAL_DS (inherited via fork),
    so no large data needs to be pickled over IPC — only the small result
    path string is returned.
    """
    shard_idx, num_shards, max_length, tmp_path = args

    # O(1) Arrow metadata slice — no row iteration
    shard = _GLOBAL_DS.shard(num_shards=num_shards, index=shard_idx, contiguous=True)

    # Vectorized C++ flatten of ListArray<int32/int64> → flat Int array
    flat = pc.list_flatten(shard.data.column("input_ids"))
    arr = flat.combine_chunks().to_pylist()  # to numpy via pyarrow is zero-copy friendly
    arr = np.asarray(arr, dtype=np.int32)

    n = len(arr) // max_length
    if n == 0:
        return None  # shard too small to produce even one chunk
    arr = arr[: n * max_length].reshape(n, max_length)

    packed = Dataset.from_dict({
        "input_ids": arr.tolist(),
        "attention_mask": [[1] * max_length] * n,
    })
    packed.save_to_disk(tmp_path)
    return tmp_path


def get_stream_generator(dataset_name, split, num_samples=None):
    """Yields exactly num_samples from the streaming dataset, or all if num_samples is None."""
    ds = load_dataset(dataset_name, split=split, streaming=True)
    count = 0
    for example in ds:
        if num_samples is not None and count >= num_samples:
            break
        yield example
        count += 1


def pack_sequences(tokenized_ds, max_length, num_proc, tmp_dir):
    """
    Parallel sequence packing.

    Splits the tokenized dataset into `num_proc` contiguous Arrow shards
    (O(1) metadata slices — no row iteration), then packs each shard in a
    separate worker process using vectorized PyArrow operations.  Workers
    save their packed shard to `tmp_dir` and return the path; the main
    process loads and concatenates the shards.

    Tokens at the tail of each shard that don't fill a complete chunk of
    `max_length` are discarded (≤ max_length-1 tokens per shard).
    """
    global _GLOBAL_DS

    print("--- Packing sequences into fixed-length chunks (parallel) ---")
    print(f"    Workers: {num_proc}  |  max_length: {max_length}")

    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Expose dataset to worker processes via inherited fork memory (no IPC copy)
    _GLOBAL_DS = tokenized_ds

    shard_args = [
        (i, num_proc, max_length, str(tmp_dir / f"shard_{i:05d}"))
        for i in range(num_proc)
    ]

    # 'fork' context so workers inherit _GLOBAL_DS without pickling
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=num_proc) as pool:
        results = pool.map(_pack_shard_worker, shard_args)

    # Filter out shards that were too small to produce any chunks
    shard_paths = [r for r in results if r is not None]

    if not shard_paths:
        raise RuntimeError("No packed chunks produced — dataset may be too small.")

    print(f"    Loading and concatenating {len(shard_paths)} packed shards ...")
    shards = [Dataset.load_from_disk(p) for p in shard_paths]
    packed_ds = concatenate_datasets(shards)

    total_chunks = sum(len(s) for s in shards)
    print(f"    Total packed examples: {total_chunks:,}")

    return packed_ds


def main():
    parser = argparse.ArgumentParser(description="Efficient Dataset Tokenizer with Sequence Packing")
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="/mloscratch/homes/navasard/qwen3_06b_base")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--num_shards", type=int, default=1000, help="Units of 10k rows (only used if --full_dataset is not set)")
    parser.add_argument("--full_dataset", action="store_true", help="Download entire dataset instead of limited shards")
    parser.add_argument("--num_proc", type=int, default=os.cpu_count() - 1)
    args = parser.parse_args()

    # 1. Setup paths and Tokenizer
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Suppress "sequence longer than model_max_length" warnings — we pack
    # raw token ids and never run long docs through the model directly.
    tokenizer.model_max_length = int(1e9)

    # 2. Materialize the subset (Download phase)
    if args.full_dataset:
        total_samples = None
        print(f"--- Downloading full dataset from {args.dataset} ---")
    else:
        total_samples = args.num_shards * 10_000
        print(f"--- Downloading {total_samples} samples from {args.dataset} ---")

    raw_ds = Dataset.from_generator(
        get_stream_generator,
        gen_kwargs={"dataset_name": args.dataset, "split": "train", "num_samples": total_samples}
    )

    # 3. Tokenize without padding or truncation — we'll pack afterwards
    print(f"--- Tokenizing with {args.num_proc} workers ---")

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=False,
            padding=False,
        )

    tokenized_ds = raw_ds.map(
        tokenize_fn,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=raw_ds.column_names,
        desc="Tokenizing"
    )

    # 3b. Report tokenized dataset size and flatten indices for contiguous access
    ds_bytes = sum(tokenized_ds.data.nbytes for _ in [tokenized_ds]) if hasattr(tokenized_ds, 'data') else 0
    print(f"--- Tokenized dataset: {len(tokenized_ds):,} examples, "
          f"{ds_bytes / 1e9:.2f} GB Arrow backing store ---")
    print("--- Flattening indices for contiguous Arrow access before packing ---")
    tokenized_ds = tokenized_ds.flatten_indices(num_proc=args.num_proc)

    # 4. Pack into fixed-length chunks of exactly max_length (parallel)
    tmp_shards_dir = out_dir / "tmp_shards"
    packed_ds = pack_sequences(
        tokenized_ds,
        max_length=args.max_length,
        num_proc=args.num_proc,
        tmp_dir=tmp_shards_dir,
    )

    # 5. Save first, then clean up temporary shard dirs
    print(f"--- Saving to {out_dir} ---")
    packed_ds.save_to_disk(str(out_dir / "tokenized"))

    if tmp_shards_dir.exists():
        shutil.rmtree(tmp_shards_dir, ignore_errors=True)

    with open(out_dir / "metadata.json", "w") as f:
        json.dump({
            "samples": len(packed_ds),
            "max_length": args.max_length,
            "tokenizer": args.tokenizer,
            "packed": True,
        }, f)

    print(f"Done! Total packed examples: {len(packed_ds)}")


if __name__ == "__main__":
    main()