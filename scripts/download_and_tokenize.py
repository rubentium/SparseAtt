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
from datasets import (
    Dataset,
    concatenate_datasets,
    get_dataset_config_names,
    get_dataset_split_names,
    interleave_datasets,
    load_dataset,
)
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


def _load_streaming_config(dataset_name, config_name, requested_split):
    available_splits = get_dataset_split_names(dataset_name, config_name)
    if not available_splits:
        raise RuntimeError(f"No splits found for {dataset_name} config {config_name}")

    if requested_split in available_splits:
        splits_to_load = [requested_split]
    else:
        print(
            f"Requested split '{requested_split}' is unavailable for {dataset_name}/{config_name}. "
            f"Falling back to available splits: {available_splits}"
        )
        preferred_order = ["train", "auxiliary_train", "validation", "dev", "test"]
        splits_to_load = [name for name in preferred_order if name in available_splits]
        splits_to_load.extend(
            name for name in available_splits if name not in splits_to_load
        )

    streams = []
    split_errors = []
    for split_name in splits_to_load:
        try:
            streams.append(
                load_dataset(
                    dataset_name,
                    config_name,
                    split=split_name,
                    streaming=True,
                )
            )
        except Exception as split_error:
            split_errors.append((split_name, split_error))

    if not streams:
        error_lines = [f"{config_name}:{name}: {error}" for name, error in split_errors]
        details = "; ".join(error_lines) if error_lines else "no splits could be loaded"
        raise RuntimeError(f"Failed to stream {dataset_name}/{config_name}: {details}")

    if len(streams) == 1:
        return streams[0]

    print(
        f"Interleaving {len(streams)} splits for {dataset_name}/{config_name}: {splits_to_load}"
    )
    return interleave_datasets(streams)


def load_streaming_dataset_with_fallback(dataset_name, split):
    try:
        return load_dataset(dataset_name, split=split, streaming=True)
    except Exception as primary_error:
        print(
            "Vanilla streaming load failed for "
            f"{dataset_name} ({split}): {primary_error}"
        )

    fallback_errors = []

    try:
        configs = get_dataset_config_names(dataset_name)
    except Exception as config_error:
        raise RuntimeError(
            f"Failed to resolve dataset configs for {dataset_name} after vanilla streaming load failed."
        ) from config_error

    if not configs:
        raise RuntimeError(
            f"Vanilla streaming load failed for {dataset_name}, and no dataset configs were found."
        )

    if "all" in configs:
        try:
            print(f"Falling back to config-aware streaming via 'all' for {dataset_name}")
            return _load_streaming_config(dataset_name, "all", split)
        except Exception as all_error:
            fallback_errors.append(("all", all_error))
    else:
        streaming_subsets = []

        for config in configs:
            try:
                print(f"Initializing stream for subset: {config}")
                subset_stream = _load_streaming_config(dataset_name, config, split)
                streaming_subsets.append(subset_stream)
            except Exception as subset_error:
                fallback_errors.append((config, subset_error))

        if streaming_subsets:
            print(f"Interleaving {len(streaming_subsets)} streaming subsets for {dataset_name}")
            return interleave_datasets(streaming_subsets)

    error_lines = [f"  - {name}: {error}" for name, error in fallback_errors]
    details = "\n".join(error_lines) if error_lines else "  - no fallback streams were created"
    raise RuntimeError(
        f"Failed to stream dataset {dataset_name} for split {split}.\n{details}"
    )


def get_stream_generator(dataset_name, split, num_samples=None):
    """Yields exactly num_samples from the streaming dataset, or all if num_samples is None."""
    ds = load_streaming_dataset_with_fallback(dataset_name, split)
    count = 0
    for example in ds:
        if num_samples is not None and count >= num_samples:
            break
        yield example
        count += 1


def _stringify_feature_value(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _serialize_example_text(example):
    for field_name in ("text", "content", "document", "body"):
        value = example.get(field_name)
        if isinstance(value, str) and value.strip():
            return value

    parts = []

    subject = example.get("subject")
    if subject:
        parts.append(f"Subject: {_stringify_feature_value(subject)}")

    question = example.get("question") or example.get("prompt") or example.get("instruction")
    if question:
        parts.append(f"Question: {_stringify_feature_value(question)}")

    choices = example.get("choices")
    if isinstance(choices, (list, tuple)) and choices:
        choice_lines = [
            f"{idx}. {_stringify_feature_value(choice)}"
            for idx, choice in enumerate(choices)
        ]
        parts.append("Choices:\n" + "\n".join(choice_lines))

        answer = example.get("answer")
        if answer is not None:
            if isinstance(answer, int) and 0 <= answer < len(choices):
                answer_text = _stringify_feature_value(choices[answer])
            else:
                answer_text = _stringify_feature_value(answer)
            parts.append(f"Answer: {answer_text}")

    if parts:
        return "\n\n".join(parts)

    fallback_parts = []
    for key, value in example.items():
        if value in (None, "", [], {}):
            continue
        fallback_parts.append(f"{key}: {_stringify_feature_value(value)}")

    if fallback_parts:
        return "\n".join(fallback_parts)

    raise RuntimeError(
        "Could not derive text content from dataset example. "
        f"Available columns: {sorted(example.keys())}"
    )


def _build_text_batch(batch):
    if not batch:
        return []

    field_names = list(batch.keys())
    batch_size = len(batch[field_names[0]])
    return [
        _serialize_example_text({name: batch[name][idx] for name in field_names})
        for idx in range(batch_size)
    ]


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

    input_ids_column = tokenized_ds.data.column("input_ids")
    total_tokens = pc.sum(pc.list_value_length(input_ids_column)).as_py()
    total_full_chunks = total_tokens // max_length
    min_chunks_per_worker = 8

    if total_full_chunks == 0:
        raise RuntimeError("No packed chunks produced — dataset may be too small.")

    worker_cap_from_chunk_budget = max(1, total_full_chunks // min_chunks_per_worker)
    effective_num_proc = max(
        1,
        min(num_proc, len(tokenized_ds), total_full_chunks, worker_cap_from_chunk_budget),
    )

    print("--- Packing sequences into fixed-length chunks (parallel) ---")
    if effective_num_proc != num_proc:
        print(
            f"    Requested {num_proc} workers, reducing to {effective_num_proc} "
            f"for {total_full_chunks} full chunks "
            f"(~{min_chunks_per_worker} chunks per worker minimum)"
        )
    print(f"    Workers: {effective_num_proc}  |  max_length: {max_length}")

    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Expose dataset to worker processes via inherited fork memory (no IPC copy)
    _GLOBAL_DS = tokenized_ds

    shard_args = [
        (i, effective_num_proc, max_length, str(tmp_dir / f"shard_{i:05d}"))
        for i in range(effective_num_proc)
    ]

    # 'fork' context so workers inherit _GLOBAL_DS without pickling
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=effective_num_proc) as pool:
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
    parser.add_argument("--num_shards", type=int, default=2500, help="Units of 10k rows (only used if --full_dataset is not set)")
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
            _build_text_batch(batch),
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