import argparse
import json
import os
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer


def get_stream_generator(dataset_name, split, num_samples=None):
    """Yields exactly num_samples from the streaming dataset, or all if num_samples is None."""
    ds = load_dataset(dataset_name, split=split, streaming=True)
    count = 0
    for example in ds:
        if num_samples is not None and count >= num_samples:
            break
        yield example
        count += 1


def pack_sequences(tokenized_ds, max_length):
    """
    Concatenate all token ids into one long stream and slice into fixed-length
    chunks of exactly max_length. No padding — every output example is full.
    The last partial chunk is discarded.
    """
    print("--- Packing sequences into fixed-length chunks ---")
    # Flatten all input_ids into a single list
    all_ids = []
    for example in tokenized_ds:
        all_ids.extend(example["input_ids"])

    # Slice into non-overlapping chunks of max_length
    total_tokens = len(all_ids)
    n_chunks = total_tokens // max_length
    print(f"Total tokens: {total_tokens:,} → {n_chunks:,} chunks of {max_length} (discarding {total_tokens % max_length} leftover tokens)")

    packed = {
        "input_ids": [],
        "attention_mask": [],
    }
    for i in range(n_chunks):
        chunk = all_ids[i * max_length : (i + 1) * max_length]
        packed["input_ids"].append(chunk)
        packed["attention_mask"].append([1] * max_length)

    return Dataset.from_dict(packed)


def main():
    parser = argparse.ArgumentParser(description="Efficient Dataset Tokenizer with Sequence Packing")
    parser.add_argument("--dataset", type=str, default="monology/pile-uncopyrighted")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="/mloscratch/homes/navasard/qwen3_06b_base")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--num_shards", type=int, default=750, help="Units of 10k rows (only used if --full_dataset is not set)")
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

    # 4. Pack into fixed-length chunks of exactly max_length
    packed_ds = pack_sequences(tokenized_ds, args.max_length)

    # 5. Save
    print(f"--- Saving to {out_dir} ---")
    packed_ds.save_to_disk(str(out_dir / "tokenized"))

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