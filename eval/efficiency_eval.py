#!/usr/bin/env python3
"""Matched teacher-forced forward latency, throughput, and peak-memory sweep."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.checkpoint import parse_dtype, resolve_device
from eval.sparse_eval import (
    _sample_sparse_indices,
    build_packed_windows,
    load_model_for_deploy,
)
from sparseatt import load_tokenizer


@torch.no_grad()
def benchmark(model, batch, deploy, mask_mode, warmup, repeats, device, dtype):
    sparse = str(deploy).lower() != "dense" and any(
        getattr(layer, "is_sparse", False) for layer in model.model.layers
    )
    for _ in range(warmup):
        indices = _sample_sparse_indices(model, mask_mode) if sparse else None
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            model(input_ids=batch, attention_mask=None, sparse_indices=indices)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(repeats):
        indices = _sample_sparse_indices(model, mask_mode) if sparse else None
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            model(input_ids=batch, attention_mask=None, sparse_indices=indices)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    latency = elapsed / repeats
    return latency, batch.numel() / latency, torch.cuda.max_memory_allocated()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--pretokenized-dir", required=True)
    parser.add_argument("--deploy-sparsity", nargs="+", required=True)
    parser.add_argument("--eval-len", type=int, required=True)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mask-mode", choices=["fixed", "resampled"], default="resampled")
    parser.add_argument("--mask-pool-size", type=int, default=128)
    parser.add_argument("--mask-seed", type=int, default=1234)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--share-masks", action="store_true")
    parser.add_argument("--force-sparse-layers", choices=["checkpoint", "all"], default="checkpoint")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--tsv-output", required=True)
    args = parser.parse_args()

    torch.manual_seed(args.sampling_seed)
    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    tokenizer = load_tokenizer(args.tokenizer_path)
    windows = build_packed_windows(
        tokenizer=tokenizer,
        eval_len=args.eval_len,
        dataset=None,
        dataset_config=None,
        split="train",
        text_column="text",
        max_windows=args.batch_size,
        cache_dir=None,
        pretokenized_dir=args.pretokenized_dir,
    )
    batch = windows[: args.batch_size].to(device)
    rows = []
    for deploy in args.deploy_sparsity:
        model = load_model_for_deploy(
            checkpoint_dir=args.checkpoint,
            deploy_sparsity=deploy,
            eval_len=args.eval_len,
            block_size=args.block_size,
            pattern="random",
            force_sparse_layers=args.force_sparse_layers,
            mask_pool_size=args.mask_pool_size,
            mask_seed=args.mask_seed,
            h2o_recent=32,
            device=device,
            dtype=dtype,
            share_masks=args.share_masks,
        )
        latency, throughput, peak_memory = benchmark(
            model,
            batch,
            deploy,
            args.mask_mode,
            args.warmup,
            args.repeats,
            device,
            dtype,
        )
        density = 1.0
        if deploy != "dense":
            densities = [
                layer.self_attn.realized_block_density()
                for layer in model.model.layers
                if getattr(layer, "is_sparse", False)
            ]
            density = sum(densities) / len(densities)
        rows.append(
            (
                args.label,
                args.checkpoint,
                deploy,
                density,
                args.eval_len,
                args.batch_size,
                latency,
                throughput,
                peak_memory,
            )
        )
        del model
        torch.cuda.empty_cache()

    output = Path(args.tsv_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        handle.write(
            "label\tcheckpoint\tdeploy\trealized_density\teval_len\tbatch_size\t"
            "latency_s\ttokens_per_second\tpeak_memory_bytes\n"
        )
        for row in rows:
            handle.write("\t".join(map(str, row)) + "\n")


if __name__ == "__main__":
    main()
