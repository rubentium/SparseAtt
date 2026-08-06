#!/usr/bin/env python3
"""Score identical suffix tokens while varying the amount of preceding context."""

from __future__ import annotations

import argparse
import math
import sys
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
def suffix_perplexity(model, windows, target_tokens, mask_mode, batch_size, device, dtype):
    total_nll = 0.0
    total_tokens = 0
    sparse = any(getattr(layer, "is_sparse", False) for layer in model.model.layers)
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size].to(device)
        indices = _sample_sparse_indices(model, mask_mode) if sparse else None
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            logits = model(
                input_ids=batch, attention_mask=None, sparse_indices=indices
            )["logits"]
            suffix_logits = logits[:, -target_tokens - 1 : -1].float()
            suffix_labels = batch[:, -target_tokens:]
            nll = torch.nn.functional.cross_entropy(
                suffix_logits.reshape(-1, suffix_logits.shape[-1]),
                suffix_labels.reshape(-1),
                reduction="sum",
            )
        total_nll += float(nll)
        total_tokens += suffix_labels.numel()
    average = total_nll / total_tokens
    perplexity = math.exp(average) if average < 100 else float("inf")
    return average, perplexity, total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--pretokenized-dir", required=True)
    parser.add_argument(
        "--context-lengths", nargs="+", type=int, default=[8192, 16384, 24576, 30720]
    )
    parser.add_argument(
        "--deploy-fractions", nargs="+", default=["dense", "0.5", "0.25"]
    )
    parser.add_argument("--target-tokens", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--max-windows", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mask-mode", choices=["fixed", "resampled"], default="resampled")
    parser.add_argument("--mask-pool-size", type=int, default=128)
    parser.add_argument("--mask-seed", type=int, default=1234)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--share-masks", action="store_true")
    parser.add_argument(
        "--force-sparse-layers", choices=["checkpoint", "all"], default="checkpoint"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--tsv-output", required=True)
    args = parser.parse_args()

    torch.manual_seed(args.sampling_seed)
    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    tokenizer = load_tokenizer(args.tokenizer_path)
    max_context = max(args.context_lengths)
    full_windows = build_packed_windows(
        tokenizer=tokenizer,
        eval_len=max_context,
        dataset=None,
        dataset_config=None,
        split="train",
        text_column="text",
        max_windows=args.max_windows,
        cache_dir=None,
        pretokenized_dir=args.pretokenized_dir,
    )
    rows = []
    for context_length in args.context_lengths:
        if context_length % args.block_size:
            raise ValueError("Every context length must be divisible by block size")
        if args.target_tokens >= context_length:
            raise ValueError("target-tokens must be smaller than every context length")
        windows = full_windows[:, -context_length:].contiguous()
        block_count = context_length // args.block_size
        for fraction in args.deploy_fractions:
            deploy = (
                "dense"
                if fraction == "dense"
                else str(max(1, round(block_count * float(fraction))))
            )
            model = load_model_for_deploy(
                checkpoint_dir=args.checkpoint,
                deploy_sparsity=deploy,
                eval_len=context_length,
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
            nll, perplexity, tokens = suffix_perplexity(
                model,
                windows,
                args.target_tokens,
                args.mask_mode,
                args.batch_size,
                device,
                dtype,
            )
            rows.append(
                (
                    args.label,
                    args.checkpoint,
                    context_length,
                    fraction,
                    deploy,
                    args.target_tokens,
                    nll,
                    perplexity,
                    tokens,
                    len(windows),
                )
            )
            del model
            torch.cuda.empty_cache()

    output = Path(args.tsv_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        handle.write(
            "label\tcheckpoint\tcontext_length\tdeploy_fraction\tdeploy_budget\t"
            "target_tokens\tavg_nll\tperplexity\ttokens\twindows\n"
        )
        for row in rows:
            handle.write("\t".join(map(str, row)) + "\n")


if __name__ == "__main__":
    main()
