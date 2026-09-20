#!/usr/bin/env python3
"""Held-out window and position-resolved NLL at a preselected attention tau."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import torch

from eval.checkpoint import parse_dtype, resolve_device
from eval.sparse_eval import build_packed_windows, load_model_for_deploy
from sparseatt import load_tokenizer

BASE = Path("/mloscratch/homes/navasard/sparse")
ROOT = BASE.parent
TOK = ROOT / "qwen3_06b_base"
DATA = {
    "fineweb": ROOT / "data/fineweb_val_seed42",
    "pg19": ROOT / "data/pg19_ood_windows",
    "arxiv": ROOT / "data/arxiv_ood_windows",
}
WINDOW_FIELDS = ["label", "checkpoint", "eval_len", "tau", "split", "corpus", "window", "avg_nll", "perplexity", "tokens"]
POSITION_FIELDS = ["label", "checkpoint", "eval_len", "tau", "split", "corpus", "window", "bin", "position_start", "position_end", "avg_nll", "perplexity", "tokens"]


def append(path: Path, fields: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        if new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def completed(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {(r["corpus"], int(r["window"])) for r in csv.DictReader(handle, delimiter="\t")}


@torch.no_grad()
def score_window(model, x: torch.Tensor, device: torch.device, dtype: torch.dtype, bins: int):
    x = x[None].to(device)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
        logits = model(input_ids=x, attention_mask=None)["logits"][:, :-1]
    target = x[:, 1:]
    length = target.shape[1]
    bounds = torch.linspace(0, length, bins + 1).round().long()
    total = 0.0
    count = 0
    by_bin = []
    for left in range(0, length, 512):
        right = min(left + 512, length)
        loss = torch.nn.functional.cross_entropy(
            logits[:, left:right].float().reshape(-1, logits.shape[-1]),
            target[:, left:right].reshape(-1), reduction="sum")
        total += float(loss)
        count += (right - left)
    for b in range(bins):
        left, right = int(bounds[b]), int(bounds[b + 1])
        subtotal = 0.0
        for chunk_left in range(left, right, 512):
            chunk_right = min(chunk_left + 512, right)
            loss = torch.nn.functional.cross_entropy(
                logits[:, chunk_left:chunk_right].float().reshape(-1, logits.shape[-1]),
                target[:, chunk_left:chunk_right].reshape(-1), reduction="sum")
            subtotal += float(loss)
        by_bin.append((b, left + 1, right, subtotal / (right - left), right - left))
    del x, logits, target
    return total / count, count, by_bin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tau", required=True, type=float)
    ap.add_argument("--eval-len", type=int, default=30720)
    ap.add_argument("--heldout-windows", type=int, default=2)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--window-output", type=Path, required=True)
    ap.add_argument("--position-output", type=Path, required=True)
    args = ap.parse_args()
    if not math.isfinite(args.tau) or args.tau <= 0:
        raise ValueError("tau must be positive and finite")

    device = resolve_device(None)
    dtype = parse_dtype("bf16")
    tokenizer = load_tokenizer(TOK)
    model = load_model_for_deploy(
        checkpoint_dir=args.checkpoint, deploy_sparsity="dense", eval_len=args.eval_len,
        block_size=128, pattern="random", force_sparse_layers="all", mask_pool_size=1,
        mask_seed=42, h2o_recent=128, device=device, dtype=dtype)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.div_(args.tau)

    done = completed(args.window_output)
    for corpus, directory in DATA.items():
        packed = build_packed_windows(
            tokenizer=tokenizer, eval_len=args.eval_len, dataset=None, dataset_config=None,
            split="train", text_column="text", max_windows=2 * args.heldout_windows,
            cache_dir=None, pretokenized_dir=str(directory))
        for index, window in enumerate(packed[args.heldout_windows:2 * args.heldout_windows]):
            if (corpus, index) in done:
                continue
            nll, tokens, positioned = score_window(model, window, device, dtype, args.bins)
            common = dict(label=args.label, checkpoint=args.checkpoint, eval_len=args.eval_len,
                          tau=args.tau, split="heldout", corpus=corpus, window=index)
            append(args.window_output, WINDOW_FIELDS, dict(common, avg_nll=nll,
                   perplexity=math.exp(nll), tokens=tokens))
            for b, left, right, bnll, btokens in positioned:
                append(args.position_output, POSITION_FIELDS, dict(common, bin=b,
                       position_start=left, position_end=right, avg_nll=bnll,
                       perplexity=math.exp(bnll), tokens=btokens))
            print(f"DONE {args.label} {corpus} window={index} nll={nll:.6f}", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
