#!/usr/bin/env python3
"""True-dense calibration, RoPE-sensitivity, and position-decay diagnostics.

One invocation evaluates one checkpoint/length across the three canonical corpora.
Rows are appended and fsynced individually so a preemption loses at most one row.
Temperature and position-scale sweeps are separate (not a Cartesian product).
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import os
from pathlib import Path

import torch

from eval.checkpoint import parse_dtype, resolve_device
from eval.sparse_eval import build_packed_windows, load_model_for_deploy
from sparseatt import load_tokenizer


BASE = Path("/mloscratch/homes/navasard/sparse")
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = {
    "fineweb": BASE / "../data/fineweb_val_seed42",
    "pg19": BASE / "../data/pg19_ood_windows",
    "arxiv": BASE / "../data/arxiv_ood_windows",
}
FIELDS = [
    "label", "checkpoint", "eval_len", "corpus", "diagnostic", "tau",
    "position_scale", "avg_nll", "perplexity", "tokens", "windows",
]
POS_FIELDS = [
    "label", "checkpoint", "eval_len", "corpus", "bin", "position_start",
    "position_end", "avg_nll", "perplexity", "tokens",
]


def append_row(path: Path, fields: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def completed(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    try:
        with path.open(newline="") as handle:
            return {(r["corpus"], r["diagnostic"]) for r in csv.DictReader(handle, delimiter="\t")}
    except Exception:
        return set()


def install_position_scale(model, scale: float) -> None:
    for layer in model.model.layers:
        rotary = layer.self_attn.rotary_emb
        if not hasattr(rotary, "_dense_diag_original_forward"):
            rotary._dense_diag_original_forward = rotary.forward
            original = rotary.forward

            def scaled_forward(x, position_ids, _original=original, _rotary=rotary):
                return _original(x, position_ids.float() * _rotary._dense_diag_scale)

            rotary.forward = scaled_forward
        rotary._dense_diag_scale = float(scale)


def apply_temperature(model, tau: float) -> None:
    for layer in model.model.layers:
        norm = layer.self_attn.q_norm
        if not hasattr(norm, "_dense_diag_pristine"):
            norm._dense_diag_pristine = norm.weight.detach().clone()
        with torch.no_grad():
            norm.weight.copy_(norm._dense_diag_pristine / float(tau))


@torch.no_grad()
def score(model, windows, device, dtype, bins: int | None = None):
    total = 0.0
    count = 0
    bin_total = [0.0] * (bins or 0)
    bin_count = [0] * (bins or 0)
    target_len = windows.shape[1] - 1
    boundaries = torch.linspace(0, target_len, (bins or 0) + 1).round().long() if bins else None
    for index in range(len(windows)):
        batch = windows[index:index + 1].to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(input_ids=batch, attention_mask=None)["logits"]
        targets = batch[:, 1:]
        shifted = logits[:, :-1]
        # Chunk to avoid a sequence-length x vocabulary float32 allocation.
        for left in range(0, target_len, 512):
            right = min(left + 512, target_len)
            loss = torch.nn.functional.cross_entropy(
                shifted[:, left:right].float().reshape(-1, shifted.shape[-1]),
                targets[:, left:right].reshape(-1), reduction="sum")
            total += float(loss)
            count += targets[:, left:right].numel()
        if bins:
            for b in range(bins):
                left, right = int(boundaries[b]), int(boundaries[b + 1])
                subtotal = 0.0
                for chunk_left in range(left, right, 512):
                    chunk_right = min(chunk_left + 512, right)
                    loss = torch.nn.functional.cross_entropy(
                        shifted[:, chunk_left:chunk_right].float().reshape(-1, shifted.shape[-1]),
                        targets[:, chunk_left:chunk_right].reshape(-1), reduction="sum")
                    subtotal += float(loss)
                bin_total[b] += subtotal
                bin_count[b] += targets[:, left:right].numel()
        del logits, shifted, targets, batch
    overall = (total / count, count)
    positioned = []
    if bins:
        for b in range(bins):
            nll = bin_total[b] / bin_count[b]
            positioned.append((b, int(boundaries[b]) + 1, int(boundaries[b + 1]), nll, bin_count[b]))
    return overall, positioned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--eval-len", required=True, type=int)
    ap.add_argument("--max-windows", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--position-out", required=True, type=Path)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.90, 0.95, 1.0, 1.05, 1.10, 1.20])
    ap.add_argument("--position-scales", nargs="+", type=float, default=[1.0, 0.95, 0.90, 0.875])
    ap.add_argument("--bins", type=int, default=8)
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint)
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(checkpoint)
    device = resolve_device(None)
    dtype = parse_dtype("bf16")
    tokenizer = load_tokenizer(TOK)
    model = load_model_for_deploy(
        checkpoint_dir=str(checkpoint), deploy_sparsity="dense", eval_len=args.eval_len,
        block_size=128, pattern="random", force_sparse_layers="checkpoint",
        mask_pool_size=1, mask_seed=0, h2o_recent=128, device=device, dtype=dtype,
    )
    done = completed(args.out)
    pi_scale = min(1.0, 8192.0 / args.eval_len)
    position_scales = list(dict.fromkeys([*args.position_scales, pi_scale]))
    settings = [("temperature", t, 1.0) for t in args.taus]
    settings += [("rope_scale", 1.0, s) for s in position_scales if abs(s - 1.0) > 1e-9]

    for corpus, data_dir in DATA.items():
        windows = build_packed_windows(
            tokenizer=tokenizer, eval_len=args.eval_len, dataset=None,
            dataset_config=None, split="train", text_column="text",
            max_windows=args.max_windows, cache_dir=None, pretokenized_dir=str(data_dir),
        )
        for diagnostic, tau, pscale in settings:
            key = f"{diagnostic}:tau={tau:g}:pscale={pscale:g}"
            if (corpus, key) in done:
                continue
            apply_temperature(model, tau)
            install_position_scale(model, pscale)
            is_baseline = diagnostic == "temperature" and abs(tau - 1.0) < 1e-9
            (nll, tokens), positioned = score(model, windows, device, dtype, args.bins if is_baseline else None)
            append_row(args.out, FIELDS, {
                "label": args.label, "checkpoint": checkpoint, "eval_len": args.eval_len,
                "corpus": corpus, "diagnostic": key, "tau": tau,
                "position_scale": pscale, "avg_nll": nll, "perplexity": math.exp(nll),
                "tokens": tokens, "windows": len(windows),
            })
            if is_baseline:
                for b, left, right, bnll, btokens in positioned:
                    append_row(args.position_out, POS_FIELDS, {
                        "label": args.label, "checkpoint": checkpoint, "eval_len": args.eval_len,
                        "corpus": corpus, "bin": b, "position_start": left,
                        "position_end": right, "avg_nll": bnll,
                        "perplexity": math.exp(bnll), "tokens": btokens,
                    })
            print(f"DONE {args.label} L={args.eval_len} {corpus} {key} ppl={math.exp(nll):.5f}", flush=True)
        del windows
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
