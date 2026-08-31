#!/usr/bin/env python3
"""Held-out evaluation of the fixed temperatures from the R2 oracle probe.

Temperatures are deliberately *not* selected here.  They were selected on the
first 24 packed windows by R2_CALIBRATION_PROBE.tsv, then applied unchanged to
the next 24 packed windows (offset 24).  This estimates deployable calibration
rather than the in-sample oracle upper bound.
"""
from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

import torch

from r2_calibration_probe import (
    ARM_DIRS,
    BASE,
    BLOCK_SIZE,
    CORPORA,
    EVAL_LEN,
    K_FULL,
    K_TIGHT,
    TOK,
    apply_temperature,
    load_moba_eager,
)
from eval.checkpoint import parse_dtype, resolve_device
from eval.moba_eval import score_ppl
from eval.sparse_eval import build_packed_windows
from sparseatt import load_tokenizer


# Fixed before looking at these held-out windows.  These were the identical
# optima in every seed/corpus cell of the original 24-window sweep.
FIXED_TAU = {
    ("dense", K_FULL): 1.00,
    ("dense", K_TIGHT): 1.10,
    ("mixed", K_FULL): 0.95,
    ("mixed", K_TIGHT): 1.05,
}
SEEDS = (42, 43, 44, 45, 46)


def checkpoint(arm: str, seed: int) -> Path:
    family = (
        "l8k365m_dense" if arm == "dense" and seed == 42
        else f"l8k365m_{arm}_seed{seed}"
    )
    matches = list((BASE / "checkpoints" / family).glob("run_*/checkpoint-44000"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one checkpoint-44000 for {arm} seed {seed}: {matches}")
    return matches[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--window-offset", type=int, default=24)
    ap.add_argument("--max-windows", type=int, default=24)
    args = ap.parse_args()
    if not (0 <= args.shard < args.shards):
        raise ValueError("shard must be in [0, shards)")

    device = resolve_device(None)
    dtype = parse_dtype("bf16")
    tokenizer = load_tokenizer(TOK)
    windows = {}
    stop = args.window_offset + args.max_windows
    for corpus, path in CORPORA.items():
        packed = build_packed_windows(
            tokenizer=tokenizer, eval_len=EVAL_LEN, dataset=None,
            dataset_config=None, split="train", text_column="text",
            max_windows=stop, cache_dir=None, pretokenized_dir=str(path),
        )
        windows[corpus] = packed[args.window_offset:stop]
        if len(windows[corpus]) != args.max_windows:
            raise RuntimeError(f"{corpus}: needed {args.max_windows} windows after offset {args.window_offset}, got {len(windows[corpus])}")
        print(f"[data] {corpus}: held-out windows [{args.window_offset}:{stop})", flush=True)

    groups = [(arm, seed, budget) for arm in ("dense", "mixed") for seed in SEEDS
              for budget in (K_FULL, K_TIGHT)]
    mine = [g for i, g in enumerate(groups) if i % args.shards == args.shard]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"shard_{args.shard}.tsv"
    rows = []
    for arm, seed, budget in mine:
        ckpt = checkpoint(arm, seed)
        print(f"[load] {arm} seed={seed} k={budget} checkpoint={ckpt}", flush=True)
        model = load_moba_eager(ckpt, budget, BLOCK_SIZE, device, dtype)
        fixed = FIXED_TAU[arm, budget]
        for tau, role in ((1.0, "baseline"), (fixed, "fixed_from_fit")):
            apply_temperature(model, tau)
            for corpus, corpus_windows in windows.items():
                nll, ppl, tokens = score_ppl(model, corpus_windows, 1, device, dtype)
                rows.append({
                    "arm": arm, "seed": seed, "budget": budget, "tau": tau,
                    "role": role, "corpus": corpus, "nll": nll, "ppl": ppl,
                    "tokens": tokens, "window_offset": args.window_offset,
                    "windows": args.max_windows, "checkpoint": str(ckpt),
                })
                print(f"[done] {arm} s{seed} k={budget} tau={tau} {corpus} ppl={ppl:.6f}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, delimiter="\t", fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[wrote] {out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
