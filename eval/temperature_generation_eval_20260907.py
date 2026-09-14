#!/usr/bin/env python3
"""Greedy answer-generation validation for calibrated dense deployment."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.checkpoint import parse_dtype, resolve_device
from eval.passkey_eval import build_example
from eval.ruler_eval import build_niah_multikey
from eval.sparse_eval import load_model_for_deploy
from sparseatt import load_tokenizer

FIELDS = ["label", "checkpoint", "task", "eval_len", "tau", "depth",
          "example", "exact_match", "token_acc", "gold", "prediction"]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def completed(path: Path) -> set[tuple[float, int]]:
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {(float(r["depth"]), int(r["example"]))
                for r in csv.DictReader(handle, delimiter="\t")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--task", choices=("passkey", "niah_multikey"), required=True)
    ap.add_argument("--tokenizer-path", required=True)
    ap.add_argument("--eval-len", type=int, default=30720)
    ap.add_argument("--attention-temperature", type=float, default=1.0)
    ap.add_argument("--depths", nargs="+", type=float,
                    default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--n-per-depth", type=int, default=5)
    ap.add_argument("--example-seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--tsv-output", type=Path, required=True)
    args = ap.parse_args()
    if not math.isfinite(args.attention_temperature) or args.attention_temperature <= 0:
        raise ValueError("attention temperature must be finite and positive")

    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    tokenizer = load_tokenizer(args.tokenizer_path)
    rng = random.Random(args.example_seed)
    examples = {}
    for depth in args.depths:
        if args.task == "passkey":
            examples[depth] = [build_example(tokenizer, args.eval_len, depth, rng)
                               for _ in range(args.n_per_depth)]
        else:
            examples[depth] = [build_niah_multikey(tokenizer, args.eval_len, depth, rng)
                               for _ in range(args.n_per_depth)]

    model = load_model_for_deploy(
        checkpoint_dir=args.checkpoint, deploy_sparsity="dense",
        eval_len=args.eval_len, block_size=128, pattern="random",
        force_sparse_layers="all", mask_pool_size=1, mask_seed=0,
        h2o_recent=32, device=device, dtype=dtype,
    )
    if args.attention_temperature != 1.0:
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.q_norm.weight.div_(args.attention_temperature)

    done = completed(args.tsv_output)
    for depth, depth_examples in examples.items():
        for index, (ids, answer_len) in enumerate(depth_examples):
            if (depth, index) in done:
                continue
            full = torch.tensor(ids, dtype=torch.long, device=device)[None]
            prompt = full[:, :-answer_len]
            gold = full[:, -answer_len:]
            generated = model.generate(
                prompt, max_new_tokens=answer_len, temperature=1.0,
                top_k=0, top_p=1.0, do_sample=False,
            )
            prediction = generated[:, -answer_len:]
            correct = prediction.eq(gold)
            row = {
                "label": args.label, "checkpoint": args.checkpoint,
                "task": args.task, "eval_len": args.eval_len,
                "tau": args.attention_temperature, "depth": depth,
                "example": index, "exact_match": float(correct.all()),
                "token_acc": float(correct.float().mean()),
                "gold": json.dumps(tokenizer.decode(gold[0].tolist())),
                "prediction": json.dumps(tokenizer.decode(prediction[0].tolist())),
            }
            append_row(args.tsv_output, row)
            print(f"DONE depth={depth} example={index} exact={row['exact_match']} "
                  f"token_acc={row['token_acc']:.3f}", flush=True)
            del full, prompt, gold, generated, prediction


if __name__ == "__main__":
    main()
