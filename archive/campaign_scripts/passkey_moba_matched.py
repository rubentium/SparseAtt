#!/usr/bin/env python3
"""Passkey retrieval sweep for a native MoBA checkpoint."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

FORK = "/mloscratch/homes/navasard/sparse/SparseAtt-baselines"
sys.path.insert(0, FORK)

from eval.checkpoint import parse_dtype, resolve_device
from eval.sparse_eval import _load_weights
from sparseatt import Qwen3Config, Qwen3ForCausalLM, load_tokenizer


FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)
PREFIX = (
    "There is an important piece of information hidden in the text below. "
    "Find it and remember it.\n\n"
)
QUESTION = "\n\nWhat is the pass key? The pass key is"


def build_example(tokenizer, eval_len: int, depth: float, rng: random.Random):
    digits = [str(rng.randint(0, 9)) for _ in range(5)]
    key = " ".join(digits)
    needle = f"\n\nThe pass key is {key}. Remember it. {key} is the pass key.\n\n"
    prefix = tokenizer(PREFIX, add_special_tokens=False)["input_ids"]
    needle_ids = tokenizer(needle, add_special_tokens=False)["input_ids"]
    question = tokenizer(QUESTION, add_special_tokens=False)["input_ids"]
    answer = tokenizer(" " + key, add_special_tokens=False)["input_ids"]
    fill_unit = tokenizer(FILLER, add_special_tokens=False)["input_ids"]

    budget = eval_len - len(prefix) - len(needle_ids) - len(question) - len(answer)
    if budget < 0:
        raise ValueError("eval_len is too small for the passkey prompt")
    fill = (fill_unit * (budget // len(fill_unit) + 2))[:budget]
    before = int(depth * budget)
    ids = prefix + fill[:before] + needle_ids + fill[before:] + question + answer
    if len(ids) > eval_len:
        cut = len(prefix) + before + len(needle_ids)
        ids = ids[:cut] + ids[cut + len(ids) - eval_len :]
    elif len(ids) < eval_len:
        cut = len(prefix) + before + len(needle_ids)
        ids = ids[:cut] + fill_unit[: eval_len - len(ids)] + ids[cut:]
    assert len(ids) == eval_len
    return ids, len(answer)


@torch.no_grad()
def score_batch(model, examples, device, dtype):
    batch = torch.tensor([ids for ids, _ in examples], dtype=torch.long, device=device)
    with torch.autocast(
        device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
    ):
        logits = model(input_ids=batch, attention_mask=None)["logits"].float()

    exact = []
    token_accuracy = []
    length = batch.shape[1]
    for index, (_, answer_len) in enumerate(examples):
        prediction = logits[index, length - answer_len - 1 : length - 1].argmax(-1)
        gold = batch[index, length - answer_len : length]
        correct = prediction == gold
        exact.append(float(correct.all()))
        token_accuracy.append(float(correct.float().mean()))
    return exact, token_accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--label", default="moba1p2b_matched")
    parser.add_argument("--top-k", nargs="+", type=int, default=[64, 31, 16, 8, 4])
    parser.add_argument(
        "--depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9]
    )
    parser.add_argument("--n-per-depth", type=int, default=100)
    parser.add_argument("--eval-len", type=int, default=8192)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--tsv-output", required=True)
    args = parser.parse_args()

    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    tokenizer = load_tokenizer(args.tokenizer_path)
    rng = random.Random(0)
    examples = {
        depth: [
            build_example(tokenizer, args.eval_len, depth, rng)
            for _ in range(args.n_per_depth)
        ]
        for depth in args.depths
    }

    rows = []
    checkpoint = Path(args.checkpoint)
    for top_k in args.top_k:
        config = Qwen3Config.from_json(str(checkpoint / "config.json"))
        config.attention_type = "moba"
        config.moba_block_size = args.block_size
        config.moba_top_k = top_k
        model = Qwen3ForCausalLM(config).to(device=device, dtype=dtype)
        _load_weights(model, checkpoint)
        model.eval()
        model = torch.compile(model)
        print(f"[{args.label}] loaded top_k={top_k}", flush=True)

        for depth in args.depths:
            exact = []
            token_accuracy = []
            depth_examples = examples[depth]
            for start in range(0, len(depth_examples), args.batch_size):
                batch = depth_examples[start : start + args.batch_size]
                batch_exact, batch_accuracy = score_batch(model, batch, device, dtype)
                exact.extend(batch_exact)
                token_accuracy.extend(batch_accuracy)
            exact_mean = sum(exact) / len(exact)
            token_mean = sum(token_accuracy) / len(token_accuracy)
            print(
                f"[{args.label}] top_k={top_k} depth={depth:.1f} "
                f"exact={exact_mean:.2f} tokacc={token_mean:.2f}",
                flush=True,
            )
            rows.append(
                (args.label, top_k, depth, exact_mean, token_mean, len(exact))
            )

        del model
        torch.cuda.empty_cache()

    output = Path(args.tsv_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        handle.write("label\tdeploy_topk\tdepth\texact_match\ttoken_acc\tn\n")
        for label, top_k, depth, exact, token_accuracy, count in rows:
            handle.write(
                f"{label}\t{top_k}\t{depth:.2f}\t{exact:.4f}\t"
                f"{token_accuracy:.4f}\t{count}\n"
            )
    print(f"[{args.label}] wrote {output}", flush=True)


if __name__ == "__main__":
    main()
