#!/usr/bin/env python3
"""Perplexity, RULER, and efficiency sweeps for native MoBA checkpoints."""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch

from eval.checkpoint import parse_dtype, resolve_device
from eval.sparse_eval import _load_weights, build_packed_windows
from sparseatt import Qwen3Config, Qwen3ForCausalLM, load_tokenizer


LOSS_CHUNK_TOKENS = 512


def _chunked_cross_entropy_sum(
    logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = LOSS_CHUNK_TOKENS,
) -> torch.Tensor:
    """Sum token losses without a full float32 sequence-vocabulary buffer."""
    total = torch.zeros((), dtype=torch.float64, device=logits.device)
    for left in range(0, targets.shape[1], chunk_tokens):
        right = min(left + chunk_tokens, targets.shape[1])
        total += torch.nn.functional.cross_entropy(
            logits[:, left:right].float().reshape(-1, logits.shape[-1]),
            targets[:, left:right].reshape(-1),
            reduction="sum",
        ).to(torch.float64)
    return total


FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)
PREFIX = "Read the text below carefully and remember the information it contains.\n\n"
WORDS = [
    "apple", "river", "copper", "meadow", "lantern", "harbor", "cactus", "velvet",
    "quartz", "maple", "cobalt", "jasmine", "falcon", "pebble", "cinder", "willow",
]


def _value(rng: random.Random, width: int = 5) -> str:
    return " ".join(str(rng.randint(0, 9)) for _ in range(width))


def _assemble(tokenizer, eval_len, depth, items, question, answer):
    prefix = tokenizer(PREFIX, add_special_tokens=False)["input_ids"]
    filler_unit = tokenizer(FILLER, add_special_tokens=False)["input_ids"]
    item_len = sum(len(item) for item in items)
    budget = eval_len - len(prefix) - item_len - len(question) - len(answer)
    filler = (filler_unit * (budget // len(filler_unit) + 2))[:budget]
    start = int(depth * budget * 0.5)
    segment = max(1, (budget - start) // max(len(items), 1))
    body = prefix + filler[:start]
    position = start
    for item in items:
        body += item
        take = min(segment, budget - position)
        body += filler[position : position + take]
        position += take
    body += filler[position:]
    ids = body + question + answer
    if len(ids) > eval_len:
        cut = len(ids) - len(question) - len(answer)
        ids = ids[: cut - (len(ids) - eval_len)] + ids[cut:]
    elif len(ids) < eval_len:
        cut = len(ids) - len(question) - len(answer)
        ids = ids[:cut] + filler_unit[: eval_len - len(ids)] + ids[cut:]
    assert len(ids) == eval_len
    return ids, len(answer)


def build_ruler_example(
    tokenizer,
    task,
    eval_len,
    depth,
    rng,
    n_keys,
    n_values,
    hops,
    value_width,
    evidence_repeats,
):
    if task == "niah_multikey":
        words = rng.sample(WORDS, n_keys)
        values = {word: _value(rng, value_width) for word in words}
        target = rng.choice(words)
        items = [
            tokenizer(
                f"\nThe special magic number for {word} is {values[word]}.\n",
                add_special_tokens=False,
            )["input_ids"]
            for word in words
        ]
        question = tokenizer(
            f"\n\nWhat is the special magic number for {target}? "
            f"The special magic number for {target} is",
            add_special_tokens=False,
        )["input_ids"]
        answer = tokenizer(" " + values[target], add_special_tokens=False)["input_ids"]
    elif task == "niah_multivalue":
        key = rng.choice(WORDS)
        values = [_value(rng, value_width) for _ in range(n_values)]
        items = [
            tokenizer(
                f"\nOne of the special magic numbers for {key} is {value}.\n",
                add_special_tokens=False,
            )["input_ids"]
            for value in values
        ]
        question = tokenizer(
            f"\n\nList the special magic numbers for {key}. They are:",
            add_special_tokens=False,
        )["input_ids"]
        answer = tokenizer(
            " " + " , ".join(values), add_special_tokens=False
        )["input_ids"]
    elif task == "niah_multivalue_query":
        key = rng.choice(WORDS)
        values = [_value(rng, value_width) for _ in range(n_values)]
        ordinals = ["first", "second", "third", "fourth"]
        if n_values > len(ordinals):
            raise ValueError("niah_multivalue_query supports at most four values")
        items = [
            tokenizer(
                f"\n[FACT] The {ordinals[i]} special value for {key} is {value}.\n",
                add_special_tokens=False,
            )["input_ids"]
            for i, value in enumerate(values)
        ]
        query_index = rng.randrange(n_values)
        question = tokenizer(
            f"\n\nWhat is the {ordinals[query_index]} special value for {key}? Answer:",
            add_special_tokens=False,
        )["input_ids"]
        answer = tokenizer(
            " " + values[query_index], add_special_tokens=False
        )["input_ids"]
    elif task == "vt_explicit":
        root = _value(rng, value_width)
        names = [chr(ord("A") + i) for i in range(hops)]
        items = [
            tokenizer(
                f"\n[ASSIGNMENT] {names[0]} has value {root}.\n",
                add_special_tokens=False,
            )["input_ids"]
        ]
        for hop in range(1, hops):
            items.append(
                tokenizer(
                    f"\n[ASSIGNMENT] {names[hop]} copies the value from {names[hop - 1]}.\n",
                    add_special_tokens=False,
                )["input_ids"]
            )
        question = tokenizer(
            f"\n\nFollow the assignments. What value does {names[-1]} have? Answer:",
            add_special_tokens=False,
        )["input_ids"]
        answer = tokenizer(" " + root, add_special_tokens=False)["input_ids"]
    else:
        root = _value(rng, value_width)
        items = [
            tokenizer(f"\nVAR X1 = {root}.\n", add_special_tokens=False)["input_ids"]
        ]
        for hop in range(2, hops + 1):
            items.append(
                tokenizer(
                    f"\nVAR X{hop} = X{hop - 1}.\n", add_special_tokens=False
                )["input_ids"]
            )
        question = tokenizer(
            f"\n\nTrace the assignments. What is the value of X{hops}? X{hops} =",
            add_special_tokens=False,
        )["input_ids"]
        answer = tokenizer(" " + root, add_special_tokens=False)["input_ids"]
    items = items * evidence_repeats
    return _assemble(tokenizer, eval_len, depth, items, question, answer)


def load_moba(checkpoint, top_k, block_size, device, dtype, attention_temperature=1.0):
    config = Qwen3Config.from_json(str(checkpoint / "config.json"))
    config.attention_type = "moba"
    config.moba_block_size = block_size
    config.moba_top_k = top_k
    model = Qwen3ForCausalLM(config).to(device=device, dtype=dtype)
    _load_weights(model, checkpoint)
    if attention_temperature <= 0:
        raise ValueError("attention_temperature must be positive")
    if attention_temperature != 1.0:
        # Match the temperature convention used by ruler_eval/passkey_eval:
        # q_norm / tau, applied only at inference.
        with torch.no_grad():
            for layer in model.model.layers:
                q_norm = getattr(layer.self_attn, "q_norm", None)
                if q_norm is not None:
                    q_norm.weight.div_(attention_temperature)
    model.eval()
    return torch.compile(model)


def set_attention_temperature(model, tau):
    """Set, rather than cumulatively apply, inference-time temperature."""
    if tau <= 0:
        raise ValueError("attention temperature must be positive")
    base = getattr(model, "_orig_mod", model)
    with torch.no_grad():
        for layer in base.model.layers:
            q_norm = layer.self_attn.q_norm
            if not hasattr(q_norm, "_temperature_pristine"):
                q_norm._temperature_pristine = q_norm.weight.detach().clone()
            q_norm.weight.copy_(q_norm._temperature_pristine / tau)


def set_top_k(model, top_k):
    base = getattr(model, "_orig_mod", model)
    for layer in base.model.layers:
        layer.self_attn.top_k = int(top_k)


@torch.no_grad()
def score_ruler(model, examples, batch_size, device, dtype):
    exact, token_accuracy = [], []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        batch = torch.tensor([ids for ids, _ in chunk], device=device)
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            logits = model(input_ids=batch, attention_mask=None)["logits"].float()
        length = batch.shape[1]
        for index, (_, answer_len) in enumerate(chunk):
            prediction = logits[
                index, length - answer_len - 1 : length - 1
            ].argmax(-1)
            gold = batch[index, length - answer_len : length]
            correct = prediction == gold
            exact.append(float(correct.all()))
            token_accuracy.append(float(correct.float().mean()))
    return sum(exact) / len(exact), sum(token_accuracy) / len(token_accuracy)


@torch.no_grad()
def score_ppl(model, windows, batch_size, device, dtype):
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size].to(device)
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            logits = model(input_ids=batch, attention_mask=None)["logits"]
            labels = batch[:, 1:]
        nll = _chunked_cross_entropy_sum(logits[:, :-1], labels)
        total_nll += float(nll)
        total_tokens += labels.numel()
    average = total_nll / total_tokens
    perplexity = math.exp(average) if average < 100 else float("inf")
    return average, perplexity, total_tokens


@torch.no_grad()
def score_efficiency(model, batch, warmup, repeats, device, dtype):
    for _ in range(warmup):
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            model(input_ids=batch, attention_mask=None)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(repeats):
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            model(input_ids=batch, attention_mask=None)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    latency = elapsed / repeats
    return latency, batch.numel() / latency, torch.cuda.max_memory_allocated()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ppl", "ruler", "efficiency"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--top-k", nargs="+", type=int, required=True)
    parser.add_argument("--eval-len", type=int, default=8192)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pretokenized-dir")
    parser.add_argument("--max-windows", type=int, default=48)
    parser.add_argument(
        "--task",
        choices=[
            "niah_multikey",
            "niah_multivalue",
            "niah_multivalue_query",
            "vt",
            "vt_explicit",
        ],
        default="niah_multikey",
    )
    parser.add_argument(
        "--depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9]
    )
    parser.add_argument("--n-per-depth", type=int, default=100)
    parser.add_argument("--n-keys", type=int, default=4)
    parser.add_argument("--n-values", type=int, default=3)
    parser.add_argument("--hops", type=int, default=4)
    parser.add_argument("--value-width", type=int, default=5)
    parser.add_argument("--evidence-repeats", type=int, default=1)
    parser.add_argument("--example-seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--attention-temperature", "--tau", dest="attention_temperature", type=float, default=1.0)
    parser.add_argument("--taus", nargs="+", type=float, help="temperatures to evaluate in one loaded process")
    parser.add_argument("--tsv-output", required=True)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    tokenizer = load_tokenizer(args.tokenizer_path)
    output = Path(args.tsv_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    windows = None
    examples = None
    if args.mode in {"ppl", "efficiency"}:
        windows = build_packed_windows(
            tokenizer=tokenizer,
            eval_len=args.eval_len,
            dataset=None,
            dataset_config=None,
            split="train",
            text_column="text",
            max_windows=args.max_windows,
            cache_dir=None,
            pretokenized_dir=args.pretokenized_dir,
        )
    else:
        rng = random.Random(args.example_seed)
        examples = {
            depth: [
                build_ruler_example(
                    tokenizer,
                    args.task,
                    args.eval_len,
                    depth,
                    rng,
                    args.n_keys,
                    args.n_values,
                    args.hops,
                    args.value_width,
                    args.evidence_repeats,
                )
                for _ in range(args.n_per_depth)
            ]
            for depth in args.depths
        }

    taus = args.taus or [args.attention_temperature]
    model = load_moba(checkpoint, args.top_k[0], args.block_size, device, dtype)
    for top_k in args.top_k:
        set_top_k(model, top_k)
        budget_fraction = top_k / (args.eval_len // args.block_size)
        for tau in taus:
            set_attention_temperature(model, tau)
            if args.mode == "ppl":
                nll, perplexity, tokens = score_ppl(model, windows, args.batch_size, device, dtype)
                rows.append((top_k, budget_fraction, tau, nll, perplexity, tokens, len(windows)))
            elif args.mode == "ruler":
                for depth, depth_examples in examples.items():
                    exact, token_accuracy = score_ruler(model, depth_examples, args.batch_size, device, dtype)
                    rows.append((top_k, budget_fraction, tau, depth, exact, token_accuracy, len(depth_examples)))
            else:
                batch = windows[: args.batch_size].to(device)
                latency, tokens_per_second, peak_memory = score_efficiency(model, batch, args.warmup, args.repeats, device, dtype)
                rows.append((top_k, budget_fraction, tau, latency, tokens_per_second, peak_memory))

    with output.open("w") as handle:
        if args.mode == "ppl":
            handle.write(
                "label\tcheckpoint\tdeploy_topk\tbudget_fraction\ttau\tavg_nll\t"
                "perplexity\ttokens\twindows\n"
            )
            for row in rows:
                handle.write(
                    f"{args.label}\t{checkpoint}\t" + "\t".join(map(str, row)) + "\n"
                )
        elif args.mode == "ruler":
            handle.write(
                "label\tcheckpoint\ttask\tdeploy_topk\tbudget_fraction\ttau\t"
                "depth\texact_match\ttoken_acc\tn\n"
            )
            for row in rows:
                handle.write(
                    f"{args.label}\t{checkpoint}\t{args.task}\t"
                    + "\t".join(map(str, row))
                    + "\n"
                )
        else:
            handle.write(
                "label\tcheckpoint\tdeploy_topk\tbudget_fraction\ttau\tlatency_s\t"
                "tokens_per_second\tpeak_memory_bytes\n"
            )
            for row in rows:
                handle.write(
                    f"{args.label}\t{checkpoint}\t" + "\t".join(map(str, row)) + "\n"
                )
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
