#!/usr/bin/env python3
"""Matched evaluation for deploy-time block selectors."""

from __future__ import annotations

import argparse
import math
import sys
import time
import types
from pathlib import Path

import torch


BASE = Path("/mloscratch/homes/navasard/sparse")
FORK = BASE / "SparseAtt-baselines"
CURRENT_EVAL = Path(__file__).resolve().parent
if str(CURRENT_EVAL) not in sys.path:
    sys.path.insert(0, str(CURRENT_EVAL))
for module_name in list(sys.modules):
    if module_name == "sparseatt" or module_name.startswith("sparseatt."):
        del sys.modules[module_name]

from moba_eval import build_ruler_example
from eval.checkpoint import parse_dtype, resolve_device
from eval.sparse_eval import _load_weights, build_packed_windows
from sparseatt import Qwen3Config, Qwen3ForCausalLM, load_tokenizer
from torch.nn.attention.flex_attention import BlockMask

from quest_selector import quest_block_scores


LOSS_CHUNK_TOKENS = 512


def _chunked_cross_entropy_sum(
    logits: torch.Tensor,
    targets: torch.Tensor,
    start: int = 0,
    end: int | None = None,
    chunk_tokens: int = LOSS_CHUNK_TOKENS,
):
    """Sum token losses without materializing a full sequence-vocabulary buffer."""
    end = targets.shape[1] if end is None else end
    total = torch.zeros((), dtype=torch.float64, device=logits.device)
    for left in range(start, end, chunk_tokens):
        right = min(left + chunk_tokens, end)
        chunk_logits = logits[:, left:right].float().reshape(
            -1, logits.shape[-1]
        )
        chunk_targets = targets[:, left:right].reshape(-1)
        total += torch.nn.functional.cross_entropy(
            chunk_logits,
            chunk_targets,
            reduction="sum",
        ).to(torch.float64)
    return total


def _selected_block_mask(
    self,
    selected_values: torch.Tensor,
    selected_indices: torch.Tensor,
    tokens: int,
):
    batch, heads, blocks, selected_count = selected_indices.shape
    block_index = torch.arange(blocks, device=selected_indices.device)
    full_valid = torch.isfinite(selected_values)
    full_kv_num_blocks = full_valid.sum(dim=-1, dtype=torch.int32)
    packed_order = torch.argsort(
        full_valid.to(torch.int8), dim=-1, descending=True, stable=True
    )
    packed_indices = selected_indices.gather(-1, packed_order).to(torch.int32)
    full_kv_indices = torch.zeros(
        batch,
        heads,
        blocks,
        blocks,
        dtype=torch.int32,
        device=selected_indices.device,
    )
    full_kv_indices[..., :selected_count] = packed_indices

    kv_num_blocks = torch.ones(
        batch,
        heads,
        blocks,
        dtype=torch.int32,
        device=selected_indices.device,
    )
    kv_indices = torch.zeros(
        batch,
        heads,
        blocks,
        blocks,
        dtype=torch.int32,
        device=selected_indices.device,
    )
    kv_indices[..., 0] = block_index.view(1, 1, blocks).to(torch.int32)

    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=self.block_size,
        mask_mod=_causal_mask_mod,
        seq_lengths=(tokens, tokens),
    )


def _causal_mask_mod(batch, head, query_index, key_index):
    return query_index >= key_index


def _past_topk(scores: torch.Tensor, total_budget: int):
    blocks = scores.shape[-1]
    block_index = torch.arange(blocks, device=scores.device)
    scores = scores.masked_fill(
        block_index[None, :] >= block_index[:, None], float("-inf")
    )
    past_budget = min(max(total_budget - 1, 0), max(blocks - 1, 0))
    return scores.topk(past_budget, dim=-1)


def _moba_build_block_mask(self, q: torch.Tensor, k: torch.Tensor):
    batch, heads, tokens, head_dim = q.shape
    blocks = tokens // self.block_size
    query_blocks = q.reshape(
        batch, heads, blocks, self.block_size, head_dim
    ).mean(dim=3)
    key_blocks = k.reshape(
        batch, heads, blocks, self.block_size, head_dim
    ).mean(dim=3)
    scores = torch.matmul(query_blocks, key_blocks.transpose(-2, -1))
    scores = scores / math.sqrt(head_dim)
    selected_values, selected_indices = _past_topk(scores, self.top_k)
    return _selected_block_mask(
        self, selected_values, selected_indices, tokens
    )


def _quest_build_block_mask(self, q: torch.Tensor, k: torch.Tensor):
    _, _, tokens, _ = q.shape
    scores = quest_block_scores(q, k, self.block_size)
    selected_values, selected_indices = _past_topk(scores, self.top_k)
    return _selected_block_mask(
        self, selected_values, selected_indices, tokens
    )


def _sliding_build_block_mask(self, q: torch.Tensor, k: torch.Tensor):
    batch, heads, tokens, _ = q.shape
    blocks = tokens // self.block_size
    block_index = torch.arange(blocks, device=q.device, dtype=torch.int32)
    selected_count = min(self.top_k, blocks)
    past_count = selected_count - 1

    kv_num_blocks = torch.ones(
        batch, heads, blocks, dtype=torch.int32, device=q.device
    )
    kv_indices = torch.zeros(
        batch, heads, blocks, blocks, dtype=torch.int32, device=q.device
    )
    kv_indices[..., 0] = block_index.view(1, 1, blocks)

    full_kv_num_blocks = torch.minimum(
        block_index,
        torch.tensor(past_count, device=q.device, dtype=torch.int32),
    ).view(1, 1, blocks).expand(batch, heads, blocks).contiguous()
    full_kv_indices = torch.zeros(
        batch, heads, blocks, blocks, dtype=torch.int32, device=q.device
    )
    if past_count > 0:
        offsets = torch.arange(
            past_count - 1, -1, -1, device=q.device, dtype=torch.int32
        )
        candidates = block_index[:, None] - offsets[None, :] - 1
        valid = candidates >= 0
        packed_order = torch.argsort(
            valid.to(torch.int8), dim=-1, descending=True, stable=True
        )
        packed = candidates.gather(-1, packed_order).clamp_min(0)
        full_kv_indices[..., :past_count] = packed.view(
            1, 1, blocks, past_count
        )

    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=self.block_size,
        mask_mod=_causal_mask_mod,
        seq_lengths=(tokens, tokens),
    )


def _sink_local_build_block_mask(self, q: torch.Tensor, k: torch.Tensor):
    batch, heads, tokens, _ = q.shape
    blocks = tokens // self.block_size
    block_index = torch.arange(blocks, device=q.device)
    scores = block_index.view(1, 1, 1, blocks).expand(
        batch, heads, blocks, blocks
    ).to(q.dtype)
    scores = scores.clone()
    scores[..., 0] = 2 * blocks
    selected_values, selected_indices = _past_topk(scores, self.top_k)
    return _selected_block_mask(
        self, selected_values, selected_indices, tokens
    )


@torch.compiler.disable
def _h2o_accumulated_history(probabilities: torch.Tensor):
    """Keep the exclusive cumulative scan out of the compiled FlexAttention graph."""
    return probabilities.cumsum(dim=-2) - probabilities


def _h2o_build_block_mask(self, q: torch.Tensor, k: torch.Tensor):
    batch, heads, tokens, head_dim = q.shape
    blocks = tokens // self.block_size
    query_blocks = q.reshape(
        batch, heads, blocks, self.block_size, head_dim
    ).mean(dim=3)
    key_blocks = k.reshape(
        batch, heads, blocks, self.block_size, head_dim
    ).mean(dim=3)
    affinities = torch.matmul(query_blocks, key_blocks.transpose(-2, -1))
    affinities = affinities / math.sqrt(head_dim)

    block_index = torch.arange(blocks, device=q.device)
    query_index = block_index[:, None]
    key_index = block_index[None, :]
    causal = key_index <= query_index
    probabilities = torch.softmax(
        affinities.masked_fill(~causal, float("-inf")),
        dim=-1,
    )
    history = _h2o_accumulated_history(probabilities)

    past_budget = min(max(self.top_k - 1, 0), max(blocks - 1, 0))
    recent_budget = past_budget // 2
    heavy_budget = past_budget - recent_budget
    recent_valid = (key_index < query_index) & (
        key_index >= query_index - recent_budget
    )

    if recent_budget:
        offsets = torch.arange(
            recent_budget,
            0,
            -1,
            device=q.device,
        )
        recent_indices = query_index - offsets[None, :]
        recent_values = recent_indices.ge(0).to(q.dtype)
        recent_values = recent_values.masked_fill(
            recent_indices < 0, float("-inf")
        )
        recent_indices = recent_indices.clamp_min(0)
        recent_values = recent_values.view(
            1, 1, blocks, recent_budget
        ).expand(batch, heads, blocks, recent_budget)
        recent_indices = recent_indices.view(
            1, 1, blocks, recent_budget
        ).expand(batch, heads, blocks, recent_budget)
    else:
        recent_values = history[..., :0]
        recent_indices = torch.empty_like(history[..., :0], dtype=torch.long)

    if heavy_budget:
        heavy_candidates = (key_index < query_index) & ~recent_valid
        heavy_values, heavy_indices = history.masked_fill(
            ~heavy_candidates, float("-inf")
        ).topk(heavy_budget, dim=-1)
    else:
        heavy_values = history[..., :0]
        heavy_indices = torch.empty_like(history[..., :0], dtype=torch.long)

    selected_values = torch.cat((heavy_values, recent_values), dim=-1)
    selected_indices = torch.cat((heavy_indices, recent_indices), dim=-1)
    return _selected_block_mask(
        self, selected_values, selected_indices, tokens
    )


def load_selector_model(
    checkpoint: Path,
    selector: str,
    top_k: int,
    block_size: int,
    device: torch.device,
    dtype: torch.dtype,
    compile_model: bool,
):
    config = Qwen3Config.from_json(str(checkpoint / "config.json"))
    if selector == "dense":
        config.attention_type = "dense"
    else:
        config.attention_type = "moba"
        config.moba_block_size = block_size
        config.moba_top_k = top_k
    model = Qwen3ForCausalLM(config)
    _load_weights(model, checkpoint)

    if selector != "dense":
        mask_builder = {
            "moba": _moba_build_block_mask,
            "quest": _quest_build_block_mask,
            "sliding": _sliding_build_block_mask,
            "h2o": _h2o_build_block_mask,
            "sink_local": _sink_local_build_block_mask,
        }[selector]
        for layer in model.model.layers:
            attention = layer.self_attn
            if not hasattr(attention, "_flex_attention"):
                raise TypeError(
                    f"{selector} requires Qwen3MoBAAttention, got "
                    f"{type(attention).__name__}"
                )
            attention._build_block_mask = types.MethodType(
                mask_builder, attention
            )
            if selector == "h2o":
                # H2O keeps its cumulative scan outside Dynamo. Compile the
                # FlexAttention call itself so the graph break cannot fall
                # back to the quadratic eager math-attention implementation.
                attention._flex_attention = torch.compile(
                    attention._flex_attention
                )

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return torch.compile(model) if compile_model else model


@torch.no_grad()
def score_ppl(model, windows, batch_size, device, dtype):
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda",
        ):
            logits = model(input_ids=batch, attention_mask=None)["logits"]
        losses = _chunked_cross_entropy_sum(
            logits[:, :-1],
            batch[:, 1:],
        )
        total_nll += float(losses)
        total_tokens += batch[:, 1:].numel()
    average_nll = total_nll / total_tokens
    perplexity = math.exp(average_nll) if average_nll < 100 else float("inf")
    return average_nll, perplexity, total_tokens


@torch.no_grad()
def score_position_ppl(model, windows, batch_size, bins, device, dtype):
    token_nll = torch.zeros(bins, dtype=torch.float64)
    token_count = torch.zeros(bins, dtype=torch.long)
    target_length = windows.shape[1] - 1
    boundaries = torch.linspace(0, target_length, bins + 1).round().long()

    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda",
        ):
            logits = model(input_ids=batch, attention_mask=None)["logits"]
        shifted_logits = logits[:, :-1]
        targets = batch[:, 1:]
        for index in range(bins):
            left = int(boundaries[index])
            right = int(boundaries[index + 1])
            token_nll[index] += float(
                _chunked_cross_entropy_sum(
                    shifted_logits,
                    targets,
                    start=left,
                    end=right,
                )
            )
            token_count[index] += targets[:, left:right].numel()

    rows = []
    for index in range(bins):
        average_nll = float(token_nll[index] / token_count[index])
        rows.append(
            (
                index,
                int(boundaries[index]) + 1,
                int(boundaries[index + 1]),
                average_nll,
                math.exp(average_nll) if average_nll < 100 else float("inf"),
                int(token_count[index]),
            )
        )
    return rows


@torch.no_grad()
def score_retrieval(model, examples, batch_size, device, dtype):
    exact, token_accuracy = [], []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        batch = torch.tensor([ids for ids, _ in chunk], device=device)
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda",
        ):
            logits = model(input_ids=batch, attention_mask=None)["logits"]
        length = batch.shape[1]
        for index, (_, answer_len) in enumerate(chunk):
            prediction = logits[
                index, length - answer_len - 1 : length - 1
            ].float().argmax(-1)
            gold = batch[index, length - answer_len : length]
            correct = prediction == gold
            exact.append(float(correct.all()))
            token_accuracy.append(float(correct.float().mean()))
    return sum(exact) / len(exact), sum(token_accuracy) / len(token_accuracy)


@torch.no_grad()
def score_efficiency(model, batch, warmup, repeats, device, dtype):
    for _ in range(warmup):
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda",
        ):
            model(input_ids=batch, attention_mask=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(repeats):
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda",
        ):
            model(input_ids=batch, attention_mask=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated()
    else:
        peak_memory = 0
    latency = (time.perf_counter() - start) / repeats
    return latency, batch.numel() / latency, peak_memory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["ppl", "position_ppl", "ruler", "passkey", "efficiency"],
        required=True,
    )
    parser.add_argument(
        "--selector",
        choices=["dense", "moba", "quest", "sliding", "h2o", "sink_local"],
        required=True,
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--top-k", nargs="+", type=int, required=True)
    parser.add_argument("--eval-len", type=int, default=8192)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pretokenized-dir")
    parser.add_argument("--max-windows", type=int, default=48)
    parser.add_argument("--position-bins", type=int, default=8)
    parser.add_argument(
        "--task",
        choices=["niah_multikey", "niah_multivalue", "vt"],
        default="niah_multikey",
    )
    parser.add_argument(
        "--depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9]
    )
    parser.add_argument("--n-per-depth", type=int, default=100)
    parser.add_argument("--n-keys", type=int, default=4)
    parser.add_argument("--n-values", type=int, default=3)
    parser.add_argument("--hops", type=int, default=4)
    parser.add_argument("--example-seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--tsv-output", required=True)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    tokenizer = load_tokenizer(args.tokenizer_path)
    output = Path(args.tsv_output)
    output.parent.mkdir(parents=True, exist_ok=True)

    windows = None
    examples = None
    if args.mode in {"ppl", "position_ppl", "efficiency"}:
        windows = build_packed_windows(
            tokenizer=tokenizer,
            eval_len=args.eval_len,
            dataset=None,
            dataset_config=None,
            split="train",
            text_column="text",
            max_windows=max(args.max_windows, args.batch_size),
            cache_dir=None,
            pretokenized_dir=args.pretokenized_dir,
        )
    elif args.mode == "ruler":
        import random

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
                )
                for _ in range(args.n_per_depth)
            ]
            for depth in args.depths
        }
    else:
        import random

        from passkey_eval import build_example

        rng = random.Random(args.example_seed)
        examples = {
            depth: [
                build_example(tokenizer, args.eval_len, depth, rng)
                for _ in range(args.n_per_depth)
            ]
            for depth in args.depths
        }

    rows = []
    for top_k in args.top_k:
        model = load_selector_model(
            checkpoint,
            args.selector,
            top_k,
            args.block_size,
            device,
            dtype,
            args.compile,
        )
        budget_fraction = (
            1.0
            if args.selector == "dense"
            else top_k / (args.eval_len // args.block_size)
        )
        if args.mode == "ppl":
            nll, perplexity, tokens = score_ppl(
                model, windows, args.batch_size, device, dtype
            )
            rows.append(
                (top_k, budget_fraction, nll, perplexity, tokens, len(windows))
            )
        elif args.mode == "position_ppl":
            for result in score_position_ppl(
                model,
                windows,
                args.batch_size,
                args.position_bins,
                device,
                dtype,
            ):
                rows.append((top_k, budget_fraction, *result))
        elif args.mode in {"ruler", "passkey"}:
            for depth, depth_examples in examples.items():
                exact, token_accuracy = score_retrieval(
                    model,
                    depth_examples,
                    args.batch_size,
                    device,
                    dtype,
                )
                rows.append(
                    (
                        top_k,
                        budget_fraction,
                        depth,
                        exact,
                        token_accuracy,
                        len(depth_examples),
                    )
                )
        else:
            batch = windows[: args.batch_size].to(device)
            latency, throughput, peak_memory = score_efficiency(
                model,
                batch,
                args.warmup,
                args.repeats,
                device,
                dtype,
            )
            rows.append(
                (
                    top_k,
                    budget_fraction,
                    latency,
                    throughput,
                    peak_memory,
                )
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with output.open("w", encoding="utf-8") as handle:
        prefix = "label\tcheckpoint\tselector\tdeploy_topk\tbudget_fraction\t"
        if args.mode == "ppl":
            handle.write(prefix + "avg_nll\tperplexity\ttokens\twindows\n")
        elif args.mode == "position_ppl":
            handle.write(
                prefix
                + "bin\tposition_start\tposition_end\tavg_nll\tperplexity\ttokens\n"
            )
        elif args.mode in {"ruler", "passkey"}:
            handle.write(
                prefix + "task\tdepth\texact_match\ttoken_acc\tn\n"
            )
        else:
            handle.write(
                prefix
                + "latency_s\ttokens_per_second\tpeak_memory_bytes\n"
            )
        for row in rows:
            values = [args.label, checkpoint, args.selector]
            if args.mode in {"ruler", "passkey"}:
                task = args.task if args.mode == "ruler" else "passkey"
                values.extend([row[0], row[1], task, *row[2:]])
            else:
                values.extend(row)
            handle.write("\t".join(map(str, values)) + "\n")


if __name__ == "__main__":
    main()
