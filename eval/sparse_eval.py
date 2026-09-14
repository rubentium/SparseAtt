"""Deploy-sparsity perplexity evaluator for SparseAtt checkpoints (E1 / E2 / E4).

Why this exists
---------------
The lm-eval downstream runner (``eval/run_benchmarks.py``) always exports
checkpoints in **dense** mode, because the sparse attention kernel requires
fixed-length, unpadded, KV-cache-free sequences (see
``sparseatt/sparse_attention.py``) which lm-eval's HF backend cannot provide.
That runner therefore can only measure the **dense-deploy** endpoint.

This module measures the rest of the deploy-sparsity axis — the actual evidence
for the elasticity thesis (see ``RESEARCH_PLAN.md``):

  * **E1** — sweep one checkpoint across deploy sparsities and plot perplexity vs
    deploy sparsity (resampled stays flat; fixed / dense-sparsified fall off).
  * **E2** — run it on long-context corpora (PG19, proof-pile, wikitext) at 8k+,
    the only regime where block sparsity actually bites (short MCQ tasks are ~2
    blocks and are effectively dense).
  * **E4** — training-free KV-sparsity baselines: ``--deploy-pattern streaming`` is
    a StreamingLLM-style sink+local pattern, and ``--deploy-pattern h2o`` is a
    token-level Heavy-Hitter Oracle (accumulated-attention heavy hitters + recent
    window) — the *expected* baseline (see ``eval/h2o.py``). Pointing this evaluator
    at a **dense-trained** checkpoint with ``--force-sparse-layers all`` reproduces
    the naive "dense model deployed sparse" point.

It mirrors the trainer's sparse ``evaluate()`` (``train.py``): a fresh mask is
sampled per window for ``--mask-mode resampled`` (deploy-time resampling), or a
single fixed mask is reused for ``--mask-mode fixed`` (BigBird-style deploy).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Optional

import torch

if __package__ in {None, ""}:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from eval.checkpoint import _normalize_state_dict, parse_dtype, resolve_device
else:
    from .checkpoint import _normalize_state_dict, parse_dtype, resolve_device

from sparseatt import Qwen3Config, Qwen3ForCausalLM, load_tokenizer


# --------------------------------------------------------------------------- #
# Data: build packed fixed-length windows from a long-context corpus.
# --------------------------------------------------------------------------- #
def _token_stream_cache_path(cache_dir: Path, dataset: str, config: str | None, split: str) -> Path:
    slug = "__".join(p.replace("/", "_") for p in [dataset, config or "default", split])
    return cache_dir / f"tokens_{slug}.pt"


def pack_token_stream(
    tokens: torch.Tensor, eval_len: int, max_windows: Optional[int]
) -> torch.Tensor:
    """Slice a 1-D token stream into ``(N, eval_len)`` non-overlapping windows."""
    num_windows = tokens.numel() // eval_len
    if num_windows == 0:
        raise ValueError(
            f"Corpus has {tokens.numel()} tokens, fewer than one window of eval_len={eval_len}."
        )
    if max_windows is not None:
        num_windows = min(num_windows, max_windows)
    return tokens[: num_windows * eval_len].view(num_windows, eval_len).contiguous()


def build_packed_windows(
    *,
    tokenizer,
    eval_len: int,
    dataset: str,
    dataset_config: Optional[str],
    split: str,
    text_column: str,
    max_windows: Optional[int],
    cache_dir: Optional[Path],
    pretokenized_dir: Optional[str],
) -> torch.Tensor:
    """Return an ``(N, eval_len)`` LongTensor of packed, non-overlapping windows."""
    if pretokenized_dir is not None:
        from datasets import load_from_disk

        ds = load_from_disk(pretokenized_dir)
        if hasattr(ds, "keys") and split in ds:
            ds = ds[split]
        token_ids: list[int] = []
        for row in ds:
            token_ids.extend(list(row["input_ids"]))
            if max_windows is not None and len(token_ids) >= (max_windows + 1) * eval_len:
                break
        tokens = torch.tensor(token_ids, dtype=torch.long)
    else:
        cache_path = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = _token_stream_cache_path(cache_dir, dataset, dataset_config, split)
        if cache_path is not None and cache_path.exists():
            tokens = torch.load(cache_path, weights_only=True)
        else:
            from datasets import load_dataset

            load_kwargs: dict[str, Any] = {"path": dataset, "split": split}
            if dataset_config is not None:
                load_kwargs["name"] = dataset_config
            ds = load_dataset(**load_kwargs)
            token_ids = []
            for row in ds:
                text = row.get(text_column)
                if not text:
                    continue
                token_ids.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
                token_ids.append(tokenizer.eos_token_id)
                if max_windows is not None and len(token_ids) >= (max_windows + 1) * eval_len:
                    break
            tokens = torch.tensor(token_ids, dtype=torch.long)
            if cache_path is not None:
                torch.save(tokens, cache_path)

    return pack_token_stream(tokens, eval_len, max_windows)


# --------------------------------------------------------------------------- #
# Model: load a checkpoint reconfigured for a chosen deploy sparsity.
# --------------------------------------------------------------------------- #
def load_model_for_deploy(
    *,
    checkpoint_dir: str,
    deploy_sparsity: str,
    eval_len: int,
    block_size: int,
    pattern: str,
    force_sparse_layers: str,
    mask_pool_size: int,
    mask_seed: Optional[int],
    h2o_recent: int,
    device: torch.device,
    dtype: torch.dtype,
    share_masks: bool = False,
) -> Qwen3ForCausalLM:
    """Build a model whose attention runs at the requested deploy sparsity.

    ``deploy_sparsity`` is either the string ``"dense"`` (run dense SDPA — the 0%
    endpoint) or an integer-valued string. Its meaning depends on ``pattern``:
      - ``random`` / ``streaming``: deploy ``num_random_blocks`` (block budget).
      - ``h2o``: per-query KV **token budget** (heavy hitters + recent window).
    """
    ckpt = Path(checkpoint_dir)
    config = Qwen3Config.from_json(str(ckpt / "config.json"))
    config = copy.deepcopy(config)

    is_dense_deploy = str(deploy_sparsity).lower() == "dense"

    if pattern == "h2o" and not is_dense_deploy:
        # H2O runs on a DENSE model whose attention is patched to the H2O keep
        # policy (it ranks tokens by accumulated attention, so it needs explicit
        # scores — incompatible with the flex block-sparse path).
        config.attention_type = "dense"
        model = Qwen3ForCausalLM(config)
        _load_weights(model, ckpt)
        from eval.h2o import install_h2o

        install_h2o(model, budget=int(deploy_sparsity), recent=h2o_recent)
        model = model.to(device=device, dtype=dtype)
        model.eval()
        return model

    if is_dense_deploy:
        config.attention_type = "dense"
    else:
        config.attention_type = "sparse_stochastic"
        config.sparse_num_random_blocks = int(deploy_sparsity)
        config.sparse_block_size = block_size
        config.sparse_max_seq_length = eval_len
        # Construct with a minimal pool: __init__ builds masks per-layer, so a
        # large pool here costs (pool x 28 layers) GPU builds. We rebuild the real
        # pool exactly once below via set_deploy_masks and share it across layers.
        config.sparse_mask_pool_size = 1
        config.sparse_mask_cache_dir = None  # always rebuild for eval-time sparsity
        if force_sparse_layers == "all":
            config.sparse_layer_indices = None  # every layer sparse
        # else: keep checkpoint's sparse_layer_indices (mirror training)

    model = Qwen3ForCausalLM(config)
    _load_weights(model, ckpt)

    # Reconfigure eval-time masks for the requested deploy pattern/budget.
    # Each sparse layer gets its OWN independently-sampled mask pool (faithful to
    # training, where layers do not share masks). GPU mask-build makes this cheap.
    # If share_masks=True, all layers share one pool (matches the FIXED model's
    # in-model construction, which used a CUDA-RNG save/restore that made every
    # layer's mask identical).
    if not is_dense_deploy:
        sparse_attns = [
            layer.self_attn
            for layer in model.model.layers
            if getattr(layer, "is_sparse", False)
        ]
        if sparse_attns:
            head = sparse_attns[0]
            head.set_deploy_masks(
                pattern=pattern,
                num_random_blocks=int(deploy_sparsity),
                pool_size=mask_pool_size,
                seed=mask_seed,
            )
            for a in sparse_attns[1:]:
                if share_masks:
                    a.num_random_blocks = head.num_random_blocks
                    a.mask_pool_size = head.mask_pool_size
                    a._rt_pool = head._rt_pool
                    a._mask_pool = head._mask_pool
                else:
                    a.set_deploy_masks(
                        pattern=pattern,
                        num_random_blocks=int(deploy_sparsity),
                        pool_size=mask_pool_size,
                        seed=mask_seed,
                    )

    model = model.to(device=device, dtype=dtype)
    model.eval()

    # Compile flex_attention so the sparse path uses the fused Triton kernel.
    # Training wraps the whole model in torch.compile (train.py); the eval used to
    # call flex_attention eagerly, which hits an ~O(seq^2) fallback (minutes per
    # forward at 8192). Mask SELECTION stays in eager Python (so we avoid the
    # dynamic list-indexing graph break that train.py works around), so we compile
    # only flex_attention itself. One shared compiled callable -> compiles once and
    # is reused across layers and deploy points (fixed shapes).
    if not is_dense_deploy:
        from torch.nn.attention.flex_attention import flex_attention as _flex_fn

        compiled_flex = torch.compile(_flex_fn, dynamic=False)
        for layer in model.model.layers:
            if getattr(layer, "is_sparse", False):
                layer.self_attn._flex_attention = compiled_flex
    return model


def _load_weights(model: Qwen3ForCausalLM, ckpt: Path) -> None:
    state = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
    state = _normalize_state_dict(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[deploy-load] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("[deploy-load] missing[:10]", missing[:10])
        if unexpected:
            print("[deploy-load] unexpected[:10]", unexpected[:10])


def _sample_sparse_indices(model: Qwen3ForCausalLM, mask_mode: str):
    """Per-window BlockMask list. ``resampled`` draws a fresh mask; ``fixed`` reuses #0."""
    layers = model.model.layers
    # Use the ACTUAL built pool size (config.sparse_mask_pool_size may be a small
    # construct-time placeholder; set_deploy_masks rebuilds the real pool on each layer).
    sparse_attns = [l.self_attn for l in layers if getattr(l, "is_sparse", False)]
    pool_size = len(sparse_attns[0]._mask_pool) if sparse_attns else 1
    if mask_mode == "fixed":
        idxs = [0] * len(layers)
    else:
        idxs = torch.randint(0, max(pool_size, 1), (len(layers),)).tolist()
    return [
        layer.self_attn.pick_mask(int(idx)) if layer.is_sparse else None
        for layer, idx in zip(layers, idxs)
    ]


# --------------------------------------------------------------------------- #
# Eval loop.
# --------------------------------------------------------------------------- #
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


@torch.no_grad()
def evaluate_perplexity(
    *,
    model: Qwen3ForCausalLM,
    windows: torch.Tensor,
    deploy_sparsity: str,
    mask_mode: str,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    """Token-weighted next-token-prediction perplexity over packed windows."""
    is_dense_deploy = str(deploy_sparsity).lower() == "dense"
    has_sparse_layers = any(getattr(l, "is_sparse", False) for l in model.model.layers)
    use_sparse_indices = (not is_dense_deploy) and has_sparse_layers
    total_nll = 0.0
    total_tokens = 0
    n = windows.shape[0]
    for start in range(0, n, batch_size):
        batch = windows[start : start + batch_size].to(device)
        sparse_indices = _sample_sparse_indices(model, mask_mode) if use_sparse_indices else None
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            out = model(input_ids=batch, attention_mask=None, sparse_indices=sparse_indices)
            logits = out["logits"]
            shift_logits = logits[..., :-1, :]
            shift_labels = batch[..., 1:]
        nll = _chunked_cross_entropy_sum(shift_logits, shift_labels)
        total_nll += float(nll.item())
        total_tokens += int(shift_labels.numel())

    avg_nll = total_nll / total_tokens if total_tokens else float("nan")
    realized_density = 1.0
    if not is_dense_deploy:
        densities = [
            layer.self_attn.realized_block_density()
            for layer in model.model.layers
            if layer.is_sparse
        ]
        realized_density = sum(densities) / len(densities) if densities else 1.0
    return {
        "avg_nll": avg_nll,
        "perplexity": math.exp(avg_nll) if avg_nll < 100 else float("inf"),
        "tokens": total_tokens,
        "windows": int(n),
        "realized_block_density": realized_density,
    }


# --------------------------------------------------------------------------- #
# CLI.
# --------------------------------------------------------------------------- #
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deploy-sparsity perplexity sweep for SparseAtt checkpoints (E1/E2/E4).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoints", nargs="+", required=True, help="Checkpoint dirs (with model.pt + config.json).")
    p.add_argument("--tokenizer-path", required=True, help="Tokenizer/base-model directory.")
    p.add_argument(
        "--deploy-sparsity",
        nargs="+",
        default=["dense", "1", "2", "4", "8"],
        help="Deploy grid. 'dense' = 0%% endpoint. Integers are pattern-dependent: "
             "for random/streaming they are deploy num_random_blocks; "
             "for sliding they are the total block budget including the diagonal; "
             "for h2o they are the per-query KV token budget.",
    )
    p.add_argument("--eval-len", type=int, default=8192, help="Packed window length (must be divisible by --block-size).")
    p.add_argument("--block-size", type=int, default=128, help="Sparse block size at deploy time.")
    p.add_argument("--mask-mode", choices=["resampled", "fixed"], default="resampled",
                   help="resampled = fresh mask per window (deploy-time resampling); fixed = reuse one mask (BigBird-style). Ignored for h2o.")
    p.add_argument("--deploy-pattern", choices=["random", "streaming", "sliding", "h2o"], default="random",
                   help="random = canonical uniform block sampling; streaming = training-free sink+local baseline; "
                        "sliding = deterministic local-window control; "
                        "h2o = training-free token-level Heavy-Hitter Oracle baseline (E4).")
    p.add_argument("--force-sparse-layers", choices=["checkpoint", "all"], default="checkpoint",                   help="all = make every layer sparse at deploy (needed to deploy a DENSE-trained model sparse). Ignored for h2o.")
    p.add_argument("--mask-pool-size", type=int, default=128, help="Eval-time mask pool size (resampled draws from this).")
    p.add_argument("--mask-seed", type=int, default=1234, help="Seed for deploy mask sampling (reproducibility).")
    p.add_argument("--sampling-seed", type=int, default=0,
                   help="Torch RNG seed used when selecting masks from the deploy pool.")
    p.add_argument("--share-masks", action="store_true",
                   help="All sparse layers share one mask pool (matches the FIXED model's in-model construction, "
                        "which made every layer's mask identical). Resampled models should NOT use this.")
    p.add_argument("--h2o-recent", type=int, default=32,
                   help="H2O recent-window size (always-kept most-recent tokens); the rest of the budget is heavy hitters.")
    # Corpus
    p.add_argument("--dataset", default="wikitext", help="HF dataset name for the long-context corpus.")
    p.add_argument("--dataset-config", default="wikitext-103-raw-v1", help="HF dataset config name.")
    p.add_argument("--split", default="test", help="Dataset split.")
    p.add_argument("--text-column", default="text", help="Text column to tokenize.")
    p.add_argument("--pretokenized-dir", default=None, help="Optional load_from_disk dataset with an 'input_ids' column (overrides --dataset).")
    p.add_argument("--max-windows", type=int, default=64, help="Cap on number of packed windows (controls runtime).")
    p.add_argument("--cache-dir", default="eval/results/sparse_eval_cache", help="Token-stream cache directory.")
    # Runtime
    p.add_argument("--device", default=None, help="cuda, cuda:0, or cpu.")
    p.add_argument("--dtype", default="bf16", help="Model dtype.")
    p.add_argument("--batch-size", type=int, default=1, help="Windows per forward pass.")
    p.add_argument("--output", default=None, help="Optional JSON results path.")
    p.add_argument("--tsv-output", default=None, help="Optional TSV results path.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.sampling_seed)
    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    print(f"[sparse-eval] loading tokenizer from {args.tokenizer_path}")
    tokenizer = load_tokenizer(args.tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[sparse-eval] building packed windows (eval_len={args.eval_len}, max_windows={args.max_windows})")
    windows = build_packed_windows(
        tokenizer=tokenizer,
        eval_len=args.eval_len,
        dataset=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        text_column=args.text_column,
        max_windows=args.max_windows,
        cache_dir=cache_dir,
        pretokenized_dir=args.pretokenized_dir,
    )
    print(f"[sparse-eval] {windows.shape[0]} windows x {windows.shape[1]} tokens")

    rows: list[dict[str, Any]] = []
    marker = Path(str(args.tsv_output) + ".inprogress") if args.tsv_output else None
    if marker: marker.parent.mkdir(parents=True, exist_ok=True); marker.touch()
    for checkpoint in args.checkpoints:
        for deploy_sparsity in args.deploy_sparsity:
            print(f"[sparse-eval] {checkpoint} @ deploy_sparsity={deploy_sparsity} "
                  f"pattern={args.deploy_pattern} mask_mode={args.mask_mode}")
            model = load_model_for_deploy(
                checkpoint_dir=checkpoint,
                deploy_sparsity=deploy_sparsity,
                eval_len=args.eval_len,
                block_size=args.block_size,
                pattern=args.deploy_pattern,
                force_sparse_layers=args.force_sparse_layers,
                mask_pool_size=args.mask_pool_size,
                mask_seed=args.mask_seed,
                h2o_recent=args.h2o_recent,
                device=device,
                dtype=dtype,
                share_masks=args.share_masks,
            )
            metrics = evaluate_perplexity(
                model=model,
                windows=windows,
                deploy_sparsity=deploy_sparsity,
                mask_mode=args.mask_mode,
                batch_size=args.batch_size,
                device=device,
                dtype=dtype,
            )
            # H2O has no block-sparse layers, so report its analytic token density.
            if args.deploy_pattern == "h2o" and str(deploy_sparsity).lower() != "dense":
                from eval.h2o import h2o_token_density

                metrics["realized_block_density"] = h2o_token_density(
                    args.eval_len, int(deploy_sparsity)
                )
            row = {
                "checkpoint": checkpoint,
                "deploy_sparsity": deploy_sparsity,
                "deploy_pattern": args.deploy_pattern,
                "mask_mode": args.mask_mode,
                "force_sparse_layers": args.force_sparse_layers,
                "eval_len": args.eval_len,
                "dataset": args.pretokenized_dir or f"{args.dataset}:{args.dataset_config}:{args.split}",
                **metrics,
            }
            print(f"[sparse-eval]   ppl={metrics['perplexity']:.4f} "
                  f"nll={metrics['avg_nll']:.4f} density={metrics['realized_block_density']:.4f} "
                  f"tokens={metrics['tokens']}")
            rows.append(row)
            if args.tsv_output:
                import csv as _csv
                _p = Path(args.tsv_output); _p.parent.mkdir(parents=True, exist_ok=True)
                _fields = ["checkpoint", "deploy_sparsity", "deploy_pattern", "mask_mode", "force_sparse_layers", "eval_len", "dataset", "realized_block_density", "avg_nll", "perplexity", "tokens", "windows"]
                _new = not _p.exists() or _p.stat().st_size == 0
                with open(_p, "a", newline="", encoding="utf-8") as _h:
                    _w = _csv.DictWriter(_h, fieldnames=_fields, delimiter="\t")
                    if _new: _w.writeheader()
                    _w.writerow({k: row.get(k, "") for k in _fields}); _h.flush(); os.fsync(_h.fileno())
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_len": args.eval_len,
        "block_size": args.block_size,
        "results": rows,
    }
    print(json.dumps(payload, indent=2, default=str))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"[sparse-eval] JSON written to {out}")

    if args.tsv_output:
        import csv

        tsv = Path(args.tsv_output)
        tsv.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "checkpoint", "deploy_sparsity", "deploy_pattern", "mask_mode",
            "force_sparse_layers", "eval_len", "dataset", "realized_block_density",
            "avg_nll", "perplexity", "tokens", "windows",
        ]
        if marker: marker.unlink(missing_ok=True)
        with open(tsv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fields})
        print(f"[sparse-eval] TSV written to {tsv}")


if __name__ == "__main__":
    main()
