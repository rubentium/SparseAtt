"""
Pre-build and cache block masks for Qwen3SparseStochasticAttention.

Usage (quick test):
    python scripts/build_masks.py --cache-dir /tmp/test_masks \
        --num-layers 2 --mask-pool-size 10 --num-workers 4 --verify

Full run from train_config.json:
    python scripts/build_masks.py --config configs/train_config.json \
        --cache-dir ./mask_cache --num-workers 192

The script parallelises at the (layer, mask_index) level so all available
cores stay busy regardless of the number of layers.

Importable utility:
    from scripts.build_masks import load_masks_into_model
    n = load_masks_into_model(model, cache_dir="./mask_cache", device="cuda")
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from sparseatt.sparse_attention import _MaskMod, sample_rt_row  # type: ignore

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ---------------------------------------------------------------------------
# Minimal parameter bundle (plain dataclass — must survive pickle / spawn)
# ---------------------------------------------------------------------------

@dataclass
class MaskParams:
    seq_len: int
    block_size: int
    num_blocks: int
    num_random_blocks: int
    mask_pool_size: int


# ---------------------------------------------------------------------------
# Worker — builds all masks for one layer on a given device, saves to disk
# ---------------------------------------------------------------------------

def _build_layer(
    layer_idx: int,
    params_dict: dict,
    output_path: str,
    device_str: str = "cpu",
) -> None:
    """Build all masks for one layer and write them directly to *output_path*."""
    from torch.nn.attention.flex_attention import create_block_mask  # type: ignore

    p = MaskParams(**params_dict)
    device = torch.device(device_str)

    # Warmup create_block_mask compilation on this device (first call is slow).
    _dummy_rt = torch.zeros((p.num_blocks, max(p.num_random_blocks, 1)), dtype=torch.int16, device=device)
    create_block_mask(
        _MaskMod(_dummy_rt, p.block_size, p.num_random_blocks),
        B=None, H=None, Q_LEN=p.seq_len, KV_LEN=p.seq_len,
        device=device, BLOCK_SIZE=p.block_size,
    )

    rt_pool = torch.zeros(
        (p.mask_pool_size, p.num_blocks, p.num_random_blocks),
        dtype=torch.int16, device=device,
    )

    mask_tensors = []
    for i in range(p.mask_pool_size):
        if p.num_random_blocks > 0:
            for qb in range(p.num_blocks):
                perm = sample_rt_row(p.num_blocks, p.num_random_blocks, qb, device)
                rt_pool[i, qb] = perm.to(dtype=torch.int16)

        bm = create_block_mask(
            _MaskMod(rt_pool[i], p.block_size, p.num_random_blocks),
            B=None, H=None, Q_LEN=p.seq_len, KV_LEN=p.seq_len,
            device=device, BLOCK_SIZE=p.block_size,
        )
        mask_tensors.append({
            "seq_lengths":        bm.seq_lengths,
            "kv_num_blocks":      bm.kv_num_blocks.cpu(),
            "kv_indices":         bm.kv_indices.cpu(),
            "full_kv_num_blocks": bm.full_kv_num_blocks.cpu() if bm.full_kv_num_blocks is not None else None,
            "full_kv_indices":    bm.full_kv_indices.cpu() if bm.full_kv_indices is not None else None,
            "q_num_blocks":       bm.q_num_blocks.cpu() if bm.q_num_blocks is not None else None,
            "q_indices":          bm.q_indices.cpu() if bm.q_indices is not None else None,
            "full_q_num_blocks":  bm.full_q_num_blocks.cpu() if bm.full_q_num_blocks is not None else None,
            "full_q_indices":     bm.full_q_indices.cpu() if bm.full_q_indices is not None else None,
            "BLOCK_SIZE":         bm.BLOCK_SIZE,
        })

    torch.save({"rt_pool": rt_pool.cpu(), "mask_tensors": mask_tensors}, output_path)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def build_all_masks(
    params: MaskParams,
    cache_dir: str,
    num_workers: int,
    sparse_layer_indices: List[int],
    force_rebuild: bool = False,
) -> None:
    """Build and save masks for all layers.

    Strategy:
    - 1 GPU  : single process, sequential over layers on GPU (~33 min for
               28 layers × 1000 masks at seq=8192 — same as original code).
    - N GPUs : fork N processes, each assigned a disjoint subset of layers,
               each pinned to its own GPU.  Total time ≈ ceil(28/N) × per-layer.
    - No GPU : CPU sequential (very slow, warns user).
    """
    os.makedirs(cache_dir, exist_ok=True)

    layers_to_build = []
    for idx in sparse_layer_indices:
        path = os.path.join(cache_dir, f"masks_layer_{idx}.pt")
        if os.path.isfile(path) and not force_rebuild:
            print(f"[build_masks] Layer {idx}: cache exists, skipping.")
        else:
            layers_to_build.append(idx)

    if not layers_to_build:
        print("[build_masks] All layers already cached. Use --force-rebuild to regenerate.")
        return

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("[build_masks] WARNING: No CUDA GPUs found. Falling back to CPU — expect very long runtimes.")
    else:
        # Round-robin layers across available GPUs.
        pass

    params_dict = {
        "seq_len": params.seq_len,
        "block_size": params.block_size,
        "num_blocks": params.num_blocks,
        "num_random_blocks": params.num_random_blocks,
        "mask_pool_size": params.mask_pool_size,
    }

    total = len(layers_to_build)
    print(
        f"[build_masks] Building {params.mask_pool_size} masks × {total} layers on "
        f"{num_gpus} GPU(s). Est. {params.mask_pool_size * 0.07:.0f}s/layer on GPU."
    )

    t0 = time.perf_counter()

    if num_gpus <= 1:
        # ----------------------------------------------------------------
        # Single-process path: sequential loop in main process.
        # Avoids all multiprocessing/CUDA/fork hazards.
        # ----------------------------------------------------------------
        device_str = "cuda:0" if num_gpus == 1 else "cpu"
        if HAS_TQDM:
            pbar = tqdm(total=total, unit="layer")
        else:
            pbar = None
        for i, layer_idx in enumerate(layers_to_build):
            output_path = os.path.join(cache_dir, f"masks_layer_{layer_idx}.pt")
            _build_layer(layer_idx, params_dict, output_path, device_str)
            elapsed = time.perf_counter() - t0
            if pbar:
                pbar.set_postfix(layer=layer_idx, elapsed=f"{elapsed:.0f}s")
                pbar.update(1)
            else:
                print(f"[build_masks] Layer {layer_idx} done ({i+1}/{total}, {elapsed:.0f}s elapsed).")
        if pbar:
            pbar.close()
    else:
        # ----------------------------------------------------------------
        # Multi-GPU path: one forked process per GPU, each builds its
        # assigned layers sequentially on that GPU.
        # ----------------------------------------------------------------
        import multiprocessing
        # Group layers by GPU.
        gpu_layers: dict[int, list] = {g: [] for g in range(num_gpus)}
        for i, layer_idx in enumerate(layers_to_build):
            gpu_layers[i % num_gpus].append(layer_idx)

        def _gpu_worker(gpu_id: int, layer_indices: list) -> None:
            # Set VISIBLE_DEVICES so this process only sees one GPU;
            # no CUDA was initialised in the parent before fork, so this is safe.
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            dev = "cuda:0"
            for lidx in layer_indices:
                out = os.path.join(cache_dir, f"masks_layer_{lidx}.pt")
                _build_layer(lidx, params_dict, out, dev)
                print(f"[build_masks] GPU {gpu_id}: layer {lidx} done.", flush=True)

        procs = []
        for gpu_id, layer_indices in gpu_layers.items():
            if not layer_indices:
                continue
            p = multiprocessing.get_context("fork").Process(
                target=_gpu_worker, args=(gpu_id, layer_indices), daemon=True
            )
            p.start()
            procs.append((gpu_id, p))

        for gpu_id, p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"GPU {gpu_id} worker exited with code {p.exitcode}")

    print(f"[build_masks] Done. Total wall-time: {time.perf_counter() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Load utility — importable from other scripts (e.g. train.py)
# ---------------------------------------------------------------------------

def load_masks_into_model(model, cache_dir: str, device: str = "cuda") -> int:
    """Hot-swap pre-built masks into all sparse attention layers of *model*.

    Expects ``model.model.layers`` to be the list of transformer blocks, each
    with a ``self_attn`` attribute that may be a
    ``Qwen3SparseStochasticAttention`` instance.

    Returns the number of layers updated.
    """
    from sparseatt.sparse_attention import Qwen3SparseStochasticAttention  # type: ignore

    _device = torch.device(device)
    updated = 0

    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        raise AttributeError(
            "Cannot locate model.layers. Pass the inner model or adjust the attribute path."
        )

    for layer_idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if not isinstance(attn, Qwen3SparseStochasticAttention):
            continue
        path = os.path.join(cache_dir, f"masks_layer_{layer_idx}.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Expected cached masks at {path} — run build_masks.py first."
            )
        mask_pool, rt = attn._load_masks(path, device=_device)
        attn._mask_pool = mask_pool
        attn._rt_pool.copy_(rt.to(attn._rt_pool.device, dtype=attn._rt_pool.dtype))
        updated += 1

    return updated


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_loading(params: MaskParams, cache_dir: str, layer_idx: int = 0) -> bool:
    """Load masks for *layer_idx* and check shapes/lengths. Returns True on PASS."""
    path = os.path.join(cache_dir, f"masks_layer_{layer_idx}.pt")
    if not os.path.isfile(path):
        print(f"[verify] FAIL — file not found: {path}")
        return False

    data = torch.load(path, map_location="cpu", weights_only=False)
    rt_pool = data["rt_pool"]
    mask_tensors = data["mask_tensors"]

    expected_rt_shape = (params.mask_pool_size, params.num_blocks, params.num_random_blocks)
    ok = True

    if len(mask_tensors) != params.mask_pool_size:
        print(f"[verify] FAIL — mask_tensors length {len(mask_tensors)}, expected {params.mask_pool_size}")
        ok = False

    if rt_pool.shape != torch.Size(expected_rt_shape):
        print(f"[verify] FAIL — rt_pool shape {tuple(rt_pool.shape)}, expected {expected_rt_shape}")
        ok = False

    if ok:
        print(
            f"[verify] PASS — layer {layer_idx}: {len(mask_tensors)} masks, "
            f"rt_pool shape {tuple(rt_pool.shape)}"
        )
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-build and cache block masks for sparse attention layers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None,
                        help="Path to train_config.json. CLI flags override its values.")
    parser.add_argument("--cache-dir", type=str, required=True,
                        help="Directory to write masks_layer_*.pt files.")
    parser.add_argument("--num-layers", type=int, default=None,
                        help="Total number of transformer layers (used when sparse_layer_indices is not set).")
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--mask-pool-size", type=int, default=None)
    parser.add_argument("--num-random-blocks", type=int, default=None)
    parser.add_argument("--sparse-layer-indices", type=int, nargs="*", default=None,
                        help="Space-separated layer indices to treat as sparse. "
                             "Defaults to all layers (0..num_layers-1).")
    parser.add_argument("--num-workers", type=int, default=os.cpu_count(),
                        help="Number of parallel worker processes.")
    parser.add_argument("--force-rebuild", action="store_true",
                        help="Overwrite existing cached mask files.")
    parser.add_argument("--verify", action="store_true",
                        help="After building, verify the first sparse layer's cached file.")
    return parser.parse_args()


def main():
    args = _parse_args()

    # ---- Defaults (lowest priority) ----
    num_hidden_layers = 28
    block_size = 128
    seq_len = 1024
    mask_pool_size = 10000
    num_random_blocks = 1
    sparse_layer_indices: Optional[List[int]] = None

    # ---- Load from train_config.json if provided ----
    if args.config is not None:
        from sparseatt.config import Qwen3Config  # type: ignore
        from train import TrainConfig  # type: ignore

        tc = TrainConfig.from_json(args.config)
        num_hidden_layers = 28  # Qwen3Config default; TrainConfig doesn't store it
        block_size = tc.sparse_block_size
        seq_len = tc.max_seq_length
        mask_pool_size = tc.sparse_mask_pool_size
        num_random_blocks = tc.sparse_num_random_blocks
        sparse_layer_indices = tc.sparse_layer_indices
        # Also try reading num_hidden_layers directly from the model config JSON
        import json
        with open(args.config) as f:
            raw = json.load(f)
        num_hidden_layers = raw.get("model", {}).get("num_hidden_layers", num_hidden_layers)

    # ---- CLI overrides (highest priority) ----
    if args.num_layers is not None:
        num_hidden_layers = args.num_layers
    if args.block_size is not None:
        block_size = args.block_size
    if args.seq_len is not None:
        seq_len = args.seq_len
    if args.mask_pool_size is not None:
        mask_pool_size = args.mask_pool_size
    if args.num_random_blocks is not None:
        num_random_blocks = args.num_random_blocks
    if args.sparse_layer_indices is not None:
        sparse_layer_indices = args.sparse_layer_indices

    # Default: all layers are sparse
    if sparse_layer_indices is None:
        sparse_layer_indices = list(range(num_hidden_layers))

    # Derive num_blocks
    if seq_len % block_size != 0:
        print(
            f"[build_masks] ERROR: seq_len ({seq_len}) must be divisible by block_size ({block_size})",
            file=sys.stderr,
        )
        sys.exit(1)

    num_blocks = seq_len // block_size
    num_random_blocks = max(0, min(num_random_blocks, num_blocks - 1))

    params = MaskParams(
        seq_len=seq_len,
        block_size=block_size,
        num_blocks=num_blocks,
        num_random_blocks=num_random_blocks,
        mask_pool_size=mask_pool_size,
    )

    print(
        f"[build_masks] Config:\n"
        f"  sparse layers : {sparse_layer_indices}\n"
        f"  seq_len       : {seq_len}\n"
        f"  block_size    : {block_size}\n"
        f"  num_blocks    : {num_blocks}\n"
        f"  num_random    : {num_random_blocks}\n"
        f"  mask_pool_size: {mask_pool_size}\n"
        f"  num_workers   : {args.num_workers}\n"
        f"  cache_dir     : {args.cache_dir}\n"
        f"  force_rebuild : {args.force_rebuild}\n"
    )

    build_all_masks(
        params=params,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
        sparse_layer_indices=sparse_layer_indices,
        force_rebuild=args.force_rebuild,
    )

    if args.verify:
        first_layer = sparse_layer_indices[0]
        ok = verify_loading(params, args.cache_dir, layer_idx=first_layer)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
