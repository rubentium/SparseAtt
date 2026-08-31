#!/usr/bin/env python3
"""Generate calibrated and full-run configs for the dense RoPE control."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


# Expected mean attended key-distance divided by Dense's mean key-distance for
# Mixed's uniformly sampled nrb levels {63,47,31,21,11} at 64 blocks.
MIXED_MEAN_DISTANCE_RATIOS = [
    1.0,
    0.9896339488176222,
    0.9692159692159692,
    0.9420289855072463,
    0.8730158730158729,
]


def scales(alpha: float) -> list[float]:
    """Blend from ordinary RoPE (alpha=0) to the matched ratios (alpha=1)."""
    values = [1.0 - alpha * (1.0 - ratio) for ratio in MIXED_MEAN_DISTANCE_RATIOS]
    if min(values) <= 0:
        raise ValueError(f"alpha={alpha} produces a non-positive scale: {values}")
    return values


def calibration_configs(repo: Path, out: Path, alphas: list[float]) -> None:
    base = json.loads(Path(
        "/mloscratch/homes/navasard/sparse/configs_dropctl/calib_p00.json"
    ).read_text())
    out.mkdir(parents=True, exist_ok=True)
    for alpha in alphas:
        cfg = copy.deepcopy(base)
        tag = str(alpha).replace(".", "p")
        cfg["model"]["attention_dropout"] = 0.0
        cfg["model"]["rope_train_position_scale_set"] = scales(alpha)
        cfg["training"]["output_dir"] = (
            f"/mloscratch/homes/navasard/sparse/checkpoints/ropectl_calib_a{tag}"
        )
        cfg["training"]["force_new_run"] = True
        cfg["wandb"]["enabled"] = False
        cfg["wandb"]["name"] = f"ropectl_calib_a{tag}"
        (out / f"calib_a{tag}.json").write_text(json.dumps(cfg, indent=2) + "\n")


def full_configs(repo: Path, out: Path, alpha: float) -> None:
    base = json.loads((repo / "configs/ladder8k/dense.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    tag = str(alpha).replace(".", "p")
    for seed in range(42, 47):
        cfg = copy.deepcopy(base)
        cfg["model"]["init_from_scratch"] = True
        cfg["model"]["attention_dropout"] = 0.0
        cfg["model"]["rope_train_position_scale_set"] = scales(alpha)
        cfg["training"].pop("resume_from_checkpoint", None)
        cfg["training"]["force_new_run"] = True
        cfg["training"]["seed"] = seed
        cfg["training"]["max_steps"] = 44000
        cfg["training"]["save_steps"] = 1000
        cfg["training"]["eval_steps"] = 1000
        cfg["training"]["logging_steps"] = 10
        cfg["training"]["output_dir"] = (
            f"/mloscratch/homes/navasard/sparse/checkpoints/"
            f"l8k365m_dense_ropectl_a{tag}_seed{seed}"
        )
        cfg["wandb"]["enabled"] = False
        cfg["wandb"]["name"] = f"l8k365m_dense_ropectl_a{tag}_seed{seed}"
        cfg["wandb"]["tags"] = ["qwen3", "365m", "8k", "dense", "rope-control"]
        (out / f"seed{seed}.json").write_text(json.dumps(cfg, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    sub = ap.add_subparsers(dest="mode", required=True)
    cal = sub.add_parser("calibration")
    cal.add_argument("--out", type=Path, required=True)
    cal.add_argument("--alphas", type=float, nargs="+", required=True)
    full = sub.add_parser("full")
    full.add_argument("--out", type=Path, required=True)
    full.add_argument("--alpha", type=float, required=True)
    args = ap.parse_args()
    if args.mode == "calibration":
        calibration_configs(args.repo, args.out, args.alphas)
    else:
        full_configs(args.repo, args.out, args.alpha)


if __name__ == "__main__":
    main()
