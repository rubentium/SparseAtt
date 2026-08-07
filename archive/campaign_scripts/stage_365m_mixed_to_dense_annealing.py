#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
BASELINES = BASE / "SparseAtt-baselines"
CONFIG_DIR = REPO / "configs/ladder8k"
CHECKPOINT_RUNS = {
    42: "run_20260719_234149",
    43: "run_20260719_234149",
    44: "run_20260722_221755",
    45: "run_20260722_223953",
    46: "run_20260722_223953",
}
SCHEDULES = {
    20: (35000, (42, 43, 44, 45, 46)),
    10: (40000, (42, 43, 44)),
}


def source_config(seed: int) -> Path:
    if seed <= 43:
        return BASELINES / f"configs/365m_mixed_8k_seed{seed}.json"
    return BASELINES / f"configs/multiseed/mixed_365m_8k_seed{seed}.json"


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for percent, (resume_step, seeds) in SCHEDULES.items():
        for seed in seeds:
            config = copy.deepcopy(json.loads(source_config(seed).read_text()))
            checkpoint = (
                BASE
                / f"checkpoints/l8k365m_mixed_seed{seed}"
                / CHECKPOINT_RUNS[seed]
                / f"checkpoint-{resume_step}"
            )
            for required in ("model.pt", "training_state.pt", "config.json"):
                path = checkpoint / required
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)

            config["training"].update(
                {
                    "output_dir": str(
                        BASE
                        / f"checkpoints/l8k365m_mixed_to_dense_{percent}pct_seed{seed}"
                    ),
                    "resume_from_checkpoint": str(checkpoint),
                    "force_new_run": True,
                    "save_steps": 250,
                    "verbose": False,
                }
            )
            config["wandb"].update(
                {
                    "name": f"365m mixed-to-dense {percent}pct seed{seed}",
                    "tags": [
                        "qwen3",
                        "365m",
                        "8k",
                        "mixed-to-dense",
                        f"{percent}pct",
                        f"seed{seed}",
                        "multiseed",
                    ],
                }
            )
            config["attention"].update(
                {
                    "type": "sparse_stochastic",
                    "dense_mode": True,
                    "sparse_num_random_blocks": 1,
                    "sparse_mask_pool_size": 1,
                    "sparse_mixed_nrb_set": None,
                    "sparse_mask_cache_dir": None,
                }
            )
            output = (
                CONFIG_DIR
                / f"365m_mixed_to_dense_{percent}pct_seed{seed}_20260730.json"
            )
            output.write_text(json.dumps(config, indent=2) + "\n")
            written.append(output)

    print(f"Staged {len(written)} configs")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
