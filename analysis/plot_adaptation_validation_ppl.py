#!/usr/bin/env python3
"""Plot matched validation perplexity for Dense, Mixed, and adaptations."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt


OUTPUT = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "DENSE_TO_MIXED_ADAPTATION_VALIDATION_PPL_20260729.png"
)
PATTERN = re.compile(
    r"Validation at step (\d+): Loss = ([0-9.]+), Perplexity = ([0-9.]+)"
)
LOGS = {
    "Dense": [
        Path(
            "/mloscratch/homes/navasard/sparse/wandb/"
            "run-20260523_215053-xj5iv7ks/files/output.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/wandb/"
            "run-20260524_011915-xj5iv7ks/files/output.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/wandb/"
            "run-20260525_182157-xj5iv7ks/files/output.log"
        ),
    ],
    "Mixed": [
        Path("/mloscratch/homes/navasard/sparse/logs/l8k1_2b_mixed.log")
    ],
    "10% adaptation": [
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_10pct_launcher.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_10pct_resume_20260728.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_10pct_4gpu_workspace_20260728.log"
        ),
    ],
    "20% adaptation": [
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_20pct_launcher.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_20pct_resume_20260728.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_20pct_4gpu_workspace_20260728.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_20pct_4gpu_a100_new_20260729.log"
        ),
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "dense_to_mixed_20pct_4gpu_resume_42500_20260729.log"
        ),
    ],
}
STYLES = {
    "Dense": ("#333333", "o"),
    "Mixed": ("#1f77b4", "o"),
    "10% adaptation": ("#d62728", "s"),
    "20% adaptation": ("#ff7f0e", "D"),
}


def read_series(paths: list[Path]) -> dict[int, float]:
    values: dict[int, float] = {}
    for path in paths:
        for match in PATTERN.finditer(path.read_text(errors="ignore")):
            step = int(match.group(1))
            if step >= 39_750:
                values[step] = float(match.group(3))
    return values


fig, ax = plt.subplots(figsize=(10.5, 6.2))
for label, paths in LOGS.items():
    values = read_series(paths)
    steps = sorted(values)
    color, marker = STYLES[label]
    ax.plot(
        steps,
        [values[step] for step in steps],
        color=color,
        marker=marker,
        markersize=3.7,
        linewidth=2,
        label=label,
    )
    last_step = steps[-1]
    ax.annotate(
        f"{values[last_step]:.2f}",
        (last_step, values[last_step]),
        xytext=(6, 0),
        textcoords="offset points",
        color=color,
        va="center",
        fontsize=9,
        fontweight="bold",
    )

ax.axvline(40_000, color="#ff7f0e", linestyle=":", linewidth=1.2, alpha=0.7)
ax.axvline(45_000, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.7)
ax.text(40_050, 14.42, "20% adaptation starts", color="#b45309", fontsize=8)
ax.text(45_050, 14.42, "10% adaptation starts", color="#b91c1c", fontsize=8)
ax.set_title("1.2B Dense-to-Mixed Adaptation: Validation Perplexity")
ax.set_xlabel("Training step")
ax.set_ylabel("Validation perplexity (lower is better)")
ax.set_xlim(39_500, 50_700)
ax.set_ylim(12.1, 14.55)
ax.grid(True, alpha=0.22)
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=180)
print(OUTPUT)
