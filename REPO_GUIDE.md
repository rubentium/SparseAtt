# Repository guide

Sparse-attention training and evaluation code for the multi-scale study
(365M / 1.2B / 3B).

## Layout

```
SparseAtt/
├── train.py                  Main training entrypoint
├── sparseatt/                Core library
│   ├── model.py                Transformer, budget-aware attention path
│   ├── sparse_attention.py     Selector / mask construction
│   └── config.py               Config schema
│
├── eval/                     Evaluation harnesses
│   ├── ruler_eval.py           RULER (incl. floor controls)
│   ├── passkey_eval.py         Passkey retrieval depth sweeps
│   ├── longbench_eval.py       LongBench
│   ├── moba_eval.py            MoBA selector
│   ├── quest_selector.py       Quest selector
│   ├── h2o.py                  H2O selector
│   ├── efficiency_eval.py      Matched-budget throughput
│   ├── sparse_eval.py          Main eval driver
│   ├── selector_eval.py        Selector sweep driver
│   ├── run_*.py / run_*.sh     Per-campaign run scripts
│   ├── build_evaluation_provenance_ledger.py
│   ├── analyze_selector_tradeoffs.py
│   └── results/                Raw outputs (gitignored, ~354G on scratch)
│
├── analysis/                 Evidence base and figure generation
│   ├── make_paper_figures.py   Renders the full 12-panel figure programme
│   ├── plot_adaptation_validation_ppl.py
│   ├── PAPER_CONTEXT.txt       3B evidence base (+ errata E1-E8)
│   ├── CROSS_SCALE_CONTEXT.txt 365M / 1.2B evidence base
│   ├── COST_QUALITY_FRONTIER.md
│   ├── RULER_CORRECTION.md
│   └── G2_RESULT.md
│
├── configs/                  Training configs
│   ├── ladder8k/  ladder30k/   Context-ladder / anneal arms
│   └── train_config_*.json
│
├── scripts/
│   ├── launch/                 Cluster orchestration (.sh)
│   ├── training/               Alternate training entrypoints
│   ├── experiments/            One-off experiment drivers
│   └── tokenize_*.py           Data preparation
│
├── tests/                    Unit tests
└── docs/
```

## Regenerating the figures

Requires `matplotlib`; results must be present under `eval/results/`.

```bash
export PYTHONPATH=/mloscratch/homes/navasard/pylibs/lib/python3.10/site-packages
python3 analysis/make_paper_figures.py
```

Writes 12 PNG/PDF pairs to `eval/results/SCALE3B_20260802/figures/`.
Figures are regenerable outputs and are not tracked in git.

`make_paper_figures.py` reads efficiency numbers from **SECTION 10 of
`analysis/PAPER_CONTEXT.txt`**, not from the eval TSVs. Override the location
with the `PAPER_CONTEXT` environment variable if needed.

## Data-integrity notes

Read these before trusting any retrieval number:

- **`analysis/RULER_CORRECTION.md`** — errata **E2 and E3 in `PAPER_CONTEXT.txt`
  are wrong**. The `niah_*` rows in SECTION 4 of the digest are the *floor
  control*, not real data. Always verify RULER and passkey numbers against the
  raw TSVs under `eval/results/`, never against the compiled digest.
- **`analysis/COST_QUALITY_FRONTIER.md`** — matched-budget cost/quality
  analysis. Key enabling fact: across all SECTION 10 rows, across-arm
  throughput spread at matched (eval_len, budget) is **0.497%**, so budget
  determines speed and arm determines quality.

## What is not in this repository

- `eval/results/` — ~354G of raw eval outputs, on scratch only.
- `checkpoints/`, `wandb/` — training artifacts, on scratch only.
- Paper drafts — kept outside the repo.
