# HANDOFF

Orientation document for whoever (human or agent) picks this up next.
Last updated 2026-08-06.

---

## 1. What this project is

A multi-scale empirical study of **sparse attention** in decoder-only LMs,
trained and evaluated at three scales: **365M / 1.2B / 3B**.

The central question: if you train with sparse attention, what do you pay, and
what do you get back? The study compares three training **arms**:

| Arm | Meaning |
| --- | --- |
| `dense` | Trained with full attention throughout |
| `mixed` | Trained with sparse (block) attention throughout |
| `m2d10` / `m2d20` | **Mixed to Dense anneal** - sparse training, then the last 10% / 20% of steps at full attention |

Models are evaluated at three context lengths - **8k / 16k / 30k** - under
varying **attention budgets** (top-k blocks retained at inference), and across
several **selectors** (MoBA, Quest, H2O) that were never seen during training.

The headline results live in `analysis/` (see section 4).

> **Hard constraint: the compute budget is closed. No more training runs, ever.**
> Any claim that would need a new training run cannot be supported. Several
> known weaknesses (notably n=1 on the anneal-schedule claim) are *unfixable*
> for this reason - do not spend time trying.

---

## 2. Where things live

Three distinct locations. Confusing them is the single most common mistake.

| Location | Contains | In git? |
| --- | --- | --- |
| **This repo** (`/mloscratch/homes/navasard/sparse/SparseAtt`) | All source: training, eval harnesses, selectors, configs, figure code, evidence base | Yes |
| **Scratch** (`eval/results/`, `checkpoints/`, `wandb/`) | ~354G of raw eval output, 3.4G checkpoints | **No** - gitignored, cluster only |
| **Copilot session dir** (`.copilot/session-state/<id>/files/`) | Paper drafts, digest compilers, verified figure copies | No - outside the repo |

The repo is self-contained for **code and analysis**. It is *not* self-contained
for **data**: the raw eval outputs are far too large and stay on scratch.

---

## 3. Repository structure

```
SparseAtt/
├── train.py                  Main training entrypoint
├── HANDOFF.md                This file
├── README.md                 Model / method description
├── RESEARCH_PLAN.md          Original experiment plan (historical)
├── EVAL_NOTES.md             Running eval log (historical)
│
├── sparseatt/                Core library
│   ├── model.py                Transformer; budget-aware attention path
│   ├── sparse_attention.py     Selector and block-mask construction
│   └── config.py               Config schema
│
├── eval/                     Evaluation harnesses
│   ├── sparse_eval.py          Main driver (perplexity, position bins)
│   ├── selector_eval.py        Selector sweep driver
│   ├── ruler_eval.py           RULER, incl. needle-removed floor controls
│   ├── passkey_eval.py         Passkey retrieval depth sweeps
│   ├── longbench_eval.py       LongBench
│   ├── efficiency_eval.py      Matched-budget throughput
│   ├── moba_eval.py            MoBA selector
│   ├── quest_selector.py       Quest selector
│   ├── h2o.py                  H2O selector
│   ├── run_*.py, run_*.sh      Per-campaign run scripts (see note below)
│   ├── build_evaluation_provenance_ledger.py
│   ├── analyze_selector_tradeoffs.py
│   └── results/                RAW OUTPUT - gitignored, ~354G
│
├── analysis/                 Evidence base + figures  <-- START HERE
│   ├── make_paper_figures.py   Renders all 12 figure panels
│   ├── plot_adaptation_validation_ppl.py
│   ├── PAPER_CONTEXT.txt       3B evidence base, SECTION 1-12 + errata E1-E8
│   ├── CROSS_SCALE_CONTEXT.txt 365M / 1.2B evidence base
│   ├── COST_QUALITY_FRONTIER.md
│   ├── RULER_CORRECTION.md     READ THIS BEFORE TRUSTING RETRIEVAL NUMBERS
│   └── G2_RESULT.md
│
├── configs/                  Training configs
│   ├── ladder8k/, ladder30k/   Context-ladder and anneal arms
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

**On the many `eval/run_*.py` scripts:** these are ~30 per-campaign drivers
accumulated over the study (e.g. `run_365m_8k_battery.py`,
`run_missing_1p2b_ruler_contexts.py`). They are kept because they document
exactly how each result was produced, and several encode non-obvious
batch-size / OOM workarounds. They are *not* a general API - treat them as
provenance records. The reusable entrypoints are `sparse_eval.py`,
`selector_eval.py`, and the per-benchmark `*_eval.py` files.

---

## 4. The evidence base

Numbers for the paper come from two compiled text digests, **not** from
re-reading the raw TSVs each time:

- **`analysis/PAPER_CONTEXT.txt`** - the 3B evidence base. Organised into
  SECTION 1-12 plus an errata list E1-E8 at the end.
  - SECTION 1: selector sweeps
  - SECTION 8: RULER needle-removed floor control
  - SECTION 9: sampling stability (n=12 vs n=24)
  - SECTION 10: clean serial efficiency (uncontended, 1 job/GPU)
  - SECTION 11: 365M paired seed stats
  - SECTION 12: measurement validity
- **`analysis/CROSS_SCALE_CONTEXT.txt`** - the 365M and 1.2B evidence base.

Derived analyses, each a standalone memo:

- **`COST_QUALITY_FRONTIER.md`** - the matched-budget cost/quality analysis.
  Its enabling fact: across all SECTION 10 rows, the across-arm throughput
  spread at matched `(eval_len, budget)` is **0.497%**. Therefore **budget
  determines speed, arm determines quality**, and a matched-budget comparison
  is automatically iso-throughput and iso-memory. This is what makes a
  Pareto/frontier framing legitimate without new runs.
- **`RULER_CORRECTION.md`** - see the warnings below.
- **`G2_RESULT.md`** - the 365M top-k U-curve result.

---

## 5. Known traps - read before touching numbers

These cost real time to find. Do not rediscover them.

**5.1 The digest floor-control bug (most important).**
Errata **E2 and E3 in `PAPER_CONTEXT.txt` are WRONG**. The `niah_*` rows in
SECTION 4 of the compiled digest are the **floor control** (needle removed),
not real measurements. Anyone reading them as real data concludes the
retrieval result is fabricated. It is not - it is real, and the digest
compiler simply pulled the wrong column.

> **Rule: verify every RULER and passkey number against the raw TSVs under
> `eval/results/`, never against the compiled digest.**

Blast radius was audited and is confined to SECTION 4, because floor controls
were only ever run for RULER (15 TSVs). Full proof in
`analysis/RULER_CORRECTION.md`.

**5.2 The figure script fails silently.**
`make_paper_figures.py` skips any panel whose input it cannot find and prints
a one-line "skipped" notice rather than raising. At one point **7 of 11 panels
were silently not rendering** and this went unnoticed. Always check the panel
count after a run.

**5.3 Genuine nulls.** `niah_multivalue` and `vt` are real nulls - flat/zero
across arms. Do not treat these as bugs to chase.

**5.4 Non-monotonicity at 30k.** RULER exact-match does *not* rise
monotonically as the budget loosens. The trend **reverses at 30k in all three
arms**. Describe the behaviour as "pronounced 30k degradation", never as a
monotone law.

**5.5 Cross-family measurement offsets.** Some 365M numbers come from
different measurement families (e.g. the G2 campaign vs the main track) and
carry a ~3% offset for the *same* arm. Do not mix families in a single
comparison; margins under ~5% will not survive it. Note also that Dense was
**never measured at 365M full attention** on the main track.

**5.6 Data-coverage gaps.** `moba_topk` is the only selector with the full
5-point budget ladder (64/31/16/8/4) and it exists **only at 8k**. At 16k and
30k, selectors have only full / 0.25 / 0.125. Corpus coverage is partial at
16k and 30k. Never aggregate win-counts across contexts.

---

## 6. Regenerating the figures

```bash
cd /mloscratch/homes/navasard/sparse/SparseAtt
export PYTHONPATH=/mloscratch/homes/navasard/pylibs/lib/python3.10/site-packages
python3 analysis/make_paper_figures.py
```

Writes 12 PNG/PDF pairs to `eval/results/SCALE3B_20260802/figures/`.
**Expect exactly 12 panels and zero "skipped" lines.** Anything less means an
input path is wrong (see trap 5.2).

| Panel | Content |
| --- | --- |
| fig1 | Robustness at 8k |
| fig2 | Context scaling |
| fig3 | Position decay |
| fig4 | Selector transfer |
| fig5 | Seed forest plot |
| fig6 / fig6b | RULER floor control / RULER by context |
| fig7 | Serial efficiency |
| fig8 | Sampling stability |
| fig9 | Passkey depth sweep |
| fig10 | 365M top-k U-curve (G2) |
| fig11 | Cost-quality frontier |

Notes:
- The pod's system `python3` has **no matplotlib**; the project's packages live
  in `/mloscratch/homes/navasard/pylibs`. Hence the `PYTHONPATH`.
- Figures are regenerable outputs and are **not tracked in git**.
- fig7 reads efficiency from **SECTION 10 of `analysis/PAPER_CONTEXT.txt`**,
  not from eval TSVs - deliberately, because an earlier contended measurement
  produced a retracted ~2.4x arm speedup. Override the file with the
  `PAPER_CONTEXT` env var if needed.
- Constants in fig9, fig10 and fig11 are hardcoded and have been verified
  cell-by-cell against source. If you edit them, re-verify.

---

## 7. Paper status

Drafting used a two-LLM loop: two agents each write a complete draft, then the
drafts are **swapped** for critique, returned to the original author for
revision, and swapped again for a final rating with no further revisions.

Current drafts (in the session `files/` dir, **not** the repo):
`DRAFT_gpt_v6.md` and `DRAFT_opus_v5.md`. Both incorporate the cost-quality
frontier and all verified corrections.

Final cross-ratings: **6/10 and 5/10**, both "borderline, lean reject" for
NeurIPS/ICLR. Zero fabricated numbers were found across ~120 re-derived cells.

**Assessment:** not trash, but not main-track. The binding limitation is
**n=1** on the novel schedule/mechanism claims, which the closed compute budget
makes unfixable. **Recommended venue: TMLR**, which evaluates correctness and
rigor rather than novelty and impact - the paper's extensive honesty artifacts
(retractions, floor controls, explicit nulls) are liabilities at NeurIPS and
assets at TMLR.

Framing requirements, both non-negotiable for honesty:
1. The large 30k wins (-44% to -61%) look huge only because the baseline is
   pathological (a train-8k Dense model at full attention on 30k). Label this
   "sparsification rescues out-of-span extrapolation", **not** a general
   efficiency win.
2. The speedup ceiling at 3B/8k is only **1.15x**, rising to 1.55x at 30k. The
   efficiency case is about *long context*, not a blanket speedup.

**Open items:**
- `DRAFT_opus_v5.md`'s bibliography has **not** been checked for fabricated
  citations. GPT v6's 14 references were checked and are legitimate. This is
  the one place the workflow could quietly manufacture something false.
- Method section: block size, layer coverage, optimizer, data mixture and
  tokenizer need to be recovered from `configs/` and written up.
- Related work needs finishing.

---

## 8. Working notes for agents

- **Drafts must be written to a file**, not returned in chat. Agents silently
  drop numbers when asked to emit "deltas" or long chat output. Ask for a
  complete self-contained document appended to a path.
- **Git operations must run on the pod** via `kubectl exec`. The local
  Windows/WSL working directory is not a git repository.
- **The pod has no GitHub credentials.** Its credential helper is a stale
  VS Code shim pointing at a deleted `/tmp` file, so `git push` fails with
  "could not read Username". Commits are made locally and pushed by the user.
- **Heredocs containing f-strings break over `kubectl exec`.** Write the file
  locally and `kubectl cp` it across.
- When parsing SECTION 10, the header row contains the literal string
  `tokens_per_second`; skip it or `float()` will raise.
- Do not `grep -r` from the repo root: `eval/results/` is 354G and the search
  will hang. Use `git grep`, which respects the index.
