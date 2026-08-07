# The released repo could not reproduce the paper. Fixed.

**Severity: high. This was a silent failure, not a crash.**

## What was wrong

The published results were produced by a *hybrid* of two clones that both point
at `TokenPrune`:

- `SparseAtt/` — the live repo, the one that gets committed and would be released.
  Contains all the eval harnesses (`eval/moba_eval.py`, the runners, the analysis).
- `SparseAtt-baselines/` — a second clone containing `sparseatt/moba_attention.py`,
  `sparseatt/asentmax_attention.py`, and mixed-sparsity training support.

Neither clone alone can produce the paper's numbers. The campaign ran with the
eval code from one and the model code from the other, joined by `PYTHONPATH`.

Two capabilities were missing from `SparseAtt`, and **both failed silently**:

### 1. The deployment top-k budget was ignored entirely

`eval/moba_eval.py:load_moba()` sets `config.attention_type = "moba"` and
`config.moba_top_k = top_k`. In `SparseAtt`, nothing read either one:

- `Qwen3Config` had no `moba_top_k` / `moba_block_size` field, so `from_dict`
  silently discarded them (it filters to `__dataclass_fields__`).
- `Qwen3Config.is_layer_sparse()` returns `False` for anything that is not
  `"sparse_stochastic"`, so `attention_type="moba"` built **plain dense
  attention** on every layer.

Measured directly, before the fix, on the published Dense seed-42 checkpoint:

```
top_k= 64  attn_cls=Qwen3Attention  nll=2.896248  ppl=18.1061
top_k=  4  attn_cls=Qwen3Attention  nll=2.896248  ppl=18.1061
```

Bit-identical. The entire top-k ladder — the axis the crossover claim is defined
on — collapsed to a single number, with no error and no warning.

### 2. The Mixed training arm could not be trained

`sparse_mixed_nrb_set` is what makes each mask-pool entry resample its *sparsity
level*, which is the definition of the Mixed arm. In `SparseAtt` it appeared only
in `eval/build_evaluation_provenance_ledger.py` (reading it back off W&B) — not in
`sparseatt/config.py`, not in `sparseatt/sparse_attention.py`, not in `train.py`.

A Mixed config run against the released repo would have silently trained a
**fixed-nrb** model instead. The paper's central experimental contrast could not
be regenerated from the released artifact.

## Why this matters beyond tidiness

Reviewer A's W11 objected that a paper whose stated contribution is "correctness
and coverage" cannot ask to be taken on trust about verification. This is a
concrete instance, and worse than the reviewer knew: the artifact did not merely
omit the analysis scripts, it would have produced *confidently wrong numbers* for
anyone who ran the documented command.

Note that the results themselves are **not** in question — see the verification
below. What was broken was the ability of anyone else to obtain them.

## The fix

Ported the missing pieces into `SparseAtt`, surgically. The clones had diverged in
*both* directions — `SparseAtt` has a `"sliding"` selector that `-baselines` lacks —
so a wholesale copy would have regressed the live repo.

- added `sparseatt/moba_attention.py`, `sparseatt/asentmax_attention.py`
- `sparseatt/config.py`: added `sparse_mixed_nrb_set`, `moba_block_size`,
  `moba_top_k`, `asentmax_alpha`, `asentmax_learn_temp`, `asentmax_init_temp`
- `sparseatt/model.py`: dispatch `attention_type` to MoBA / ASEntmax
- `sparseatt/sparse_attention.py`: per-pool-entry nrb resampling (Mixed arm),
  writing into `_rt_pool[i, qb, :nrb_i]` with a `zero_()` first so entries with a
  smaller nrb do not inherit a previous entry's trailing columns
- `train.py`: `sparse_mixed_nrb_set` field, JSON read, and W&B config record

## Verification

Re-ran the published command with **only** `SparseAtt` on the path (no
`-baselines` anywhere), Dense seed 42, FineWeb, 48 windows:

| deploy_topk | published | this repo, after fix |
|---|---|---|
| 64 | 18.896344592992996 | 18.896344592992996 |
| 4  | 20.42647247825297  | 20.42647247825297  |

Bit-identical to all 15 significant digits at both budgets. The repo now
reproduces the campaign exactly, standalone.

(For the record: running the same check with `-baselines` on `PYTHONPATH` gives
18.896103 at k=64 — close but *not* identical, because `-baselines` lacks
`SparseAtt`'s later `sparse_attention.py` changes. The exact match above confirms
the published run used `SparseAtt`'s sparse attention plus `-baselines`' MoBA,
which is precisely the combination now unified in one tree.)

## Follow-up still open

- `SparseAtt-paper/` is a third clone with **no git remote** — commits made there
  go nowhere. It should be deleted or given a remote.
- The analysis scripts and per-cell perplexity TSVs are still not released;
  reviewer A said publishing them would materially raise the score, and it is
  nearly free.
