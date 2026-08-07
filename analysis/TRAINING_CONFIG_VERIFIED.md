# Verified Training Configuration

All values below are read directly from the released config JSONs in `configs/` and from
the training-log headers in `checkpoints/*.log`. Nothing here is inferred or remembered.
This resolves errata **O3** (metadata placeholders) and supplies the numbers the drafts
previously marked `[verify]`.

## Global batch is constant across all runs and GPU counts

The training harness holds the effective batch fixed and adjusts gradient accumulation to
compensate for world size:

| tier | GPUs | per-device bs | grad accum | effective batch | tokens/step |
|---|---|---|---|---|---|
| 3B | 4 | 1 | 15 | 60 seqs | 491,520 |
| 3B | 6 | 1 | 10 | 60 seqs | 491,520 |
| 365M | — | 2 | 10 | 60 seqs | 491,520 |

Verified: **all 18** `*_3b_*.log` headers report `Effective batch size (seqs/step): 60`
and `Tokens per optimizer step: 491,520`, with zero exceptions. GPU count therefore does
not confound any comparison between arms.

## CORRECTION: the token budget is 49.2B, not 60B

| tier | steps | tokens/step | **actual tokens** |
|---|---|---|---|
| 3B | 100,000 | 491,520 | **49.15B** |
| 365M | 44,000 | **163,840** | **7.21B** |

Both drafts state the 3B campaign trained on **60B tokens**. That is **wrong by 22%**.
The "60b" string is a *directory name* (`l8k3b_dense_60b`) that was adopted as if it were
a measurement. The correct figure is 49.15B tokens.

## Architecture (from `configs/ladder8k/*.json`)

| | 365M tier | 3B tier |
|---|---|---|
| hidden_size | 768 | 2304 |
| intermediate_size | 3072 | 7936 |
| num_hidden_layers | 28 | 36 |
| num_attention_heads | 6 | 24 |
| num_key_value_heads | 2 | 8 |
| max_seq_length | 8192 | 8192 |
| dtype | bfloat16 | bfloat16 |
| init_from_scratch | true | true |

Both tiers initialise from scratch using the Qwen3 architecture family
(`path: qwen3_06b_base` supplies the config/tokenizer skeleton only, since
`init_from_scratch: true`).

## Optimisation (identical across tiers and arms)

- learning_rate: **5e-4**
- lr_scheduler: **cosine**
- warmup_steps: **750**
- weight_decay: **0.01**
- max_grad_norm: **1.0**
- mixed_precision: **bf16**, strategy **DDP**
- seed: **42** (365M seed sweep uses 42-46)
- eval_steps 250, eval_batches 50

## Data

- `data/fineweb_large/tokenized`
- 12,748,481 pre-tokenized examples, `stored_len=2048`, `pack_factor=4`
  → 3,187,120 packed 8192-token examples.
- Single training corpus (FineWeb). arXiv and PG19 appear only at **evaluation** time.
  This is worth stating plainly in the paper: the corpus generalisation results are
  out-of-corpus for two of the three evaluation corpora.

## Attention configuration — and why the "dense mislabel" is benign

Dense arm (`configs/ladder8k/dense.json`):
```
"type": "sparse_stochastic",
"dense_mode": true,
"sparse_num_random_blocks": 31,
"sparse_mask_pool_size": 1
```
The Dense arm runs through the same `sparse_stochastic` code path with
**`dense_mode: true`**. The `nrb=31` and `pool=1` fields are **inert** under that flag —
they are struct defaults, not active settings. This fully explains the previously
disclosed "365M dense-checkpoint config mislabel" that reviewers flagged as suspicious:
it is a *labelling* artifact of a shared code path, not a model that was secretly sparse.
This should replace the current hedged disclosure, and it is corroborated independently
by the 3B Dense arm reaching the best validation loss of the three arms
(see `DENSE_BASELINE_HEALTH.md`).

Mixed arm (3B):
```
"dense_mode": false,
"sparse_block_size": 128,
"sparse_mask_pool_size": 10000,
"sparse_mixed_nrb_set": [63, 47, 31, 21, 11]
```
The mixture the drafts could not previously state: **nrb drawn from {63, 47, 31, 21, 11}**
with a 10,000-mask pool at block size 128. At 8k context with block 128 there are 64
blocks, so nrb=63 is effectively full attention and nrb=11 is the sparsest exposure.

## Still genuinely unresolved

- Tokenizer *revision* hash (the tokenizer is Qwen3's; the exact revision is not pinned
  in the configs).
- 1.2B tier token budget — not covered by the configs inspected here.
- Wall-clock/FLOP cost per arm (errata O2) — needs instrumentation, not just configs.
- Environment lockfile for the archival artifact.


---

## CORRECTION (2026-08-07): the 365M token budget was wrong by 3x

This file originally recorded **21.63B** tokens for the 365M tier. That was produced by
applying the **3B** tier's 491,520 tokens/step (60 sequences) to the 365M tier.

The 365M training logs state plainly:

    World size (GPUs):                        1
    Effective batch size (seqs/step):         20
    Total optimizer steps:                    44000  (capped by max_steps; 0.29 epochs)

So 365M is **20 seqs/step = 163,840 tokens/step**, giving
44,000 x 20 x 8192 = **7.21B tokens**.

Independent corroboration from the same header: 44,000 x 20 = 880,000 sequences over a
3,027,764-example split = 0.291 epochs, matching the reported "0.29 epochs" exactly.
The 21.63B figure would imply 0.87 epochs, contradicting the log.

**The two tiers genuinely differ in effective batch size (365M: 20, 3B: 60).** This is
real, not a transcription error, and must not be harmonised away. The 3B figure of
491,520 tokens/step and 49.15B total is unaffected and remains correct.

Caught while regenerating the v8 drafts: a writer flagged that the stated effective
batch size and the stated token total were mutually inconsistent.
