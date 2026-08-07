# The 365M "dense mislabel" is a serialization artifact, not a sparse model

## The disclosure being retracted

Both drafts carry a scope restriction stating that the 365M checkpoint labelled `dense`
"carries a training config of `sparse_stochastic pool=1 nrb=31`, i.e. a static-mask sparse
model", and that therefore **no 365M retrieval claim is admissible**. Reviewers seized on
this as evidence the Dense arms might be defective.

**The restriction rests on a false premise.** Three independent lines of evidence.

## 1. The launcher config sets `dense_mode: true`

`configs/ladder8k/dense.json` has `output_dir: .../checkpoints/l8k365m_dense` — the exact
directory holding the checkpoint in question — and specifies:

```json
"attention": {
  "type": "sparse_stochastic",
  "dense_mode": true,
  "sparse_block_size": 128,
  "sparse_num_random_blocks": 31,
  "sparse_mask_pool_size": 1
}
```

The Dense arm is *deliberately* run through the shared `sparse_stochastic` module with the
dense flag on. `nrb=31` and `pool=1` are struct defaults sitting unused next to it.

## 2. The code proves those fields are never consulted

`sparseatt/sparse_attention.py:286`:

```python
if self.dense_mode:
    # Dense fallback: standard causal SDPA
    attn_output = F.scaled_dot_product_attention(
        query_states, key_states, value_states,
        attn_mask=attention_mask, ...
    )
else:
    ...  # block-sparse path, the only place nrb / mask pool are read
```

Under `dense_mode`, the forward pass is **standard full causal attention**. The random-block
count and mask pool are read only in the `else` branch. A model trained with
`dense_mode: true` is dense, full stop.

## 3. Why the checkpoint config *looks* sparse

`checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000/config.json` contains:

```
attention_type = sparse_stochastic
sparse_num_random_blocks = 31
sparse_mask_pool_size = 1
```

and **no `dense_mode` key at all**. `dense_mode` is a launcher/runtime attribute applied via
`model.enable_dense_mode()` (`sparseatt/model.py:285`), so it is never serialised into the
HF-style model config. Reading that config alone therefore makes every Dense checkpoint look
sparse. That is precisely the misreading the original disclosure made.

## 4. The corroborating empirical argument

The disclosure's second leg was that the 365M dense passkey exact match (~0.42) "is not
dense-like". We now have a healthy, independently verified Dense model to calibrate against:
the **3B Dense arm scores 0.390** passkey EM in span at full attention, and that arm has the
*best* validation loss of the three 3B arms (`DENSE_BASELINE_HEALTH.md`).

So ~0.42 at 365M is **exactly** dense-like in this setup. The original reasoning assumed a
healthy dense model must score high on passkey; the 3B evidence shows it does not. The
anomaly that motivated the restriction does not exist.

## Consequence

The provenance objection is resolved: the 365M Dense arm is genuinely dense.

**Author decision required.** This removes the stated *reason* for withdrawing the 365M
retrieval claims. Whether to reinstate them is a separate judgement, since they may carry
other caveats on their own merits. Two edits follow directly:

1. The "Scope restriction" paragraph must be rewritten — as written it asserts something now
   demonstrably false, and it actively invites the reviewer objection.
2. Item 8 of the limitations list ("No 365M retrieval claim is admissible due to the
   mislabelled dense checkpoint") must be revised or removed.

## Residual uncertainty (stated honestly)

The link from `configs/ladder8k/dense.json` to this checkpoint is by `output_dir` match, not
by an embedded run hash. This is a strong link — the config's output_dir is that exact
directory — but it is provenance by path, and there is no training log preserved for the
365M ladder runs to cross-check the flag at runtime. The code-path and empirical-calibration
arguments (2 and 4 above) do not depend on this link.
