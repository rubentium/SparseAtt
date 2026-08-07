## 5.2.4 Position-binned perplexity — where the failure lives

Aggregate perplexity hides *where* in the context a model fails. Binning by token position at 3B shows the failure is concentrated in the far tail. The starkest cell is FineWeb at eval 30,720, position bin 8 (the most distant bin), under dense deployment: **Dense 244.458 against M2D20 451.265.** The terminal-anneal arm is not merely less robust than Mixed there; it is substantially worse than the model that never trained sparse at all. This is n = 1 and is reported as an observation; §5.3 shows the same pattern at 1.2B, and §6 treats the mechanism as a hypothesis, not a finding.

**Validity check.** §12 of the 3B evidence base reconciles the position-binned tables against the aggregate perplexities computed independently; the bins integrate to the aggregates, so the far-tail effect is a property of the data and not of the binning code.

## 5.2.5 LongBench and downstream (`[pooled]`)

On LongBench and on MMLU/ARC, **we find no downstream cost to sparse-exposure pretraining that we are willing to call a difference.** The arms sit within the range we would attribute to single-seed variation, and at 3B we have no seed replicates with which to bound that range. The LongBench aggregates in our evidence base are **`[pooled]` under caveat P3** across subtasks and deployment settings, and pooled aggregates can invert conditioned orderings; we therefore make no downstream claim in either direction — not an advantage, and equally not a demonstrated absence of harm.

## 5.2.6 Efficiency — arm-independent facts only

**All three arms share architecture, kernels and deployment code and differ only in weights. An arm-specific throughput difference is impossible by construction, and we make none.**

A serial re-measurement confirms this: at 8k dense deployment, **47794 / 47889 / 47919 tok/s** for Dense / Mixed / M2D20 — a **0.26% spread**, with a maximum spread of 0.29% across all measured cells.

**Retraction.** An earlier reading of ~2.4× between arms was a GPU-contention artefact and is discarded. The internal tell is decisive: the 30k rows of that same contended table happened to run uncontended, and there the arms agree to within 1.6%. A real weight-dependent speed difference could not vanish at one context length. The figure-generation code's efficiency panel has been repointed at the serial re-measurement and now carries an assertion that the arm spread stays below 1%; the serial numbers above are the evidence.

**Density-dependent speedups are real and arm-independent**: +15.3% at 8k (47794 → 55093 tok/s), +29.7% at 16k (42461 → 55072), +55.5% at 30k (34897 → 54274).

**Peak memory rises under block-sparse deployment at 30k**: 15.5 GB dense against 19.8–20.1 GB sparse, because the mask is materialised. This cuts against the naive efficiency story and we report it plainly: in this implementation, sparsity buys throughput and costs memory.

## 5.2.7 Sampling stability

Doubling the evaluation window count from 12 to 24 shifts results by **−1.6% to +2.4%**, and **arm ordering is preserved in all 15 configurations tested**. We therefore do not interpret any 3B 30k PG19 difference below roughly 2.4%.

## 5.2.8 Why the mechanism ablation is absent at 3B

The 3B `Resampled` checkpoint halted at **step 19,250 against 100,000** for 3B Dense and Mixed — a compute mismatch of roughly 5×. Any comparison would confound mechanism with training budget. **The static-versus-resampled ablation is therefore unverified at 3B and lives only at 1.2B and 365M** (§5.3).
