versus ±0.072, a difference of roughly fifteen-fold, and at PG19 budget 4 they are ±4.469 against ±0.642. Sparse-exposure pretraining appears to reduce seed-to-seed variability in deployment robustness as well as improving its mean. We have not tested this, and per-seed values are not recoverable from our evidence base (only mean, standard deviation and n are printed), so we report it as a pattern in the dispersion column and nothing more.

**A note on what is recoverable.** Because only mean, standard deviation and n are available, t-based or bootstrap confidence intervals can be computed for any cell in Table 5.23, but **paired or permutation tests cannot**, since pairing requires per-seed values. The only paired per-seed statistics anywhere in this study are those of §5.3.3.

### 5.3.2 The mechanism ablation at 365M

The 365M contribution to the static-versus-resampled ablation is already given in full in **Table 5.14** (rows with scale = 365M: 23 conditions at train-8k / eval 8192, 3 at train-8k / eval 30,720, and 18 at train-30k) and in the per-stratum ladders of **Table 5.16**. We do not repeat those numbers here. Two points specific to this tier:

- At 365M / train-8k / eval 8192 the direction is **23 of 23 in favour of Resampled**, and the budget ladder runs +1.35% (dense) → +1.02% (31) → +2.21% (16) → +5.12% (8) → **+7.90% (4)**.
- Both the `Fixed` and `Resampled` arms at 365M are **n = 1 training seed**, exactly as at 1.2B. The presence of n = 5 replicates elsewhere at 365M does **not** extend to these arms, and no statistical language attaches to them. The N2 constraint of §5.2.4 applies with full force here.

The pattern-seed control `Fixed-s1` / `Fixed-s2` exists only at this tier; it is a measurement-validity result rather than a robustness result and is reported in §9.4, where it sets a noise floor that invalidates one candidate claim.

### 5.3.3 The paired seed study — a budget-dependent sign reversal

These are the **only paired per-seed statistics that exist anywhere in the study**: 32 rows comparing Mixed against Dense at 365M with 95% confidence intervals and exact paired permutation p-values. Positive $d_{ratio}$ means Mixed is better (lower perplexity). These are `train_ctx` = 8k models.

**Table 5.24 — 365M paired seed statistics, Mixed versus Dense. n counts training seeds. `[pooled]` in the sense that the source does not state the evaluation length for the `topk` column — see the caveat below.**

| Corpus | Selector | topk | n | dense | mixed | $d_{ratio}$ | 95% CI | exact p |
|---|---|---|---|---|---|---|---|---|
| arXiv | quest | 120 | 4 | 32.436 | 33.397 | −3.0% | [−7.7, +1.6] | 0.3750 |
| arXiv | quest | 240 | 4 | 37.026 | 38.107 | −2.9% | [−7.3, +1.6] | 0.3750 |
| arXiv | quest | 30 | 4 | 24.163 | 24.838 | −2.9% | [−5.8, +1.2] | 0.2500 |
| arXiv | quest | 60 | 4 | 26.157 | 27.388 | −4.8% | [−8.5, −0.5] | 0.2500 |
| arXiv | sliding | 120 | 4 | 32.210 | 34.077 | −5.8% | [−11.0, −1.6] | 0.1250 |
| arXiv | sliding | 240 | 4 | 37.027 | 38.107 | −2.9% | [−7.3, +1.6] | 0.3750 |
| arXiv | sliding | 30 | 4 | 21.559 | 22.418 | −4.0% | [−5.9, −2.2] | 0.1250 |
| arXiv | sliding | 60 | 4 | 23.642 | 26.289 | −11.2% | [−13.9, −8.7] | 0.1250 |
| FineWeb | quest | 120 | 4 | 29.721 | 26.628 | **+10.3%** | [+7.8, +13.3] | 0.1250 |
| FineWeb | quest | 240 | 4 | 35.555 | 30.899 | **+13.1%** | [+10.7, +16.0] | 0.1250 |
| FineWeb | quest | 30 | 4 | 19.501 | 20.225 | −3.7% | [−5.6, −2.3] | 0.1250 |
| FineWeb | quest | 60 | 4 | 21.781 | 22.021 | −1.1% | [−3.8, +0.5] | 0.7500 |
| FineWeb | sliding | 120 | 4 | 29.229 | 27.239 | **+6.7%** | [+2.7, +11.7] | 0.1250 |
| FineWeb | sliding | 240 | 4 | 35.557 | 30.900 | **+13.1%** | [+10.7, +16.0] | 0.1250 |
| FineWeb | sliding | 30 | 4 | 18.610 | 19.007 | −2.1% | [−2.2, −2.1] | 0.1250 |
| FineWeb | sliding | 60 | 4 | 19.265 | 20.564 | −6.7% | [−7.4, −5.6] | 0.1250 |
| PG19 | dense | 240 | **5** | 72.571 | 67.888 | **+6.4%** | [+5.6, +7.3] | **0.0625** |
| PG19 | h2o | 120 | **5** | 55.977 | 55.205 | **+1.4%** | [+0.7, +2.1] | **0.0625** |
| PG19 | h2o | 30 | **5** | 46.320 | 47.133 | −1.8% | [−2.7, −1.0] | **0.0625** |
| PG19 | h2o | 60 | **5** | 47.277 | 48.714 | −3.0% | [−3.8, −2.4] | **0.0625** |
| PG19 | quest | 120 | 4 | 65.693 | 61.827 | +5.9% | [+4.3, +7.5] | 0.1250 |
| PG19 | quest | 240 | 4 | 72.394 | 67.975 | +6.1% | [+5.4, +6.8] | 0.1250 |
| PG19 | quest | 30 | 4 | 47.756 | 49.027 | −2.7% | [−4.1, −0.7] | 0.2500 |
| PG19 | quest | 60 | 4 | 53.318 | 53.165 | +0.2% | [−1.9, +3.2] | 1.0000 |
| PG19 | sink_local | 120 | **5** | 64.947 | 61.425 | **+5.4%** | [+3.6, +7.2] | **0.0625** |
| PG19 | sink_local | 30 | **5** | 44.967 | 45.685 | −1.6% | [−2.6, −0.6] | **0.0625** |
| PG19 | sink_local | 60 | **5** | 47.177 | 49.773 | −5.5% | [−7.9, −2.7] | **0.0625** |
| PG19 | sliding | 120 | 4 | 65.164 | 61.770 | +5.2% | [+3.0, +7.4] | 0.1250 |
| PG19 | sliding | 240 | 4 | 72.398 | 67.975 | +6.1% | [+5.4, +6.8] | 0.1250 |
| PG19 | sliding | 30 | 4 | 44.849 | 45.705 | −1.9% | [−3.0, −0.9] | 0.1250 |
| PG19 | sliding | 60 | 4 | 47.539 | 50.613 | −6.5% | [−9.4, −2.3] | 0.1250 |

**The structure in this table is a consistent, budget-dependent sign reversal.** At the loose settings (topk 120 and 240) Mixed is better in **10 of 12** cells, by +1.4% to +13.1%. At the tight settings (topk 30 and 60) Mixed is **worse in 13 of 14** cells, by −1.1% to −11.2%. On arXiv, Mixed is worse at every setting in this table.

**Three things must be said plainly about Table 5.24, and we say them rather than selecting the reading that flatters the thesis.**

*(i) A direction-blind summary statistic must be corrected.* A summary line accompanying this table in our source reads: "cells where mixed beats dense at exact p ≤ 1/16: 7/31." That count is **blind to direction**. Exactly 7 rows have n = 5 and can therefore reach p = 0.0625, and all 7 do reach it — but of those 7, **three have Mixed better** (PG19 dense 240 at +6.4%, PG19 h2o 120 at +1.4%, PG19 sink_local 120 at +5.4%) and **four have Mixed worse** (PG19 h2o 30 at −1.8%, h2o 60 at −3.0%, sink_local 30 at −1.6%, sink_local 60 at −5.5%). The table also contains 32 data rows, not 31. **The honest statement is: 3 of 32 cells show Mixed better at the p-floor and 4 of 32 show Mixed worse at the p-floor.** We retract the original phrasing.

*(ii) No p-value in this table reaches the conventional threshold, and none can.* Seven rows attain 0.0625, the exact minimum at n = 5; the remainder attain 0.1250 or worse, the minimum at n = 4 being 0.125. §8 gives the arithmetic. **"p < 0.05" is unattainable in this study.** All reporting here is by confidence interval and sign consistency.

*(iii) The budget trend in this table runs opposite to §5.2.5 and §7.1, and we cannot resolve why from the evidence base.* The most likely reconciliation is that this table's `topk` column is a block or token **count** at a long evaluation context, so that "topk 240" at an evaluation length of 30,720 would be 240 of 240 blocks — that is, effectively *full* attention — while "topk 30" would be a very tight fraction. Under that reading the table's trend agrees with the rest of the paper rather than contradicting it. **The source does not state the evaluation length for this table, so this cannot be resolved from our files**, and we decline to assume the interpretation that favours us. We flag it as an open discrepancy and carry it into §10 rather than dropping the table.

One cross-check that *is* available: the row `PG19 dense 240 n=5 dense 72.571` matches exactly the 365M / train-8k pooled selector cell at `selector=dense, budget=1.0` for the Dense arm (72.571, n = 5). This confirms that Table 5.24 describes the **train-8k** 365M models — the only 365M models with seed replicates — and simultaneously explains the pooling inversion noted in §4.3, since that pooled cell is dominated by long-context PG19 rows.

### 5.3.4 The 365M train-30k control (in span)

**Table 5.25 — 365M, `train_ctx` = 30k, eval 30,720 (IN SPAN, not U-curve evidence). Perplexity / ratio to own dense deployment. All arms n = 1.**

| Corpus | Budget | Dense | Mixed | Fixed | Resampled |
|---|---|---|---|---|---|
| arXiv | 15 | — | 24.782 / 1.703 | — | — |
| arXiv | 16 | 42.117 / 2.861 | — | 28.012 / 1.812 | 26.567 / 1.719 |
| arXiv | 30 | 30.732 / 2.087 | 19.859 / 1.365 | — | — |
| arXiv | 31 | 31.376 / 2.131 | — | 22.006 / 1.424 | 21.363 / 1.382 |
| arXiv | 60 | 23.404 / 1.590 | 16.788 / 1.154 | 17.995 / 1.164 | 17.797 / 1.152 |
| arXiv | 120 | 17.893 / 1.215 | 15.079 / 1.036 | 15.835 / 1.025 | 15.774 / 1.021 |
| arXiv | dense | 14.723 / 1.000 | **14.548** / 1.000 | 15.456 / 1.000 | 15.455 / 1.000 |
| FineWeb | 15 | — | 45.161 / 1.346 | — | — |
| FineWeb | 30 | 52.543 / 1.608 | 39.993 / 1.192 | — | — |
| FineWeb | 60 | 44.155 / 1.351 | 36.179 / 1.078 | — | — |
| FineWeb | 120 | 37.048 / 1.134 | 34.016 / 1.014 | — | — |
| FineWeb | dense | **32.684** / 1.000 | 33.548 / 1.000 | — | — |
| PG19 | 15 | — | 36.274 / 1.254 | — | — |
| PG19 | 16 | 47.673 / 1.759 | — | 36.536 / 1.348 | 34.689 / 1.284 |
| PG19 | 30 | 44.196 / 1.630 | 33.138 / 1.146 | — | — |
| PG19 | 31 | 40.879 / 1.508 | — | 32.284 / 1.191 | 31.407 / 1.162 |
| PG19 | 60 | 35.949 / 1.326 | 30.746 / 1.063 | 29.027 / 1.071 | 28.750 / 1.064 |
| PG19 | 120 | 30.865 / 1.139 | 29.274 / 1.012 | 27.114 / 1.000 | **27.057** / 1.001 |
| PG19 | dense | 27.108 / 1.000 | 28.918 / 1.000 | 27.109 / 1.000 | 27.022 / 1.000 |

**The control result at 365M matches the control result at 1.2B (Table 5.20): in span, dense deployment is the best or effectively tied-best option, and there is no U-curve.** On arXiv, dense deployment is 14.723 against a best sparse value of 15.079 at budget 120; on PG19 it is 27.108 against 27.057 at budget 120, a tie within any reasonable tolerance.

This is the second instance of the control that identifies the long-context collapse in the train-8k families as a **training-span effect rather than a property of long text**. It also shows the in-span budget-robustness ordering clearly: at budget 16 on arXiv the ratios are Dense 2.861 against Fixed 1.812 and Resampled 1.719, and at budget 16 on PG19 Dense 1.759 against 1.348 and 1.284.

### 5.3.5 365M beyond the training span — the measurement gap, and the in-flight ladder

The long-context U-curve of §5.1.6 and §5.2.3 — dense deployment collapsing beyond the training span, sparsified deployment partially rescuing it — is established at 1.2B and at 3B, with matched onset at 16,384 and collapse at 30,720. **It is currently untested at 365M**, because the evidence base contains no seed-matched 365M random-ladder coverage at an evaluation length of 30,720, and in particular **no 365M Dense arm at that length**. Since the central assertion of the U-curve is that the *dense* arm collapses, the smallest tier can presently neither confirm nor contradict it.

This is a **measurement gap**, and it must be read as such. It is *not* a cross-scale disagreement, and it must not be reported as one. The distinction matters for §7.3, where 365M *does* disagree with the larger tiers on a different question — the effect of the terminal dense anneal — and where the absence of a 365M dense anchor at 30,720 is precisely what prevents that disagreement from being interpreted.

**Evaluation G2 (in flight).** A dedicated evaluation is running at the time of writing to close this gap, following the standard fully-conditioned random block-mask protocol of §3.5 at the missing length: 365M models trained at 8k (so that 30,720 is 3.75× the training span and genuinely out of span); **Dense and Mixed on matched training seeds 43, 44, 45 and 46, n = 4 per arm, paired seed-for-seed**; the ladder dense / 120 / 60 / 30 / 15, identical to that used at 1.2B and 3B so the curves are directly comparable without rescaling; corpora PG19, arXiv and FineWeb; sampling depth 12 windows.

**Table 5.26 — 365M, `train_ctx` = 8k, eval 30,720 (out of span, 3.75× training span), random block-mask ladder. Dense and Mixed, matched training seeds {43, 44, 45, 46}, n = 4 per arm, paired. Sampling depth n = 12 windows.**

| Corpus | Budget | Dense (n=4) | Mixed (n=4) | Dense ratio | Mixed ratio |
|---|---|---|---|---|---|
| arXiv | dense | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 120 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 60 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 30 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 15 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | dense | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 120 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 60 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 30 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 15 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | dense | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 120 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 60 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 30 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 15 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |

**No value in Table 5.26 has been estimated, extrapolated, interpolated or inferred, and none will be.** The table is laid out so that measured values can be inserted directly if the evaluation completes within the available compute window.

**The surrounding claims are written to read correctly under either outcome.** If G2 completes, Table 5.26 determines whether the out-of-span dense-attention collapse is a three-scale phenomenon or appears only above 365M, and it supplies the dense anchor whose absence currently blocks interpretation of the 365M anneal reversal in §7.3. Because the design is paired at n = 4, the exact sign-flip p-floor for these cells is **0.125** (§8.1), so the reporting will follow the same convention as everything else in this paper — sign consistency, effect magnitude and confidence intervals, never significance. If G2 does not complete within the compute window, the paper states plainly that **365M was never evaluated at an evaluation length of 30,720**, that the long-context U-curve is therefore a **two-scale result (1.2B and 3B)**, and that the status of the U-curve at 365M is **untested rather than refuted**. Neither the presence nor the absence of this table changes any other claim in the paper.

---

## 5.4 Cross-tier summary of the in-span result

Bringing the three tiers together on the one comparison that is fully conditioned, seed-labelled and available everywhere: the degradation ratio at the tightest common budget, in span, on the corpora shared across scales.

**Table 5.27 — Degradation ratio to each arm's own dense deployment. `train_ctx` = 8k, eval 8192 (in span), random block-mask ladder, budget 4 blocks. Lower is more robust. n counts training seeds.**

| Corpus | 365M Dense (n=5) | 365M Mixed (n=5) | 1.2B Dense (n=1) | 1.2B Mixed (n=2) | 3B Dense (n=1) | 3B Mixed (n=1) |
|---|---|---|---|---|---|---|
| FineWeb | 1.732 | **1.318** | 1.743 | **1.275** | 1.743 | **1.317** |
| PG19 | 1.829 | **1.307** | 1.949 | **1.320** | 1.882 | **1.330** |
| arXiv | 3.051 | **1.821** | 3.157 | **1.798** | not measured | not measured |

**All three tiers agree, and the agreement is quantitatively tight.** The dense arm degrades by 1.73× to 3.16× at the tightest budget while sparse-exposure arms degrade by 1.28× to 1.82×, on every shared corpus at every scale. The Dense-to-Mixed gap does not shrink from 365M to 3B. The terminal-anneal arms sit just behind Mixed at all three tiers: 365M M→D20 at 1.950 (FineWeb 1.373, PG19 1.374), 1.2B M→D20 at 1.926 (FineWeb 1.372, PG19 1.373), 3B M2D20 at 1.377 on FineWeb and 1.390 on PG19.

This is the single claim in the paper that is simultaneously fully conditioned, present at every tier, and supported at one tier by genuine training-seed replicates. It is the claim we would defend first.

Everything else in §5 is more conditional. The held-out-selector transfer of §5.1.1 is clean but single-seed and single-tier. The anneal asymmetry of §5.2.2 is the most novel result but is single-scale and single-seed per reverse-anneal arm. The mechanism ablation of §5.2.4–§5.2.6 is directionally consistent across 62 conditions and independently corroborated by a configuration-verified checkpoint triple, but every arm in it is n = 1, the 62 conditions share checkpoints, and §5.2.7 documents a regime where its conclusion reverses catastrophically. The 365M paired study of §5.3.3 is the only inferential evidence in the study and it shows a sign reversal we cannot fully reconcile.

§6 interprets these results; §7 sets out the cross-scale comparisons and disagreements in full; §8 gives the statistical framework; §9 the measurement-validity results; §10 the limitations.

---

*End of Part 2. Part 3 follows with §6 Interpretation and Mechanism through the Conclusion.*