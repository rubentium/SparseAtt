## 7 Limitations and threats to validity

**Seed poverty is the study's defining constraint.** The 3B tier is n = 1 training seed, and nearly every 1.2B arm is n = 1 (Mixed is n = 2). Only 365M carries genuine training replicates (n = 4–5). Our inferential procedure is the exact paired sign-flip test, whose two-sided floor is $2^{-(n-1)}$ — 0.0625 at n = 5, 0.125 at n = 4, undefined at n = 1. **"p < 0.05" is arithmetically unattainable anywhere in this study**, for any effect of any size. Every 3B and 1.2B statement is descriptive.

**The mechanism ablation rests on a single checkpoint pair.** Its 62 matched conditions are 62 *evaluation* conditions, not 62 experiments; a single unlucky initialisation of either `Fixed` or `Resampled` could produce the entire pattern, including its monotone budget trend. Relative to how interesting the claim is, this is the study's most load-bearing weakness. What would settle it is unremarkable — a second training seed for each of `Fixed` and `Resampled` at 1.2B, ideally a third. **We did not run it.**

**The mechanism is unverified at 3B.** The 3B `Resampled` checkpoint halted at step 19,250 against 100,000, a ~5× compute mismatch that would confound mechanism with training budget. The ablation exists only at 1.2B and 365M.

**Availability gaps.** Several comparisons cannot be made with the checkpoints that exist, not merely were not made; the availability matrix enumerates them. Where an arm × scale × train-context cell is empty we say "not measured" and draw no inference from absence.

**365M at 30,720.** Every 30,720 row in the pre-existing evidence base is 1.2B, so 365M has no coverage at that length and, critically, no Dense anchor there. Any statement that the long-context U-curve "does not hold at 365M" is therefore **untested at that length, not refuted**. A dedicated paired evaluation was launched to close this gap; its cells are marked **[PENDING]** and no value has been estimated or extrapolated. If it did not complete, the U-curve stands as a two-scale result (1.2B, 3B).

**Pooling and bookkeeping.** The structured-selector, efficiency and LongBench aggregates are `[pooled]` under caveat P3, and pooled cells can invert conditioned orderings. The sampling-depth table suffered a key collision in which n = 24 rows overwrote n = 12 rows for 3B / 30k / PG19; that cell is bookkeeping-compromised.

**Narrowness.** One tokenizer, one data mixture, one architecture family; no instruction-tuned or RLHF'd models. Perplexity and passkey are narrow proxies for deployment quality, and the NIAH/VT null shows how easily a retrieval metric can be uninformative.

**Flagged anomaly.** The 1.2B / train-30k / PG19 dense-deployment cell is anomalous and is used for no claim.

**Retractions, printed rather than silently dropped.** (i) The contended ~2.4× throughput reading; the arms differ by 0.26%. (ii) Fabricated NIAH exact-match triples that appear in no data file — every NIAH/VT cell is 0.000. (iii) The direction-blind "7/31" summary: of the 7 cells that attain the p-floor, 3 favour Mixed and 4 favour Dense, out of 31 rows in total. (iv) The over-broad claim that a terminal dense anneal destroys robustness; it is destructive only at far-out-of-span full-attention deployment.
