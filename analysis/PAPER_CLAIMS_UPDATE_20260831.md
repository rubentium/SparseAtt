# Mixed-training claim update (2026-08-31)

## Bottom line

The evidence supports a **specific robustness/efficiency claim**, not a claim that mixed training improves every downstream task. Relative to the matched dense arm, mixed training:

1. improves long-context extension perplexity at 365M (30k evaluation; mean NLL delta -0.0278 across 90 cells, approximately 2.7% lower PPL; all six seeds favorable on their mean);
2. improves single-key retrieval strongly at 1.2B and 3B, especially at 16k;
3. is approximately neutral on two-key retrieval;
4. preserves ordinary capability approximately, with selective gains on some multi-hop long-context tasks.

## Locked retrieval (matched dense vs mixed)

At 1.2B, averaged over seeds 70 and 71 and all locked cells:

| task | dense exact/token | mixed exact/token | mixed - dense |
|---|---:|---:|---:|
| one-key, 8k | 0.1925 / 0.5725 | 0.3331 / 0.6666 | +14.1pp / +9.4pp |
| two-key, 8k | 0.2038 / 0.5731 | 0.1962 / 0.5972 | -0.8pp / +2.4pp |
| one-key, 16k | 0.1562 / 0.5166 | 0.4906 / 0.7453 | +33.4pp / +22.9pp |
| all locked cells | ~18.4 / 55.4 | ~34.0 / 67.0 | +15.6pp / +11.6pp |

The 3B matched pair replicates the direction: one-key 16k exact match 23.5% -> 60.9% (+37.4pp), token accuracy 53.7% -> 80.4% (+26.8pp); two-key is effectively neutral/slightly down.

At 365M, mixed is not consistently superior on retrieval across all lengths/seeds; the clear single-key advantage emerges at larger scale. This should be presented as a scaling result, not as a universal small-model result.

## Extension perplexity

The completed 365M 30k matched suite contains 90 dataset/budget cells (FineWeb, PG19, arXiv; five top-k budgets; six seeds). Mixed has mean NLL delta **-0.02779** versus dense, with seed-level deltas from -0.0091 to -0.0466 and 6/6 seeds favorable on their aggregate. Gains are strongest on FineWeb and PG19 at the larger retained budgets; arXiv is near-tie/slightly unfavorable except at the most sparse endpoint.

This supports “better long-context extension perplexity on average,” with a domain/budget caveat.

## Generic downstream capability (3B matched pair)

These are one dense and one mixed 3B checkpoint under the same harness:

| benchmark | dense | mixed | interpretation |
|---|---:|---:|---|
| MMLU, 5-shot | 25.33% | 26.23% | +0.90pp; small positive |
| ARC-Challenge, 0-shot normalized | 34.98% | 36.60% | +1.62pp |
| ARC-Challenge, 25-shot normalized | 38.14% | 39.76% | +1.62pp |
| GSM8K, 5-shot flexible extract | 1.44% | 1.90% | noisy/very low absolute accuracy |

The generic suite is therefore consistent with **no meaningful capability regression**, with small positive point estimates in this 3B pair. It is not strong enough to claim broad general-knowledge improvement: the MMLU gain is modest and GSM8K is too weak/noisy to carry a claim.

## LongBench (matched 1.2B legacy dense vs mixed)

Mean score across seven tasks is 4.917% for dense and 4.931% for mixed (difference +0.014 percentage points: effectively neutral overall). Per-task mixed minus dense:

| task | delta |
|---|---:|
| 2WikiMQA | +0.89pp |
| MuSiQue | +0.60pp |
| NarrativeQA | +0.03pp |
| Qasper | +0.08pp |
| HotpotQA | -0.18pp |
| MultiFieldQA-en | -0.66pp |
| Passage Retrieval-en | -0.66pp |

This is useful evidence for **preservation plus selective multi-hop gains**, but not a broad LongBench win. The large locked synthetic retrieval gains remain the stronger retrieval result.

## Efficiency/position evidence

The existing efficiency and position files compare deployment selectors (dense, MoBA, Quest, sliding) within the mixed checkpoint. They show that mixed can be evaluated at approximately half the attention budget with similar position-level perplexity and lower latency, but they do **not** constitute a clean training-arm (dense-vs-mixed) efficiency comparison. Do not use them as evidence that mixed training itself is faster unless a matched end-to-end throughput/memory experiment is added.

## Defensible paper claim

> Mixed training produces a more robust long-context quality–sparsity frontier: at scale it substantially improves single-key retrieval and improves extension perplexity on average, while retaining approximately the dense model's ordinary downstream capability and remaining neutral on harder multi-key retrieval.

Avoid: “mixed training universally improves downstream performance,” “mixed always beats dense,” or “mixed improves multi-key retrieval.”
