# Missing evaluation matrix (2026-09-01)

This is a **clean-comparison gap list**, not a claim that no related TSV exists. Historical files often exist under different checkpoints, selectors, seeds, or mask protocols and should not be silently treated as matched evidence.

## Extension PPL (dense vs mixed, same checkpoint/protocol)

| Model | 8k | 16k | 24k | 30k | Missing clean comparison |
|---|---|---|---|---|---|
| 365M | available | available | available (older extrapolation campaign) | available | No essential cell; seed-level balancing may still be useful |
| 1.2B | available (matched random campaign) | **mixed/dense pairing missing** | available (Seeds 70/71) | **dense counterpart missing** in the new native endpoint suite | 16k dense-vs-mixed; 30k dense-vs-mixed |
| 3B | available | available | available | available | No essential cell |

Optional controls still missing at several lengths: a fully balanced fixed-mask and resampled-mask sweep for every model/context, especially 1.2B/3B at 24k and 30k.

## Synthetic retrieval (dense vs mixed)

Tasks: passkey/single-key, NIAH multi-key, NIAH multi-value, and variable tracking.

| Model | 8k | 16k | 24k | 30k | Missing clean comparison |
|---|---|---|---|---|---|
| 365M | available | available | **missing** | available | matched 24k retrieval battery |
| 1.2B | available | available | **missing** | **missing paired dense arm** | 24k battery; matched dense 30k battery |
| 3B | available | available | **missing** | available in older campaign | matched 24k battery |

The 30k Seed71 mixed battery is complete, but it is mixed-only and therefore cannot establish a dense-vs-mixed delta.

## Other attention/deployment types

The following are incomplete as balanced model × context matrices:

- **Fixed masks:** missing balanced dense/mixed/fixed comparisons at 24k and 30k for 1.2B and 3B; partial 365M coverage exists.
- **Resampled masks:** missing balanced dense/mixed/resampled comparisons at 24k for all sizes; 1.2B/3B 30k coverage is not fully seed-matched.
- **MoBA, Quest, sliding, H2O, StreamingLLM:** these have selector-specific tests, but not a complete training-arm × model-size × context matrix. They should be treated as deployment baselines, not additional training types.

## General downstream capability

- **LongBench:** no complete 8k/16k/24k/30k sweep. The main valid comparison is a 1.2B endpoint with length bins; matched 365M and 3B context sweeps are missing.
- **MMLU/ARC/GSM8K:** a matched 3B endpoint pair exists. Matched 365M and 1.2B pairs, and context-length sweeps, are missing.
- **Efficiency/position:** 365M/1.2B selector measurements exist at selected lengths, but matched dense-vs-mixed end-to-end throughput/memory tests—especially at 24k—are missing. 3B coverage is incomplete.

## Priority order

1. 1.2B dense-vs-mixed **16k PPL**.
2. 1.2B dense-vs-mixed **30k PPL**.
3. Matched **24k retrieval** for 365M, 1.2B, and 3B.
4. Matched **24k retrieval** for all four retrieval tasks, not just passkey.
5. Balanced fixed/resampled controls at 24k/30k.
6. Optional LongBench and generic-capability context sweeps.

The paper does not require every optional cell above. The first four items are the highest-value gaps for making the scale/context claims fully symmetric.

## Execution status (2026-09-01)

The states below refer to the current evaluation queues. “Scheduled” means a command is queued or running; it does not mean that a completed TSV already exists.

### Completed

- Existing matched 1.2B/3B PPL and retrieval campaigns, including the prior 3B context results.
- Seed-71 mixed retrieval battery (22/22 files).
- Scale-matched 8k/16k/24k/30k campaign (75/75 files).

### Scheduled or in flight

- **P4 matched gaps:** 365M seed-43 24k retrieval; 1.2B seed-70 16k/30k PPL and 24k retrieval; 3B 24k retrieval.
- **P4 extra seeds:** 365M seeds 44–47 dense/mixed 24k retrieval; 1.2B seed-71 dense/mixed 16k/30k PPL and 24k retrieval.
- **A100-safe follow-up:** 365M seeds 44–47 dense/mixed 24k PPL, plus 1.2B seeds 70–71 dense/mixed 16k PPL. This queue starts automatically after the current 365M A100 queue and skips failed/timed-out jobs.
- These queues cover the high-priority extension-PPL and 24k retrieval gaps. Results remain pending until their TSVs are written.

### Not scheduled

- Balanced fixed-mask controls at 24k/30k for 1.2B and 3B.
- The remaining balanced resampled-mask controls (especially seed-balanced 24k/30k comparisons).
- Complete LongBench context sweep.
- Matched MMLU/ARC/GSM8K comparisons for 365M and 1.2B, including context sweeps.
- Matched 24k throughput/memory measurements.
- Selector-specific deployment baselines (MoBA, Quest, sliding, H2O, StreamingLLM) beyond the existing partial tests.

The currently scheduled queues address the core paper claims; the “Not scheduled” items are optional controls or broadening work and should not be interpreted as completed evidence.
