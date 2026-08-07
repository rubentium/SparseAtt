# Evaluation coverage matrix — 2026-07-26

This matrix counts only nonempty result artifacts. It excludes
`MAINTRACK_20260722_INVALID_DENSE_20260722_0052`.

Live queue snapshot: **2026-07-26 08:21 UTC**.

Legend:

- ✅ complete for the scope written in the row
- `5s` = seeds 42–46; otherwise the result is normally seed 42
- ◐ partial coverage
- ⚠ complete artifact, but not an exact checkpoint-matched comparison
- — not run
- ⏳ checkpoint still training or replication not ready

Selectors are kept separate:

- **Content top-k** = the block relevance / MoBA-style top-k evaluation
- **Random mask** = random block selection at evaluation
- **Quest** = query-aware page selector
- **H2O** = recent tokens plus accumulated-attention heavy hitters
- **Sink-local** = positional sink plus local window
- **Dense deploy** = ordinary full causal attention

## Result-freeze provenance decisions

1. **The completed native-30k Dense baseline is valid and the native matrix is
   usable.** Its launch config, W&B config, and runtime logs record
   `dense_mode=true`; the training code routes every attention layer through
   standard causal SDPA. The checkpoint artifact is ambiguous only because
   `dense_mode` is not serialized. The optional pure `attention.type=dense`
   replication was stopped and its checkpoints deleted after this was resolved.
2. **The corrected 27-job Dense rerun used only `dense`, `h2o`, and
   `sink_local`.** It did not include Quest or sliding. Therefore Quest/sliding
   Dense rows remain the historical checkpoint-46,000 results.
3. **The equivalent checkpoint-50,462 Resampled 27-job rerun completed 27/27.**
   Its severe 30k extrapolation behavior was reproduced at the final checkpoint.
4. **A corrected 77-job final-endpoint refresh is active on six H100s.** It
   replaces historical 46k Dense/Resampled evaluations with checkpoint 50,462.
   Fixed was deliberately removed from this queue while its exact three-rank
   continuation trains from step 47,000 to 50,462; Fixed receives a separate
   final refresh after training.
5. **The machine-generated provenance ledger found no valid-suite identity
   mismatches.** Across 18 manifests, 1,722 jobs, 1,773 job/checkpoint rows, and
   81 unique checkpoints, all 1,598 non-invalid rows map consistently to the
   claimed model family and scale, exact checkpoint folder, W&B ID, and
   recovered training semantics. The 175 archived invalid-Dense rows are
   explicitly excluded. The issues ledger contains only its header.

## 365M — 8k-trained checkpoints

| Evaluation type ↓ | Dense | Fixed | Resampled | Mixed | MoBA |
|---|---|---|---|---|---|
| Content top-k PPL — FineWeb/PG19/arXiv, 8k/16k/30k | ◐ 8k only | ◐ 8k all; 16k PG19/arXiv; 30k arXiv only | ◐ 8k all; 16k PG19/arXiv; 30k arXiv only | ✅ | ◐ 8k all; 16k PG19/arXiv; 30k arXiv only |
| Random-mask PPL — FineWeb/PG19/arXiv, 16k/30k | — 8k only | ◐ 30k arXiv only | ◐ 30k arXiv only | ✅ | ◐ 30k arXiv only |
| Quest PPL — FineWeb/PG19/arXiv, 30k | ✅ 5s | ✅ | ✅ | ✅ 5s | ✅ |
| Quest PPL — FineWeb/PG19/arXiv, 8k/16k | — | — | — | ✅ | — |
| Sliding PPL — FineWeb/PG19/arXiv, 30k | ✅ 5s | ✅ | ✅ | ✅ 5s | ✅ |
| Sliding PPL — FineWeb/PG19/arXiv, 8k/16k | — | — | — | ✅ | — |
| Dense-deploy PPL — PG19, 30k | ✅ 5s | ✅ | ✅ | ✅ 5s | ✅ |
| H2O PPL — PG19, 30k, 12.5/25/50% | ✅ 5s | ✅ | ✅ | ✅ 5s | ✅ |
| Sink-local PPL — PG19, 30k, 12.5/25/50% | ✅ 5s | ✅ | ✅ | ✅ 5s | ✅ |
| Natural OOD content-top-k PPL — Gutenberg/arXiv/PubMed, 30k | — | ✅ legacy | ✅ legacy | — | ✅ legacy |
| H2O/sink-local PPL — FineWeb/arXiv/Gutenberg/PubMed, 8k/16k/30k | ✅ 24/24 | ✅ 24/24 | ✅ 24/24 | ✅ 24/24 | ✅ 24/24 |
| RULER — Quest/sliding, 30k | — | — | — | ✅ | ✅ |
| RULER — dense/H2O/sink-local, 30k | ✅ 5s | ✅ | ✅ | ✅ 5s | ✅ |
| Passkey — dense/H2O/sink-local, 30k | ✅ 5s | ✅ | ✅ | ✅ 5s | ✅ |
| Position-binned PPL — dense/Quest/sliding, 8k/16k/30k | — | — | — | ✅ | — |
| Selector efficiency — dense/content-top-k/Quest/sliding, 8k/16k/30k | — | — | — | ✅ | — |
| Dense-deploy downstream seven-task battery | ✅ 5s | ✅ legacy | ✅ legacy | ✅ 5s | — |
| LongBench | — | — | — | — | — |

The 15 missing content-top-k combinations in the first row are staged in
`COMPLETE_365M_TOPK_ROW_20260726` and will launch on the four-A100 evaluation
pod after the active native-30k context-extension queue completes.

## 365M — native-30k checkpoints

| Evaluation type ↓ | Dense | Fixed | Resampled | Mixed | MoBA |
|---|---|---|---|---|---|
| Dense-deploy PPL — PG19, 30k | ✅ | ✅ | ✅ | ✅ | — no native checkpoint |
| Quest PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | — |
| Sliding PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | — |
| H2O PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | — |
| Sink-local PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | — |
| RULER — all five selectors above, 30k | ✅ | ✅ | ✅ | ✅ | — |
| Passkey — all five selectors above, 30k | ✅ | ✅ | ✅ | ✅ | — |
| Content top-k PPL — FineWeb/PG19/arXiv, 30k | — | — | — | ✅ | — no native checkpoint |
| Random-mask PPL — FineWeb/PG19/arXiv, 30k | ◐ PG19/arXiv only | ◐ PG19/arXiv only | ◐ PG19/arXiv only | ✅ | — no native checkpoint |
| Natural OOD content-top-k PPL — Gutenberg/arXiv/PubMed, 30k | — | — | — | — | — no native checkpoint |
| H2O/sink-local on FineWeb/arXiv/Gutenberg/PubMed, 30k | ✅ 8/8 | ✅ 8/8 | ✅ 8/8 | ✅ 8/8 | — no native checkpoint |
| Position diagnostics / efficiency / downstream / LongBench | — | — | — | — | — |

No native-30k 365M MoBA model was trained. The existing 365M MoBA results at
30k use the **8k-trained** checkpoint and are recorded in the preceding
8k-trained section; they must not be interpreted as native-30k MoBA coverage.

## 1.2B — 8k-trained checkpoints

| Evaluation type ↓ | Dense | Fixed | Resampled | Mixed | MoBA |
|---|---|---|---|---|---|
| Content top-k PPL — FineWeb/PG19/arXiv, 8k/16k/30k | ◐ 50,462 at 8k/16k; 30k stalled | ⚠ 46k; ⏳ training to 50,462 | ◐ 50,462 at 8k/16k; 30k stalled | ✅ 50,462 | ✅ 50,462 |
| Random-mask PPL — FineWeb/PG19/arXiv, 16k/30k | ◐ 50,462 at 16k; 30k stalled | ⚠ 46k; ⏳ training to 50,462 | ◐ 50,462 at 16k; 30k stalled | ✅ 50,462 | — |
| Quest PPL — PG19, 30k | ✅ 50,462 | ⚠ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ 50,462 | ✅ 50,462 |
| Quest PPL — FineWeb/arXiv at 30k; all three corpora at 8k/16k | — | — | — | ✅ | — |
| Sliding PPL — PG19, 30k | ✅ 50,462 | ⚠ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ 50,462 | ✅ 50,462 |
| Sliding PPL — FineWeb/arXiv at 30k; all three corpora at 8k/16k | — | — | — | ✅ | — |
| Dense-deploy PPL — PG19, 8k/16k/30k | ✅ 50,462 | ✅ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ 50,462 | ✅ 50,462 |
| H2O PPL — PG19, 8k/16k/30k, 12.5/25/50% | ✅ 50,462 | ✅ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ 50,462 | ✅ 50,462 |
| Sink-local PPL — PG19, 8k/16k/30k, 12.5/25/50% | ✅ 50,462 | ✅ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ 50,462 | ✅ 50,462 |
| H2O/sink-local PPL — FineWeb/arXiv/Gutenberg/PubMed, 8k/16k/30k | ✅ 24/24 | ✅ 24/24 at 46k; final refresh pending | ✅ 24/24 | ✅ 24/24 | ✅ 24/24 |
| RULER — Quest/sliding, 30k, three tasks | ✅ 50,462 | — | — | ✅ 50,462 | ✅ 50,462 |
| RULER multikey — dense/H2O/sink-local, 8k/16k/30k | ✅ 50,462 | ✅ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ 50,462 | ✅ 50,462 |
| Passkey — dense/H2O/sink-local, 8k/16k/30k | ✅ 50,462 | ✅ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ 50,462 | ✅ 50,462 |
| Position-binned PPL — dense/H2O/sink-local, 8k/16k/30k | ⚠ 46k; ⏳ 50,462 refresh | ⚠ 46k; ⏳ training to 50,462 | — | ✅ 50,462 | — |
| Position-binned PPL — dense/Quest/sliding, 8k/16k/30k | — | — | — | ✅ 50,462 | — |
| Selector efficiency — systematic 8k/16k/30k suite | ◐ | ◐ | ◐ | ✅ | ◐ |
| Dense-deploy downstream seven-task battery | ⚠ 46k; ⏳ 50,462 refresh | ⚠ 46k; ⏳ training to 50,462 | ⚠ 46k; ⏳ 50,462 refresh plus R65 | ✅ | ✅ |
| LongBench — seven tasks, dense deployment | ✅ 50,462 | ⚠ 46k; ⏳ training to 50,462 | ✅ 50,462 | ✅ | ✅ |
| Multiple independent training seeds | — | — | — | ◐ seed 43 incomplete | — |

The Dense/Resampled endpoint refresh completed Quest, sliding, Quest/sliding
RULER, LongBench, and 8k/16k top-k/random artifacts before H100 preemption.
Its remaining 35 jobs are stalled. Fixed remains at step 46,000 in evaluation
artifacts while its exact continuation trains from 47,000 toward 50,462.

## 1.2B — native-30k checkpoints

| Evaluation type ↓ | Dense | Fixed | Resampled | Mixed | MoBA |
|---|---|---|---|---|---|
| Dense-deploy PPL — PG19, 30k | ✅ | ✅ | ✅ | ✅ | ✅ |
| Quest PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | ✅ |
| Sliding PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | ✅ |
| H2O PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | ✅ |
| Sink-local PPL — PG19, 30k, 12.5/25/50% | ✅ | ✅ | ✅ | ✅ | ✅ |
| RULER multikey — all five selectors, 30k | ✅ | ✅ | ✅ | ✅ | ✅ |
| Passkey — all five selectors, 30k | ✅ | ✅ | ✅ | ✅ | ✅ |
| Random-mask PPL — PG19/arXiv, 30k | ✅ legacy | ✅ legacy | ✅ legacy | — | — |
| H2O/sink-local PPL — FineWeb/arXiv/Gutenberg/PubMed, 30k | ✅ 8/8 | ✅ 8/8 | ✅ 8/8 | ✅ 8/8 | ✅ 8/8 |
| 30k→60k/90k smoke — dense/H2O/sink-local PPL, position PPL, RULER, passkey | ✅ 54/54 | ◐ 60k complete; 90k queued | ◐ 60k active; 90k queued | ✅ 54/54 | ⏳ 0/54 queued |
| Position diagnostics / efficiency | — | — | — | — | — |
| Downstream / LongBench | — | — | — | — | — |
| Pure `attention.type=dense` replication | cancelled; checkpoints deleted | n/a | n/a | n/a | n/a |

The completed native-30k Dense checkpoint uses full causal SDPA through
`dense_mode=true` and remains valid. The optional pure-class replication was
cancelled to free the H100 pod for evaluations.

## 3B — 8k-trained checkpoints

| Evaluation type ↓ | Dense | Fixed | Resampled | Mixed | MoBA |
|---|---|---|---|---|---|
| Training completion | ◐ active near 63,260/122,070 | — | — | ◐ active near 16,880/122,070 | — |
| Any matched PPL selector matrix | — | — | — | — | — |
| RULER / passkey | — | — | — | — | — |
| Position / efficiency | — | — | — | — | — |
| Downstream / LongBench | — | — | — | — | — |

## Verified completion counts

| Artifact suite | Complete |
|---|---:|
| `MAINTRACK_20260722` | 175/175 |
| `NATIVE30K_CORE_SELECTORS_20260725` | 120/120 |
| `FIVESEED_365M_HELDOUT_20260725` | 108/108 |
| `MULTISEED_365M_DOWNSTREAM_20260725` | 70/70 |
| `CONTROLS_1P2B_HELDOUT_20260725` | 54/54 |
| `MOBA_HELDOUT_CONTROLS_20260725` | 51/51 |
| `MULTISEED_365M_SELECTORS_20260725` | 48/48 |
| Corrected Dense checkpoint-50,462 held-out rerun | 27/27 |
| Corrected Resampled checkpoint-50,462 held-out rerun | 27/27 |
| `POSITION_HELDOUT_1P2B_20260725` | 27/27 |
| Native-30k context extension, 30k→60k smoke | active; Dense/Mixed/Fixed complete, Resampled running, MoBA queued |
| Native-30k context extension, 90k smoke | 36/90; 54 queued |
| `COMPLETE_365M_TOPK_ROW_20260726` | 0/15 scheduled after context extension |
| `BROAD_OOD_HELDOUT_20260726` | 312/312 |
| `FINAL_ENDPOINT_REFRESH_1P2B_20260726` | 42/77 stalled after H100 preemption; 35 remaining |
| Provenance ledger — non-invalid job/checkpoint rows | 1,598/1,598 verified |
| Provenance ledger — unique evaluated checkpoints | 81/81 mapped to W&B run IDs; readable indexed configs for 71 |

The ten checkpoint entries without separately readable indexed W&B configs are
Fixed checkpoints associated with shared run `33yw8345`; their identity and
attention semantics remain verified from the shared run and checkpoint state.

## Highest-value missing evaluations

1. Finish the remaining 35 Dense/Resampled checkpoint-50,462 endpoint jobs.
2. Complete the active 162 native-30k Fixed/Resampled/MoBA 60k/90k smoke
   controls before increasing context-extension sample count.
3. After Fixed reaches checkpoint 50,462, run its separate final-endpoint and
   broad-OOD refreshes before freezing the five-arm comparison.
4. Train a native-30k 365M MoBA checkpoint only if the native scaling claim
   must include all five training regimes at both model sizes.
5. Add Fixed/Resampled/MoBA position diagnostics only if position behavior
   becomes a central claim.
6. Run the 3B matrix only after both 3B checkpoints reach a matched target.
