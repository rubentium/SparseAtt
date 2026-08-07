# Training-run audit reconciliation

Compared:

- `training-run-audit-gpt56sol.md`
- `training-run-audit-opus48.md`

## Overall agreement

The audits agree on the main inventory and science-critical risks:

- July/native/3B runs named Dense genuinely trained with full attention through
  `dense_mode=true`; checkpoint `config.json` alone cannot distinguish them
  from fixed-mask seed-0 artifacts.
- The 1.2B 8k Dense checkpoint is unambiguously native
  `attention_type="dense"`.
- The original held-out comparison used Dense checkpoint 46,000 against Mixed
  checkpoint 50,462. The 27-job Dense checkpoint-50,462 rerun corrects the
  central Dense-versus-Mixed comparison.
- The 1.2B Mixed seed-43 run is stalled around step 37,660.
- The 3B Mixed config has a stale resume pin at 13,500 despite a complete
  checkpoint at 16,000, creating rollback risk.
- The 3B Dense run is paused around logged step 62,420 / complete checkpoint
  62,250; 3B Mixed is active around step 16k.
- The canonical 365M five-seed 8k Dense/Mixed runs are complete, while native
  30k seeds 43/44 are active replacement lineages.
- The optional pure-class native-30k Dense replication was W&B run `tsh05ezb`.
  It was stopped and its checkpoints deleted after the completed dense-mode
  baseline was definitively validated.

## Disagreements and adjudication

### 1. 3B Dense global batch

- GPT-5.6 Sol: global batch remained 60 across migrations.
- Opus 4.8: global batch changed among 30, 60, and 90.
- **Adjudication: GPT-5.6 Sol is correct.**

Direct logs record:

- 4 GPUs × accumulation 15 = 60
- 6 GPUs × accumulation 10 = 60
- 2 GPUs × accumulation 30 = 60

The 4/5/6/2-GPU configs also use accumulation 15/12/10/30 respectively.
World size changed, but effective global batch did not.

### 2. 365M Mixed mask seeds

- GPT-5.6 Sol: 8k Mixed uses mask seed 0; native-30k Mixed uses mask seed 42.
- Opus 4.8 inventory: reports mask seed 42 for the 8k Mixed rows.
- **Adjudication: GPT-5.6 Sol is correct.**

Direct checkpoint configs show:

- `l8k365m_mixed_seed42/.../checkpoint-44000/config.json`:
  `sparse_mask_seed=0`
- `l8k365m_mixed_seed43/.../checkpoint-44000/config.json`:
  `sparse_mask_seed=0`
- `l30k365m_mixed_seed42/.../checkpoint-11700/config.json`:
  `sparse_mask_seed=42`

### 3. Legacy 1.2B 8k global batch

- GPT-5.6 Sol: Dense/Fixed/Resampled used global batch 60.
- Opus 4.8: global batch was unresolved.
- **Adjudication: GPT-5.6 Sol is correct for the canonical recipes.**

Evidence:

- Dense and Resampled W&B configs: per-device batch 2, accumulation 10.
- Fixed launch config: per-device batch 2, accumulation 10.
- All three checkpoints contain rank states 0-2, establishing world size 3.
- Therefore global batch = 2 × 10 × 3 = 60.

## Interpretive difference

Opus calls the completed dense-mode native-30k checkpoint “superseded” by the
new pure-class replication. That is premature. The completed dense-mode run is
verified full-attention training and remains the valid baseline. The pure-class
run is an audit replication and becomes a replacement candidate only after it
finishes and agrees scientifically.

## Reconciled conclusion

The two audits strongly agree on the run inventory and principal bookkeeping
risks. GPT-5.6 Sol is more exhaustive over all 143 folders and is correct on
the three disputed configuration facts above. Opus provides useful additional
warnings about artifact self-description and the incomplete Fixed arm, but its
3B global-batch claim and 365M 8k Mixed mask seeds should not be used.
