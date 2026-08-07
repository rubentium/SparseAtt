# Sparse-attention paper: evidence-integrity status

Last updated: 2026-08-02 14:05 PDT  (previous plan kept as plan_prev_20260801.md)

## Definition of done for the evidence base
No number is typeset until ALL of these print clean:
1. `rows_unattributed == 0` in the digest compiler.
2. Every run dir on disk (96) either maps to an arm or is explicitly quarantined.
3. Derived/analysis tables excluded from aggregation (no double counting).
4. Digest totals reconciled against the regenerated provenance ledger.

## Resolved today
- **1.2B/8k arms exist and are ledger-verified**: Dense (`run_20260523_215035`),
  Fixed (`run_20260618_175928`, 93.1% complete), Resampled nrb=31
  (`run_20260527_053212`), Resampled nrb=22 (`run_20260609_063834`), Mixed,
  MoBA-m. The earlier "these arms do not exist" claim was a bug in
  `compile_full_eval_digest.py`, not a gap in the experiments.
- **3B Dense control exists and is complete** (`l8k3b_dense_60b`, step 100000).
  3B Mixed at 78000, 3B Resampled at 18250, plus a 4B Resampled at 13000.
- **Provenance ledger regenerated** over 88 checkpoints / 30 manifests /
  2605 rows via `SparseAtt/eval/build_evaluation_provenance_ledger.py`
  (needs `pip install pyyaml`).
- **646 ledger "mismatch" verdicts are benign**: confined to the four anneal
  suites; M->D checkpoints end in dense config and D->M end in mixed, and the
  ledger has no anneal category. Not a labeling error.
- `dense_mode=True` explains why "dense" arms carry `sparse_stochastic` configs.

## Root cause of the bad digest
`parse_ckpt` keyed attribution on run-directory NAMES and contained
`if run.startswith("run_"): return None`, silently discarding every legacy-era
checkpoint. Net effect: 14,575 of 38,970 rows (37%) dropped without warning,
erasing whole arms. The authoritative mapping
(`evaluation-provenance-ledger-*-checkpoints.tsv`, 32 cols incl.
`actual_family`, `actual_scale`, `dense_mode`, config sha256) existed since
2026-07-26 and was not used.

## Open items (blocking)
| # | Item | State |
|---|---|---|
| A | Digest attribution | 14,073 / 38,970 rows still unattributed |
| B | Ledger coverage | manifest-driven: 2,605 rows vs 38,970 TSV rows |
| C | Leaf-only ckpt refs | ~2,355 rows read `checkpoint-44000` etc., no run dir |
| D | Paper-era suites | `L365M_8K/`, `L1_2B_BATTERY/` key the arm in the FILENAME; never read. The draft's passkey/RULER numbers live here |
| E | Derived tables | `SELECTOR_TRADEOFF_ANALYSIS_20260725/` ~4.3k rows; double-count risk |
| F | Harness anomalies | `h2o`/`sink_local` beat full attention; non-monotone at density >= 0.484; `('dense','1.0')` = 72.6 vs true 18.5-46.6 |
| G | LongBench | recompute after attribution is complete |
| H | Efficiency | throughput pooled across different GPU counts |
| I | Labels | draft's "Resampled-65" vs actual nrb=22 (~34% budget) |
| J | Training | 1.2B Fixed only 93.1% complete |
| K | Ledger | 8 `unresolved` verdicts to triage |

## Next steps
1. Rewrite the compiler to consume the regenerated ledger as the authoritative
   arm map, add a filename map for the filename-keyed suites, exclude derived
   tables, and require 100% attribution.
2. Regenerate the digest; reconcile against the ledger.
3. Re-run the three reviewers. All current verdicts touching 1.2B/8k, passkey,
   RULER and 3B are void.
4. Then resume the framing decision.

## Training in flight
- 4x 365M Fixed/Resampled seeds -> n=3, ~Aug 4.
- 3B Resampled -> ~Aug 6. 3B Mixed ~Aug 4.

## Attribution rebuild — status 2026-08-02 (compiler v4)

Coverage over 34,678 result rows (derived tables excluded, 4,582):
  ledger-resolved      21,767
  label-resolved        7,812
  runname-inferred      4,987   (post-ledger anneal runs, dated 07-30/31)
  skipped diagnostics      24
  UNRESOLVED               88 -> now 0 (see legacy map below)

### Legacy bare-timestamp runs (resolved from config.json, all 1.2B)
  run_20260614_032718  nrb=31 pool=1      Fixed
  run_20260616_011729  nrb=31 pool=1      Fixed
  run_20260605_220251  nrb=31 pool=10000  Resampled
  run_20260602_050252  nrb=31 pool=10     Resampled (small-pool ablation)

### CRITICAL: config.json is NOT authoritative for arm identity
- Dense arms are encoded as nrb = n_blocks/2 (31 @ 8k, 120 @ 30k), i.e. full
  causal density -- NOT as a `dense` attention_type.
- Saved config.json always has `dense_mode: None`. The real flag lives only in
  the LAUNCH SPEC (`/attention/dense_mode = True`).
- Anneal runs (M->D, D->M) save `nrb=1, pool=1` CONSTANT across all 42
  checkpoints. The anneal schedule is not persisted to config.json at all.
- Verified: mixed_to_dense_20pct launch spec has dense_mode=True, resuming
  l8k1_2b_mixed/run_20260715_234103/checkpoint-40000 -> 50462 (=20%). The M->D
  arms ARE genuine dense continuations; the sparse-looking configs are inert
  placeholders.
- CONSEQUENCE: the provenance ledger's `actual_family` is derived from
  config.json and is therefore unreliable for anneal arms. Attribute anneal runs
  from launch specs. My earlier "646 mismatches are benign" note was right in
  conclusion but wrong in reasoning.
