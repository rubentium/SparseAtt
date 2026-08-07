# Handoff — sparse-attention paper, paused 2026-08-07

Written for someone (probably you, in a few weeks) with no memory of the
last two days. Read this file first; it links everything else.

## Where the paper stands

Two complete v9 drafts, both passing verification:

| draft | words | file |
|---|---|---|
| Opus | 9,432 | `analysis/DRAFT_opus_v9.md` |
| GPT  | 8,952 | `analysis/DRAFT_gpt_v9.md` |

They are independent write-ups of the same evidence base. Pick one to take
forward, or merge. **Neither has been blind-reviewed** — see "why no
reviews" below.

## The claim, as it now stands

Sparse-training exposure reduces degradation under tight deployment-time
attention budgets. The estimand is C, the difference-in-differences of
log-perplexity between Dense and Mixed arms across budget levels.

  mean C = -7.085%   bootstrap 95% CI [-7.83, -6.50]   5/5 seeds negative

This is **differential degradation, not a located crossover**. The 3B tier
has C strongly negative with no crossover anywhere. v8's title claimed a
located sign flip and was wrong; both v9 drafts reframe.

## Three corrections made since v8 — all still true, all verifiable

### 1. The design is paired (`analysis/PAIRED_INFERENCE_CORRECTION.md`)
Dense and Mixed share seed numbers. Verified in the training logs:
`dense8k365m_s43.run.log` and `mixed8k365m_s43.run.log` both record
`"seed": 43`. The arms are matched, so the ten runs are not exchangeable
and v8's C(10,5)=252 unpaired permutation was inadmissible.

| scheme | p | admissible |
|---|---|---|
| unpaired 252 (v8) | 0.00794 | no |
| paired two-sided | .0625 | yes — floor exceeds alpha=0.05 |
| paired one-sided | .03125 | yes, at floor, needs prespecified direction |

**At n=5 no two-sided paired test can reach 0.05 at any effect size.** The
honest framing is a consistent effect with a CI that excludes zero, not a
significant p. Adding seeds is the only fix: n=6 gives a two-sided floor of
.03125. Est. ~5h/seed-pair on one H100.

### 2. Calibration explains 37.2% (`analysis/R2_CALIBRATION_RESULT.md`)
Rival R2 said the crossover is deployment miscalibration, not a learned
representation difference. Tested by rescaling `q_norm.weight` by 1/tau,
which scales attention logits exactly while leaving MoBA top-k *selection*
invariant — so it isolates calibration from block choice.

  tau=1 (reproduces published ppl):    C = -6.889%
  both arms oracle-recalibrated:       C = -4.327%
  => 37.2% calibration, 63% survives, 5/5 seeds still negative

tau was fitted on the scored windows, so **37.2% is an upper bound** on the
calibration share. Both drafts say so.

### 3. 365M token count is 7.21B, not 21.63B
44,000 steps x 20 seqs x 8192. The 21.63B figure wrongly applied the 3B
tier's tokens/step. Withdrawn in both drafts. 3B = 100,000 x 60 x 8192 =
49.15B. Tiers are step- and context-matched but **not** token-matched (~7x).

## The bug that mattered most (`analysis/REPRODUCIBILITY_FIX.md`)

The published numbers came from a **hybrid of two clones** joined by
PYTHONPATH. The released repo silently could not reproduce its own paper:

- **Top-k budget was ignored.** `load_moba` set `attention_type="moba"` and
  `moba_top_k`, but `Qwen3Config` had no such fields — `from_dict` filters
  to `__dataclass_fields__` and discarded them silently — and
  `is_layer_sparse()` returned False for anything but `"sparse_stochastic"`.
  Every layer was built plain dense. Proof: top_k 64 and 4 returned
  bit-identical `nll=2.896248`.
- **The Mixed arm could not be trained.** `sparse_mixed_nrb_set` existed
  only in a ledger script, not in config/model/trainer. A Mixed config
  silently trained a fixed-nrb model.

Fixed by surgical port (the clones had diverged *both* ways, so wholesale
copy would have regressed the `sliding` selector). **Verified bit-identical
to 15 significant digits**: k=64 -> 18.896344592992996, k=4 ->
20.42647247825297.

This was invisible to every review round and would have been fatal at
artifact evaluation. If you touch the eval path, re-run that check.

## Two traps that will bite you again

1. **Eager `flex_attention` silently ignores the BlockMask.** Budgets 64
   and 4 give identical perplexity without `torch.compile`. Compile is
   required for *correctness*, not speed. Cost me two false starts.
2. **Monkeypatching under `torch.compile` may never retrace.** Rescale
   parameters instead — that's why the probe uses `q_norm.weight`.

Also: three clones exist (`SparseAtt/`, `SparseAtt-baselines/`,
`SparseAtt-paper/`). See `analysis/SCRATCH_DIR_MAP.md`. **`SparseAtt-paper/`
has commits and no remote — they are unrecoverable if that disk is wiped.**

## Why there are no v9 reviews

There are two loops and they behave differently. The *factual-correction*
loop converges: finitely many real errors, found at a decreasing rate. The
*score-chasing* loop does not. v7 scored 4.5/5.0, we fixed real problems,
v8 scored 4.0/4.0 — and the v8 global permutation test, which was my own
fix, is what created the fatal paired-design finding.

Reviewers were told only "NeurIPS/ICML-calibre, 1-10" with **no anchored
rubric**. Those scores are a community prior, not a measurement; a 5.0->4.0
move is noise. I stopped commissioning reviews and pursued only findings
independently checkable against the artifact. That is what surfaced the
reproducibility bug.

If you resume reviews, anchor the rubric first or the numbers mean nothing.

## What I'd do next, in order

1. **Push.** 8 commits are unpushed and the pod has no git credentials.
   ```
   cd /mloscratch/homes/navasard/sparse/SparseAtt && git push origin main
   ```
2. **Pick one draft.** They are close; the difference is voice, not facts.
3. **R1, the strongest untested rival.** Positional/RoPE augmentation:
   deleting contiguous blocks alters realised key distances, which could
   produce the differential degradation, the inverted-U, *and* the
   position-decay story without any representation-quality story. Neither
   completed control touches it. The dropout control was cancelled (224
   GPU-h) precisely because unstructured dropout deletes no contiguous
   blocks and so cannot discriminate R1. Scope it eval-only, in the spirit
   of the R2 probe: compare realised key-distance distributions per arm.
4. **Add a 6th seed pair** if you want a two-sided p below 0.05.
5. **`SparseAtt-paper/`**: add a remote or delete it.

## Environment

- Pod `h100-train-4-gpu-0-12`, 4x H100, clock UTC (~7h ahead of PDT)
- Campaign python: `/mloscratch/homes/navasard/conda/bin/python3.13`
- `kubectl cp` **strips exec bits** — restore with `git update-index --chmod=+x`
- Heredocs through `kubectl exec` mangle quotes: write locally, `kubectl cp`,
  then exec. Use `git commit -F`.
- NFS greps can hang; wrap in `timeout`
- Full R2 sweep (300 evals, 24 windows) ~6 min

## Repo hygiene note

`*.tsv` is gitignored, so the repo shipped figure code with no figure data.
Fixed: 438 TSVs are now tracked (the exact set `make_paper_figures.py`
reads — verified sufficient, all 12 figures regenerate from it alone).

**Do not `git add -f` a results directory.** The -f overrides .gitignore
for everything beneath it; doing this swept three 5.6GB checkpoints into a
commit and took `.git` from 3MB to 14GB. Recovered via reset + reflog
expire + gc. Stage data files by name (`find -name '*.tsv'`), never by
directory. `.gitignore` now also blocks `*.bin`, `*.safetensors`, `*.pt`,
`*.pth`, `checkpoint-*/`, `hf_exports/`.

## Open authorial decision

Whether to reinstate the withdrawn 365M retrieval claims. Left for you —
it's a judgement call about scope, not a factual question.

## Note on `DRAFT_opus_v9.md` — it is an intermediate snapshot

The committed Opus draft is **9,432 words**, not the 8,994 the writer finished
with. The 8,994 version was lost when local scratch was cleared; the committed
copy is the only surviving one.

This was diagnosed by the writer against its own working record, and the
finding is benign:

**No section, table, figure, appendix, claim or number is missing.** The
~438-word gap is compression only — a "Conditional computation" paragraph in
Related Work, the §7.1 limitation list merged from 14 items to 12, shortened
table/figure captions, dropped arXiv IDs, and sentence-level tightening.

Everything mandated for v9 is present at 9,432 words: the paired-inference
correction (0.0625 floor stated before any p-value, one-sided 0.03125 flagged
as at-floor), the robustness argument, the 37.2% calibration section, the
reproducibility section with bit-identical verification, the
differential-degradation reframing, the self-refuting in-span control, and the
Appendix B retraction list.

**The only defect is that it exceeds the 9,000-word cap by ~432 words.** If the
cap matters for the venue, it needs a fresh trimming pass. The content does not
need revisiting.

For contrast, `DRAFT_gpt_v9.md` at 8,952 words is within cap.

## Fact-check pass, 2026-08-07 (post-pause verification)

Every headline number in both drafts was re-derived from the eval artifacts
and matches. Verified by re-running the analysis scripts and reading the
source TSVs directly:

| claim | source | status |
|---|---|---|
| mean C = −7.085%, per-seed −7.019/−7.098/−6.380/−6.362/−8.565 | `crossover_paired_test.py`, 12 cells | exact |
| paired p one-sided .03125 / two-sided .0625 | same | exact |
| bootstrap CI [−7.83, −6.50], LOO-corpus −4.199/−9.662/−7.392 | same | exact |
| −6.889% → −4.327%, 37.2%, 5/5 negative | `r2_merge.py`, 15 cells | exact |
| 7.21B = 44,000×20×8,192; 49.15B = 100,000×60×8,192 | arithmetic | exact |
| 3B full-attn ppl: PG19 66.100, FineWeb 26.860, arXiv 29.192 | `3b_dense/ppl/ppl_30k_dense_*` | exact |
| position bins 10.148→244.458 / 10.215→98.458 / 10.156→451.265 | `*/position/position_30k_*_fineweb.tsv` | exact |
| M→D20 FineWeb full-attn 33.801 | `3b_m2d20/ppl/` | exact |
| throughput spread 0.4988% at 16k/k64 (45,302.588 / 45,486.302 / 45,528.568) | PAPER_CONTEXT §10 | exact |
| ceilings 1.15× at 8k, 1.55× at 30k | §10, per-arm 1.147–1.153 / 1.553–1.556 | exact |
| passkey 8k full-attn 0.390 / 0.982 / 0.922; 30k k60 0.004 / 0.172 / 0.144 | `*/passkey/*.tsv` | exact |
| val loss 2.2856/2.2881/2.3086 → ppl 9.83/9.86/10.06 | exp() | exact |
| 37.2% = 1 − 4.327/6.889; 63% survives | arithmetic | exact |

All 13 figures are committed under `paper/figures/`, and every `![...]`
link in both drafts resolves.

### One error found and fixed

`DRAFT_opus_v9.md` described the passkey separation (Mixed 0.982 vs Dense
0.390) as "under budget-constrained retrieval", in both the body and the
Figure 6 caption. Those are the **full-attention** numbers (`deploy=dense`,
density 1.0) at 8k. The values were right; the experimental condition was
mislabelled. Fixed, and the genuinely budget-constrained numbers (8k/k=31:
0.746 vs 0.042; 30k/k=60: 0.172 vs 0.004) added — they support the same
conclusion more directly. `DRAFT_gpt_v9.md` had it right already ("At
8k/full attention").

### Known artifact gap — the headline result is not reproducible from this repo

The committed TSVs cover the three trees `make_paper_figures.py` reads.
They do **not** include the campaigns behind the headline statistic:

    SEED365M_8K_20260806
    SEED365M_16K_20260806
    SEED365M_EXTRAP_20260807

So `crossover_paired_test.py`, `r2_merge.py` and `fig_ucurve_seeded.py`
cannot run against a fresh clone. Their outputs were verified live on the
cluster before the pod was deleted, and match the drafts exactly — but a
third party cannot currently re-derive mean C, the paired p-values, or the
37.2% calibration share.

**Fix on resume:** those campaigns live on `/mloscratch` (which outlives the
pod). Mount it from a new pod and commit the three trees by name, e.g.
`find eval/results/SEED365M_* -name '*.tsv' -print0 | xargs -0 git add -f`.
Do not `git add -f` the directories themselves — see the note above about
the 14GB incident.

### Coverage limit

This pass verified every headline and cross-referenced number, plus all
figure links. It did not independently re-derive every one of the several
hundred per-cell values in the appendix tables; those come from the same
TSVs via the same scripts, and every value spot-checked matched.

## R1 positional/RoPE rival — scoped, deliberately not run

Scoped 2026-08-07 and **postponed**: it does not fit a short session, and a
rushed version would produce exactly the kind of under-verified number this
project spent two days removing.

### The rival

Deleting contiguous blocks changes the *realised query–key distance
distribution*, not just which content is visible. Sparse-trained models may
therefore be better at tight budgets because they saw altered positional
statistics during training — a RoPE/extrapolation adaptation — rather than
because they learned better content selection. R1 could account for the
differential degradation, the inverted-U **and** the position-decay result
with no representation-quality mechanism at all.

It is the strongest untested rival. Neither completed control touches it:

- The R2 calibration probe rescales logits; it leaves block selection, and
  therefore realised distances, invariant by construction.
- The 224 GPU-h dropout control was cancelled precisely because unstructured
  dropout deletes no contiguous blocks, so it cannot discriminate R1.

### Two-stage design (eval-only, no training)

**Stage 1 — instrumentation (~1h, describes but cannot refute).** Log the
block indices MoBA's top-k gate selects per (arm, budget, corpus), convert to
query–key distances, and compare distributions across arms. Hook: the top-k
gate in `_build_block_mask` in `sparseatt/moba_attention.py`. If Dense and
Mixed realise *identical* distance profiles at matched budgets, R1 is already
implausible and stage 2 is unnecessary.

**Stage 2 — the discriminating test (~2–4h, real overrun risk).** Build a
distance-matched control selector: choose blocks at random *within distance
strata* so the realised distance profile matches top-k's, while destroying
content-based selection. Then:

- if the Mixed advantage **survives** distance-matching → R1 refuted, the
  effect is content selection;
- if it **vanishes** → R1 explains the result, and the paper's central claim
  needs restating as positional adaptation.

Either outcome is publishable; that is what makes it worth doing properly.

### Why it costs more than it looks

1. A fresh pod must re-verify the MoBA reproduction **before any number is
   trusted** — k=64 → 18.896344592992996, k=4 → 20.42647247825297. This is
   the silent bug that nearly sank the paper.
2. `flex_attention` must run under `torch.compile` or the BlockMask is
   silently ignored and every budget returns identical perplexity. Two false
   starts on the R2 probe came from this.
3. A new selector must be injected in a way that survives compilation —
   monkeypatching after `torch.compile` may never retrace. The R2 probe
   sidestepped this by rescaling parameters; stage 2 cannot, because it must
   genuinely change selection.

Budget a half-day, not an hour. Run stage 1 first and let its result decide
whether stage 2 is needed.
