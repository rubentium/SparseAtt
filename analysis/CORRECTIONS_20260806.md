# CORRECTIONS — verified 2026-08-06, BINDING ON ALL NEW DRAFTS

Every item below was **recomputed from primary data** during this session, not
taken on a reviewer's word. Four independent reviewers (2 models x 2 targets)
converged on several of these. Where a correction changes a number, the
corrected value is authoritative and the old value must not appear anywhere.

---

## C1. The 30k frontier row dropped all PG19 cells  [CONFIRMED BY RECOUNT]

- **Old (wrong):** "Mixed beats Dense 10 of 20 cells at 30k, median +0.8%, best -15.1%"
- **Correct:** **17 of 30 cells**, median **-0.42%**, best **-17.84%**
- Breakdown: arXiv 8/10, FineWeb 2/10, PG19 7/10.
- Verified by enumerating all 30 sparsified cells in `PAPER_CONTEXT.txt` SECTION 1
  `-- context 30k --`. Re-running the count with PG19 excluded reproduces the old
  "10/20, best -15.12%" exactly, which pins the bug.
- **Any strict-Pareto total derived from the 20-cell version is an undercount.**
  Do not reuse "34"; recount over all 30.
- Note this error **understated our own result**.

## C2. "arXiv not measured at 3B" is FALSE  [CONFIRMED, DATA EXISTS]

- Appeared in `CROSS_SCALE_CONTEXT.txt` L969 and propagated into draft tables.
- The data is in `PAPER_CONTEXT.txt` SECTION 1 L153-157 (`arxiv_ood_windows`, 3B).
- Budget-4 ratios: **Dense 2.964** (38.468/12.980), **Mixed 1.738** (22.609/13.006),
  **M2D20 1.849** (23.867/12.907).
- This was a compiler gap (arXiv omitted from the 3B corpus list), not missing data.
- Filling it **completes** the arXiv row at all three scales and strengthens the
  cross-scale claim. `CROSS_SCALE_CONTEXT.txt` has been patched in place.

## C3. Max across-arm throughput spread is 0.499%, not 0.29%  [RECOMPUTED]

- Recomputed over all 15 (deploy, eval_len) cells of SECTION 10.
- **True max = 0.4988%**, at eval_len 16384 / deploy top-k 64:
  dense 45,302.588 vs m2d20 45,528.568 (mixed 45,486.302).
- "0.29%" is wrong wherever it appears (it appeared ~3x).
- 0.497 vs 0.499 is a denominator choice (max vs min); **state the denominator
  once in the appendix and use one value everywhere.**
- The *claim* this supports is unaffected and still holds:
  **budget determines speed; training arm does not.**

## C4. Seed coverage is NOT uniformly n=1  [VERIFIED ON CLUSTER]

- **365M: n=5** genuine training seeds (42-46) in all three arms
  (dense / mixed / m2d20). Verified by resolving checkpoint paths inside the
  result JSONs to distinct run directories.
- **1.2B anneal (M->D): n=2.**
- **3B: n=1.** D->M and Fixed-vs-Resampled controls: **n=1.**
- Result dirs named like `365m_dense_seed44_seed43` are **not** a fallback bug;
  the trailing token is the *eval/sampling* seed, the leading one the training seed.
- Checkpoint dirs matching `*_NAN_*` are **dead runs** and must be excluded.
- Previous drafts **under-sold** their own seed coverage by implying n=1 broadly.
  Describe seed coverage **per tier**, never globally.

## C5. Figure 7 is VALID; its caption was stale  [OBJECTION WITHDRAWN]

- A reviewer initially recommended deleting Figure 7 as invalid. That objection
  was **withdrawn** after re-checking the code.
- `fig7_efficiency` reads SECTION 10 (clean, uncontended, 1 job/GPU), forbids
  fallback, and asserts the throughput null.
- The retracted ~2.4x contended-measurement result is **not** what it plots.
- **Fix the caption, keep the figure.**

## C6. RULER 30k sample size is n=25, not n=50  [CONFIRMED]

- Table captions claiming "50 examples per depth" are wrong for the **nine 30k
  cells**, which are n=25 (see digest L263-264). 8k/16k are unaffected.

## C7. Errata E2 and E3 were themselves proven wrong

- Do not reinstate them. See `PAPER_CONTEXT.txt`.

## C8. Abstract-vs-body numeric contradictions to resolve

Each of these had two different values in the same draft. Recompute from primary
data and use ONE value:
- "38-126%" vs "52-126%" (arms were mixed together). The 3B range is
  **6.9-74.0%**; the 38-126% band is 1.2B / M->D10 only. **Scope every range
  to its tier.**
- "0.9-5% at top-k 15-60" — true range is ~**0.9-10.8%**.
- Intro "1.33x" should be **1.32x** (FineWeb 1.317).

---

# NEW EVIDENCE ADDED 2026-08-06 (was not available to any previous draft)

## N1. Densified `moba_topk` ladder at 16k/30k, 3B  (`SCALE3B_20260802`)

Matched 5-point ladder (1.0 / ~0.5 / 0.25 / 0.125 / 0.0625), all 3 corpora,
18 jobs, 0 failures.

| context | Mixed beats Dense | median delta |
|---|---|---:|
| 16k | **14 of 15** | **-3.93%** |
| 30k | 12 of 15 | -15.15% |

**This retires the "16k is the weakest stratum" claim.** That claim rested on
**FineWeb-only** coverage at 16k (5 selectors x 2 budgets = 10 cells, no arXiv,
no PG19) — and FineWeb is the corpus where all arms sit within ~1%. With the two
missing corpora added, 16k goes from "3 of 10, +0.4%" to "14 of 15, -3.93%".
Frame this as a **coverage correction**, not as a contradiction: nothing
previously measured changed.

## N2. Seeded 365M 16k ladder — U-curve with error bars (`SEED365M_16K_20260806`)

45 jobs (3 arms x 5 seeds x 3 corpora), **0 failures**. Full detail and all
mean±sd tables in **`SEEDED_LADDER_RESULT.md`** — cite that file.

**(a) The U-curve is real and its location is seed-invariant.** Interior optimum
in **45/45** seed-runs, bracketed on both sides. argmin-k has **zero variance**
across the 5 seeds in all 9 arm x corpus cells (arXiv 32/32/32; FineWeb 32/16/16;
PG19 32/16/32 for Dense/Mixed/M2D20). Sparsifying to 25% of blocks *improves*
perplexity over full attention at 16k.

**(b) The finding is a CROSSOVER, not "Mixed wins."** Exact two-sided permutation
test, C(10,5)=252 relabellings, min attainable p=0.0079:

| k | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 128 | **+4.11%** p=.024 | -0.21% ns | **+1.59%** p=.032 |
| 64 | **+3.83%** p=.024 | +1.06% ns | +1.49% ns |
| 32 | +0.52% ns | +0.89% ns | +0.64% ns |
| 16 | **-4.71%** p=.048 | **-1.10%** p=.048 | **-2.32%** p=.008 |
| 8 | **-10.14%** p=.008 | **-4.21%** p=.008 | **-6.59%** p=.008 |

Sign flips at k=32 in **all three** corpora, significant on **both** sides.
Mixed training buys sparsity tolerance at the cost of full-attention quality.

**(c) Variance reduction.** Mixed/M2D20 have ~6-12x lower across-seed sd than
Dense on FineWeb (0.042 / 0.021 vs 0.255 at k=128).

## N3. Harness validated twice against already-published numbers

- 3B 16k FineWeb (k=128/32/16, all arms): matches published to **4 decimal places**.
- 365M 16k PG19 seed42 (full 5-point ladder): matches to **~0.004%**.
- Residual is kernel reduction-order noise. The k-variation also proves sparsity
  is genuinely applied (not silently running dense — a real past bug).

---

# HONESTY CONSTRAINTS — these are not optional

1. **Do not write a blanket "Mixed beats Dense."** The loose-budget sign is
   **scale-dependent**: at 3B Mixed wins at every budget including full; at 365M
   it is *significantly worse* at full budget (+4.11%, p=.024). Only the
   **tight-budget win** and the **crossover** replicate at both scales.
2. **The 3B "14 of 15" is budget-mixed** and its loose end is contradicted at
   365M. Report per-budget.
3. **30k minima are all at the EDGE** (k=15) — the pathological-baseline regime.
   Do **not** present 30k as an efficiency win. The 30k full-attention baselines
   are themselves bad (PG19 Dense full = 66.1 ppl).
4. **M2D20 negative result:** at 30k M2D20 beats Dense in only **3 of 15** cells
   (FineWeb full 33.79 vs Dense 26.86). The anneal degrades at long context.
   Report it.
5. **Multiple comparisons:** 3 corpora x 5 budgets = 15 uncorrected tests per arm
   pair. p=.0079 cells survive Bonferroni within a corpus (5 tests, alpha=.01);
   **p=.0476 cells do not.** Say so.
6. **The permutation test is unpaired.** Seeds share an index across arms but are
   independent runs; pairing is not assumed.
7. **Speedup ceiling is real and bounded:** 1.15x at 8k, rising to 1.55x at 30k.
   The in-span efficiency prize is small; do not oversell it.
8. **Never aggregate the 8k / 16k / 30k rows into one number** — they differ in
   corpus coverage, selector set, and budget grid.
9. `eval/results/` is **gitignored**; all raw TSVs live only on cluster scratch.
