# FIGURE CODE AUDIT — `analysis/make_paper_figures.py`

**Audited artifact:** `h100-train-4-gpu-0-11:/mloscratch/homes/navasard/sparse/SparseAtt/analysis/make_paper_figures.py`
(1,122 lines, 43,162 bytes, mtime 2026-08-06 21:11). Byte-identical to the local copy
`files/make_paper_figures.py` (`diff` → no differences), so all line numbers below apply to both.
Read-only audit; nothing was modified. Evidence base: `PAPER_CONTEXT.txt` (SECTION 1, SECTION 10,
SECTION 11, ERRATA E1–E8), `CORRECTIONS_20260806.md`, `COST_QUALITY_FRONTIER.md`,
`SEEDED_LADDER_RESULT.md`, `G2_RESULT.md`, plus the raw TSVs on cluster scratch.

---

## Verdict

**NO — not safe to publish as-is.** Four figures (`fig11`, `fig9`, `fig6`, `fig5`) will put a
demonstrably wrong number or a retracted claim into the paper; `fig11` reproduces the *exact*
PG19-dropping bug that CORRECTIONS item C1 was written to fix.

**Counts:** 5 CRITICAL · 9 HIGH · 11 MEDIUM/LOW · 22 items verified correct.

---

## CRITICAL — wrong numbers that reach the page

### C-1. `fig11_cost_quality`: `FRONTIER_30K` drops all of PG19 — this *is* the C1 bug, still live

Lines **987–992**:

```python
# out-of-span 30k, selector quest
FRONTIER_30K = {
    "arxiv":   [(240, "dense", 29.194, 21.836), (60, "60", 17.557, 15.509),
                (30, "30", 14.751, 14.055)],
    "fineweb": [(240, "dense", 26.860, 19.421), (60, "60", 13.064, 12.593),
                (30, "30", 10.961, 11.418)],
}
```

There is no `"pg19"` key. `PAPER_CONTEXT.txt` SECTION 1 `-- context 30k --` (L96–150) contains a
complete PG19 × quest row set. The smoking gun that this is an omission and not a design choice:
`FRONTIER_COLORS` on line **994** *does* define `"pg19": "#2a9d5c"` — the colour was kept, the data
was dropped. This is structurally identical to the aggregation bug C1 documents ("silently dropped
all ten PG19 cells").

Correct values from SECTION 1 (Dense / Mixed, selector `quest`, 30k):

| topk | PG19 Dense | PG19 Mixed |
|---|---:|---:|
| 240 (full) | 66.103 | 43.565 |
| 60 | 36.028 | 32.403 |
| 30 | 28.595 | 29.730 |

**Downstream numeric damage:** `_frontier_panel` counts Pareto stars at lines **1024–1029**. With
PG19 absent, panel (b) yields 4 stars; with PG19 restored it yields 6 (PG19 quest 60 → 32.403 and
quest 30 → 29.730 are both far below Dense@full 66.103 and both faster). The number `{n_pareto}`
printed in the suptitle (line **1077**) is therefore **6 today and should be 8**.

**Fix:** add to `FRONTIER_30K`
`"pg19": [(240, "dense", 66.103, 43.565), (60, "60", 36.028, 32.403), (30, "30", 28.595, 29.730)]`.

### C-2. `fig11_cost_quality`: `TOTAL_PARETO_WINS = 34` is a forbidden stale constant

Line **999**: `TOTAL_PARETO_WINS = 34`, rendered into the suptitle at line **1077**
(`f"...{TOTAL_PARETO_WINS} across all selectors, corpora and contexts"`).

`CORRECTIONS_20260806.md` C1 is explicit: *"Any strict-Pareto total derived from the 20-cell
version is an undercount. **Do not reuse '34'**; recount over all 30."* The code comment on lines
997–998 asserts it was "counted across every selector, corpus and context in SECTION 1" — per the
audit rules, that comment is not evidence, and C1 says the provenance is the 20-cell count.

**Wrong value:** 34. **Correct value:** unknown to this audit — it must be recomputed over all 30
sparsified 30k cells (arXiv 8/10, FineWeb 2/10, PG19 7/10 = 17/30 beat Dense at matched budget) plus
the 8k and 16k strata. **Fix:** recount programmatically from SECTION 1 rather than hardcoding, or
remove the clause from the suptitle until recounted. Publishing "34" is a known undercount.

### C-3. `fig9_passkey`: suptitle asserts a null that the data contradicts (reinstates retracted E2)

Line **871**: `"All niah_*/vt exact match is a uniform 0.000 null."`

This is `PAPER_CONTEXT.txt` erratum **E2/E8** verbatim — and `CORRECTIONS_20260806.md` **C7** states
*"Errata E2 and E3 were themselves proven wrong. Do not reinstate them."*

Recomputed directly from `SCALE3B_20260802/*/ruler/*.tsv` (excluding `_floor`): **96 rows have
`exact_match > 0`.** Examples:

- `3b_dense`, niah_multikey, 8k, deploy 32, depth 0.9 → **EM = 0.26** (n=50)
- `3b_m2d20`, niah_multikey, 16k, deploy 64, depth 0.7 → **EM = 0.30** (n=50)
- max real niah_multikey EM at 8k = **0.36**; vt reaches **0.04**

**Wrong value:** "uniform 0.000". **Correct:** niah_multivalue EM is a true uniform 0.000; niah_multikey
is *not* (up to 0.36); vt is *not* (up to 0.04). **Fix:** delete the clause, or restate as
"niah_multivalue exact match is a uniform 0.000; niah_multikey and vt are at or near the
needle-removed floor but not identically zero."

### C-4. `fig6_ruler_floor`: hardcoded token-accuracy floor range is wrong

Lines **575–577**:

```python
f"RULER at {ctx} against a needle-removed floor control: exact match has a "
"verified zero floor, but ~0.42-0.48 of\ntoken accuracy is format prediction "
"alone, and variable tracking sits entirely at its floor",
```

Recomputed over every 8k `*_floor.tsv` row (3 arms × 3 tasks × 3 budgets × 5 depths):

| task | floor token_acc range (8k) |
|---|---|
| niah_multikey | 0.368 – 0.460 |
| niah_multivalue | 0.467 – 0.491 |
| vt | 0.402 – 0.456 |
| **all tasks** | **0.368 – 0.491** |

**Wrong value:** "~0.42-0.48". **Correct:** 0.368–0.491 (or state per task). Both ends are wrong,
and the true low end is 0.05 absolute below the printed one.

### C-5. `fig6_ruler_floor`: "variable tracking sits entirely at its floor" is false

Same string, line **577**. Real (needle-present) vt token accuracy at 8k spans **0.400–0.552**;
the vt floor spans **0.402–0.456**. The real maximum exceeds the floor maximum by ~0.10, and vt real
exact match reaches 0.04 where the floor is exactly 0.000. **Fix:** "variable tracking sits close to
its floor (real 0.400–0.552 vs floor 0.402–0.456) and separates no arm."

---

## HIGH — misleading visuals and unsupported statistics

### H-1. `fig5_seed_forest` presents a paired analysis the evidence base forbids

Line **456**: `"Paired across training seeds; bars are 95% bootstrap CIs"`, backed by the paired
difference at lines **407–409** (`rel = (dense[s] - mixed[s]) / dense[s]`).

`SEEDED_LADDER_RESULT.md` honesty constraint 4 and `CORRECTIONS_20260806.md` C4 both state the
seeds are **independent runs** and that pairing must not be assumed ("seeds share an index across
arms but are independent runs; we do not assume pairing"). The figure's headline claim of
*paired* seed-level inference is exactly what the evidence base disallows. The per-cell means are
numerically identical to SECTION 11 (verified), so this is a labelling/inference defect, not a data
defect — but it is the paper's only inferential figure.

### H-2. `fig5_seed_forest` annotation assumes n=5 when 24 of 31 rows are n=4

Lines **459–462**: *"With 5 seeds a two-sided exact sign-flip test has a floor of p = 1/16 = 0.0625"*.

Reproduced the collector against the live TSVs: **7 rows have n=5** (all PG19: dense/240,
h2o/30·60·120, sink_local/30·60·120); **24 rows have n=4** (all quest and sliding cells). For n=4 the
two-sided sign-flip floor is 2/16 = **0.125**, not 0.0625. The annotation is a blanket statement
that is wrong for 77% of the rows it sits next to. (The per-row `n=` in the y-tick labels, line
451, is correct — the annotation contradicts it.)

### H-3. `fig5_seed_forest` — 95% percentile bootstrap CIs at n=4/5 are not defensible

`_boot_ci` (lines **372–379**) draws B=20000 percentile-bootstrap means from 4–5 observations. With
n=4 there are only 4⁴=256 distinct resamples; the percentile interval is severely anti-conservative
and cannot deliver nominal 95% coverage. These are the **only error bars in the entire figure set**,
and the label (line 456) calls them "95% bootstrap CIs" with no caveat. Either switch to the exact
sign-flip / permutation interval already used elsewhere in the project, or label them descriptively
("bootstrap spread, n≤5, not calibrated").

### H-4. `fig1_robustness_8k` silently drops three available corpora — including the only unfavourable one

Line **165**: `corpora = ["pg19", "fineweb", "arxiv"]`.

Six 8k random-ladder corpora exist on disk for all three arms: `arxiv`, `fineweb`
(= fineweb_val_seed42), `fwtail`, `gutenberg`, `pg19`, `pubmed`. The headline robustness figure
shows three. The omitted **gutenberg** is the single corpus where Mixed is materially *worse* than
Dense at full attention:

| gutenberg 8k | full | 31 | 16 | 8 | 4 |
|---|---:|---:|---:|---:|---:|
| Dense | **7.348** | 8.524 | 10.380 | 12.807 | 15.270 |
| Mixed | 8.383 (+14.1%) | 8.423 | 8.958 | 10.044 | 11.612 |

Dropping the corpus with the worst full-attention penalty for Mixed from the headline figure, with
no statement of the selection rule, is a selective-presentation hazard. `pubmed` and `fwtail` are
favourable and also omitted, so the omission is not uniformly self-serving — but the rule must be
stated in the caption, or all six plotted.

### H-5. `fig9_passkey` left panel shows 4 depths while the right panels average 5

Lines **779–784**: `PASSKEY_DEPTH_8K` has four values per arm and `PASSKEY_DEPTHS = [0.3, 0.5, 0.7, 0.9]`.
These match erratum E4 exactly. But `PASSKEY_AGG` (lines 787–796) and the y-label at line **851**
are "mean exact match over 5 depths" (E7). The two panels cannot be reconciled by a reader: the
mean of the four plotted Dense values is 0.4875, while the panel beside it plots 0.390.

Back-solving E7 against E4 recovers the missing depth-0.1 cell: **Dense 0.000 / Mixed 0.930 /
M2D20 0.730**. It is a real measured cell that the figure omits. **Fix:** add depth 0.1 to
`PASSKEY_DEPTH_8K` and `PASSKEY_DEPTHS`, or relabel the right panels "mean over the 4 plotted depths".

### H-6. `fig10_g2_365m_ucurve` right panel excludes the one point where Dense wins

Line **936**: `budgets = [120, 60, 30, 15]` — the full-attention point is dropped from the
"Dense PPL / Mixed PPL" panel titled *"Sparse-exposure advantage grows as the budget tightens"*
(line **946**). At full attention on arXiv the ratio is **36.769 / 40.086 = 0.917**, i.e. Dense wins,
which `G2_RESULT.md` finding 4 calls out explicitly ("At full attention on arXiv, Dense wins…
The Mixed advantage is specific to sparsified deployment"). Excluding the sole sub-1.0 point from an
advantage-ratio panel makes the advantage look unconditional. **Fix:** include the full-attention
point (it strengthens the "grows as budget tightens" reading while staying honest).

### H-7. `fig11_cost_quality` omits the M2D20 arm entirely, including its required negative result

`FRONTIER_8K` / `FRONTIER_30K` (lines 977–992) carry only `(topk, tput_key, dense_ppl, mixed_ppl)`.
SECTION 1 has a third arm column. `COST_QUALITY_FRONTIER.md` and `CORRECTIONS_20260806.md` honesty
constraint 4 require reporting the M2D20 30k degradation (FineWeb full attention **33.801** vs Dense
26.860 — M2D20 beats Dense in only 3 of 15 cells). A cost–quality frontier that shows only the two
arms where the story is good, in a paper with three training arms, is a presentation defect.

### H-8. `fig11_cost_quality` omits the 16k stratum, where the corrected result lives

`fig11` has an 8k panel and a 30k panel only. The 16k stratum is where the biggest *correction* in
the evidence base landed (N1: "3 of 10, +0.4%" → **14 of 15, −3.93%**, a coverage artifact). The
figure set contains no rendering of the corrected 16k frontier and no rendering of the n=5 seeded
16k crossover from `SEEDED_LADDER_RESULT.md` at all — the paper's newest and best-powered result has
no figure.

### H-9. `fig6` / `fig6b`: unequal, unstated sample sizes across panels; no uncertainty anywhere

`load_ruler` (lines **508–528**) reads the `n` column's neighbours but **never reads `n` itself**, so
the figure cannot and does not state it. Verified on disk: 8k and 16k RULER cells are **n=50**;
**30k cells are n=25** (C6). `fig6b` places 8k / 16k / 30k panels side by side with no n annotation,
no error bars, and n=1 training seed. At n=25 the EM quantum is 0.04, so the 30k bars of height
0.04 in the data are single examples. Additionally each panel's EM axis is autoscaled independently
(`ax_em.set_ylim(0, em_max * 1.25)`, line **545**), so equal bar heights across panels mean different
scores. **Fix:** annotate n per panel and use a common 0–1 EM axis, or state the rescaling.

---

## MEDIUM / LOW — formatting, accessibility, reproducibility

- **M-1 (line 88) `DPI = 180`.** Below the 300 dpi print standard. PDFs are vector so they are fine;
  the PNGs are not print-safe.
- **M-2 (lines 66–70) colour palette.** `#1f77b4` / `#d62728` / `#2ca02c` — a red/green pair.
  In the line plots (fig1/2/3/7/10) markers `o`/`s`/`^` disambiguate, but **fig4, fig6, fig6b and
  fig9's left panel are bar charts where colour is the only arm encoding**. All three hues also
  have near-identical luminance, so they collapse in greyscale.
- **M-3 (line 653) `_assert_arm_null(..., tol: float = 0.01)`.** The guard is 1%, but the true worst
  spread is 0.4988% (recomputed, see V-2). The tolerance is 2× the real value; tightening it to
  ~0.6% would make it an actual regression detector rather than a smoke alarm. It does still catch
  the contended data (spread there is >100%).
- **M-4 (lines 964, 1075) `0.497%` vs fig7's computed `0.5%`.** C3 says 0.497 vs 0.499 is a
  min-vs-max denominator choice and *"state the denominator once and use one value everywhere."*
  `fig7` computes `(hi - lo) / lo = 0.4988%` and prints "0.5%"; `fig11` hardcodes "0.497%". Two
  numbers for one quantity in one figure set. Not a wrong number, but a reviewer-visible
  inconsistency. Pick one and state the denominator.
- **M-5 (line 768) `"all rankings preserved"` is a hardcoded claim, not a computed one.**
  I verified it is **true today**: across all 5 budgets the n=12 and n=24 arm orderings are
  identical and max shift is 2.44%. But `worst` is computed while the ranking claim is not, so a
  data refresh can silently falsify the caption.
- **M-6 (line 210 / 226–228) `fig2_context_scaling`.** Three panels, independent linear y-axes, no
  shared scale and no log y. PG19 spans ~26 PPL at 8k and ~66 at 30k; the "collapse" is invisible in
  panel height and only readable from the tick labels.
- **M-7 (lines 282–285) `fig3_position_decay`.** `ax.get_ylim()[1]` is evaluated *before*
  `ax.set_yscale("log")` on line 286, so the "8k training span" annotation is anchored to the
  pre-log autoscale limit.
- **M-8 (line 253) `fig3` hardcodes `["fineweb", "pg19", "arxiv"]`** but only
  `position_30k_*_fineweb.tsv` exists (verified for all three arms). The figure silently degrades to
  a single panel with no warning printed — benign today, but it is the same silent-drop pattern.
- **M-9 (lines 500–505) `_budget_sort` sends `"dense"` to `+inf`,** so full attention is the
  right-most bar in fig6/fig6b, while fig1/fig2/fig7 place dense at the left via `invert_xaxis()`.
  Inconsistent reading direction across the figure set.
- **L-1 (line 331) `fig4` y-label** "Perplexity at tightest budget" describes only the solid bars;
  the hatched full-attention reference bars share the axis. The suptitle explains it, the axis does not.
- **L-2 (lines 6–23) module docstring registry is stale** — it documents fig1–fig8 only and omits
  `fig9_passkey`, `fig10_g2_365m_ucurve` and `fig11_cost_quality`, which are in the `FIGURES` dict
  at lines 1085–1097.

---

## VERIFIED CORRECT — checked against primary evidence and found sound

- **V-1. `fig7_efficiency` reads SECTION 10 and cannot fall back (E5 / C5 resolved).**
  `_load_serial_efficiency` (lines 617–648) scans for `line.startswith("SECTION 10:")` (matches
  `PAPER_CONTEXT.txt` L605) and terminates on the next `SECTION `/`ERRATA` marker. If the file is
  missing it returns `[]` and `fig7` prints a skip message (lines 684–686) — **no `try/except`, no
  fallback, no substitution.** Executed the parser: **45 rows** recovered, exactly 3 arms × 15 cells.
- **V-2. The throughput null is genuinely asserted and matches C3.** `_assert_arm_null` recomputes the
  spread; I ran it: **worst = 0.4988%**, at `eval_len=16384 / deploy=64` (dense 45,302.588 vs m2d20
  45,528.568), which is precisely the cell C3 names. No stale 0.29% anywhere in the file.
- **V-3. The retracted contended data is unreachable.** The contended TSVs still exist at
  `SCALE3B_20260802/_contended_efficiency_backup/` and `<arm>/efficiency/`, but no glob or path in
  the file resolves to them (`load_ruler`'s `RESULTS/*/ruler/*.tsv` returns exactly 30 files, all
  under the three arm directories). Verified by executing the glob on the pod.
- **V-4. All 15 `TPUT` constants (lines 968–972) are exact.** Recomputed the per-arm mean tokens/sec
  from SECTION 10 for every `(eval_len, deploy)` cell: all 15 match the hardcoded values to the
  printed precision (e.g. 8192/dense → 47867.7; 30720/15 → 54240.9).
- **V-5. All 30 `FRONTIER_8K` perplexities (lines 977–985) match SECTION 1 exactly** — arXiv,
  FineWeb and PG19, selector `moba_topk`, topk 64/31/16/8/4, both arms. Zero discrepancies.
- **V-6. All 12 `FRONTIER_30K` perplexities that are *present* match SECTION 1 exactly** (arXiv and
  FineWeb, selector `quest`). The defect in C-1 is omission, not corruption.
- **V-7. `fig11` panel (c) uses the correct — and non-obvious — denominator.** Lines **1057–1067**:
  `d0, m0 = rows[0][2], rows[0][3]`, then `100*(d/d0 - 1)/gain` and `100*(m/m0 - 1)/gain`. Each arm
  is measured against **its own** full-attention baseline, exactly as `COST_QUALITY_FRONTIER.md`
  Result 2 requires. Spot-checked arXiv k=16: gain = +9.376%, Dense **1.06**, Mixed **0.21** —
  reproduces the published table to 2 dp.
- **V-8. `fig11` panels (a)/(b) use the correct baseline for their different question.**
  `base = rows[0][2]` (Dense@full) normalises *both* arms, which is the right convention for a
  "frontier vs the dense baseline" plot and is stated on the axis label (line 1032) and by the
  annotated reference line at y=1.0 (lines 1030–1032).
- **V-9. The Pareto-star predicate is the correct strict definition.** Line **1025**:
  `if m < base and tp[k] > tp["dense"]` — better quality *and* faster than Dense@full. Manually
  enumerated: 2 stars in panel (a) (PG19 moba_topk 31 and 16), consistent with the 4 in-span cells
  `COST_QUALITY_FRONTIER.md` lists across all selectors.
- **V-10. `fig5`'s data pipeline reproduces SECTION 11 exactly.** Executed `collect_365m_paired`'s
  logic against the live TSVs: **31 cells**, identical n and identical means to SECTION 11 (e.g.
  pg19·dense·240 → +6.447% vs the digest's +6.4%; arxiv·sliding·60 → −11.247% vs −11.2%).
- **V-11. `fig5`'s regex does not silently drop arm data.** The 6 unmatched files in
  `FIVESEED_365M_HELDOUT_20260725` are `365m_fixed_s42_*` and `365m_resampled_s42_*` — the
  Fixed-vs-Resampled *controls*, correctly excluded from a Mixed-vs-Dense contrast. Zero legitimate
  dense/mixed files fail the regex, and `sink_local` survives the non-greedy `(\w+?)_30k_` group.
- **V-12. `fig5` budget keys are preserved.** The TSVs really do have `selector` and `deploy_topk`
  columns (header verified), so `r.get("deploy_topk", "")` on line **399** never silently collapses
  budgets into one key.
- **V-13. `fig5`'s sign convention is right.** `rel = (dense - mixed)/dense` with the axis label
  "[>0 favours Mixed]" (line 453) matches SECTION 11's `d_ratio` sign convention.
- **V-14. `fig4_selector_transfer` picks the right two budgets.** `fracs = sorted(d)` ascending, so
  `d[fracs[0]]` is genuinely the *tightest* budget (line 324) and `d.get(1.0, d[fracs[-1]])` is
  genuinely full attention (line 325). Both 8k and 30k selector grids bottom out at
  budget_fraction 0.125 for every selector, so the "tightest" bars are comparable across selectors.
- **V-15. `fig4`'s decision to plot absolute PPL rather than a ratio is correct and correctly
  reasoned** (docstring lines 305–310): at 30k the Dense arm's own dense-deploy baseline is ~66 PPL,
  so ratio-normalising would flatter Dense. Confirmed from SECTION 1 (pg19 dense 240 → 66.100).
- **V-16. Axis inversion is handled correctly in both idioms.** `fig1` uses `sharex=True` and
  inverts exactly once on `axes[0]` with a comment explaining why (lines 200–202); `fig2` and `fig7`
  use independent axes and invert per-axis. No double-inversion anywhere.
- **V-17. `fig6`'s context choice is factually right.** `ctx = "8k"` with the comment "the only
  context where all three tasks were run" — verified on disk: `niah_multivalue` and `vt` exist only
  at 8k; `niah_multikey` exists at 8k/16k/30k.
- **V-18. `fig6b` does not pool incomparable budgets.** Budgets are keyed per context in
  `load_ruler` (line 524, `key = (label, task, ctx, deploy)`) and each panel derives its own budget
  list (line 531). 8k really does use 8/16/32 and 30k really does use 30/60/120 — no shared axis.
- **V-19. The "floor = 0.000, verified" label (lines 571, 602) is true.** Every needle-removed floor
  row across all three tasks, three contexts, three arms and five depths has `exact_match == 0.0`.
  (This is the *floor* claim and is sound — unlike the *real*-data claim in C-3.)
- **V-20. All 20 `G2_365M_30K` values (lines 900–909) match `G2_RESULT.md` exactly,** and the
  right-hand panel's Dense/Mixed ratios reproduce the published column (arXiv 0.974 → 1.128 → 1.290
  → 1.415). `fig10`'s suptitle correctly discloses **n = 1**.
- **V-21. `PASSKEY_DEPTH_8K` and `PASSKEY_AGG` (lines 779–796) match errata E4 and E7 value-for-value.**
  `_passkey_win_count` computes 14 strict + 1 tie from the data rather than hardcoding, and the
  suptitle discloses the split — consistent with E7(a)'s "14 of 15" under the stricter reading.
- **V-22. `fig8_sampling_stability` is sound.** The n=12 and n=24 files genuinely carry
  `windows = 12` and `24`; `worst` is computed from data; axes are square with a y=x identity line
  and matched limits. Independently recomputed: max shift **2.44%**, arm ordering identical at all
  5 budgets.
- **Reproducibility positives:** `_boot_ci` pins `seed=0` (line 373); there is no unpinned jitter
  anywhere; `finish()` (lines 140–147) writes both PNG and PDF with `bbox_inches="tight"`; all
  dict/glob iteration feeds either commutative accumulation or an explicitly sorted list, so figure
  output is deterministic.

---

## Explicitly NOT verified

- **The correct replacement for `TOTAL_PARETO_WINS`.** C1 invalidates 34 but does not publish the
  recount, and the strict-Pareto definition spans strata the evidence base forbids aggregating
  (honesty constraint 8). This must be recomputed by the authors, not guessed.
- **Rendered output.** I did not execute the figure functions (that would write files into the
  results tree); axis/annotation findings M-6, M-7 and H-9 are read from code and data, not from
  inspecting a rendered PDF.
- **Whether the corpus selection in H-4 and the depth omission in H-5 were deliberate.** I can show
  the data exists and is excluded; I cannot show intent.
