# FIGURE VISUAL REVIEW — figures_v2, rendered-output audit
Reviewer pass: 2026-08-06. All 12 PNGs viewed at full resolution and at crop-zoom.
Scope: what a reviewer/reader SEES. Code correctness is a separate audit.

---

## Verdict

**Not publication-ready.** The science is there, but the figure set has one
disqualifying cross-figure defect (the arm colour mapping is *reused for corpora*
in the two headline figures), several panels with colliding or overlapped text,
one figure whose title contradicts a binding honesty constraint, and — most
seriously — the headline U-curve figure still shows the **n=1, seed-43** version
when an **n=5** seeded result now exists. Roughly 2 days of figure work will fix it.

---

## Per-figure assessment

### fig1_robustness_8k — **B**
*Shows:* PPL vs realized block density, 3 corpora × 3 arms at 8k, with degradation
ratios annotated at the sparse end.

Strengths: the cleanest figure in the set. Redundant encoding (colour + marker +
line), human-readable arm names ("Mixed→Dense 20%"), log x-axis explicitly marked
"(log, dense → sparse)", ratio annotations colour-matched to their curves.

Defects / fixes:
- **Red/green pair (Mixed #d62728 vs M2D20 #2ca02c) is the classic deuteranope
  failure.** The two curves also *sit on top of each other* in all three panels —
  exactly the case where hue is doing all the work. Markers (square vs triangle)
  save it, barely, but at 3.3 in the markers are ~4 pt. Fix: recolour to
  Okabe–Ito — Dense `#0072B2`, Mixed `#D55E00` (vermillion), M2D20 `#009E73`
  (bluish-green) — and increase marker size to 6 pt with white edge.
- Three panels have **three different y-ranges** (25–50, 10–18, 13–38) with no
  shared axis and no warning. A reader will read the arXiv panel's steeper visual
  slope as a bigger effect. Fix: either add "note: independent y-scales" to the
  caption, or replot as ratio-to-own-full-attention (as fig10 does) so all three
  panels share 1.0-anchored limits.
- Y-axis has no unit qualifier beyond "Perplexity (lower is better)". State the
  corpus/window count.
- The `1.88×` / `1.39×` / `1.33×` annotations are unexplained in-figure — a
  reader cannot tell these are *degradation ratios vs that arm's own full
  attention*. Add "×= PPL at tightest budget ÷ own full attention" as a sub-label.
- Legend appears only in panel 1 (correct — don't repeat it).

*Verdict: load-bearing, keep, recolour.*

### fig2_context_scaling — **B−**
*Shows:* PG19 PPL vs block density at eval 8k / 16k / 30k — dense deployment
collapses out of span.

Defects / fixes:
- Same red/green problem.
- **Panel 3 (30k) is the whole point and it is the least legible**: the Dense and
  M2D20 curves start at 66 and 63 and crash, compressing everything else into the
  bottom third. Fix: log y-axis on panel 3, or a broken axis.
- The grey annotation "dense deploy collapses beyond the trained span" sits at
  top-right in panel 3 **directly over the plot region** and nearly touches the
  Dense curve's first point. Fix: `loc` it in the lower-right dead space or move
  to the caption.
- **Panel 3's x-range differs from panels 1–2** (extends to ~0.07 vs 0.09) so
  vertically-aligned points are not at the same density. Fix: `sharex=True`.
- Y-axis units differ per panel again (25–50 / 27–47 / 28–66) — same complaint.
- Only PG19 is shown but the panel titles say only "Evaluation context 8k". The
  corpus is buried in the y-label. Put "PG19" in the suptitle.

*Verdict: keep, but it substantially overlaps fig1 (panel 1 of fig2 ≈ panel 1 of
fig1). Merge candidate — see cut list.*

### fig3_position_decay — **B**
*Shows:* per-position PPL at 30k under dense deployment, FineWeb only, with the
8k training-span line marked.

Strengths: the 8k span marker with rotated inline label is genuinely good; log y
is labelled "(log)"; the story (collapse starts right at the span boundary) reads
in one second.

Defects / fixes:
- **Single-panel figure occupying a full float.** At 1204×765 it is the smallest
  figure and the least dense. It is one corpus (FineWeb) and one context (30k) —
  a 3-panel version (arXiv/FineWeb/PG19) would cost the same page area and be 3×
  the evidence, or it belongs in the appendix.
- Legend sits **inside the plot at mid-left, overlapping the Mixed curve's flat
  region** near x≈5000–13000. Fix: `loc='upper left'` (that region is empty) or
  `bbox_to_anchor` outside.
- X-axis "Token position" has no unit — should be "Token position (tokens)" and
  ideally ticks at 8k/16k/24k/30k rather than 5000/10000/…, so the reader can map
  to the context labels used everywhere else.
- Y-label "Perplexity in position bin (log)" — bin width is never stated. Add
  "(4096-token bins)" or whatever it is.
- M2D20 (green) is **worse than Dense** here, which is an important negative
  result (matches honesty constraint #4) but the title says nothing about it.
  Retitle: "…dense deployment; the anneal does not rescue extrapolation."

### fig4_selector_transfer — **D**
*Shows:* PPL at tightest budget for 5 held-out selectors × 3 arms, at 8k and 30k,
with each arm's dense deployment as a hatched overlay.

This is the most confusing figure in the set. The overlaid solid/hatched bars are
**visually indistinguishable from stacked bars**, and a reader's first reading of
the 8k panel is "the coloured bit is an increment on top of the hatched bit,"
which is wrong — they are two independent measurements sharing a baseline of 0.

Defects / fixes:
- **Replace the overlay with paired side-by-side bars** (sparse vs dense deploy,
  2 bars per arm), or better: plot the *ratio* sparse÷dense as a single bar per
  arm with a 1.0 reference line. That is the actual claim.
- **Legend in the 8k panel sits on top of the Dense/Mixed/M2D20 bars at
  x=MoBA/Sink+Local**, bottom-centre. Fix: `loc='upper left'` — the top-left of
  the 8k panel is empty above y=29.5 — or move outside with `ncol=3` under the
  x-axis.
- **The 30k panel has no legend at all.** Standalone-illegible.
- The grey annotation in the 30k panel ("at 30k the sparse selector beats that
  arm's own dense deployment") **runs straight through the H2O/Quest hatched
  bars** and the word "dense" is unreadable against the hatching. Move it to the
  caption.
- 8k panel y starts at 0 (good) but the **entire signal lives between 25 and 30**
  — 85% of the panel is empty bar body. This is the rare case where a broken axis
  or a zoomed inset is justified; as drawn the 8k differences are invisible.
- Two panels have **wildly different y-limits** (0–30 vs 0–67) with no visual cue.
- Selector names are properly capitalised (H2O, Quest, Sliding, MoBA, Sink+Local) —
  good, and inconsistent with fig5 which uses `sink_local`/`h2o`.

### fig5_seed_forest — **C−**
*Shows:* 30-row forest plot of paired relative PPL improvement of Mixed over Dense
at 30k, 365M, with 95% bootstrap CIs; blue = favours Dense, red = favours Mixed.

Strengths: this is the *right chart type* for this data, the per-row `(n=4)`/`(n=5)`
annotations are exactly the honesty the paper needs, the zero line is drawn, and
the inset box explaining the p-value floor (1/16 = 0.0625) is a genuinely
excellent piece of statistical candour.

Defects / fixes:
- **The explanatory text box overlaps the bottom two rows' CIs** (`pg19 · quest ·
  topk=240` and `pg19 · sliding · topk=240`) — the final row's marker and interval
  are partly hidden behind it, and the last row's CI is **clipped at the right
  axis edge**. Fix: `ax.set_xlim(-16, 18)` and move the box to the empty
  upper-right quadrant, or render it as figure text below the axes.
- **Raw identifiers everywhere**: `arxiv`, `fineweb`, `pg19`, `h2o`, `sink_local`,
  `topk=30`. Should be `arXiv`, `FineWeb`, `PG19`, `H2O`, `Sink+Local`,
  `top-k = 30` — matching fig4's own capitalisation.
- **Title says "Paired across training seeds" — this contradicts the binding
  honesty constraint** that the seed test is *unpaired* (CORRECTIONS §N2 note 6 /
  SEEDED_LADDER §4: "seeds share an index across arms but are independent runs;
  we do not assume pairing"). The x-label repeats "Paired relative PPL
  improvement". Either the figure computes something different from the reported
  test, or the label is wrong. **Fix the wording to match the unpaired test**;
  as drawn this is a factual inconsistency a referee will catch.
- Rows are **grouped by top-k but the grouping is implicit** — you have to read
  30 labels to notice the four blocks. Add horizontal separators or a grouped
  y-axis with a `topk=30 / 60 / 120 / 240` bracket label on the left.
- **Does it overstate precision?** Mostly no — n is per-row and bootstrap CIs on
  n=4–5 are honestly wide. But bootstrap CIs at n=4 are near-meaningless and the
  figure gives them the same visual authority as everything else. Add a note that
  n≤5 CIs are indicative.
- **Aspect ratio 1690×1943 is portrait and unique in the set** — it will consume
  a full page. This is the strongest argument for moving it to the appendix.
- Red/blue by sign is colourblind-safe. Good.

### fig6_ruler_floor — **D+**
*Shows:* RULER at 8k, 3 tasks × 2 metrics, against a needle-removed floor control.

Defects / fixes:
- **The top-middle panel is completely empty** — an entire panel devoted to
  "exact match = 0.000 for every arm and budget", drawn on a 0–1.0 axis. That is
  1/6 of the figure area carrying one sentence. Delete the panel and state it in
  the caption or as a footnote in the multi-key panel.
- **Top-right (Variable tracking) has y-limits 0–0.010 for a single 0.008 bar.**
  This is a textbook axis-exaggeration: a value that is *statistically zero* is
  rendered as a bar filling 80% of the panel. A reader glancing at the row sees
  three panels with big bars. Fix: set all three top panels to a common 0–0.35
  y-limit; the variable-tracking bar then correctly vanishes, which is the point.
- **Six panels at single-column width is mush.** Tick labels are already ~7 pt at
  full res; at 3.3 in they will be sub-4 pt. This figure needs double-column or
  needs to lose two panels.
- Red/green arm pair again, and here there are **no markers to fall back on** —
  bars are hue-only apart from the hatch, which encodes something else entirely
  (the floor). A deuteranope cannot separate Mixed from M2D20 in any bar panel.
  **This is the single worst colourblind failure in the set.** Fix: Okabe–Ito, or
  add a distinct hatch per arm and reserve solid/outline for the floor.
- The hatched "floor" overlay has the same ambiguity as fig4 — reads as stacked.
- C6 constraint: the n per depth differs by context; nothing in the figure states
  n. Add "n = 50 per depth (8k)".

### fig6b_ruler_context — **C**
*Shows:* NIAH multi-key across 8k / 16k / 30k, exact match and token accuracy.

Defects / fixes:
- **The three top panels have y-limits 0.35, 0.30, and 0.040.** The suptitle even
  says budgets "are never pooled across panels" — but the *y-axes* are also not
  pooled, and that is the misleading part. The 30k panel's bars look comparable in
  height to the 8k panel's while representing values ~8× smaller. A reader
  skimming will conclude 30k retrieval works. **Fix: share y across the top row
  (0–0.30) and add a zoomed inset for 30k if the detail matters.** As drawn this
  is the most quantitatively misleading panel in the paper.
- Same for the bottom row (0.8 / 0.8 / 0.6).
- Missing bars (Dense at 30k/k=120) are **silently absent** rather than shown as
  zero — reads as missing data. Draw a zero-height bar with a tick or a "0" label.
- Red/green, hue-only, as fig6.
- Substantially redundant with fig6: the 8k column of fig6b **is** the left column
  of fig6, pixel-for-pixel. Merge.

### fig7_efficiency — **B+ (as a null), C (as drawn)**
*Shows:* tokens/s vs realized block density at 3 contexts, all 3 arms overlapping.

This *does* make the null visually convincing — the three curves are literally
indistinguishable, y starts at 0, and the suptitle states the measurement
conditions (serial, one idle GPU) and the 0.5% bound. That is the right instinct
and it correctly does **not** suggest a difference exists.

Defects / fixes:
- **The Dense curve is completely invisible** — it is drawn first and fully
  occluded by Mixed and M2D20. The legend shows a blue entry that appears nowhere
  in the plot. A reviewer's first reaction is "where is Dense / did it fail to
  plot?" Fix: draw the arms with progressively larger open markers and
  `alpha=0.7`, or offset markers slightly in x, so all three are visibly
  co-located rather than one hiding two.
- **A null needs a residual panel.** The strongest version of this figure is a
  4th panel (or an inset) plotting *percent deviation from the across-arm mean*
  on a ±1% y-axis with a shaded ±0.499% band. That converts "the lines look the
  same at this scale" (weak) into "the spread is bounded at 0.499%" (strong, and
  it is your actual claim). Do this — it is the highest-value single fix in the
  paper.
- The suptitle says "within 0.5%" but CORRECTIONS §C3 fixes the number at
  **0.499% (max) with the denominator stated once**. fig11's title says 0.497%.
  **Two figures state two different values for the same quantity.** Pick one.
- Legend sits at lower-left inside panel 1 in empty space — fine.
- Y-label "Tokens / second" — good; add the hardware (e.g. "1×A100, bs=1") since
  absolute tok/s is meaningless without it.
- Panels have slightly different x-ranges again (`sharex=True`).

### fig8_sampling_stability — **C (content fine, value low)**
*Shows:* PPL at n=12 windows vs n=24 windows, y=x line, 30k.

Defects / fixes:
- Chart type and message are correct and it lands immediately.
- **No encoding of corpus or budget** — 15 points, and you cannot tell which is
  which. If a point *had* deviated you could not diagnose it. Add marker fill or
  size for budget.
- **~55% of the panel is empty** (upper-left and lower-right triangles are
  structurally empty, plus a large gap between the cluster at 29–44 and the
  outlier at 63–66). Fix: log-log axes, or plot *relative shift %* vs
  *PPL at n=12* — a residual plot uses the whole canvas and shows the 2.4% bound
  directly.
- Square aspect (1132×1056) is inconsistent with every other figure.
- This is a **methods sanity check, not a result.** Appendix.

### fig9_passkey — **C+**
*Shows:* passkey retrieval — depth breakdown at 8k full attention, then mean exact
match vs deployment budget at 8k / 16k / 30k.

Strengths: this is the *real* retrieval result and the effect is enormous
(Mixed 0.98 vs Dense 0.39 at 8k dense deploy). Genuinely load-bearing.

Defects / fixes:
- **Panel 1's legend overlaps the Mixed and M2D20 bars at depth 0.3 and 0.5.**
  Concretely: move to `loc='lower right'` (the 0.3/0.5 Dense region is empty) or
  drop the legend from panel 1 entirely since panel 2 carries one.
- **Two legends in one figure** (panels 1 and 2), which is redundant and eats
  space. One legend, figure-level, below the axes with `ncol=3`.
- **Panel titles are inconsistent in style and capitalisation**: "8k, full
  attention / Dense finds only a late needle" vs "eval 8k" vs "eval 16k" vs
  "eval 30k / sparsifying beats full attention". Two of four have interpretive
  subtitles, two do not. Standardise: "(a) 8k · by needle depth", "(b) 8k",
  "(c) 16k", "(d) 30k".
- **All axis labels are lowercase** ("passkey exact match", "deployment budget
  (top-k)", "needle depth") while figs 1–7 use sentence case. Inconsistent.
- Panels 2–4 are **line plots over a categorical x-axis whose first category is
  `dense` and whose remaining categories are integers** (dense, 31, 16, 8, 4).
  Connecting "dense" to "31" with a straight line implies an interpolable
  quantity that does not exist. Fix: label the first tick "full" (as fig10 does —
  fig10 and fig9 disagree on this term!) and consider a visual break between the
  full-attention point and the sparse ladder.
- Panels 2–4 share y (0–1.0) — **good**, and it correctly shows the 30k panel is
  nearly flat at zero. Keep that.
- `niah_*/vt` appears in the suptitle — **raw code identifiers in a published
  figure**. Write "all NIAH and variable-tracking exact match is a uniform 0.000".
- 3041×765 is the widest figure in the set; 4 panels this wide will be scaled
  down hard in a double-column layout and the depth-panel ticks will suffer.

### fig10_g2_365m_ucurve — **C− (and it is a headline figure)**
*Shows:* 365M, eval 30,720, PPL ÷ own full attention vs deployment budget, Dense
vs Mixed on arXiv and PG19, plus a Dense/Mixed ratio panel.

Judged hard, as instructed. The U-curve *is* legible as a U in panels 1 and 2 —
that part works, and normalising to each arm's own full attention with a 1.0
reference line is the right transform. But:

- **The title says "seed 43, n = 1".** You now have a **n=5, 45/45-job seeded
  ladder** (`SEEDED_LADDER_RESULT.md`) showing the interior optimum in 45/45
  seed-runs with *zero variance in argmin-k*. **The paper's headline figure is
  the weakest available version of the headline result.** Replot fig10 from the
  seeded data with mean ± sd ribbons and the argmin annotated. This is the single
  highest-impact change available. As it stands, a reviewer sees "n = 1" on the
  headline figure and stops reading.
- **Colour semantics flip between panels of the same figure.** Panels 1–2: blue =
  Dense, red = Mixed. Panel 3: blue = arXiv, orange = PG19. *Blue means two
  different things 4 cm apart.* Fix: keep arms as blue/orange-red in panels 1–2
  and encode corpora in panel 3 by **linestyle or marker on a neutral colour**,
  or drop panel 3 entirely (see next point).
- **Panel 3 is derivable by eye from panels 1–2** and carries no new information —
  it is the ratio of two curves already plotted. Cutting it buys 33% of the
  figure's width and removes the colour collision. Cut it.
- FineWeb is **missing** with no explanation; panels 1–2 are arXiv and PG19 only.
  FineWeb is where the arms are within ~1% — omitting it looks like cherry-picking.
  Either include it (3 panels, one per corpus, arms as colour) or say why.
- Panels 1 and 2 have **different y-limits** (0.74–1.55 vs 0.735–1.005) for the
  *same normalised quantity*. Since both are ratios to 1.0, they should share
  limits — otherwise the arXiv Dense blow-up and the PG19 curves are not visually
  comparable, which is precisely the comparison the title invites.
- X-axis is categorical (`full, 120, 60, 30, 15`) drawn with a connecting line at
  even spacing — the budget halves each step, so even spacing is defensible
  (log-like), but say so: label it "deployment budget (top-k, log-spaced)".
- Title is a single 130-character line at the top of a 2680 px strip; at print
  size it will be ~5 pt. Move the parenthetical to the caption.
- Only 2 arms — M2D20 is absent here but present in figs 1–9. Unexplained.

### fig11_cost_quality — **D+ (and it is the other headline figure)**
*Shows:* (a) in-span 8k quality-vs-speedup frontier, (b) out-of-span 30k frontier,
(c) "exchange rate" — % perplexity paid per 1% throughput gained.

Judged hardest. This figure has the paper's best idea and its worst execution.

- **CATASTROPHIC ENCODING COLLISION.** Panels (a)/(b) use **blue = arXiv,
  red = FineWeb, green = PG19**. In figs 1–9, **blue = Dense, red = Mixed,
  green = M2D20**. The same three colours mean arms in nine figures and corpora
  in the headline figure. Worse, panel (c) of this same figure introduces a
  **third** mapping: grey = Dense-trained, green = Mixed-trained — so green means
  M2D20 (figs 1–9), PG19 (fig11 a/b), and Mixed (fig11 c). A reader who has built
  the arm mapping over ten pages will misread this figure on sight.
  **Fix:** corpora → marker shape and linestyle only, on a single neutral colour
  ramp (or three sequential blues); arms → the established Dense/Mixed colours.
  Panel (c) must use the same arm colours as everywhere else.
- Panels (a)/(b) additionally encode arm as **solid vs dashed of the same hue** —
  so the reader must track hue=corpus × dash=arm × star=Pareto simultaneously.
  Six lines in panel (a) with a **6-entry legend using "·" separators** at ~6 pt.
  At 3.3 in this is unreadable. Split into two panels (one per arm) or plot only
  the arm difference.
- **Panel (c) x tick labels physically collide.** Verified at crop-zoom: the four
  FineWeb labels overlap into "FineWebFineWebFineWebFineWeb" — the k=31 and k=16
  labels are unreadable. Fix: rotate 45°, or group with a two-level axis (corpus
  as a bracket below, k as the tick), or use 3 sub-panels of 4 bars.
- **Panel (c) is a grouped bar chart with 24 bars in a single-column-width panel.**
  Bar widths will be <2 pt at print size. This panel needs its own figure or needs
  to become a 3×4 small-multiple.
- The suptitle is a **single 200-character line** spanning 3145 px at what will be
  ~4.5 pt in print — completely unreadable. It also contains the substantive
  claims ("34 across all selectors"). Move to caption.
- Panel (b) shows **only arXiv and FineWeb — PG19 is missing** while panel (a) has
  all three. Unexplained asymmetry in a headline figure.
- Panel (b)'s "Dense @ full attention" dotted reference line at 1.0 is **outside
  the data range** (all curves are 0.4–0.75), so the top 30% of the panel is empty
  whitespace holding one dotted line and its label. Either clip the y-axis and put
  the reference in the caption, or annotate the gap.
- **Stars overlap the data markers they annotate** in both panels — in (a) the
  green star at x≈1.04 sits directly on the PG19 marker and the two shapes merge
  into an unreadable blob. Fix: offset the star vertically by ~0.005 and connect
  with a hairline, or use an open ring around the marker.
- The claim "arm-independent to within 0.497%" conflicts with fig7's "0.5%" and
  CORRECTIONS' authoritative **0.499%**. Fix globally.
- Panel (c) bars correctly start at 0 and correctly show negative values below the
  axis — that part is right.
- Panel (a) y-axis 1.0–1.5 with the interesting action all between 1.00 and 1.10:
  the in-span story is squashed by the single arXiv Dense point at 1.47.
  Consider log y or a separate zoom.
- Axis labels are good ("speedup vs full attention (measured tok/s)").

---

## Cross-cutting issues

1. **Arm colour mapping is NOT consistent across the 12 figures.** Verified in the
   generator: figs 1–9 use `#1f77b4` Dense / `#d62728` Mixed / `#2ca02c` M2D20;
   fig10 keeps blue/red for arms **but reuses blue for arXiv in its own panel 3**;
   fig11 reassigns blue/red/green to **arXiv/FineWeb/PG19** and then uses
   **grey/green for Dense/Mixed** in panel (c). Three conflicting mappings for the
   same three colours, two of them in the headline figures. This is the most
   serious readability defect in the set and must be fixed before submission.

2. **Red/green is the primary arm distinction in 9 of 12 figures.** ~8% of male
   reviewers cannot separate Mixed from M2D20. The line figures (1, 2, 3, 7, 9)
   survive on markers; the **bar figures (4, 6, 6b) do not** — they are hue-only
   and are unreadable to a deuteranope. Switch the whole set to Okabe–Ito
   (`#0072B2` / `#D55E00` / `#009E73`) and add per-arm hatching to all bar charts.

3. **Panel y-limits are almost never shared** (figs 1, 2, 4, 6, 6b, 10), including
   in figures whose entire point is a cross-panel comparison. fig6b is the worst
   offender (0.35 / 0.30 / 0.040 across contexts). Add `sharey=True` where the
   quantity is the same, and say "independent scales" in the caption where it is not.

4. **One number, three values.** "0.5%" (fig7 title), "0.497%" (fig11 title),
   "0.499%" (CORRECTIONS §C3, authoritative). Fix everywhere and state the
   denominator once.

5. **Raw code identifiers leak into rendered output:** `niah_*/vt` (fig9 suptitle),
   `sink_local`, `h2o`, `arxiv`, `fineweb`, `pg19`, `topk=30` (fig5 y-labels),
   `moba_topk`/`quest` (fig11 panel titles). fig4 gets this right (H2O, Quest,
   Sink+Local) — apply fig4's naming everywhere. Arm names are handled well
   ("Mixed→Dense 20%") — keep that, never print `m2d20`.

6. **Terminology drift for the same x-tick:** fig10 calls full attention "full",
   fig9 calls it "dense", fig11 calls it "Dense @ full attention". Pick one.

7. **Suptitles are doing caption work.** figs 9, 10, 11 have 130–200 character
   single-line suptitles that will render at 4–5 pt. Titles should be ≤60
   characters; move claims, sample sizes and conditions to captions.

8. **Uncertainty is shown in exactly one figure (fig5).** Everything else is drawn
   as clean deterministic lines. fig10 at least *says* n=1; figs 1, 2, 3, 6, 6b,
   9, 11 show no uncertainty and no n at all, which implicitly claims a precision
   the 3B (n=1) and control (n=1) tiers do not have. **Every figure needs its n
   and its tier on the face of the plot**, per CORRECTIONS §C4 ("describe seed
   coverage per tier, never globally").

9. **Inconsistent figure dimensions:** 1132×1056 (fig8, square), 1204×765 (fig3),
   1690×1943 (fig5, portrait), 2406–2463×756–1314, 3145×838 (fig11). No consistent
   column width. Standardise on two widths (single ≈ 3.3 in, double ≈ 7 in) and
   render at those sizes to check font legibility, rather than downscaling.

10. **Legends sit inside the axes and collide with data in figs 3, 4, 9.** All
    three have empty regions available.

---

## Cut list (ranked — the paper is over length)

1. **fig8_sampling_stability → APPENDIX.** A methods sanity check, not a result.
   The claim ("max shift 2.4%, all rankings preserved") is one sentence of text.
   Cheapest full float to reclaim. **Cut from main body.**
2. **fig6_ruler_floor → APPENDIX, and merge with fig6b.** fig6's 8k column is
   duplicated exactly as fig6b's 8k column, and one of fig6's six panels is
   *empty*. Keep one RULER figure in the main body (the fig6b context sweep,
   fixed), move the floor-control decomposition to the appendix. **Saves a full
   double-column float.**
3. **fig5_seed_forest → APPENDIX.** Portrait, full-page, 30 rows, n=4–5 bootstrap
   CIs. The main body needs *one* seed statement, and the new n=5 seeded U-curve
   (fig10 replot) makes it far better than this 30k forest does. Keep the forest
   as appendix support. **Saves the single largest float in the paper.**
4. **fig2_context_scaling → MERGE INTO fig1.** fig2 panel 1 (PG19 @ 8k) is
   literally fig1 panel 1. Recast as one 2×3 figure: rows = {8k in-span, 30k
   out-of-span}, columns = corpora. Saves one float and strengthens both.
5. **fig10 panel (c) → CUT.** Ratio of two curves already plotted; removing it
   also removes the within-figure colour collision.
6. **fig3_position_decay → keep but shrink,** or fold into the fig1/fig2 merge as
   a fourth panel. It is one corpus and currently owns a full float.

**Load-bearing — must stay in the main body, no exceptions:**
`fig1` (the core robustness claim), `fig9` (the only real retrieval result, and a
large effect), `fig10` (headline U-curve — **replotted at n=5**), `fig11` (headline
cost/quality — **rebuilt**), `fig7` (the throughput null; small, cheap, and it is
what licenses "matched budget = matched speed" in fig11).

Net: this cut list reclaims roughly **3 full floats** (≈1.5–2 pages) while
*improving* the remaining figures.

---

## Top 5 fixes (ordered by impact)

1. **Replot fig10 from the n=5 seeded ladder.** Mean ± sd ribbon per arm, argmin-k
   annotated, "interior optimum in 45/45 seed-runs" on the face of the plot. The
   headline figure currently reads "n = 1, seed 43" while an n=5 result sits in
   `SEEDED_LADDER_RESULT.md`. Nothing else you can do buys as much reviewer
   confidence. While you are in there: drop panel (c), add FineWeb, share y-limits.

2. **Impose ONE colour mapping across all 12 figures.** Arms only:
   Dense `#0072B2` ●, Mixed `#D55E00` ■, M2D20 `#009E73` ▲ (Okabe–Ito, greyscale-
   separable, deuteranope-safe). **Corpora must never use those three colours** —
   encode corpora by panel, marker, or linestyle. This alone fixes fig11's worst
   defect, fig10's within-figure flip, and the red/green failure in figs 4/6/6b.

3. **Rebuild fig11.** Split panel (c) into its own figure or a 3×4 small-multiple
   with rotated/two-level tick labels (the FineWeb labels currently overlap into
   an unreadable blob). Reduce panels (a)/(b) to one line per arm with corpora as
   separate panels. Move the 200-character suptitle into the caption. Offset the
   Pareto stars off their markers. Add PG19 to panel (b) or explain its absence.

4. **Add a residual/null panel to fig7 and make Dense visible.** A ±1% deviation
   panel with a shaded ±0.499% band converts a "the lines overlap" argument into a
   quantitative bound. Currently the Dense curve is 100% occluded and its legend
   entry points at nothing visible — which reads as a plotting failure, not a null.

5. **Fix axis-scale honesty and label collisions in the bar figures.** Share the
   y-limits across fig6b's top row (0.040 vs 0.35 makes near-zero 30k retrieval
   look substantial); give fig6's variable-tracking panel a real scale instead of
   0–0.010; replace fig4's overlaid solid/hatched bars with paired bars or a
   ratio; move the legends in figs 3, 4 and 9 off the data; extend fig5's x-limit
   and relocate its text box off the bottom two rows.

**Also, before submission:** reconcile fig5's "Paired across training seeds" title
with the binding constraint that the test is **unpaired**, and unify
0.5% / 0.497% / 0.499% to the authoritative **0.499%**.
