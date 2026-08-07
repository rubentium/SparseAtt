Agent is idle (waiting for messages). agent_id: framing-judge, agent_type: general-purpose, status: idle, description: Judge framing reversion, elapsed: 718s, total_turns: 1, model: claude-opus-5

[Turn 0]
# Framing Decision for the Sparse-Attention Paper

**Verdict up front: (c) a specific synthesis — but not the synthesis you are hoping for.** Do **not** revert to the July-19 Resampled framing. Do **not** keep the M→D anneal headline. The defensible paper is a **budget-elasticity / deployment-regret measurement paper whose active ingredient is mask diversity, with the anneal demoted to a knob** — and it is gated on one experiment landing Aug 4 and one that has not been run.

I read all 2,246 digest lines, re-derived every number independently with a parser, and found **three of your premises materially wrong**, one of them fatal to the July-19 revert.

---

## 1. THE FRAMING DECISION

### Recommendation

**Title:** *Deployment Regret: Pretraining Language Models for an Unknown Attention Budget*

**Central claim (one sentence, pre-registered):**
> Pretraining across a distribution of block-sparse masks costs ~2% perplexity at full attention but reduces worst-case deployment regret across a 16× density range from **0.360 to 0.027 nats** at 365M/8k (n=5, native length); the reduction decomposes as **69% from training sparse at all, 25% from mask resampling, and 0% from budget diversity**, and a terminal dense anneal trades regret back for anchor quality along a monotone, single-parameter frontier.

I verified this decomposition myself (365M/8k, 3 corpora × 5 densities, eval **at native 8k**, max-regret in log units):

| arm | max regret (nats) | flatness Δln PPL (16×) | anchor cost vs Dense | n |
|---|---|---|---|---|
| Dense | 0.3595 | 0.756 | 0% | 5 |
| Fixed | 0.1103 | 0.475 | +4.4% | **1** |
| **Resampled** | **0.0273** | 0.399 | +3.1% | **1** |
| **Mixed** | **0.0286** | 0.381 | +2.1% | 5 |
| M→D10 | 0.0371 | 0.410 | +1.8% | 3 |
| M→D20 | 0.0510 | 0.434 | +1.1% | 5 |

This reproduces the constructive review's arithmetic to 3 decimals (0.360/0.110/0.028/0.028/0.051), so that review's numbers are sound. It also **confirms your ladder**: Dense → Fixed is 69% of the total regret reduction, Fixed → Resampled is 25%, Resampled → Mixed is **−0.0013 nats, i.e. Mixed is nominally *worse***. Budget diversity buys nothing on this axis.

### Why not (a), the July-19 Resampled revert

Three reasons, in descending severity.

**(a1) The July-19 headline retrieval claim is not in the data, and the current data points the other way.** The digest contains **zero `random`-selector RULER rows** — the RULER section holds only `dense`, `quest`, `sliding`, `sink_local`, `h2o`, `topk`, `?`. The numbers `0.630`, `0.224`, `0.414`, `0.952` appear nowhere. Worse, the one comparable cell inverts the draft's Table 3 almost perfectly:

| | July-19 draft (Table `tab:passkey`, dense column) | current digest, 365M/8k `('dense','1.0','passkey')` |
|---|---|---|
| Dense | **.028** | **0.436 ± 0.013 (n=5)** |
| Resampled | **.952** | **0.058 (n=1)** |
| MoBA | .368 | 0.061 (n=1) |
| Mixed | .594 | 0.464 ± 0.035 (n=5) |
| M→D20 | — | 0.627 ± 0.108 (n=5) |

That is not drift; that is a sign reversal on the paper's most striking claim. Note the pattern: **every floored arm is an n=1 arm** (Fixed 0.051, Resampled 0.058, MoBA 0.061) and **every non-floored arm is an n≥3 arm**. Retrieval score correlating perfectly with which eval pass produced it is a harness-version artifact, not a finding. Until you re-run passkey for Fixed/Resampled/MoBA under the current harness, **you cannot claim the dissociation in either direction**, and reverting the paper to a framing whose headline rests on it would be reckless.

**(a2) Resampled is the *worst* arm on held-out selectors.** At 365M/8k, absolute PPL under structured selectors (all n=5 except Fixed/Resampled n=1):

| selector | Dense | Mixed | Fixed | Resampled |
|---|---|---|---|---|
| sliding 0.25 | 29.79 | 30.72 | 38.46 | **42.81** |
| quest 0.25 | 31.15 | 31.27 | 43.29 | **40.46** |
| topk 0.25 | 30.25 | 30.52 | 41.65 | **40.07** |
| quest 1.0 | 36.56 | 35.64 | 74.73 | **69.89** |
| sliding 0.5 | 35.81 | 37.53 | 66.85 | **67.39** |

The two constant-budget arms — Fixed and Resampled — degrade 30–90% *below Dense* under selectors they never trained on, while Mixed tracks Dense within ~3%. This is non-monotone in density (Resampled is fine at 0.125, explodes at 0.25), so part of it is a harness bug, but **it is not evidence for Resampled, and a hostile reviewer will find it.** "Selection-robust" is precisely the word the data refuses.

**(a3) Same story on RULER held-out selectors.** Native-30k `niah_multikey` @ 0.125, the cell the constructive review calls the anti-circularity win:

| | sliding | sink_local | h2o |
|---|---|---|---|
| 365M Dense | 0.374 | 0.384 | 0.397 |
| 365M **Mixed** | **0.433** | **0.431** | **0.416** |
| 365M **Resampled** | **0.335** | **0.336** | **0.330** |
| 1.2B Dense | 0.333 | 0.332 | 0.334 |
| 1.2B **Mixed** | **0.423** | **0.428** | **0.420** |
| 1.2B **Resampled** | **0.347** | **0.349** | **0.344** |

Mixed beats Dense 6/6. **Resampled loses to Dense 4/6 and is at the floor at both scales.** Whatever held-out-selector transfer exists belongs to Mixed, not to Resampled. Reverting to Resampled-centric framing throws away the only cross-family evidence you have.

### Why not (b), keep Mixed-elasticity + M→D anneal headline

The anneal is real as a *knob* and dead as a *headline*. At 365M with n=5, M→D20 has the **best anchor** (+1.1% cost) and the **worst regret of the three mask-diverse arms** (0.051 vs 0.027). It is monotone and well-behaved — a genuine Pareto dial — but it never dominates. The two cells where it looked like a free lunch are both compromised:
- **1.2B/30k arXiv full attention: M→D20 9.626 < Dense 9.990.** n=1, and the sibling PG19 cell for the same models is corrupt (Dense 65.112, Fixed 64.454, Resampled 64.747 against a 120-budget value of 19.236 — the anchor is 3.4× the *sparse* value).
- **LongBench**, which you already know died. I re-derived the 365M macro: Dense 3.662 / Mixed 3.347 / M→D20 2.985. Dense wins **5/7 tasks**, ties 1 (sign test p≈0.11). The only task going the other way is `passage_retrieval_en` (Dense 2.152±1.258 vs M→D10 3.028±0.884). At 1.2B **there is no Dense LongBench control at all**, so no scale-reversal claim is possible.

Keeping the anneal as the headline costs you the one thing you have — a clean, multi-seed, monotone decomposition — in exchange for an n=1 cell sitting next to a corrupt one.

### The synthesis, and what it costs / buys

**Costs:** you give up the flashy retrieval dissociation (unsupported), the "beats dense for free" anneal (n=1), and the word "robust" applied to selectors (contradicted). The paper becomes a measurement paper with a decomposition, not a method paper with a win.

**Buys:** every headline number becomes n=5 at native training length, immune to the length-extrapolation objection (R1), backed by a pre-registered metric that cannot be accused of self-normalization, with the anneal as an honest one-parameter frontier and the negatives (LongBench, no efficiency, selector-family decay) reported by you rather than discovered by a reviewer. That is a ~45% COLM paper. The alternatives are ~12%.

**Critically, the synthesis lets you keep the July-19 *insight* without the July-19 *framing*:** say plainly that mask diversity, not budget diversity, is the active ingredient (Fixed 0.110 → Resampled 0.027 → Mixed 0.029), and that budget diversity earns its keep only on held-out-selector transfer (6/6 vs 3/6) and anchor preservation at 1.2B. That is a *better* mechanism story than either previous framing, and it is honest about the fact that the arm named "Mixed" is not winning for the reason its name suggests.

---

## 2. VERIFYING YOUR PREMISES

### (i) Does Resampled really match Mixed? — **Partly. It matches on the one axis you measured and loses on every other.**

| axis | Resampled vs Mixed | verdict |
|---|---|---|
| 365M/8k random-mask regret (n=1 vs 5) | 0.0273 vs 0.0286 | **tie** ✅ |
| 365M/8k flatness | 0.399 vs 0.381 | tie (Mixed slightly flatter) |
| 365M/8k anchor | 18.82/22.34/49.25 vs 18.88/23.39/47.24 | **split**: Resampled better on fineweb+arXiv, ~2 PPL worse on PG19 |
| absolute PPL @ nrb4 | fineweb 24.88=24.88, arXiv 41.69<42.59, **pg19 65.99≫61.72** | split, Mixed wins the worst case |
| native-30k PPL, 1.2B PG19 (120/60) | 17.27/18.30 vs 19.79/20.60 | **Resampled clearly better** ✅ |
| native-30k PPL, 1.2B arXiv (120/60) | 10.39/11.49 vs 10.37/11.31 | tie |
| **held-out structured selectors, 365M/8k** | 40–67 vs 30–37 PPL | **Resampled far worse** ❌ |
| **held-out selectors, RULER native-30k** | 3/6 vs 6/6 beat Dense | **Resampled far worse** ❌ |

Two things you should know that the premise obscures:
- **At native 30k, Resampled and Mixed were never evaluated on the same budget grid.** Resampled/Fixed/Dense ran {120, 60, 31, 16}; Mixed ran {120, 60, 30, 15}. They overlap **only at 120 and 60**. Every deep-sparsity native-30k claim about Resampled-vs-Mixed is currently untestable.
- Your statement "Dense loses the anchor to nobody at 8k" is **false on arXiv**: Resampled 22.343 < Dense 22.536 (n=1). Minor, but it is in your premise table.

### (ii) Is the sliding "null" a floor artifact? — **No. This is your worst finding and the premise is wrong.**

The constructive review's rescue rests on RULER token accuracy at native 30k. But **the native-30k structured-selector PPL suite — which has no floor and no length extrapolation — shows the null even more starkly.** Every arm, every selector, every density, 1.2B/30k, relative to its own full-attention anchor:

| selector @0.125 | Dense | Fixed | Resampled | Mixed | MoBA |
|---|---|---|---|---|---|
| sliding | **+3.8%** | +0.7% | +0.8% | +0.4% | −5.7% |
| quest | +3.1% | −0.7% | −0.6% | −1.1% | −4.9% |

Compare the same models on **random** masks at comparable density (1.2B/30k arXiv, nrb=31): **Dense +112.5% vs Resampled +33.1%** — a 79-percentage-point spread. Under sliding@0.125 the spread is **3 percentage points**. The held-out-family effect is **~4% of the on-family effect**, at native length, with no floor, consistent across 2 scales × 4 selector families × 3 densities.

The honest reading — which is also the *correct* reading and salvageable — is the dose-response one: **structured selectors barely damage any model** (Dense loses only 3.8% under sliding@12.5%), so there is nothing to be robust to. Robustness gains are proportional to how much the selector destroys. That is a testable law and you should plot it. But you must stop asserting that native-30k "separates cleanly." It does not, on PPL.

Two further integrity flags I found in the same suite:
- `h2o` and `sink_local` **improve** PPL by 34–40% versus full attention at every density and every arm. A sparsifying selector cannot do that. These two families are measuring a different effective context and must be quarantined or re-derived.
- The RULER held-out-selector cells are floor/ceiling-bound in both directions: **quest** is at ceiling (all arms 0.877–0.936, no discrimination), **sliding/sink_local/h2o @0.125** are in the 0.33–0.43 band — and Mixed's "winning" value, **0.433**, is *numerically identical to the 0.43–0.44 value every arm and every selector returns in the known-degenerate 8k-trained-at-30k cells*. The review's own floor diagnosis undercuts its own rescue. **K2 is the most likely kill criterion to trigger and it must be run first.**

### (iii) Do the July-19 headline numbers hold?

- **PG19 30k @7.5% density: Resampled 22.84 / Dense 32.98 / Fixed 24.66** — ✅ **EXACT MATCH**, digest lines 85–87: 32.965 / 24.657 / 22.845. This is your single most robust headline number. Caveat: the *dense-anchor column* of that same draft table (16.90/17.33/17.27) does **not** reconcile with the current digest, whose anchors for those three models read 65.112/64.454/64.747 — corrupt. The sparse columns (19.22/22.71/27.26/32.98) match the digest to 3 decimals. So the table is right and the anchor column comes from an eval pass the current digest has since broken. Re-run it.
- **8k ~50% passkey: Resampled 0.630 / Dense 0.060 / MoBA 0.224** — ❌ **NOT FOUND, AND CONTRADICTED.** See §1(a1). No random-selector RULER exists in the digest. The comparable cell reverses the ranking.

### (iv) "15% faster per step than MoBA" — **UNVERIFIABLE from this data.**

The EFFICIENCY section contains **inference tokens/sec only**, and has **no 365M MoBA row at all** (only 1.2B `MoBA-m`). The strings `315`/`370` ms and `samples/s` do not appear. That claim lives only in raw training logs and must be re-measured or dropped. What the digest *does* support:
- At matched deployment density, throughput is **identical across training arms**: 1.2B/30k d=0.075 → Dense 56266 / Fixed 56145 / Resampled 56150; d=1.0 → 33132 / 32922 / 32959. **Spread 0.2%.** This is your iso-realized-FLOP proof — keep the table.
- **MoBA's kernel is faster**: MoBA-m 74937 tok/s @0.0625 vs Mixed 56013 @0.092.
- The `M->D10`/`M->D20` efficiency rows are **unusable**: 90830 ± 48950 (n=2). Two seeds measured on different hardware. Delete or re-measure.

### Premises that DID hold
Your 365M degradation table reproduces exactly (Dense +73.2/+205.1/+82.9; Mixed +31.8/+82.1/+30.7; M→D20 +37.3/+95.0/+37.4); the 16k figures hold; M→D20's 16k anchor does beat Dense on fineweb (19.931 vs 20.724) and PG19 (49.553 vs 50.774) and ties arXiv; the LongBench macro (3.662/3.347/2.985) is exact; and **there is no 1.2B/8k Dense, Fixed, or Resampled run anywhere** — the ARM INVENTORY confirms 1.2B/8k contains only D→M10/20, M→D10/20, Mixed, MoBA-m.

---

## 3. THE JULY-19 DRAFT, CLAIM BY CLAIM

| §  | Claim | Status |
|---|---|---|
| **Title** | "Train Random, Deploy Anywhere: Selection-Robust…" | **CUT.** "Deploy Anywhere" is falsified by the 4%-transfer structured-selector result; "Selection-Robust" is falsified by Resampled's 40–67 PPL under held-out selectors. |
| **Abstract** | "22.84 vs 32.98 vs 24.66" | **KEEP verbatim.** Only fully verified headline. |
| **Abstract** | "0.630 vs 0.060 vs 0.224 passkey" | **CUT.** Not in data; contradicted. |
| **Abstract** | "Mixed improves PPL broadly, fixed-rate resampling stronger on retrieval" | **CUT.** See §4. |
| **Abstract** | "15% faster per step than MoBA" | **CUT** pending re-measurement. |
| **§Intro, conclusion 2** | "Resampled produces much flatter PPL and retrieval curves" | **PPL half SURVIVES** (flatness 0.399 vs Dense 0.756, n=1); **retrieval half CUT.** |
| **§Intro, conclusion 3** | "content routing superior at moderate density" | **SURVIVES and strengthens.** MoBA topk@0.5 15.349 vs M→D20 16.135 at 1.2B/30k. |
| **§Intro, conclusion 4** | "measurably faster than MoBA" | **CUT** (unverifiable + MoBA's inference kernel is faster). |
| **§Method, Δ_sel metric** | selector-sensitivity gap | **KEEP but re-derive.** It is the right metric and it is what shows the 79pt-vs-3pt gradient. Report the gradient, don't hide it. |
| **§Setup** | "resampled models centered near 50% and 65%" | **PROBLEM:** the current 365M/8k ladder has a single Resampled arm (nrb=31/64). Resampled-65 does not exist in the inventory. Reconcile or drop. |
| **§Results 5.1, Table `tab:pg19`** | 30k rows | **KEEP sparse columns; REGENERATE the Dense column** (digest anchors corrupt). |
| | 8k rows (31.01/32.54/32.27/…) | **REGENERATE.** Superseded by the n=5 8k grid (46.59/50.64/50.12/…). Different eval; do not mix. |
| **§5.2 + Table `tab:passkey` + Fig 2** | entire section | **CUT ENTIRELY** pending re-run. Sign-reversed against n=5 data. |
| **§5.3** | "Mixed trades retrieval for broad PPL" | **CUT.** Both halves fail: Mixed does *not* beat Resampled on PPL (regret 0.0286 vs 0.0273), and the retrieval evidence is void. |
| **§5.4** | "selection robustness distinct from routing quality"; "28–79% selector penalty, 3–4× larger" | **WEAKEN HARD.** Re-derive from the native-30k suite; the honest number is 3 percentage points on sliding/quest at 1.2B, not 28–79%. |
| **§5.5 + Fig 5** | RULER multi-key 0.270/0.222/0.170/0.004 | **CUT.** Not in digest; the RULER cells that do exist are floor/ceiling-bound. |
| **§5.6 + Fig 6** | 315 vs 370 ms | **CUT or re-measure.** Fig 6's right panel is self-admittedly transcribed. |
| **§Limitations** | all 8 items | **KEEP, EXPAND.** Add: eval-harness corruption with quarantine list; disjoint budget grids at native 30k; no 1.2B/8k Dense control; no 3B Dense control. |

**Figures:** `fig01` regenerate against the n=5 8k grid; `fig02` **delete**; `fig05` **delete**; `fig06` **delete/re-measure**. **New Figure 1** = the regret-vs-anchor Pareto frontier with per-seed dots — it is the only object that presents this data honestly and it makes the anneal a dial rather than a contested win.

---

## 4. RETRIEVAL vs PPL: DOES THE DISSOCIATION SURVIVE?

**No. It is currently unsupported in both directions, and I would not build on it.**

Scrutinizing hard, as asked:

1. **The draft's version is contradicted by n=5 data.** Draft: Dense .028, Resampled .952. Current: Dense 0.436±0.013 (n=5), Resampled 0.058 (n=1). A near-perfect swap.
2. **The current version has a fatal confound.** In `('dense','1.0','passkey')`, the floored arms are exactly {Fixed 0.051, Resampled 0.058, MoBA 0.061} = exactly the n=1 arms; the healthy arms are exactly {Dense 0.436, Mixed 0.464, M→D10 0.655, M→D20 0.627} = exactly the n≥3 arms. **Score is perfectly confounded with eval-harness vintage.** No causal claim survives that.
3. **The one axis where a dissociation *would* be visible is floor/ceiling-bound.** RULER held-out selectors: quest saturates at 0.88–0.94; sliding/sink/h2o sit in a 0.33–0.43 band that all arms and all selectors return in known-degenerate cells.
4. **There is a weak, opposite-signed hint worth preserving**: among arms measured under the *same* harness pass, retrieval tracks dense exposure monotonically — Dense 0.436 < Mixed 0.464 < M→D20 0.627 < M→D10 0.655. If that survives re-scoring, the finding is "**dense annealing buys retrieval**," which is a *different and better* paper for the anneal than the one you have. It is also consistent with `passage_retrieval_en` on LongBench (Dense 2.152 vs M→D10 3.028) and with 1.2B/8k `passkey` (Mixed 0.704, M→D20 0.586, D→M20 0.334).

**Bottom line:** the dissociation would indeed be a genuinely novel contribution if real — a model whose next-token PPL is fine while its long-range retrieval is destroyed is exactly the kind of result that makes reviewers sit up. **But you cannot claim it on this evidence, and the version you'd be claiming (Resampled retrieves best) is the one the current data most directly refutes.** Re-run passkey + RULER for Fixed/Resampled/MoBA under the *current* harness, with span-level EM and a no-context floor control, before writing a single sentence about it. That is Tier-0 item #1 below.

---

## 5. WHAT TO RUN NEXT (ranked, costed, falsifiable)

Budget model: 365M/44k-step run ≈ 2 days; 1.2B ≈ 1 week; 3B unrepeatable. Eval workers are separate and cheap.

### Tier 0 — eval-only, ~2–4 days, do all of it, it gates everything

| # | Run | Cost | Buys | Falsification condition |
|---|---|---|---|---|
| **0.1** | **Re-run passkey + RULER for Fixed, Resampled, MoBA under the current harness**, span-level EM, no-context and shuffled-context floor controls, all arms same pass | ~60 jobs | Resolves §4 outright. Decides whether the July-19 dissociation exists at all. **Highest value per GPU-hour in the entire plan.** | If Fixed/Resampled come back at 0.4–0.5 (not 0.05), the old table was the artifact and the dissociation is dead permanently → delete §5.2 forever. If the 0.43 band collapses to ~0 under span-EM, all held-out-selector RULER dies → K2. |
| **0.2** | **Integrity audit + quarantine list.** Targets: 1.2B/30k PG19 dense triple (65.112/64.454/64.747); all `('dense','1.0')` selector cells (365M Dense 72.571 vs true 18.54); all structured-selector cells at density ≥0.484 **and 0.25** (Resampled non-monotone: 29.2@0.125 → 42.8@0.25 → 67.4@0.5); entire `h2o`/`sink_local` family (−35% PPL is impossible); all cells with σ/μ>0.3 | ~200 jobs | Kills the discipline objection; you find it before a reviewer does | If >30% of the structured-selector suite is unrecoverable, drop the selector-PPL suite and rest cross-family evidence on the new 2×2 alone |
| **0.3** | **Close the native-30k grid gap**: evaluate Mixed at nrb {31,16} and Resampled/Fixed/Dense at {30,15}, both scales | ~40 jobs | Makes Resampled-vs-Mixed at native 30k *testable at all* — currently they overlap only at 120/60 | If Mixed matches Resampled at nrb16 on PG19 at 1.2B, the last Resampled-specific advantage disappears and the arm can be demoted to an ablation rung |
| **0.4** | **Never-trained perturbation families** (inference-only): random head ablation 10/25/50%, layer drop, KV 4/8-bit quantization, SnapKV | ~120 jobs | Potentially converts the paper into "mask-diverse pretraining induces general representational redundancy" — the total answer to circularity | If Mixed ≈ Dense under head ablation and quantization, the redundancy story is dead; say so and stay a sparse-attention paper |
| **0.5** | **Paired-by-seed stats** + BH-FDR over the pre-registered cell family + per-seed dots everywhere; delete all σ-multiple language | free | Real power for free at the n=5 tier | — |

### Tier 1 — compute

| rank | Run | Cost | Buys | Falsifier |
|---|---|---|---|---|
| **1** | **Fixed ×2 + Resampled ×2 → n=3 (already training, lands ~Aug 4)** | in flight | **The entire decomposition rests on two n=1 cells.** Fixed→Resampled (0.110→0.027) is the *only* step distinguishing this work from BigBird | **K5: if Fixed's regret at n=3 lands ≤0.038 (within 0.010 of Mixed), mask diversity is not the ingredient, the result is "train sparse at all" = BigBird's recipe re-measured, and the paper is not publishable as framed.** Currently 4× apart, so unlikely — but this is the pre-registered line and it lands in 2 days. |
| **2** | **Cross-family 2×2: train `Mixed-S`** — budget-diverse with *structured* training masks (sink + random-width sliding + strided/BigBird), 365M/8k, **3 seeds**; evaluate {Dense, Mixed, Mixed-S} on both families | 3 runs ≈ 9 days / 3 pods | The only experiment that converts circularity from *defended* to *answered*. Given that measured off-family transfer is currently **~4%**, this is now the paper's central question, not a side quest | **K1: if off-diagonal regret reduction < 25% of on-diagonal, abandon the elasticity framing** and retitle to a mask-family-specific measurement note |
| **3** | **Iso-FLOP Dense**: 365M/8k, +26% tokens, 2 seeds | 2 runs | Pre-empts the most technically credible attack; the 0.2% throughput spread proves iso-*realized*-FLOP but not iso-*achievable*-FLOP | **K3: if +26%-token Dense closes ≥60% of the regret gap, the effect is a compute artifact — abandon** |
| **4** | **365M/30k seed 43, Dense + Mixed** | 2 runs ≈ 8 slots | Turns the native-30k tier (where the *only* verified headline lives) from n=1 into n=2 | If seed 43 reverses the native-30k ordering, every 30k claim including 22.84-vs-32.98 becomes n=1 noise |
| **5** | **3B: kill Resampled, start Dense; compare iso-step** | reallocation | 3B Resampled is at ~9.75k/100k and cannot finish; **there is no 3B Dense control**, so 3B Mixed alone is uninterpretable | **K4: if iso-step 3B reverses sign on the random-mask grid, restrict all claims to ≤1.5B and state it in the abstract** |
| — | More 1.2B seeds, D→M at 365M, LongBench expansion | — | **Skip.** D→M is already Pareto-dominated at 1.2B on every cell (16k/pg19/nrb8: 48.117/45.326 vs Mixed 40.030). More LongBench buys precision on a null. | — |

**One addition neither review made:** run **1.2B/8k Dense + Resampled** (2 runs, ~2 weeks) *if and only if* you intend any 1.2B/8k claim. There is currently no Dense control at that scale, which means the entire 1.2B/8k section of the digest — 5 arms, hundreds of cells — cannot support a single comparative statement against dense training.

---

## 6. VENUE AND TIMELINE

**Primary: COLM 2027. Conditional shot: ICLR 2027. Safety net: TMLR. Workshop now.**

| Date | Action |
|---|---|
| Aug 2–5 | Tier 0.1 + 0.2. Kill 3B Resampled, launch 3B Dense. |
| **Aug 4** | **Fixed/Resampled n=3 lands → evaluate K5 immediately.** This is the highest-information moment in the schedule. |
| Aug 5 | **Go/no-go.** If K5 or K2 trips, drop to TMLR-only and stop spending compute on framing. |
| Aug 5–8 | Launch Mixed-S ×3, iso-FLOP Dense ×2. Tier 0.3–0.5 on eval workers. |
| Aug 15 | Workshop submission of the **length-extrapolation inversion** (Mixed −3.8/−2.7/−4.9% at 2× length vs Dense +2.9/+11.6/+2.1%, n=5). Near-certain accept; timestamps the finding; free reviews. |
| Aug 25–Sep 5 | Mixed-S lands → **evaluate K1**. Write against surviving evidence. |
| Sep 15 | ICLR decision point. |
| ~Mar 2027 | COLM submission (primary). |

| Venue / state | P(accept) | Reasoning |
|---|---|---|
| ICLR 2027 as-is today | **8–12%** | Two of three reviewers need only find {4% cross-family transfer, sign-reversed passkey, n=1 headline, no efficiency, LongBench null}. The passkey reversal alone is a desk-reject-grade integrity flag. |
| ICLR 2027, Tier 0 + Tier 1 #1–#3, **positive 2×2** | **28–33%** | Circularity answered, iso-FLOP closed, n≥3 throughout. Still an unflashy empirical paper with no method and no kernel; ICLR variance dominates. |
| ICLR 2027, **diagonal-dominant 2×2** | **10–14%** | Don't submit. A public OpenReview rejection containing "circular" is a cost you carry into COLM. |
| **COLM 2027**, full plan + 3B iso-step + 30k seeds | **40–48%** | COLM's pool rewards careful LM-pretraining empiricism and honest negatives. Seven extra months converts every n=1 cell to n≥2. **Best expected value.** |
| **TMLR**, Tier 0 + Tier 1 | **70–80%** | No novelty bar; action-editor model turns circularity into a revision request, not a rejection. |
| NeurIPS 2026 | **15–20%** | Timeline is too tight for Mixed-S; you would be submitting the current evidence. |
| EMNLP/ACL | **<15%** | Benchmark-driven pool punishes exactly your LongBench null and weak speedups. Avoid. |

I am ~5 points below the constructive review across the board, because that review did not weigh the native-30k structured-selector PPL result (3pt vs 79pt spread) or the passkey sign reversal.

---

## 7. KILL CRITERIA

Stated in advance, in priority order by probability of triggering.

- **K5 — Diversity is not the ingredient (lands Aug 4, ~15% likely).** If at n=3 Fixed's max deployment regret at 365M/8k falls within 0.010 nats of Mixed's (≤0.038 vs the current 0.110), then everything beyond "train sparse at all" contributes nothing, the contribution is BigBird's training recipe re-measured, and **the paper is not publishable as framed.** Reframe as a pure measurement paper or abandon.
- **K2 — Retrieval is a scoring artifact (~40% likely, run first).** If span-level EM plus a no-context floor control shows the 0.33–0.43 RULER band is template-copying, **delete all held-out-selector RULER claims.** Combined with §4, this removes retrieval from the paper entirely; only the PPL frontier survives → TMLR-only.
- **K1 — Cross-family transfer (~35% likely).** If off-diagonal regret reduction in the Mixed-S 2×2 is <25% of on-diagonal, **abandon the elasticity/robustness framing.** Given measured structured-selector transfer is currently ~4% of on-family, this is a live risk, not a formality. Residual honest paper: a short note, "sparse-attention pretraining robustness is mask-family-specific."
- **K3 — Compute artifact (~15%).** +26%-token Dense closes ≥60% of the regret gap → abandon.
- **K4 — Anti-scaling (~15%).** Iso-step 3B Dense-vs-Mixed reverses sign on the random-mask grid → restrict all claims to ≤1.5B in the abstract, or abandon.
- **K6 — Integrity (~20%).** If the Tier-0.2 audit finds corruption above ~5% in the **random-mask n=5 365M/8k cells** — the tier every surviving headline rests on — **stop and rebuild the eval harness before writing anything.** (Corruption in the structured-selector and `h2o`/`sink_local` suites is already confirmed and is survivable by quarantine; corruption in the random-mask n=5 tier is not.)
- **K7 — The 30k anchor is one seed (~30%).** If 365M/30k seed 43 reverses M→D20's full-attention win, drop "anneal beats dense" and keep the anneal purely as a trade-off dial. Low cost — the knob survives either way.

**The single most dangerous number in this dataset** is not any of the ones you listed. It is that **held-out-selector transfer measures 3 percentage points against 79 on the trained family, at native length, with no floor, at both scales.** Everything else is fixable with seeds and re-runs. That one needs the Mixed-S experiment, and if it comes back diagonal-dominant, K1 fires and the honest paper is a workshop note.