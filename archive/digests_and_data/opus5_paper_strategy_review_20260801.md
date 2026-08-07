# Second opinion: skeptical read

I'll be blunt throughout. There is a paper here, but not the paper you currently think you have, and the version you're leaning toward is the one most likely to be rejected.

---

## (1) Outlook — what survives, what dies

**Yes, there's a real paper. It is a smaller paper than the current framing.**

The single defensible headline claim, stated as I'd want it in an abstract:

> *Pretraining a language model across a distribution of attention sparsity budgets and masks costs ~2% perplexity at full attention, but makes quality degrade 2–3× more gracefully when the deployment-time attention budget, selector, or sequence length differs from training conditions — including at budgets below any seen in training. A short dense anneal at the end of training recovers roughly half the full-attention quality cost while retaining ~80% of the robustness gain, giving a controllable quality/elasticity trade-off.*

That claim is supported: it's multi-seed, it's at the tier where you have power, the anneal points are cleanly monotone on both axes, and it's honest about the cost. Everything else is decoration or liability.

**Must be weakened or dropped:**

- **Efficiency as a contribution — drop it.** 1.06–1.61× throughput with *zero* memory reduction is not a systems contribution; it's an invitation. Worse, "no measured peak-memory reduction" tells a kernel-literate reviewer you're materializing dense attention and masking it, which means your throughput numbers are also not the achievable ones. Report it in one honest table, state explicitly "this is not a kernel contribution," and never use the word "efficient" in the abstract.
- **"Mixed is better at long context" — drop.** It's better at long context *under aggressive sparsity*. At full budget it is not.
- **All LongBench-derived claims — drop as claims, keep as reported negatives.** See (5); you're over-reading a p≈0.09 result.
- **All 30k claims — drop unless you get a native-30k Dense control.** A native-30k Mixed run with no matched Dense run is uninterpretable. Right now you'd be comparing a 30k-native model against an 8k model extrapolating, and calling the difference "sparsity."
- **"Sparsification improves length extrapolation" — keep, but do not claim novelty.** LM-Infinite, StreamingLLM, and the Λ-shaped-attention line established this for position-based windows. Your twist (it holds for *content-based* top-k, and interacts with training-time mask diversity) is the only new part.
- **3B — do not make scaling claims from n=1 at a different token/param ratio.** You get to say "the sign is preserved at 3B." That's all.
- **"10–30 sigma" — stop saying this.** With n=3 your σ estimate has 2 degrees of freedom. Claiming 30σ off a 2-df variance estimate reads as statistical naïveté and will actively cost you credibility. Say "all three Mixed seeds fall below all three Dense seeds," show the per-seed dots, and let the reader do it.

**One thing that scares me more than anything you listed:** you have not told me whether the Dense/Mixed comparison is **iso-step or iso-FLOP**. Sparse attention is cheaper per step. If Mixed and Dense both ran 100k steps, Mixed consumed less compute — a reviewer will ask, and if you don't have the answer ready the paper is in serious trouble. Compute and report both accountings. This is free and it is mandatory.

---

## (2) The random-mask problem and the circularity objection

**Not fatal. Currently a framing problem that is one reviewer away from becoming fatal.**

Reframe random masks as exactly what they are: a **controlled distribution-shift diagnostic**, not a deployment mechanism. Random block masks are the sparse-attention analogue of Gaussian noise in ImageNet-C — nobody deploys Gaussian noise either, and that's fine, because the point is a *parameterized, monotone, mechanism-free* perturbation that isolates sensitivity from selector quality. Say that in one sentence in the intro and the "unrealistic" attack loses most of its force. Structured selectors confound sparsity robustness with selector intelligence; random masks don't. That's a genuine methodological strength and you should argue it as one.

**The circularity attack, however, largely succeeds today.** Here is the hostile review, and I'd write it myself:

> *The Mixed arm is trained on random block masks and evaluated on random block masks. The headline 3.5× reduction in degradation therefore measures train/test distributional overlap, not robustness. Consistent with this, the effect size decays monotonically with distance from the training distribution: enormous on random masks (the trained family), moderate under Quest, and approximately zero under sliding-window. This is the signature of train/test matching, not of general elasticity.*

That gradient — random ≫ Quest > sliding ≈ 0 — is in your own Section 3(c), and it is the most damaging pattern in the entire dataset. You have a partial defense (sliding at 0.12 is at floor for all arms; sliding discards long range entirely so it's a different regime) and one genuinely good one you're underusing: **the 8/64 = 12.5% stress budget is below your minimum trained density (nrb=11/64 ≈ 17%)**, so the headline number is already budget-extrapolation, not budget-interpolation. Say that explicitly and mark it in every table.

**Three experiments that actually neutralize it, in order of value:**

1. **Cross-family 2×2.** Train a Mixed variant whose training mask family is *structured* (e.g., block-local + strided/BigBird-ish, budget-diverse) and evaluate both variants on both families. If robustness transfers off-diagonal, you have elasticity. If the matrix is diagonal-dominant, you have train/test matching and you must retitle the paper. This is the decisive experiment. 365M, 2–3 seeds. Do it.
2. **Robustness to perturbation families never trained on at all.** This is the cheapest, highest-leverage thing on your entire list and it isn't in your Section 6: test Dense vs Mixed under **random head ablation, random layer/block dropping, KV-cache eviction (H2O/SnapKV-style), and weight/KV quantization**. All inference-only, all essentially free. If mask-diverse training induces *general representational redundancy* — robustness to perturbations it was never trained on — the circularity objection collapses entirely and your paper gets substantially more interesting ("mask-diverse pretraining as a redundancy-inducing regularizer"). If it *doesn't* transfer, you've learned something important before a reviewer teaches it to you.
3. **Budget extrapolation sweep.** Evaluate at densities interleaved with and below the trained set (nrb = 5, 3, 55, 40) and mark in-distribution vs held-out budgets in the table. Nearly free.

---

## (3) The anneal

**Genuine, but you're selling the wrong thing about it.**

The "M→D20 beats both Dense and Mixed at 16k full budget" headline is your weakest strong-looking result: it's a single cell, at an extrapolated length, in a regime where you've independently shown that *everything* is anomalous (the inversion). It almost certainly reflects the anneal producing a model that happens to extrapolate better, not the anneal recovering quality. And it directly contradicts LongBench, where the anneal is worst. Lead with it and a reviewer will find that contradiction in ten minutes.

What's actually good — and you seem not to have noticed — is that **the two anneal points are cleanly monotone on both axes simultaneously.** More dense anneal → better full-budget quality (18.892 → 18.802 → 18.700 → 18.471) and → worse stress-test elasticity (+16.4 → +20.7 → +25.0 → +58.8). That is a well-behaved one-parameter knob, and the trade-off is *convex in your favor*: M→D20 recovers ~46% of the full-attention quality gap while retaining ~80% of the robustness gain.

**Position it as a Pareto frontier, not as a winner.** Make that figure — x-axis full-budget quality, y-axis an elasticity scalar, points {Dense, M→D20, M→D10, Mixed, Fixed, Resampled} — your **Figure 1**. It is by far your most persuasive single object: it is honest, it shows a trade-off rather than a miracle, and it makes the anneal a *practitioner knob* rather than a contested claim. Reviewers reward papers that hand them a dial.

Also: you have M→D (mixed then dense). **You do not have D→M** (dense then a short mixed adaptation). That asymmetry is glaring and a reviewer will name it: *"why pretrain from scratch when you could finetune a dense model for 2% of steps?"* If D→M matches Mixed, your paper becomes a cheap-adaptation recipe — which is more useful, more deployable, and frankly a better paper. Either way you need the number.

---

## (4) The 16k inversion

First, the decisive observation is already in your data: **there is no inversion at 8k** (Dense 18.471 at full budget vs 18.630 at 0.25). The inversion appears only under length extrapolation. So it is an extrapolation phenomenon, not a general property of attention. Frame it that way or you'll overclaim.

Candidate mechanisms, ranked by my priors:

- **(b) RoPE out-of-distribution positions (~55%).** Beyond 8k, long-range query–key pairs sit at unseen relative positions and produce miscalibrated scores; any sparsification that preferentially removes long-distance pairs deletes the corrupted evidence. Top-k inherits this because low-quality OOD scores rarely make the top-k.
- **(a) Attention entropy dilution (~30%).** Softmax over 2× the keys spreads mass; top-k restores sharpness. This is the "attention entropy grows with length" story behind temperature-scaled extrapolation fixes.
- **(c) Distractor accumulation (~10%)** — many small irrelevant contributions summing to noise. Hard to separate from (a).
- **(d) Sink/massive-activation pathologies (~5%).**

**Cheapest decisive diagnostic (inference-only, hours not days):** at matched density, compare three mask types at 16k — (i) content-based top-k, (ii) *position-restricted* masks keeping only pairs within the 8k trained distance (plus attention sinks), (iii) random. If (ii) recovers as much as (i), it's RoPE-OOD (b) and content selection is incidental. If (i) ≫ (ii), it's entropy/distractor (a/c). Simultaneously log **what fraction of top-k-selected keys lie beyond 8k relative distance** and **attention entropy as a function of context length**. Two more free legs: apply NTK/YaRN position scaling to Dense at 16k — if the inversion vanishes, (b) is confirmed; and evaluate your **native-30k 1.2B Mixed** run at 16k — if a natively-trained model shows no inversion, that settles it. You already have that run. Use it.

**Publishable separately? No.** Position-based windowing rescuing extrapolation is established (LM-Infinite, StreamingLLM). Publish it as a *highlighted secondary result* with the honest novelty: it holds for content-based selection, it's uniform across training arms, and — importantly — it means **any 16k "win" in your paper is confounded with extrapolation quality**. Owning that confound explicitly is worth more to you than the finding itself.

---

## (5) The LongBench reversal

**There is no contradiction to reconcile, because neither number is significant.** Run the numbers you gave me: Dense 3.703±0.165 (n=4) vs Mixed 3.333±0.337 (n=4) gives t ≈ 1.97, p ≈ 0.09. "Dense is clearly best" is not what your data says — that's an underpowered trend. And the 1.2B "tie" is n=1, which has no error bar at all. You are comparing a p≈0.09 result against a single sample and calling it a scale-dependent reversal.

**(a) small-model floor plus noise, at ~85% confidence.** A 365M base model on LongBench is measuring almost nothing: the tasks require instruction-following and generation quality that doesn't exist at that scale. Your own seed spread (2.248 to 3.808 within an arm) is larger than every between-arm difference. That's the signature of noise, not of a scale interaction.

**How to handle it honestly without wrecking the narrative:** report it in a clearly-labeled negative-results subsection, state the power analysis explicitly ("with n=4 and observed seed variance, we are powered to detect only differences >0.5; we observe 0.37"), and say you therefore draw no conclusion. Reviewers punish *hidden* negatives far more savagely than reported ones — a paper with an explicit "here is what didn't work and why we can't tell" section reads as competent, not weak.

**What would settle it:** not more LongBench at 365M. Instead (i) break LongBench into per-subtask scores and check whether the gap is driven by one generation-heavy subtask, (ii) replace it at this scale with tasks that have signal — full RULER suite, needle variants, synthetic associative recall, likelihood-scored QA rather than generation, and (iii) move real downstream evaluation to 1.2B with 2–3 seeds. If a 1.2B Dense-vs-Mixed comparison with n=2–3 also shows no difference, you say "no downstream difference detected" and move on.

---

## (6) Experiment ranking, value per GPU-hour

**Tier A — do all of these before submitting.**

1. **Fix the corrupted evals and complete n=5 everywhere.** Free, and non-negotiable. 92/835 ≈ 11% silently corrupted, plus tables comparing Dense n=4 against Mixed n=2 in the same cell, is a hygiene problem a reviewer will generalize ("what else failed silently?"). Also fix the root cause — compute perplexity in log space, never `math.exp` an aggregated NLL — and say so. And run **paired-by-seed** analysis where init/data order is shared; that buys you real power for free.
2. **Held-out structured selectors, inference-only.** H2O, SnapKV, StreamingLLM, MInference vertical-slash, BigBird-style block-sparse, Quest at unseen budgets. Near-zero training cost, and it is the direct answer to the circularity objection. Highest value/GPU-hour on the list by a wide margin.
3. **Never-trained perturbation families** (head ablation, layer drop, KV eviction, quantization). Also inference-only. Potentially converts your paper from "sparse attention" to "mask-diverse pretraining induces redundancy," which is a strictly better paper.
4. **The missing controls: report the Fixed arm, and run D→M.** You defined Fixed and never showed it. If Fixed also gets +18% on the stress test, your entire thesis — that *diversity* matters — is dead, and the story is just "any sparse training helps." That is a paper-killer sitting untested in your own experiment matrix. D→M (dense pretrain + short mixed adaptation) is the baseline every reviewer demands.
5. **Cross-family train/eval 2×2** at 365M, 2–3 seeds. The decisive anti-circularity test.
6. **Resampled at 365M with 3–5 seeds.** Note: you launched Resampled at **3B, n=1** — that's backwards. A mechanistic ablation needs statistical power, not scale. I would seriously consider killing the 3B Resampled arm and spending that compute on 365M Resampled + the 2×2. That's the single biggest reallocation I'd make.
7. **Narrow, hypothesis-driven mechanistic analysis** — specifically the 16k-inversion diagnostic in (4) plus induction-head survival under masking. Inference-only. Do the *targeted* version; a broad "let's look at attention entropy" fishing trip is garnish and will read as such.

**Tier B — finish or defer.**

8. **Finish 3B Mixed.** It's 63% done; sunk cost says finish. It buys you "sign preserved across three scales," which reviewers want. But launch nothing new at 3B.
9. **Another 1.2B Dense seed.** Overrated. n=2 gives a variance estimate with 1 df — statistically near-useless. Its only value is the sentence "seed spread at 1.2B is comparable to 365M." Low priority.
10. **Native-30k replications.** Binary decision: either you get the native-30k *Dense* control (mandatory if you keep any 30k claim) or you drop 30k entirely. I'd drop it and bank the compute.
11. **Expanding LongBench.** Lowest value at 365M — you'd be buying more precision on a floor. Swap in tasks with signal instead.

**Missing and important:** the iso-FLOP vs iso-step accounting (free, and a potential paper-killer if unaddressed), the held-out budget sweep, and absolute-value reporting. Right now your headline is a *percentage degradation from each arm's own dense baseline* — and Mixed's dense baseline is worse (51.6 vs 50.4), which flatters the normalization. The absolute endpoints (60.1 vs 80.1) are still a decisive win, so just report absolutes prominently. Never let a reviewer be the one to notice a self-normalized metric.

---

## (7) Venue and probability

**Today: 12–18% at NeurIPS/ICML/ICLR main track.** The rejection writes itself — circular evaluation, modest speedups with no memory savings, headline effect on an admittedly unrealistic condition, a negative downstream result, tier-inconsistent conclusions, n=1 at scale, 11% corrupted evals, and an unresolved iso-FLOP question. Three reviewers only need to find two of those.

**With Tier A completed: 30–40%.** The variance at these venues is enormous and this is not a flashy paper; even a genuinely solid version lands near the borderline and gets decided by reviewer temperament. "Robust to the thing you also trained on" is exactly the trigger you named, and the only thing that defuses it is held-out perturbation families plus the cross-family matrix. If the never-trained-perturbation result (Tier A #3) comes back positive, I'd move to 40–45%.

**My actual recommendation: TMLR.** It's the right venue for this work — no novelty bar, explicit tolerance for careful-but-unflashy empirical work, reviewers who reward honest negatives and reproducibility rather than punishing them, and no arbitrary deadline forcing you to submit with n=2 cells. I'd put you at **~55% today, ~75–80% with Tier A.** And TMLR's action-editor model means the circularity objection becomes a revision request rather than a rejection.

In parallel: put the **16k inversion + early 3B** into **ES-FoMo or an efficient-ML workshop** (near-certain acceptance, gets the finding timestamped and generates feedback). ACL/EMNLP I'd avoid — that community is more benchmark-driven and would hammer you on the missing downstream signal and the weak speedups.

Strategy: workshop now, TMLR when Tier A lands, ICLR only if Tier A produces a *strong* cross-family transfer result.

---

## (8) Narrative structure and titles

**Framing: none of your three options.** "Elasticity" is overloaded and will mis-anchor reviewers to model-size elasticity. But that mis-anchoring points at the right reframe — **this is slimmable/once-for-all/supernet training applied to attention sparsity.** Train one model across a configuration distribution so it serves many deployment configurations. Framing it that way (a) makes the contribution legible in one sentence, (b) connects you to a respected lineage, and (c) preempts the "this is just attention dropout with a new name" review — which you *will* get, and which you can only answer with the Fixed/Resampled ablations.

You are currently missing an entire related-work cluster and it's a real risk: **Slimmable Networks, Once-for-All, MatFormer/Matryoshka, LayerDrop, stochastic depth, nested dropout, DropAttention/DropHead**, alongside the sparse-attention line (BigBird, Longformer, StreamingLLM, H2O, SnapKV, Quest, MInference). Cite them and differentiate explicitly: you drop *blocks in a structure that matches deployment-time sparsity*, and the objective is deployment-matched generalization, not regularization.

**Titles:**
- *Slimmable Attention: Training Across Sparsity Budgets for Deployment-Time Robustness*
- *Train Sparse, Deploy Anywhere: Mask-Diverse Pretraining for Sparsity-Elastic Language Models*
- *One Model, Many Budgets: Robustness to Attention Sparsity Shift*

**Outline:**

1. **Intro.** Deployment sparsity is chosen post hoc; models are trained dense; the mismatch is the problem. **Fig 1 = the quality/elasticity Pareto frontier** (Dense, M→D20, M→D10, Mixed, Fixed, Resampled). Lead with the trade-off, not with a win.
2. **Related work.** Supernet/slimmable lineage + sparse attention + structured dropout.
3. **Method.** Mask pool, budget schedule, anneal. One diagram.
4. **Setup.** Ladder, tokens/param, **iso-step vs iso-FLOP accounting**, and an **evaluation-matrix table (selector × budget × length × corpus) that explicitly marks in-distribution vs held-out cells.** This table is your honesty device and your single best defense — make it prominent, not an appendix.
5. **Elasticity across budgets.** Define *one* headline scalar (e.g. mean |Δ log-PPL| per unit Δ log-density, or area between the curve and its dense anchor). One number reviewers can carry.
6. **Distribution-shift stress test (random masks)** — labeled a diagnostic, with the cross-family 2×2 immediately adjacent as the anti-circularity control.
7. **Held-out selectors and held-out perturbations** (H2O/SnapKV/StreamingLLM/head-ablation/KV-eviction). This is your generalization claim and the section that decides the paper.
8. **Long-context (RULER)** — selector × budget grid.
9. **The dense anneal as a controllable knob** — the Pareto frontier again, quantified.
10. **Ablations and mechanism** — Fixed vs Resampled vs Mixed (mask diversity vs budget diversity); the 16k-inversion diagnostic as a highlighted secondary finding.
11. **Scale** — sign consistency across three tiers, explicit about n=1 and the token-ratio inconsistency.
12. **Limitations and negative results** — prominent, not buried: LongBench, efficiency, corrupted evals, no memory savings. Volunteering this is worth more than hiding it costs.

---

**Bottom line.** The paper you have is: *a controllable quality/robustness trade-off for attention sparsity, with an honest Pareto frontier and a well-characterized extrapolation artifact.* The paper you're drafting is: *mixed-sparsity training makes models robust*, whose headline rests on evaluating a model on the perturbation family it was trained on, with a monotone decay in effect size as you move away from that family. The gap between those two papers is roughly four inference-only experiments and one 2×2. Do those, drop the efficiency framing, and go to TMLR.