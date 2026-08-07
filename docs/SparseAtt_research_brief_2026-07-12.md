# SparseAtt — Research Story & Direction (Interview Brief)

_Prepared 2026-07-12. Synthesized from the cluster docs: `SparseAtt/RESEARCH_PLAN.md`,
`RESULTS.md` (+ post-Fable framing), `RESULTS_1p2b_scaleup.md`, `RESULTS_365m_16k_passkey.md`,
and `docs/SPARSE_SAMPLING_ALGORITHM.md`._

---

## The one-liner
Train a **decoder** LM with **stochastic block-sparse attention** — the attention mask is a
*fresh random subset of key-blocks, resampled every training step* — to obtain **one model
deployable at any attention density / KV-cache budget** with minimal quality loss.
Base model: Qwen3 (0.6B family); scale ladder 365M → 1.2B → 4B; block size 128 (64 blocks over 8k).

---

## The method (be ready to sketch it)
- Attention is computed over **128-token blocks**. Each query block attends to its **own diagonal
  block + `nrb` uniformly-random other blocks** (drawn without replacement from all non-diagonal
  blocks). Above-diagonal picks are dropped by causality, so they cost no kernel work.
- **Realized density is position-dependent**: early query blocks see few random globals, late blocks
  see nearly all (expectation `nrb·qb/(num_blocks−1)`). Always report **realized block density**, not
  raw `nrb` (nrb is length-dependent: nrb31 ≈ 0.50 @8k but ≈ 0.13 @30k).
- **Arms:** `resampled` = new random mask every step (**the method**); `fixed` = one frozen random
  mask (ablation); `dense` = full attention (baseline).
- Real kernel-level speedup via **FlexAttention** (compiled block mask), not simulated.

---

## Why it started — the efficiency hook
At 1.2B/8k, 50% sparse trains **+68% steps/s vs vanilla** and **+33% vs FlashAttention**
(64% sparse: +74% / +38%). Cheaper training is the entry point.

---

## Core empirical findings (the meat)

**1. Deploy-sparsity crossover.** Dense-trained wins near full attention; **random-mask training
wins at aggressive sparsity** (keep ≤ 8 blocks) — on in-domain (fineweb) and OOD (pg19, arxiv,
pubmed). The margin *grows* with scale (pg19 keep=4: resampled beats dense by 2.15 PPL at 1.2B).

**2. Selection-robustness.** Resampled is nearly **agnostic to the deploy rule** (random blocks ≈
content-aware top-k). Dense **collapses** without top-k (pg19 keep=4: 64.1 random → 37.8 top-k).
Random-mask training teaches the model to use *whatever* blocks it is given.

**3. Retrieval — sparse-trained models retrieve well (⚠️ NOT a clean "dense fails" dissociation).**
Sparse-trained 1.2B arms retrieve strongly on passkey (resampled **0.93**, fixed 0.79). **Do not**
present the earlier "dense fails passkey even at full attention (0.01)" as a headline: that number
comes from a **single degenerate 1.2B/8k dense run** (`run_20260523_215035`) whose checkpoints *all*
fail retrieval despite good PPL. **Config-verified dense models at other scales retrieve fine**
(600M ≈ 0.31, 1.2B/30k ≈ 0.48–0.85; 365M ≈ 0.43 — though the 365M "dense" arm is itself a mislabeled
fixed-mask model). So there is **no clean PPL ⟂ retrieval dissociation**, and the "native-dense
control" argument does *not* rule out degeneracy. **Safe claim:** *random-block-sparse training yields
strong retrieval that sharpens with scale; do NOT claim dense uniquely cannot retrieve.*

**4. Length extension.** At 2× train length full attention costs **+17–29% PPL**; sparse top-k
deploy recovers to within **0–3%** of train-length quality. At 4× (32k), full attention breaks for
*every* model (PG19: dense 65.5, resampled 307) and sparse deploy rescues it (dense→41,
**resampled→34**). Optimal deploy density **grows with context length** (≈48% @8k → 12–25% @16k).

### Key numbers to memorize
| Metric | Value |
|---|---|
| Training speedup (50% sparse) | +68% vs vanilla, +33% vs Flash |
| 1.2B/8k PPL (dense-eval / sparse-eval) | dense 12.31 / 14.93 · resamp 12.48 / **12.65** · fixed 12.58 / 14.03 |
| 1.2B passkey (sparse arms retrieve) | resamp **0.93** · fixed 0.79 · ⚠️ dense-8k 0.01 = *degenerate run*, not a real finding (600M/1.2B-30k dense retrieve 0.31–0.85) |
| 32k full → sparse-deploy (PG19) | dense 65.5→41.3 · resamp 307→**34.0** |

---

## The story arc — how the framing evolved (this *is* "the research story")

1. **Original thesis:** sparse-train → dense-deploy, no quality loss. **DOA at a top venue** — if you
   deploy dense, a fixed BigBird-like mask *also* recovers, so resampling looks unnecessary
   ("just train fixed-sparse and eval dense"); the story also reads as "BigBird + annealing."

2. **Pivot → deploy-sparsity elasticity:** reinterpret dense-eval and sparse-eval as the **two ends of
   one deploy-sparsity axis**. Resampled is the **only** arm good at *both* ends → "deploy-sparsity-
   elastic, Pareto-dominant," which maps directly onto **elastic KV-cache budgets** in autoregressive
   inference (the dominant long-context cost).

3. **Honest re-scope (post-Fable review):** the "elastic across the *whole* spectrum" claim is
   **falsified at length-extrapolation** — at 16k/32k *full density* resampled is *worse* than dense.
   So the defensible headline became the **length-extension result**: at long context sparse deploy is
   a **quality requirement, not a tradeoff**, and the random-mask model wins there.
   Correct phrasing: *"Pareto-dominant at train length; best-in-class in the sparse-deploy regime that
   long context forces on everyone."*

---

## Current direction — what's training on the cluster now
- **The decisive scale-up:** 1.2B / **30k-context** triad — `dense` (done), `resampled` (~done),
  `fixed` (resuming) — plus a **token-matched MoBA baseline** (paused).
- **Why 30k:** genuinely long context is needed to (a) land the length-extension headline at scale and
  (b) get **non-floored RULER at 1.2B/30k**, which the Fable review calls **"the spine"**
  (task-level evidence > mechanism).
- **Chosen legs:** **A — mechanism** (resampling = implicit *ensembling over masks* → better sparse
  optimum than fixed) + **D — payoff** (elastic deploy / KV budget). Long-context is used as the
  *measurement regime*, deliberately **not** the headline (avoids collision with the crowded
  long-context field).
- **Decisive experiments (E1–E4):** elasticity sweep across deploy densities (the "money figure");
  long-context PPL + RULER + LongBench + passkey; a cheap mechanism probe (mask-variance /
  resampling-frequency); and **mandatory training-free KV-sparsity baselines** — H2O + StreamingLLM
  implemented, **Quest** page-KV baseline still to add.

---

## Positioning & prior art (know these names)
- **Nearest decoder prior art:** Child et al. 2019 Sparse Transformers · GPT-3 sparse layers ·
  **NSA (DeepSeek 2025)** · **MoBA**. Inference-time KV sparsity: **StreamingLLM, H2O, Quest,
  MInference**. BigBird/Longformer are *encoders* → weaker comparisons.
- **Differentiator / novelty knife-edge:** *content-agnostic **random** block masks used during
  **training** for deploy-density elasticity* — no attention sinks, no learned router. Recent work
  (SSA, ASEntmax) overlaps the elasticity/length-collapse angles, so the surviving edge is
  **"random-is-enough" simplicity + retrieval + length-extension at scale.**
- **Venue:** realistic **ICLR 2027** if A+D land (elasticity curve + non-floored RULER + beating a
  training-free KV baseline); **TMLR** as the archival floor (rewards rigor, neutralizes the novelty
  worry). Workshops: ENLSP, ES-FoMo, SNN.

---

## Likely interview probes → your answers
- **"Why not just deploy dense — simpler and ~2% better?"** At long context you *can't*: full
  attention degrades +17–29% (catastrophic at 32k); sparse deploy is *required*, and random-mask
  training wins there. (⚠️ Do **not** use the old "dense can't retrieve (0.01)" point — that was a
  degenerate 1.2B/8k dense run; other-scale dense models retrieve fine.)
- **"Isn't this BigBird + annealing?"** BigBird = fixed *encoder* mask. The claim is that
  **resampling during decoder training** produces selection-robustness + retrieval + length-
  generalization that fixed masks do not.
- **"Why random over learned routing (MoBA)?"** Random-mask arms **beat MoBA at aggressive sparsity
  and length-generalize better** (crossover on pg19/arxiv/pubmed), with **no runtime selector**.
- **"Is the 3% PPL loss free?"** No — treat it as a real cost. The justification is retrieval +
  length-extension + the *necessity* of sparse deploy, not "free."

---

## Honest risk assessment (from the plan)
The A+D story on limited compute is **strong-but-borderline** for a main track. It lives or dies on:
(a) sparse deploy being non-optional, (b) long-context *tasks* (not just PPL) holding near the ~3% gap,
(c) a real mechanism for resampling, (d) beating a training-free KV-sparsity baseline. If those don't
all land: a clean **TMLR / efficiency-workshop** paper.
