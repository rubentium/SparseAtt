# IN-SPAN CONTROL — the U-curve is an OUT-OF-SPAN phenomenon

Derived 2026-08-06 from data already in hand (`PAPER_CONTEXT.txt` SECTION 1,
`moba_topk` rows) joined to the new seeded 365M 16k ladder. **No new runs.**

This is the control that decides how the interior-optimum result must be framed.
It should be run down before the U-curve is presented as a general property of
sparse attention, because it is not one.

## The question

The densified 16k ladder shows a bracketed interior optimum in every arm x
corpus, at both 3B and 365M (45/45 seed-runs). Read naively that says
"sparsifying to 25% of blocks *improves* perplexity". A reviewer's first probe
will be: **does this also happen in-span?** If it does, it is a general property
of sparse attention. If it does not, it is a length-extrapolation effect.

## The answer: it does NOT happen in-span

Improvement of the best budget on the ladder over that arm's own **full-attention**
point. Negative = sparsity helps. Models are trained at 8k.

| corpus | arm | 8k (IN-SPAN) | 16k (OUT-OF-SPAN, n=5) |
|---|---|---:|---:|
| arXiv | Dense | +0.00% | **-5.50%** |
| arXiv | Mixed | +0.00% | **-8.76%** |
| arXiv | M2D20 | +0.00% | **-6.51%** |
| FineWeb | Dense | +0.00% | **-7.12%** |
| FineWeb | Mixed | -0.15% | **-7.14%** |
| FineWeb | M2D20 | -0.02% | **-3.93%** |
| PG19 | Dense | +0.00% | **-5.70%** |
| PG19 | Mixed | -0.18% | **-7.17%** |
| PG19 | M2D20 | +0.00% | **-4.27%** |

In-span, 6 of 9 cells have their minimum at **full attention** (edge), and the
three nominal "interior" minima are dips of **0.02-0.18%** — indistinguishable
from noise. Out-of-span, all 9 cells have deep interior minima of **3.9-8.8%**.

8k `moba_topk` ladders (in-span), showing monotone degradation for Dense:

| corpus | arm | k=64 | k=31 | k=16 | k=8 | k=4 |
|---|---|---|---|---|---|---|
| arXiv | Dense | **12.978** | 13.336 | 14.268 | 16.040 | 19.091 |
| arXiv | Mixed | **13.004** | 13.005 | 13.264 | 13.943 | 15.308 |
| FineWeb | Dense | **10.270** | 10.287 | 10.382 | 10.620 | 11.111 |
| FineWeb | Mixed | 10.367 | **10.351** | 10.355 | 10.423 | 10.631 |
| PG19 | Dense | **26.049** | 26.151 | 26.799 | 28.285 | 30.953 |
| PG19 | Mixed | 25.672 | **25.626** | 25.801 | 26.420 | 27.786 |

## The budgets are comparable in ABSOLUTE terms — this is the key control

Block size is 128 throughout.

- 8k: 8192/128 = **64 blocks**; k=31 attends at most 31 x 128 = **3,968 tokens**
- 16k: 16384/128 = **128 blocks**; k=32 attends at most 32 x 128 = **4,096 tokens**

So at *both* context lengths the model is restricted to roughly **4k attended
tokens**. In-span that buys ~0%. Out-of-span it buys 4-9%. The benefit is
therefore **not** a property of the attended budget itself — it is a property of
being evaluated outside the training length.

**Conclusion: sparse attention here acts as a length-extrapolation repair
mechanism, not a quality improvement.**

## What does NOT fit the simplest story — the residual novelty

The obvious mechanism is "sparsification restores the effective span the model
was trained on (8k)". That does **not** fit the data:

- The optimum sits at ~**4,096** attended tokens, i.e. **half** the 8,192
  training length, not equal to it.
- Mixed's optimum is tighter still: k=16 = **2,048** tokens on FineWeb and PG19,
  a quarter of the training length.
- The optimum's location is **arm-dependent** (Dense 32, Mixed 16 on 2 of 3
  corpora) — a pure span-restoration account predicts the same location for all
  arms, since they share architecture and training length.

So the location of the optimum is not explained by span restoration alone, and
its arm-dependence is exactly the part that carries scientific content. This is
the honest framing: **the existence of the interior optimum is an extrapolation
artifact; its arm-dependent location is the finding.**

## Required framing

1. **Do NOT write "sparsity improves quality."** Write "under length
   extrapolation, moderate sparsification recovers quality lost to
   out-of-span evaluation."
2. **Always state the regime.** Every interior-optimum claim must carry
   "8k-trained, evaluated at 16k".
3. **Report the in-span null.** It is a strength, not a weakness: it shows the
   effect is not an artifact of the sparsification kernel or of the metric, and
   it pre-empts the reviewer's first objection.
4. **The 30k minima are at the EDGE** (k=15), a further-degraded regime with
   pathological full-attention baselines (PG19 Dense full = 66.1 ppl). Do not
   merge 30k into the 16k interior-optimum claim.

## Suggested control that would settle the mechanism (NOT yet run)

Sweep the extrapolation ratio: evaluate the same 8k-trained checkpoints at
12k / 16k / 24k / 32k and locate the optimum at each. If the optimum's attended-token
count scales with the *evaluation* length (staying near a fixed fraction) the
effect is about the extrapolation ratio; if it stays pinned near a fixed absolute
token count the effect is about a learned absolute span. Either outcome is
publishable and the experiment is cheap (eval-only, no training). This is the
single highest-value remaining experiment.
