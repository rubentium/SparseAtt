#!/usr/bin/env python3
"""R2 probe: is the tight-budget crossover a logit-calibration artifact?

Reviewer A (v8) raised a rival explanation for the crossover that the expensive
224-GPU-h dropout control provably cannot discriminate:

  A model trained with fewer attended keys is habituated to smaller softmax
  denominators and different attention entropies. At deployment under a tight
  budget, Dense is out-of-calibration and Mixed is not. This predicts the
  tight-budget win, the crossover, the deepening with budget tightness, and the
  passkey dissociation in section 5.6 -- all of it, with no appeal to sparsity
  learning anything structural.

If that account is right, then simply rescaling Dense's attention logits by a
per-budget temperature should recover much of its tight-budget deficit, WITHOUT
retraining. If it is wrong, temperature will do little and the sparsity account
survives a serious challenge.

This costs no training. It is a pure evaluation sweep.

Method: reuse the exact deployment path from the published campaign
(`load_moba`, MoBA block selection, the same pretokenised windows), and inject a
temperature into the attention logits via flex_attention's `score_mod` hook.
score_mod sees the post-scale logit, so multiplying by 1/tau is exactly a softmax
temperature. tau = 1.0 must reproduce the published number -- that is the control.

Reported quantity is the same estimand as the paper: the difference-in-differences
C between the tight and full budgets across arms, but now as a function of tau.

  C(tau) = 100 * [ (logppl_mixed_tight - logppl_dense_tight(tau))
                 - (logppl_mixed_full  - logppl_dense_full(tau)) ]

Only Dense is recalibrated: the question is whether Dense, given a fair logit
scale, still loses at tight budget. If C(tau*) is near zero for some tau*, the
crossover is a calibration artifact.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import types
from pathlib import Path

import torch

REPO = Path("/mloscratch/homes/navasard/sparse/SparseAtt")
sys.path.insert(0, str(REPO))

from eval.checkpoint import parse_dtype, resolve_device          # noqa: E402
from eval.moba_eval import load_moba, score_ppl                  # noqa: E402
from eval.sparse_eval import build_packed_windows                # noqa: E402
from sparseatt import load_tokenizer                             # noqa: E402

BASE = Path("/mloscratch/homes/navasard/sparse")
CKPT = BASE / "checkpoints"
DATA = Path("/mloscratch/homes/navasard/data")
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"

CORPORA = {
    "arxiv": DATA / "arxiv_ood_windows",
    "fineweb": DATA / "fineweb_val_seed42",
    "pg19": DATA / "pg19_ood_windows",
}
ARM_DIRS = {
    "dense": {42: "l8k365m_dense", 43: "l8k365m_dense_seed43",
              44: "l8k365m_dense_seed44", 45: "l8k365m_dense_seed45",
              46: "l8k365m_dense_seed46"},
    "mixed": {s: f"l8k365m_mixed_seed{s}" for s in (42, 43, 44, 45, 46)},
}
EVAL_LEN = 8192
BLOCK_SIZE = 128
K_FULL = 64
K_TIGHT = 4


def resolve(dirname: str) -> str | None:
    root = CKPT / dirname
    cands = sorted(root.glob("run_*/checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(cands[-1]) if cands else None


def apply_temperature(model, tau: float) -> None:
    """Scale attention logits by 1/tau via flex_attention's score_mod hook.

    score_mod receives the logit AFTER the 1/sqrt(d) scale, so this is exactly a
    softmax temperature. tau > 1 flattens the attention distribution, tau < 1
    sharpens it. Idempotent per call: we always rebuild from the pristine bound
    method stashed on first use.
    """
    inv = 1.0 / tau
    for layer in model.model.layers:
        attn = layer.self_attn
        if not hasattr(attn, "_flex_attention"):
            raise TypeError(f"expected MoBA attention, got {type(attn).__name__}")
        if not hasattr(attn, "_pristine_flex"):
            attn._pristine_flex = attn._flex_attention
        orig = attn._pristine_flex
        if tau == 1.0:
            attn._flex_attention = orig
            continue

        def wrapped(q, k, v, *a, _orig=orig, _inv=inv, **kw):
            kw["score_mod"] = lambda s, b, h, qi, ki: s * _inv
            return _orig(q, k, v, *a, **kw)

        attn._flex_attention = wrapped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--corpora", nargs="+", default=list(CORPORA))
    ap.add_argument("--taus", nargs="+", type=float,
                    default=[0.85, 0.925, 1.0, 1.075, 1.15])
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--out", default=str(REPO / "analysis/R2_CALIBRATION_PROBE.tsv"))
    args = ap.parse_args()

    device = resolve_device(None)
    dtype = parse_dtype("bf16")
    tokenizer = load_tokenizer(TOK)

    windows = {}
    for c in args.corpora:
        windows[c] = build_packed_windows(
            tokenizer=tokenizer, eval_len=EVAL_LEN, dataset=None,
            dataset_config=None, split="train", text_column="text",
            max_windows=args.max_windows, cache_dir=None,
            pretokenized_dir=str(CORPORA[c]),
        )
        print(f"[data] {c}: {len(windows[c])} windows", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for arm in ("dense", "mixed"):
        for seed in args.seeds:
            ck = resolve(ARM_DIRS[arm][seed])
            if ck is None:
                print(f"[warn] no checkpoint for {arm} seed{seed}", flush=True)
                continue
            for budget in (K_FULL, K_TIGHT):
                model = load_moba(Path(ck), budget, BLOCK_SIZE, device, dtype)
                # Only Dense needs recalibration; Mixed is evaluated at tau=1 as
                # the reference arm. Sweeping Mixed too would confound the test.
                taus = args.taus if arm == "dense" else [1.0]
                for tau in taus:
                    apply_temperature(model, tau)
                    for c in args.corpora:
                        nll, ppl, ntok = score_ppl(
                            model, windows[c], 1, device, dtype)
                        rows.append(dict(arm=arm, seed=seed, budget=budget,
                                         tau=tau, corpus=c, nll=nll, ppl=ppl,
                                         tokens=ntok))
                        print(f"{arm} s{seed} k={budget:>3} tau={tau:<6} "
                              f"{c:<8} ppl={ppl:.4f}", flush=True)
                del model
                torch.cuda.empty_cache()

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, delimiter="\t", fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[wrote] {out}  ({len(rows)} rows)", flush=True)

    # ---- C(tau): does recalibrating Dense remove the crossover? ----
    def lm(arm, seed, budget, tau, c):
        for r in rows:
            if (r["arm"] == arm and r["seed"] == seed and r["budget"] == budget
                    and r["tau"] == tau and r["corpus"] == c):
                return math.log(r["ppl"])
        return None

    print("\n=== C(tau), mean over seeds and corpora ===")
    print("tau     mean C %    interpretation")
    summary = {}
    for tau in args.taus:
        vals = []
        for seed in args.seeds:
            for c in args.corpora:
                dt = lm("dense", seed, K_TIGHT, tau, c)
                df = lm("dense", seed, K_FULL, tau, c)
                mt = lm("mixed", seed, K_TIGHT, 1.0, c)
                mf = lm("mixed", seed, K_FULL, 1.0, c)
                if None in (dt, df, mt, mf):
                    continue
                vals.append(100.0 * ((mt - dt) - (mf - df)))
        if vals:
            summary[tau] = sum(vals) / len(vals)
            print(f"{tau:<7} {summary[tau]:+7.3f}     "
                  f"({len(vals)} cells)")
    if summary:
        best = min(summary, key=lambda t: abs(summary[t]))
        print(f"\nC closest to zero at tau = {best} (C = {summary[best]:+.3f} %)")
        print(f"C at tau = 1.0 (published path)  : {summary.get(1.0, float('nan')):+.3f} %")
        print("\nIf |C| at the best tau is close to |C| at tau=1.0, temperature")
        print("does NOT explain the crossover and the calibration rival is weakened.")
        print("If it collapses toward zero, the crossover is largely a calibration")
        print("artifact and the sparsity attribution does not survive.")
    json.dump({str(k): v for k, v in summary.items()},
              open(str(out).replace(".tsv", "_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
