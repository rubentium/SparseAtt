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
from eval.moba_eval import score_ppl                            # noqa: E402
from eval.sparse_eval import _load_weights, build_packed_windows  # noqa: E402
from sparseatt import Qwen3Config, Qwen3ForCausalLM, load_tokenizer  # noqa: E402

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


def load_moba_eager(ckpt: Path, top_k: int, block_size: int, device, dtype):
    """Same as eval.moba_eval.load_moba, including torch.compile.

    Compilation is required for correctness here, not just speed: eager
    flex_attention was measured to ignore the BlockMask entirely (top_k 64 and 4
    gave identical perplexity), which would silently void the whole probe.
    """
    config = Qwen3Config.from_json(str(ckpt / "config.json"))
    config.attention_type = "moba"
    config.moba_block_size = block_size
    config.moba_top_k = top_k
    model = Qwen3ForCausalLM(config).to(device=device, dtype=dtype)
    _load_weights(model, ckpt)
    model.eval()
    return torch.compile(model)


def apply_temperature(model, tau: float) -> None:
    """Scale attention logits by 1/tau by rescaling the query RMSNorm gain.

    Why not a flex_attention score_mod hook: in eager mode flex_attention ignores
    the BlockMask (verified -- budgets 64 and 4 returned identical perplexity), and
    under torch.compile a monkeypatched callable may never be retraced. Rescaling a
    parameter is exact and works in both modes.

    Correctness: logits = (q . k)/sqrt(d), and q is produced by q_norm, whose output
    is then rotated by RoPE. RoPE is a rotation and therefore linear, so scaling
    q_norm's gain by 1/tau scales the logits by exactly 1/tau -- a softmax
    temperature.

    Note this deliberately leaves the MoBA top-k block SELECTION unchanged: the
    gate scores are scaled by the same positive constant, and top-k is invariant to
    that. So this isolates the calibration of the attention distribution from the
    choice of which blocks are attended, which is exactly the rival being tested.
    """
    for layer in model.model.layers:
        attn = layer.self_attn
        if not hasattr(attn, "q_norm"):
            raise TypeError(f"expected MoBA attention, got {type(attn).__name__}")
        if not hasattr(attn, "_pristine_qnorm"):
            attn._pristine_qnorm = attn.q_norm.weight.detach().clone()
        with torch.no_grad():
            attn.q_norm.weight.copy_(attn._pristine_qnorm / tau)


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
                model = load_moba_eager(Path(ck), budget, BLOCK_SIZE, device, dtype)
                # Both arms are swept: the fair question is whether the crossover
                # survives when EACH arm is granted its best per-budget temperature.
                for tau in args.taus:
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

    # ---- Does per-budget recalibration remove the crossover? ----
    def ppl_at(arm, seed, budget, tau, c):
        for r in rows:
            if (r["arm"] == arm and r["seed"] == seed and r["budget"] == budget
                    and r["tau"] == tau and r["corpus"] == c):
                return r["ppl"]
        return None

    def best_tau(arm, seed, budget, c):
        """Oracle-optimal temperature for this arm/budget/corpus."""
        cand = [(ppl_at(arm, seed, budget, t, c), t) for t in args.taus]
        cand = [(p, t) for p, t in cand if p is not None]
        return min(cand)[1] if cand else None

    base_vals, orac_vals, chosen = [], [], []
    for seed in args.seeds:
        for c in args.corpora:
            b = {}
            ok = True
            for arm in ("dense", "mixed"):
                for budget in (K_FULL, K_TIGHT):
                    t = best_tau(arm, seed, budget, c)
                    p1 = ppl_at(arm, seed, budget, 1.0, c)
                    p2 = ppl_at(arm, seed, budget, t, c) if t else None
                    if p1 is None or p2 is None:
                        ok = False
                        break
                    b[(arm, budget)] = (math.log(p1), math.log(p2))
                    if arm == "dense":
                        chosen.append((seed, c, budget, t))
            if not ok:
                continue
            dt, mt = b[("dense", K_TIGHT)], b[("mixed", K_TIGHT)]
            df, mf = b[("dense", K_FULL)], b[("mixed", K_FULL)]
            base_vals.append(100.0 * ((mt[0] - dt[0]) - (mf[0] - df[0])))
            orac_vals.append(100.0 * ((mt[1] - dt[1]) - (mf[1] - df[1])))

    print("\n=== Does per-budget temperature recalibration explain the crossover? ===")
    if base_vals:
        base = sum(base_vals) / len(base_vals)
        orac = sum(orac_vals) / len(orac_vals)
        print(f"cells                                  : {len(base_vals)}")
        print(f"mean C, published path (tau = 1)       : {base:+7.3f} %")
        print(f"mean C, both arms oracle-recalibrated  : {orac:+7.3f} %")
        if abs(base) > 1e-9:
            print(f"fraction of the crossover explained     : "
                  f"{100.0 * (1 - orac / base):+6.1f} %")
        print("\nDense's chosen temperature by budget:")
        for budget in (K_FULL, K_TIGHT):
            ts = [t for (_, _, bg, t) in chosen if bg == budget and t]
            if ts:
                print(f"  k={budget:>3}: mean tau = {sum(ts)/len(ts):.4f}  "
                      f"(values: {sorted(set(ts))})")
        print("\nReading this: the oracle temperature is fitted on the same windows")
        print("it is scored on, so it is an UPPER BOUND on what calibration can")
        print("explain. If C survives even this generous treatment, the calibration")
        print("rival is weakened. If C collapses toward zero, a large part of the")
        print("crossover is deployment-time miscalibration rather than sparsity.")
        json.dump({"mean_C_tau1": base, "mean_C_oracle": orac,
                   "cells": len(base_vals)},
                  open(str(out).replace(".tsv", "_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
