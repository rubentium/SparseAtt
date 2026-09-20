#!/usr/bin/env python3
"""Passkey / needle-in-a-haystack retrieval under sparse deploy.

Fable's existential falsification: does block-sparse RANDOM selection destroy
retrieval at exactly the low densities where our PPL story shines?

For one checkpoint, sweeps deploy sparsity x needle depth, teacher-forces a
passkey prompt at 8k, and scores whether the model recovers the passkey tokens.
Reuses eval.sparse_eval.load_model_for_deploy (+ _sample_sparse_indices) so the
sparse-deploy path is identical to the PPL sweep.

Run one instance per GPU (one checkpoint each).
"""
from __future__ import annotations
import argparse, json, random, sys, math, os
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.sparse_eval import load_model_for_deploy, _sample_sparse_indices
from eval.moba_eval import load_moba
from eval.checkpoint import parse_dtype, resolve_device
from sparseatt import load_tokenizer

FILLER = ("The grass is green. The sky is blue. The sun is yellow. "
          "Here we go. There and back again. ")
PREFIX = ("There is an important piece of information hidden in the text below. "
          "Find it and remember it.\n\n")
QUESTION = "\n\nWhat is the pass key? The pass key is"


def build_example(tok, eval_len, depth_frac, rng):
    digits = [str(rng.randint(0, 9)) for _ in range(5)]
    key = " ".join(digits)  # space-separated -> reliably 1 token per digit
    needle = f"\n\nThe pass key is {key}. Remember it. {key} is the pass key.\n\n"
    ids_prefix = tok(PREFIX, add_special_tokens=False)["input_ids"]
    ids_needle = tok(needle, add_special_tokens=False)["input_ids"]
    ids_q = tok(QUESTION, add_special_tokens=False)["input_ids"]
    ids_ans = tok(" " + key, add_special_tokens=False)["input_ids"]
    fill_unit = tok(FILLER, add_special_tokens=False)["input_ids"]

    budget = eval_len - (len(ids_prefix) + len(ids_needle) + len(ids_q) + len(ids_ans))
    if budget < 0:
        raise ValueError("eval_len too small for prompt")
    reps = budget // len(fill_unit) + 2
    fill = (fill_unit * reps)[:budget]
    n_before = int(depth_frac * budget)
    n_after = budget - n_before
    ids = ids_prefix + fill[:n_before] + ids_needle + fill[n_before:n_before + n_after] + ids_q + ids_ans
    # exact-length fixups from rounding
    if len(ids) > eval_len:
        # trim from the after-filler region (keep needle + answer intact)
        over = len(ids) - eval_len
        cut_at = len(ids_prefix) + n_before + len(ids_needle)
        ids = ids[:cut_at] + ids[cut_at + over:]
    elif len(ids) < eval_len:
        pad = eval_len - len(ids)
        cut_at = len(ids_prefix) + n_before + len(ids_needle)
        ids = ids[:cut_at] + fill_unit[:pad] + ids[cut_at:]
    assert len(ids) == eval_len, (len(ids), eval_len)
    ans_len = len(ids_ans)
    return ids, ans_len


@torch.no_grad()
def score_batch(model, batch_ids, ans_lens, mask_mode, device, dtype, use_sparse):
    batch = torch.tensor(batch_ids, dtype=torch.long, device=device)
    si = _sample_sparse_indices(model, mask_mode) if use_sparse else None
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
        out = model(input_ids=batch, attention_mask=None, sparse_indices=si)
        logits = out["logits"].float()
    L = batch.shape[1]
    exact, tok_acc = [], []
    for i in range(batch.shape[0]):
        la = ans_lens[i]
        pred = logits[i, L - la - 1: L - 1, :].argmax(-1)   # [la]
        gold = batch[i, L - la: L]                          # [la]
        correct = (pred == gold)
        tok_acc.append(correct.float().mean().item())
        exact.append(float(correct.all().item()))
    return exact, tok_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tokenizer-path", required=True)
    ap.add_argument("--deploy-sparsity", nargs="+", default=["dense", "31", "16", "8", "4"])
    ap.add_argument("--deploy-mode", choices=["random", "topk"], default="random",
                    help="Deployment selector for non-dense values.")
    ap.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--n-per-depth", type=int, default=20)
    ap.add_argument("--eval-len", type=int, default=8192)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--mask-mode", default="resampled", choices=["resampled", "fixed"])
    ap.add_argument("--mask-pool-size", type=int, default=128)
    ap.add_argument("--mask-seed", type=int, default=1234)
    ap.add_argument("--example-seed", type=int, default=0)
    ap.add_argument("--sampling-seed", type=int, default=0)
    ap.add_argument("--share-masks", action="store_true")
    ap.add_argument("--force-sparse-layers", default="all", choices=["all", "checkpoint"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attention-temperature", type=float, default=1.0,
                    help="Evaluation-only global attention temperature (q_norm / tau).")
    ap.add_argument("--tsv-output", required=True)
    args = ap.parse_args()
    if not math.isfinite(args.attention_temperature) or args.attention_temperature <= 0:
        raise ValueError("--attention-temperature must be finite and > 0")

    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    tok = load_tokenizer(args.tokenizer_path)
    rng = random.Random(args.example_seed)
    torch.manual_seed(args.sampling_seed)

    # pre-build examples per depth (same across densities for a fair comparison)
    examples = {d: [build_example(tok, args.eval_len, d, rng) for _ in range(args.n_per_depth)]
                for d in args.depths}

    rows = []
    partial = Path(args.tsv_output); partial.parent.mkdir(parents=True, exist_ok=True)
    marker = Path(str(partial) + ".inprogress"); marker.touch()
    fields = ["label", "ckpt", "deploy", "density", "depth", "exact_match", "token_acc", "n"]
    def flush_row(row):
        new = not partial.exists() or partial.stat().st_size == 0
        with open(partial, "a") as h:
            if new: h.write("\t".join(fields) + "\n")
            h.write("\t".join(str(row[k]) for k in fields) + "\n"); h.flush(); os.fsync(h.fileno())
    for ds in args.deploy_sparsity:
        print(f"[{args.label}] loading deploy_sparsity={ds} ...", flush=True)
        if args.deploy_mode == "topk" and str(ds).lower() != "dense":
            model = load_moba(Path(args.checkpoint), int(ds), args.block_size, device, dtype,
                              attention_temperature=args.attention_temperature)
        else:
            model = load_model_for_deploy(
                checkpoint_dir=args.checkpoint, deploy_sparsity=ds, eval_len=args.eval_len,
                block_size=args.block_size, pattern="random",
                force_sparse_layers=args.force_sparse_layers, mask_pool_size=args.mask_pool_size,
                mask_seed=args.mask_seed, h2o_recent=32, device=device, dtype=dtype,
                share_masks=args.share_masks)
        if args.attention_temperature != 1.0:
            with torch.no_grad():
                for layer in model.model.layers:
                    layer.self_attn.q_norm.weight.div_(args.attention_temperature)
        use_sparse = str(ds).lower() != "dense"
        dens = None
        for depth in args.depths:
            ex = examples[depth]
            ans_len = ex[0][1]
            all_exact, all_tok = [], []
            for i in range(0, len(ex), args.batch_size):
                chunk = ex[i:i + args.batch_size]
                bids = [ids for ids, _ in chunk]
                alens = [a for _, a in chunk]
                e, t = score_batch(model, bids, alens, args.mask_mode, device, dtype,
                                   use_sparse and args.deploy_mode == "random")
                all_exact += e; all_tok += t
            if use_sparse and dens is None:
                if args.deploy_mode == "topk":
                    dens = int(ds) / max(args.eval_len // args.block_size, 1)
                else:
                    dens = sum(l.self_attn.realized_block_density() for l in model.model.layers
                               if getattr(l, "is_sparse", False))
                    nlayer = sum(1 for l in model.model.layers if getattr(l, "is_sparse", False))
                    dens = dens / max(nlayer, 1)
            density = 1.0 if not use_sparse else dens
            em = sum(all_exact) / len(all_exact)
            ta = sum(all_tok) / len(all_tok)
            print(f"[{args.label}] ds={ds} density={density:.3f} depth={depth} "
                  f"exact={em:.2f} tokacc={ta:.2f}", flush=True)
            rows.append(dict(label=args.label, ckpt=Path(args.checkpoint).name, deploy=ds,
                             density=round(density, 4), depth=depth, exact_match=round(em, 4),
                             token_acc=round(ta, 4), n=len(all_exact)))
            flush_row(rows[-1])
        del model
        torch.cuda.empty_cache()

    out = Path(args.tsv_output); out.parent.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    with open(out, "w") as f:
        f.write("label\tckpt\tdeploy\tdensity\tdepth\texact_match\ttoken_acc\tn\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in
                    ["label", "ckpt", "deploy", "density", "depth", "exact_match", "token_acc", "n"]) + "\n")
    # density-averaged summary
    print(f"\n[{args.label}] === retrieval accuracy (exact-match) vs deploy density ===", flush=True)
    bydens = {}
    for r in rows:
        bydens.setdefault((r["deploy"], r["density"]), []).append(r["exact_match"])
    for (dp, de), vs in bydens.items():
        print(f"[{args.label}]   deploy={dp:>5} density={de:.3f}  mean_exact={sum(vs)/len(vs):.3f}", flush=True)
    print(f"[{args.label}] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
