#!/usr/bin/env python3
"""RULER-style long-context eval under sparse deploy (Fable's 'does the retrieval gap
survive real long-context tasks, not just passkey' test).

Tasks (the retrieval + multi-hop families Fable flagged):
  - niah_multikey : K distractor key->value pairs planted in a haystack; retrieve ONE
                    target key's value. Tests retrieval robustness to distractors.
  - niah_multivalue: one key with V values; retrieve all V. (scored on all value tokens)
  - vt            : variable-tracking chain X1=val; X2=X1; ...; Xh=X(h-1); retrieve X_h's
                    root value. Multi-hop reasoning over long context.

Reuses eval.sparse_eval.load_model_for_deploy + eval.passkey_eval.score_batch so the
sparse-deploy path is identical to passkey/PPL. One instance per GPU per (task).
"""
from __future__ import annotations
import os
import argparse, math, random, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.sparse_eval import load_model_for_deploy
from eval.passkey_eval import score_batch, FILLER
from eval.checkpoint import parse_dtype, resolve_device
from sparseatt import load_tokenizer

WORDS = ["apple", "river", "copper", "meadow", "lantern", "harbor", "cactus", "velvet",
         "quartz", "maple", "cobalt", "jasmine", "falcon", "pebble", "cinder", "willow"]
PREFIX = "Read the text below carefully and remember the information it contains.\n\n"


def _val(rng):
    return " ".join(str(rng.randint(0, 9)) for _ in range(5))


def _assemble(tok, eval_len, depth_frac, ids_items_spread, ids_q, ids_ans, context_mode="normal"):
    """Place the item-token-lists spread across a filler haystack at ~depth_frac,
    then question + answer, padded/trimmed to exactly eval_len."""
    ids_prefix = tok(PREFIX, add_special_tokens=False)["input_ids"]
    fill_unit = tok(FILLER, add_special_tokens=False)["input_ids"]
    items_len = sum(len(x) for x in ids_items_spread)
    budget = eval_len - (len(ids_prefix) + items_len + len(ids_q) + len(ids_ans))
    if budget < 0:
        raise ValueError("eval_len too small")
    reps = budget // len(fill_unit) + 2
    fill = (fill_unit * reps)[:budget]
    if context_mode == "no_needle":
        # Floor control: replace each evidence item with equal-length filler so the
        # answer is unrecoverable while length, layout and prompt format are identical.
        _cyc = (fill_unit * (max((len(x) for x in ids_items_spread), default=0) // len(fill_unit) + 2))
        ids_items_spread = [_cyc[:len(x)] for x in ids_items_spread]
    # spread items through the filler: place them starting around depth_frac, spaced out
    n = len(ids_items_spread)
    body = list(ids_prefix)
    start = int(depth_frac * budget * 0.5)
    seg = max(1, (budget - start) // max(n, 1))
    fpos = 0
    body += fill[:start]; fpos = start
    for i, item in enumerate(ids_items_spread):
        body += item
        take = min(seg, budget - fpos)
        if take > 0:
            body += fill[fpos:fpos + take]; fpos += take
    if fpos < budget:
        body += fill[fpos:budget]
    ids = body + ids_q + ids_ans
    if len(ids) > eval_len:
        over = len(ids) - eval_len
        # trim from the tail filler region (before the question)
        cut = len(ids) - len(ids_q) - len(ids_ans)
        ids = ids[:cut - over] + ids[cut:]
    elif len(ids) < eval_len:
        pad = eval_len - len(ids)
        cut = len(ids) - len(ids_q) - len(ids_ans)
        ids = ids[:cut] + fill_unit[:pad] + ids[cut:]
    assert len(ids) == eval_len, (len(ids), eval_len)
    return ids, len(ids_ans)


def build_niah_multikey(tok, eval_len, depth, rng, n_keys=4, context_mode="normal", **_):
    words = rng.sample(WORDS, n_keys)
    vals = {w: _val(rng) for w in words}
    target = rng.choice(words)
    items = [tok(f"\nThe special magic number for {w} is {vals[w]}.\n",
                 add_special_tokens=False)["input_ids"] for w in words]
    q = tok(f"\n\nWhat is the special magic number for {target}? "
            f"The special magic number for {target} is", add_special_tokens=False)["input_ids"]
    ans = tok(" " + vals[target], add_special_tokens=False)["input_ids"]
    return _assemble(tok, eval_len, depth, items, q, ans, context_mode)


def build_niah_multivalue(tok, eval_len, depth, rng, n_vals=3, context_mode="normal", **_):
    key = rng.choice(WORDS)
    vals = [_val(rng) for _ in range(n_vals)]
    items = [tok(f"\nOne of the special magic numbers for {key} is {v}.\n",
                 add_special_tokens=False)["input_ids"] for v in vals]
    q = tok(f"\n\nList the special magic numbers for {key}. They are:", add_special_tokens=False)["input_ids"]
    ans = tok(" " + " , ".join(vals), add_special_tokens=False)["input_ids"]
    return _assemble(tok, eval_len, depth, items, q, ans, context_mode)


def build_vt(tok, eval_len, depth, rng, hops=4, context_mode="normal", **_):
    root = _val(rng)
    items = [tok(f"\nVAR X1 = {root}.\n", add_special_tokens=False)["input_ids"]]
    for h in range(2, hops + 1):
        items.append(tok(f"\nVAR X{h} = X{h-1}.\n", add_special_tokens=False)["input_ids"])
    q = tok(f"\n\nTrace the assignments. What is the value of X{hops}? X{hops} =",
            add_special_tokens=False)["input_ids"]
    ans = tok(" " + root, add_special_tokens=False)["input_ids"]
    return _assemble(tok, eval_len, depth, items, q, ans, context_mode)


BUILDERS = {"niah_multikey": build_niah_multikey,
            "niah_multivalue": build_niah_multivalue,
            "vt": build_vt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--task", required=True, choices=list(BUILDERS))
    ap.add_argument("--tokenizer-path", required=True)
    ap.add_argument("--deploy-sparsity", nargs="+", default=["dense", "31", "16", "8"])
    ap.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--n-per-depth", type=int, default=50)
    ap.add_argument("--eval-len", type=int, default=8192)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--mask-mode", default="resampled")
    ap.add_argument("--mask-pool-size", type=int, default=128)
    ap.add_argument("--mask-seed", type=int, default=1234)
    ap.add_argument("--example-seed", type=int, default=0)
    ap.add_argument("--sampling-seed", type=int, default=0)
    ap.add_argument("--share-masks", action="store_true")
    ap.add_argument("--n-keys", type=int, default=4)
    ap.add_argument("--n-values", type=int, default=3)
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument(
        "--attention-temperature",
        type=float,
        default=1.0,
        help="Evaluation-only softmax temperature: scales q_norm gains by 1/tau.",
    )
    ap.add_argument("--tsv-output", required=True)
    ap.add_argument("--context-mode", default="normal", choices=["normal", "no_needle"],
                    help="no_needle replaces evidence spans with filler: retrieval floor control.")
    args = ap.parse_args()
    if not math.isfinite(args.attention_temperature) or args.attention_temperature <= 0:
        raise ValueError("--attention-temperature must be finite and > 0")

    device = resolve_device(args.device); dtype = parse_dtype(args.dtype)
    tok = load_tokenizer(args.tokenizer_path); rng = random.Random(args.example_seed)
    torch.manual_seed(args.sampling_seed)
    builder = BUILDERS[args.task]
    builder_args = {
        "n_keys": args.n_keys,
        "n_vals": args.n_values,
        "hops": args.hops,
        "context_mode": args.context_mode,
    }
    examples = {d: [builder(tok, args.eval_len, d, rng, **builder_args) for _ in range(args.n_per_depth)]
                for d in args.depths}

    rows = []
    partial = Path(args.tsv_output); partial.parent.mkdir(parents=True, exist_ok=True)
    marker = Path(str(partial) + ".inprogress"); marker.touch()
    def flush_row(row):
        new = not partial.exists() or partial.stat().st_size == 0
        with open(partial, "a") as h:
            if new: h.write("label\ttask\tdeploy\tdensity\tdepth\texact_match\ttoken_acc\tn\n")
            h.write("\t".join(str(x) for x in row) + "\n"); h.flush(); os.fsync(h.fileno())
    for ds in args.deploy_sparsity:
        print(f"[{args.label}/{args.task}] deploy={ds} loading ...", flush=True)
        model = load_model_for_deploy(
            checkpoint_dir=args.checkpoint, deploy_sparsity=ds, eval_len=args.eval_len,
            block_size=args.block_size, pattern="random", force_sparse_layers="all",
            mask_pool_size=args.mask_pool_size, mask_seed=args.mask_seed, h2o_recent=32,
            device=device, dtype=dtype, share_masks=args.share_masks)
        if args.attention_temperature != 1.0:
            with torch.no_grad():
                for layer in model.model.layers:
                    attn = layer.self_attn
                    if not hasattr(attn, "q_norm"):
                        raise TypeError(
                            "Temperature calibration requires q_norm attention layers, "
                            f"got {type(attn).__name__}"
                        )
                    attn.q_norm.weight.div_(args.attention_temperature)
            print(
                f"[{args.label}/{args.task}] attention_temperature="
                f"{args.attention_temperature}",
                flush=True,
            )
        use_sparse = str(ds).lower() != "dense"
        dens = None
        for depth in args.depths:
            ex = examples[depth]
            all_exact, all_tok = [], []
            for i in range(0, len(ex), args.batch_size):
                chunk = ex[i:i + args.batch_size]
                bids = [a for a, _ in chunk]; alens = [b for _, b in chunk]
                e, t = score_batch(model, bids, alens, args.mask_mode, device, dtype, use_sparse)
                all_exact += e; all_tok += t
            if use_sparse and dens is None:
                ll = [l.self_attn.realized_block_density() for l in model.model.layers if getattr(l, "is_sparse", False)]
                dens = sum(ll) / max(len(ll), 1)
            density = 1.0 if not use_sparse else dens
            em = sum(all_exact) / len(all_exact); ta = sum(all_tok) / len(all_tok)
            print(f"[{args.label}/{args.task}] deploy={ds} density={density:.3f} depth={depth} "
                  f"exact={em:.2f} tokacc={ta:.2f}", flush=True)
            rows.append((args.label, args.task, ds, round(density, 4), depth, round(em, 4), round(ta, 4), len(all_exact)))
            flush_row(rows[-1])
        del model; torch.cuda.empty_cache()

    out = Path(args.tsv_output); out.parent.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    with open(out, "w") as f:
        f.write("label\ttask\tdeploy\tdensity\tdepth\texact_match\ttoken_acc\tn\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    print(f"[{args.label}/{args.task}] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
