#!/usr/bin/env python3
"""Generate additional TRAINING seeds for the Fixed and Resampled 365M arms.

Why: Fixed and Resampled currently have n=1. They are the two arms that carry
the flatness/anchor decomposition -- the paper's most defensible mechanistic
claim -- and at n=1 the decomposition cannot be defended. Notably the n=1 data
suggests Resampled ~= Mixed on BOTH axes, which would mean budget diversity
(the thing the method is named for) is redundant. That has to be measured, not
assumed, and it cuts either way.

Design: clone the existing seed-42 configs byte-for-byte and change ONLY
`training.seed` and `training.output_dir`. In particular `sparse_mask_seed` and
`sparse_mask_cache_dir` are held fixed, so the new runs vary the TRAINING seed
(init + data order) and not the mask family. Note the pre-existing `fixed_s1`
vs `fixed_s2` pair varies the *mask* seed at one training seed, so it does not
provide training-seed variance -- which is exactly the gap this fills.

Geometry is unchanged from the originals: single GPU, per_device_batch 2,
accum 10 => 163,840 tokens/optimizer step, 44,000 steps.
"""
import json
import os

BASE = "/mloscratch/homes/navasard/sparse"
CFG = f"{BASE}/SparseAtt/configs/ladder8k"
CKPT = f"{BASE}/checkpoints"

# (base config, arm tag, new training seeds)
PLAN = [
    ("resampled.json", "l8k365m_resampled", [43, 44]),
    ("fixed_s1.json", "l8k365m_fixed_s1", [43, 44]),
]


def main():
    made = []
    for base_name, arm, seeds in PLAN:
        base = json.load(open(os.path.join(CFG, base_name)))
        for s in seeds:
            c = json.loads(json.dumps(base))
            out = f"{CKPT}/{arm}_seed{s}"
            c["training"]["seed"] = s
            c["training"]["output_dir"] = out
            c["training"]["resume_from_checkpoint"] = None
            c["training"]["force_new_run"] = False  # allow clean auto-resume
            w = c.setdefault("wandb", {})
            w["name"] = f"{w.get('name', arm)} seed{s}"
            w["tags"] = list(w.get("tags", [])) + [f"seed{s}", "seedvariance"]

            # sanity: the mask family must be identical to seed 42
            assert c["attention"]["sparse_mask_seed"] == base["attention"]["sparse_mask_seed"]
            assert c["attention"]["sparse_mask_cache_dir"] == base["attention"]["sparse_mask_cache_dir"]
            assert c["attention"]["sparse_mask_pool_size"] == base["attention"]["sparse_mask_pool_size"]
            assert c["attention"]["sparse_num_random_blocks"] == 31

            path = os.path.join(CFG, f"{arm}_seed{s}.json")
            json.dump(c, open(path, "w"), indent=2)
            made.append((path, out, c["attention"]["sparse_mask_pool_size"], s))
            print(f"wrote {path}\n   -> output_dir={out} pool={c['attention']['sparse_mask_pool_size']} seed={s}")

    print("\n=== collision check (must all be absent) ===")
    for _, out, _, _ in made:
        print(f"  {out}: {'EXISTS -- WILL RESUME' if os.path.exists(out) else 'clean'}")


if __name__ == "__main__":
    main()
