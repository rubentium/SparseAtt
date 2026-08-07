#!/usr/bin/env python3
"""Generate continuation-control configs (R2-1 non-sparse corruption control).

Resumes the existing Dense 365M checkpoints and continues training with attention
dropout. Critical detail: the checkpoints sit at step 44000 of a COSINE schedule, so
the restored LR is ~0. We therefore force lr_scheduler="constant" with warmup_steps=0,
which makes the restored LambdaLR return a flat multiplier of 1.0; combined with the
existing resume-time base_lrs override this yields a genuine constant LR. Without
this the dropout would be applied at zero LR and the experiment would be void.
"""
import json, sys, pathlib

CKPT = {
    "42": "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense/run_20260707_034553",
    "43": "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed43/run_20260722_221755",
    "44": "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed44/run_20260722_223953",
    "45": "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed45/run_20260722_221755",
    "46": "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed46/run_20260722_223953",
}
BASE = pathlib.Path("/mloscratch/homes/navasard/sparse/SparseAtt/configs/ladder8k/dense.json")
OUT = pathlib.Path("/mloscratch/homes/navasard/sparse/configs_dropctl")
OUT.mkdir(parents=True, exist_ok=True)

def make(seed, p, steps, lr, tag):
    c = json.loads(BASE.read_text())
    c["model"]["init_from_scratch"] = False
    c["model"]["attention_dropout"] = p
    c["data"]["val_path"] = "/mloscratch/homes/navasard/data/fineweb_val_seed42"
    t = c["training"]
    t["resume_from_checkpoint"] = f"{CKPT[seed]}/checkpoint-44000"
    t["force_new_run"] = True
    t["output_dir"] = f"/mloscratch/homes/navasard/sparse/checkpoints/dropctl_{tag}"
    t["max_steps"] = 44000 + steps
    t["learning_rate"] = lr
    t["lr_scheduler"] = "constant"   # see module docstring: cosine is exhausted
    t["warmup_steps"] = 0
    t["seed"] = int(seed)
    t["eval_steps"] = max(25, steps // 4)
    t["save_steps"] = steps          # single save at the end
    t["logging_steps"] = 10
    c["wandb"]["enabled"] = False
    c["wandb"]["name"] = f"dropctl_{tag}"
    resume_parent = str(pathlib.Path(t["resume_from_checkpoint"]).parent)
    assert not t["output_dir"].startswith(resume_parent), (
        f"output_dir {t['output_dir']} would write into the baseline dir {resume_parent}")
    assert t["force_new_run"] is True, "force_new_run must be True or baselines get contaminated"
    f = OUT / f"{tag}.json"
    f.write_text(json.dumps(c, indent=2))
    return f

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        print(make("42", 0.30, 20, 5e-5, "smoke_p30"))
    elif mode == "calib":
        for p in (0.0, 0.05, 0.10, 0.20):
            print(make("42", p, 300, 5e-5, f"calib_p{int(p*100):02d}"))
