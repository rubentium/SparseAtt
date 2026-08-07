#!/usr/bin/env python3
"""Generate the missing 365M seed-42 Dense/Mixed evaluation jobs.

Seed-42 Dense and Mixed were evaluated under older, differently-parameterised
suites, so they are absent from M2D_365M_MULTISEED_20260731. That leaves the
paired multiseed cells at n=4 for those arms. Cloning the seed-43 job
definitions guarantees byte-identical evaluation parameters, which is the whole
point -- the seed-42 numbers are only usable if the eval config matches.

Seed 42 lives in a differently-named checkpoint directory for Dense
(l8k365m_dense, not l8k365m_dense_seed42), so that path is remapped explicitly.
"""
import json
import os

BASE = (
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731/"
)
OUT = BASE + "jobs.seed42_fill.json"
CKPT_ROOT = "/mloscratch/homes/navasard/sparse/checkpoints/"

# Dense seed 42 predates the seed-suffixed naming scheme, so the generic
# seed43 -> seed42 rewrite would produce a path that does not exist.
DENSE_43 = "l8k365m_dense_seed43/run_20260722_221755"
DENSE_42 = "l8k365m_dense/run_20260707_034553"
SENTINEL = "__DENSE42_PATH__"


def rewrite(job, arm):
    s = json.dumps(job)
    if arm == "dense":
        s = s.replace(DENSE_43, SENTINEL)
    s = s.replace("seed43", "seed42")
    if arm == "dense":
        s = s.replace(SENTINEL, DENSE_42)
    return json.loads(s)


def checkpoint_of(job):
    """Some eval entrypoints take --checkpoint, others --checkpoints."""
    cmd = job["command"]
    for i, tok in enumerate(cmd):
        if tok in ("--checkpoint", "--checkpoints"):
            return cmd[i + 1]
    return None


def main():
    jobs = []
    for jf in ("jobs.json", "jobs.baselines.json"):
        d = json.load(open(BASE + jf))
        jobs += d if isinstance(d, list) else d.get("jobs", [])

    out, skipped, bad = [], 0, []
    for arm, token in (("dense", "l8k365m_dense_seed43/"),
                       ("mixed", "l8k365m_mixed_seed43/")):
        src = [j for j in jobs if token in " ".join(j["command"])]
        for j in src:
            nj = rewrite(j, arm)
            ck = checkpoint_of(nj)
            if not ck or not os.path.isdir(ck):
                bad.append(ck)
                continue
            # Never silently reuse a stale artefact from an older suite.
            if os.path.isfile(nj["output"]) and os.path.getsize(nj["output"]) > 20:
                skipped += 1
                continue
            nj["status"] = "pending"
            out.append(nj)
        print(f"{arm:6s} seed43 source jobs: {len(src)}")

    if bad:
        print(f"\nERROR: {len(bad)} jobs reference a missing checkpoint")
        for b in sorted(set(bad))[:5]:
            print("  ", b)
        raise SystemExit(1)

    seen, dedup = set(), []
    for j in out:
        if j["output"] not in seen:
            seen.add(j["output"])
            dedup.append(j)

    for j in dedup:
        os.makedirs(os.path.dirname(j["output"]), exist_ok=True)
        if j.get("log"):
            os.makedirs(os.path.dirname(j["log"]), exist_ok=True)

    json.dump({"jobs": dedup}, open(OUT, "w"), indent=1)
    ckpts = sorted({checkpoint_of(j) for j in dedup})
    print(f"\nalready present, skipped : {skipped}")
    print(f"new seed-42 jobs staged  : {len(dedup)}")
    print(f"jobfile                  : {OUT}")
    print("\ncheckpoints referenced:")
    for c in ckpts:
        print("  ", c)


if __name__ == "__main__":
    main()
