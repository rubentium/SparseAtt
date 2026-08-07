#!/usr/bin/env python3
"""Serialize training-arm identity from train logs into a durable manifest.

WHY THIS EXISTS
---------------
`dense_mode=True` is a trainer-level flag that is NEVER written into checkpoint
config.json. A Dense-trained run therefore has a config.json byte-identical to a
Fixed-mask arm (attention_type=sparse_stochastic, sparse_mask_pool_size=1).
Arm identity for those runs exists ONLY in the training log. If logs rotate or a
pod is reclaimed, that identity becomes permanently unrecoverable.

A single log may cover several runs (resume -> new output_dir), so the file is
parsed in per-run segments rather than as one blob.
"""
import json, os, re, glob
from collections import Counter

LOG_DIR = "/mloscratch/homes/navasard/sparse/train_logs"
OUT = "/mloscratch/homes/navasard/sparse/arm_manifest.json"
SKIP_EXT = {".py", ".sh", ".json", ".tsv", ".md", ".pid"}
OUTDIR_RE = re.compile(r'"output_dir"\s*:\s*"([^"]+)"')


def field(txt, key):
    m = re.search(r'"%s"\s*:\s*("?)([^",\n]*)\1' % re.escape(key), txt)
    return m.group(2).strip() if m else None


def nrb_set(txt):
    m = re.search(r'"sparse_mixed_nrb_set"\s*:\s*(\[[^\]]*\]|null)', txt)
    if not m:
        return None
    v = m.group(1)
    return None if v == "null" else re.sub(r"\s+", "", v)


def classify(dense_mode, attn, pool, nset):
    """Arm from TRAINER semantics. dense_mode overrides everything."""
    if dense_mode or attn == "dense":
        return "Dense"
    if attn == "moba":
        return "MoBA"
    if attn == "asentmax":
        return "ASentMax"
    if attn == "sparse_stochastic":
        if nset:
            return "Mixed"
        try:
            if int(pool) <= 1:
                return "Fixed"
        except (TypeError, ValueError):
            pass
        return "Resampled"
    return "UNKNOWN"


def config_arm(outdir):
    """Read the newest checkpoint config.json. Authoritative for sparse params
    (a resumed run's log may omit sparse_mixed_nrb_set), but blind to
    dense_mode, which the caller must apply first."""
    try:
        steps = [
            (int(d.split("-")[1]), d)
            for d in os.listdir(outdir)
            if d.startswith("checkpoint-") and d.split("-")[1].isdigit()
        ]
    except OSError:
        return None, None
    if not steps:
        return None, None
    for _, d in sorted(steps, reverse=True):
        cp = os.path.join(outdir, d, "config.json")
        if os.path.exists(cp):
            try:
                c = json.load(open(cp))
            except (OSError, ValueError):
                continue
            nset = c.get("sparse_mixed_nrb_set")
            return classify(
                False,
                c.get("attention_type"),
                c.get("sparse_mask_pool_size"),
                re.sub(r"\s+", "", json.dumps(nset)) if nset else None,
            ), cp
    return None, None


records = {}
for path in sorted(glob.glob(os.path.join(LOG_DIR, "*"))):
    if not os.path.isfile(path) or os.path.splitext(path)[1] in SKIP_EXT:
        continue
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        continue

    hits = list(OUTDIR_RE.finditer(txt))
    if not hits:
        continue

    base = os.path.basename(path)
    status = "ok"
    for tag in ("NAN", "INTERRUPTED", "PARTIAL", "REPRO", "GPU1"):
        if tag in base:
            status = "aborted:" + tag
            break

    for i, h in enumerate(hits):
        outdir = h.group(1)
        if not outdir.startswith("/") or outdir.startswith("/tmp/"):
            continue
        # window: the config dump containing this output_dir, through to the
        # next run's dump (or EOF for the last one).
        lo = max(0, h.start() - 4000)
        hi = hits[i + 1].start() if i + 1 < len(hits) else len(txt)
        seg = txt[lo:hi]

        dense_mode = "dense_mode=True" in seg
        attn = field(seg, "attention_type")
        pool = field(seg, "sparse_mask_pool_size")
        nset = nrb_set(seg)
        log_arm = classify(dense_mode, attn, pool, nset)
        cfg_arm, cfg_path = config_arm(outdir)
        # dense_mode is only ever in the log and overrides everything;
        # otherwise config.json wins because resume logs can omit sparse params.
        if dense_mode:
            arm, arm_source = "Dense", "log:dense_mode"
        elif cfg_arm:
            arm, arm_source = cfg_arm, "config.json"
        else:
            arm, arm_source = log_arm, "log"
        wb = re.findall(r"run-[0-9_]+-[a-z0-9]+", seg)
        steps = re.findall(r"checkpoint-(\d+)", seg)

        rec = {
            "arm": arm,
            "arm_source": arm_source,
            "arm_from_log": log_arm,
            "arm_from_config": cfg_arm,
            "dense_mode": dense_mode,
            "attention_type": attn,
            "sparse_mask_pool_size": pool,
            "sparse_mixed_nrb_set": nset,
            "wandb_run": wb[-1] if wb else None,
            "max_checkpoint_step": max((int(s) for s in steps), default=None),
            "source_log": base,
            "status": status,
            "config_json_is_misleading": bool(dense_mode),
        }
        prev = records.get(outdir)
        if (
            prev is None
            or (prev["status"] != "ok" and status == "ok")
            or (
                prev["status"] == status
                and (rec["max_checkpoint_step"] or 0) > (prev["max_checkpoint_step"] or 0)
            )
        ):
            records[outdir] = rec

manifest = {
    "_README": (
        "Arm identity resolved from TRAINING LOGS, not config.json. "
        "dense_mode=true means the run trained with standard causal SDPA (Dense) "
        "even though config.json reports attention_type=sparse_stochastic with "
        "sparse_mask_pool_size=1, which is indistinguishable from a Fixed arm. "
        "Entries with config_json_is_misleading=true MUST NOT be attributed from "
        "config.json. Note: logs cannot distinguish MoBA from MoBA-matched; use "
        "the checkpoint directory name for that distinction."
    ),
    "runs": records,
}
with open(OUT, "w") as f:
    json.dump(manifest, f, indent=2, sort_keys=True)

mis = sum(1 for r in records.values() if r["config_json_is_misleading"])
print("wrote %s" % OUT)
print("runs: %d   config.json-misleading: %d" % (len(records), mis))
print("arms:", dict(Counter(r["arm"] for r in records.values())))
