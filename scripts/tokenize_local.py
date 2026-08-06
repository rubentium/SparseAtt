#!/usr/bin/env python3
"""Local-file long-document tokenizer (no HF streaming, no throttle).

Reads raw text directly from the on-disk HF cache and tokenizes per-document,
keeping docs >= --min-len tokens, concat-within-source (EOS-separated), chunk to
--max-len. Writes parquet parts with the SAME schema as tokenize_longdoc.py so the
existing finalize step merges them with the already-built papers/pg19/gutenberg parts.

Sources (all local under /mloscratch/hf_cache):
  - web    : HuggingFaceFW/fineweb-edu sample/100BT   (parquet)
  - slimpj : cerebras/SlimPajama-627B train/chunk1     (jsonl.zst), DROP RedPajamaBook (Books3, IP)
"""
import argparse
import glob
import io
import json
import multiprocessing as mp
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pyarrow as pa
import pyarrow.parquet as pq

TOKENIZER = "/mloscratch/homes/navasard/qwen3_06b_base"
CACHE = "/mloscratch/hf_cache/hub"

DROP_TAGS = {"RedPajamaBook"}  # Books3 — IP


def find_files(pattern):
    return sorted(glob.glob(pattern, recursive=True))


SOURCES = {
    "web": {
        "reader": "parquet",
        "glob": CACHE + "/datasets--HuggingFaceFW--fineweb-edu/snapshots/*/sample/100BT/*.parquet",
        "field": "text",
    },
    "slimpj": {
        "reader": "jsonl_zst",
        "glob": CACHE + "/datasets--cerebras--SlimPajama-627B/snapshots/*/train/chunk1/*.zst",
        "field": "text",
    },
    "finewebfull": {
        "reader": "parquet",
        "glob": CACHE + "/datasets--HuggingFaceFW--fineweb/snapshots/*/**/*.parquet",
        "field": "text",
        # GPT2 token_count pre-filter (cheap) before Qwen-tokenizing; conservative
        # (14000 GPT2 ~ >=16384 Qwen after exact --min-len filter).
        "prefilter": ("token_count", 14000),
    },
}


def iter_docs_parquet(path, field, prefilter=None):
    cols = [field] + ([prefilter[0]] if prefilter else [])
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000, columns=cols):
        d = batch.to_pydict()
        texts = d[field]
        pcol = d.get(prefilter[0]) if prefilter else None
        for i, v in enumerate(texts):
            if not v:
                continue
            if prefilter and (pcol[i] is None or pcol[i] < prefilter[1]):
                continue
            yield v, None


def iter_docs_jsonl_zst(path, field, prefilter=None):
    import zstandard as zstd
    with open(path, "rb") as fh:
        reader = zstd.ZstdDecompressor().stream_reader(fh)
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            try:
                o = json.loads(line)
            except Exception:
                continue
            txt = o.get(field)
            if not txt:
                continue
            tag = (o.get("meta") or {}).get("redpajama_set_name")
            yield txt, tag


def worker(task):
    src, reader, files, field, wid, min_len, max_len, parts_dir, batch, prefilter = task
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER, use_fast=True)
    tok.model_max_length = int(1e9)
    eos = tok.eos_token_id

    out_path = os.path.join(parts_dir, "%s_local_%03d.parquet" % (src, wid))
    schema = pa.schema([
        ("input_ids", pa.list_(pa.int64())),
        ("attention_mask", pa.list_(pa.int8())),
        ("source", pa.string()),
    ])
    ones = [1] * max_len
    writer = {"w": None}
    win_batch, win_src = [], []
    text_batch, tag_batch = [], []
    buf, buf_tag = [], "?"
    produced = n_docs = n_kept = 0

    itfn = iter_docs_parquet if reader == "parquet" else iter_docs_jsonl_zst

    def flush_writer():
        if not win_batch:
            return
        if writer["w"] is None:
            writer["w"] = pq.ParquetWriter(out_path, schema)
        n = len(win_batch)
        t = pa.table({
            "input_ids": pa.array(win_batch, pa.list_(pa.int64())),
            "attention_mask": pa.array([ones] * n, pa.list_(pa.int8())),
            "source": pa.array(list(win_src), pa.string()),
        }, schema=schema)
        writer["w"].write_table(t)
        win_batch.clear(); win_src.clear()

    def tokenize_flush():
        nonlocal n_kept, buf, buf_tag
        if not text_batch:
            return
        enc = tok(text_batch, add_special_tokens=False)["input_ids"]
        for ids, tag in zip(enc, tag_batch):
            if len(ids) < min_len:
                continue
            n_kept += 1
            lab = ("slimpj_" + tag.replace("RedPajama", "").lower()) if (src == "slimpj" and tag) else src
            buf.extend(ids); buf.append(eos)
            while len(buf) >= max_len:
                win_batch.append(buf[:max_len]); win_src.append(lab)
                del buf[:max_len]
        text_batch.clear(); tag_batch.clear()

    try:
        for f in files:
            for txt, tag in itfn(f, field, prefilter):
                if tag in DROP_TAGS:
                    continue
                text_batch.append(txt); tag_batch.append(tag); n_docs += 1
                if len(text_batch) >= batch:
                    tokenize_flush()
                    if len(win_batch) >= 256:
                        produced += len(win_batch) * max_len
                        flush_writer()
        tokenize_flush()
        produced += len(win_batch) * max_len
        flush_writer()
    finally:
        if writer["w"] is not None:
            writer["w"].close()
    return {"src": src, "wid": wid, "produced": produced, "n_docs": n_docs, "n_kept": n_kept}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-len", type=int, default=8192)
    ap.add_argument("--max-len", type=int, default=30720)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", default="web:4,slimpj:48")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--only", default=None, help="comma-list of sources to run (subset of SOURCES)")
    args = ap.parse_args()

    parts_dir = os.path.join(args.output, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    workers = dict((p.split(":")[0], int(p.split(":")[1])) for p in args.workers.split(",") if p)
    only = set(args.only.split(",")) if args.only else None

    tasks = []
    for src, spec in SOURCES.items():
        if only and src not in only:
            continue
        files = find_files(spec["glob"])
        if not files:
            print("WARN no files for %s (%s)" % (src, spec["glob"]))
            continue
        w = min(workers.get(src, 8), len(files))
        # round-robin assign files to workers
        buckets = [[] for _ in range(w)]
        for i, f in enumerate(files):
            buckets[i % w].append(f)
        for wid in range(w):
            tasks.append((src, spec["reader"], buckets[wid], spec["field"], wid,
                          args.min_len, args.max_len, parts_dir, args.batch, spec.get("prefilter")))
        print("source %-12s files=%d workers=%d prefilter=%s" % (src, len(files), w, spec.get("prefilter")), flush=True)

    print("launching %d local tasks on %d procs ..." % (len(tasks), args.procs), flush=True)
    t0 = time.time()
    with mp.Pool(args.procs) as pool:
        results = pool.map(worker, tasks)
    dt = time.time() - t0

    agg = {}
    for r in results:
        d = agg.setdefault(r["src"], {"produced": 0, "n_docs": 0, "n_kept": 0})
        d["produced"] += r["produced"]; d["n_docs"] += r["n_docs"]; d["n_kept"] += r["n_kept"]
    tot = 0
    print("=== local tokenize done in %.0fs ===" % dt, flush=True)
    for src, d in agg.items():
        tot += d["produced"]
        print("  %-8s produced=%.3fB docs=%d kept>=min=%d" %
              (src, d["produced"] / 1e9, d["n_docs"], d["n_kept"]), flush=True)
    print("  TOTAL added=%.3fB tokens (%.0f tok/s)" % (tot / 1e9, tot / dt), flush=True)


if __name__ == "__main__":
    main()
