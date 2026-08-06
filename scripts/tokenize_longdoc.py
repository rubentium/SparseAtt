#!/usr/bin/env python3
"""Parallel long-document tokenizer for 30k long-context training.

Streams diverse, IP-clean sources, tokenizes per-document, keeps docs with
>= --min-len tokens, concatenates within-source (EOS-separated) and chunks into
fixed --max-len windows. Every emitted window is exactly --max-len REAL tokens
(attention_mask all 1s), so train.py's PreTokenizedDataset gets pack_factor=1
(no re-packing) when config.max_seq_length == --max-len.

Parallel: N workers per source via split_dataset_by_node (auto-capped to
n_shards). Each worker streams its shard and appends to its own parquet part.
Finalize concatenates all parts into a load_from_disk-compatible HF dataset.

Output layout:
    <output>/parts/<src>_<rank>.parquet   (intermediate)
    <output>/tokenized/                    (final, load_from_disk)
    <output>/metadata.json
"""
import argparse
import glob
import json
import math
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME", "/mloscratch/homes/navasard/hf_cache")

import multiprocessing as mp

import pyarrow as pa
import pyarrow.parquet as pq

TOKENIZER = "/mloscratch/homes/navasard/qwen3_06b_base"

# name -> (hf_repo, config, text_field)
SOURCES = {
    "web":       ("HuggingFaceFW/fineweb-edu", "sample-100BT", "text"),
    "papers":    ("common-pile/arxiv_papers", None, "text"),
    "pg19":      ("emozilla/pg19", None, "text"),
    "gutenberg": ("sedthh/gutenberg_english", None, "TEXT"),
    "pubmed":    ("common-pile/pubmed", None, "text"),
}


def load_stream(hf, cfg):
    from datasets import load_dataset
    if cfg:
        return load_dataset(hf, cfg, split="train", streaming=True)
    return load_dataset(hf, split="train", streaming=True)


def get_text(ex, fld):
    v = ex.get(fld)
    if v:
        return v
    for f in ("text", "content", "TEXT", "document", "body"):
        w = ex.get(f)
        if w:
            return w
    return ""


def worker(task):
    (src, hf, cfg, fld, rank, world, budget, min_len, max_len,
     parts_dir, batch, flush_n) = task
    from transformers import AutoTokenizer
    from datasets.distributed import split_dataset_by_node

    tok = AutoTokenizer.from_pretrained(TOKENIZER, use_fast=True)
    tok.model_max_length = int(1e9)
    eos = tok.eos_token_id

    ds = load_stream(hf, cfg)
    if world > 1:
        ds = split_dataset_by_node(ds, rank, world)

    out_path = os.path.join(parts_dir, "%s_%03d.parquet" % (src, rank))
    schema = pa.schema([
        ("input_ids", pa.list_(pa.int64())),
        ("attention_mask", pa.list_(pa.int8())),
        ("source", pa.string()),
    ])
    ones = [1] * max_len
    writer = {"w": None}
    buf = []
    win_batch = []
    text_batch = []
    produced = 0
    n_docs = 0
    n_kept = 0

    def flush_writer():
        if not win_batch:
            return
        if writer["w"] is None:
            writer["w"] = pq.ParquetWriter(out_path, schema)
        n = len(win_batch)
        t = pa.table({
            "input_ids": pa.array(win_batch, pa.list_(pa.int64())),
            "attention_mask": pa.array([ones] * n, pa.list_(pa.int8())),
            "source": pa.array([src] * n, pa.string()),
        }, schema=schema)
        writer["w"].write_table(t)
        win_batch.clear()

    def tokenize_flush():
        nonlocal n_kept
        if not text_batch:
            return
        enc = tok(text_batch, add_special_tokens=False)["input_ids"]
        for ids in enc:
            if len(ids) < min_len:
                continue
            n_kept += 1
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= max_len:
                win_batch.append(buf[:max_len])
                del buf[:max_len]

    try:
        for ex in ds:
            if produced >= budget:
                break
            text_batch.append(get_text(ex, fld))
            n_docs += 1
            if len(text_batch) >= batch:
                tokenize_flush()
                text_batch.clear()
                if len(win_batch) >= flush_n:
                    produced += len(win_batch) * max_len
                    flush_writer()
                    if produced >= budget:
                        break
        if produced < budget:
            tokenize_flush()
            text_batch.clear()
            produced += len(win_batch) * max_len
            flush_writer()
    finally:
        if writer["w"] is not None:
            writer["w"].close()

    return {"src": src, "rank": rank, "produced": produced,
            "n_docs": n_docs, "n_kept": n_kept}


def parse_budgets(s):
    out = {}
    for p in s.split(","):
        if not p.strip():
            continue
        k, v = p.split(":")
        out[k.strip()] = int(float(v))
    return out


def parse_workers(s):
    out = {}
    for p in s.split(","):
        if not p.strip():
            continue
        k, v = p.split(":")
        out[k.strip()] = int(v)
    return out


def finalize(output, max_len, min_len, budgets):
    from datasets import load_dataset
    files = sorted(glob.glob(os.path.join(output, "parts", "*.parquet")))
    if not files:
        raise RuntimeError("no parquet parts produced")
    print("finalize: loading %d parquet parts ..." % len(files), flush=True)
    ds = load_dataset("parquet", data_files=files, split="train")
    tok_dir = os.path.join(output, "tokenized")
    print("finalize: %d sequences -> save_to_disk %s" % (len(ds), tok_dir), flush=True)
    ds.save_to_disk(tok_dir)
    meta = {
        "samples": len(ds),
        "max_length": max_len,
        "min_doc_len": min_len,
        "total_tokens": len(ds) * max_len,
        "tokenizer": TOKENIZER,
        "sources": list(budgets.keys()),
        "packed": "longdoc_concat_within_source",
    }
    with open(os.path.join(output, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("finalize: done. total tokens = %.2fB" % (len(ds) * max_len / 1e9), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-len", type=int, default=8192)
    ap.add_argument("--max-len", type=int, default=30720)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--flush-n", type=int, default=256)
    ap.add_argument("--budgets", default="papers:10e9,web:9e9,pg19:2.7e9,gutenberg:2.3e9")
    ap.add_argument("--workers", default="papers:16,web:48,pg19:8,gutenberg:8")
    ap.add_argument("--procs", type=int, default=96)
    ap.add_argument("--finalize-only", action="store_true")
    args = ap.parse_args()

    parts_dir = os.path.join(args.output, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    budgets = parse_budgets(args.budgets)
    workers = parse_workers(args.workers)

    if args.finalize_only:
        finalize(args.output, args.max_len, args.min_len, budgets)
        return

    tasks = []
    for src, (hf, cfg, fld) in SOURCES.items():
        if src not in budgets:
            continue
        ds = load_stream(hf, cfg)
        try:
            nsh = ds.n_shards
        except Exception:
            nsh = 1
        w = min(workers.get(src, 8), max(1, nsh))
        per = budgets[src] / w
        for r in range(w):
            tasks.append((src, hf, cfg, fld, r, w, per, args.min_len,
                          args.max_len, parts_dir, args.batch, args.flush_n))
        print("source %-10s n_shards=%-4s workers=%-2d budget=%.2fB per_worker=%.3fB"
              % (src, nsh, w, budgets[src] / 1e9, per / 1e9), flush=True)

    print("launching %d tasks on %d procs ..." % (len(tasks), args.procs), flush=True)
    t0 = time.time()
    with mp.Pool(args.procs) as pool:
        results = pool.map(worker, tasks)
    dt = time.time() - t0

    per_src = {}
    for r in results:
        d = per_src.setdefault(r["src"], {"produced": 0, "n_docs": 0, "n_kept": 0})
        d["produced"] += r["produced"]
        d["n_docs"] += r["n_docs"]
        d["n_kept"] += r["n_kept"]
    print("=== worker phase done in %.0fs ===" % dt, flush=True)
    total = 0
    for src, d in per_src.items():
        total += d["produced"]
        print("  %-10s produced=%.3fB  docs_streamed=%d kept>=min=%d"
              % (src, d["produced"] / 1e9, d["n_docs"], d["n_kept"]), flush=True)
    print("  TOTAL produced=%.3fB tokens (%.0f tok/s)" % (total / 1e9, total / dt), flush=True)

    finalize(args.output, args.max_len, args.min_len, budgets)


if __name__ == "__main__":
    main()
