"""CLI for evaluating SparseAtt checkpoints with the EleutherAI LM Evaluation Harness."""

from __future__ import annotations

import argparse
from typing import Any, cast
import json
import os
from pathlib import Path
import sys
import lm_eval

if __package__ in {None, ""}:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from eval.checkpoint import (
        build_lm_eval_model_args,
        export_checkpoint_to_hf_bundle,
        parse_dtype,
        resolve_device,
    )
else:
    from .checkpoint import (
        build_lm_eval_model_args,
        export_checkpoint_to_hf_bundle,
        parse_dtype,
        resolve_device,
    )


DEFAULT_TASKS = ["mmlu", "hellaswag", "arc_easy", "arc_challenge", "piqa"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SparseAtt checkpoints with the EleutherAI LM Evaluation Harness.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more checkpoint directories to evaluate.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="/mloscratch/homes/navasard/qwen3_06b_base",
        help="Tokenizer/base-model directory used for checkpoint evaluation.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=DEFAULT_TASKS,
        help="lm-eval task names to evaluate.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./eval_data",
        help="Optional Hugging Face cache root used by lm-eval task downloads.",
    )
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Kept for CLI compatibility. lm-eval manages task downloads automatically.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device, for example cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        help="Model dtype for evaluation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of evaluation examples per task.",
    )
    parser.add_argument(
        "--fewshot",
        type=int,
        default=5,
        help="Number of in-context examples passed to lm-eval.",
    )
    parser.add_argument(
        "--batch-size",
        type=str,
        default="auto",
        help="Batch size forwarded to lm-eval. Use 'auto' to enable automatic batch sizing.",
    )
    parser.add_argument(
        "--parallelize",
        action="store_true",
        help="Shard a single evaluation model across all visible GPUs via lm-eval's HF backend.",
    )
    parser.add_argument(
        "--max-memory-per-gpu",
        type=str,
        default=None,
        help="Optional per-GPU memory cap forwarded to lm-eval when --parallelize is set, for example 10GiB.",
    )
    parser.add_argument(
        "--max-cpu-memory",
        type=str,
        default=None,
        help="Optional CPU offload memory cap forwarded to lm-eval when --parallelize is set.",
    )
    parser.add_argument(
        "--offload-folder",
        type=str,
        default=None,
        help="Optional offload directory used by lm-eval when weights spill to CPU/disk.",
    )
    parser.add_argument(
        "--hf-export-dir",
        type=str,
        default="./eval/results/hf_exports",
        help="Directory where checkpoint-specific HF eval bundles are materialized.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save the aggregated lm-eval results as JSON.",
    )
    return parser.parse_args()


def _configure_cache_root(cache_root: str | None) -> None:
    if not cache_root:
        return

    cache_path = Path(cache_root)
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_path)
    os.environ["HF_DATASETS_CACHE"] = str(cache_path / "datasets")
    os.environ["TRANSFORMERS_CACHE"] = str(cache_path / "transformers")


def _print_checkpoint_summary(checkpoint_path: str, results: dict) -> None:
    task_results = results.get("results", {})
    if not task_results:
        print(f"[eval] No per-task metrics returned for {checkpoint_path}")
        return

    print(f"[eval] Summary for {checkpoint_path}")
    for task_name, metrics in task_results.items():
        scalar_metrics = {
            metric_name: metric_value
            for metric_name, metric_value in metrics.items()
            if isinstance(metric_value, (int, float))
        }
        if not scalar_metrics:
            print(f"[eval]   {task_name}: no scalar metrics")
            continue
        formatted = ", ".join(
            f"{metric_name}={metric_value:.4f}"
            for metric_name, metric_value in scalar_metrics.items()
        )
        print(f"[eval]   {task_name}: {formatted}")


def main() -> None:
    args = _parse_args()
    runtime_device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    simple_evaluate = cast(Any, lm_eval.simple_evaluate)
    _configure_cache_root(args.data_dir)

    all_results = []
    for checkpoint_path in args.checkpoints:
        print(f"[eval] Exporting checkpoint bundle for {checkpoint_path}")
        hf_bundle_path = export_checkpoint_to_hf_bundle(
            checkpoint_path,
            args.tokenizer_path,
            args.hf_export_dir,
            force_dense=True,
        )
        model_args = build_lm_eval_model_args(
            str(hf_bundle_path),
            args.tokenizer_path,
            dtype=dtype,
            parallelize=args.parallelize,
            max_memory_per_gpu=args.max_memory_per_gpu,
            max_cpu_memory=args.max_cpu_memory,
            offload_folder=args.offload_folder,
        )
        print(f"[eval] Running lm-eval on {checkpoint_path}")
        result = cast(
            dict[str, Any],
            simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=args.tasks,
            num_fewshot=args.fewshot,
            batch_size=args.batch_size,
            device=str(runtime_device),
            limit=args.limit,
            ),
        )
        _print_checkpoint_summary(checkpoint_path, result)
        all_results.append(
            {
                "checkpoint": checkpoint_path,
                "tokenizer_path": args.tokenizer_path,
                "hf_export_path": str(hf_bundle_path),
                "device": str(runtime_device),
                "parallelize": args.parallelize,
                "max_memory_per_gpu": args.max_memory_per_gpu,
                "max_cpu_memory": args.max_cpu_memory,
                "offload_folder": args.offload_folder,
                "dtype": args.dtype,
                "tasks": list(args.tasks),
                "num_fewshot": args.fewshot,
                "batch_size": args.batch_size,
                "lm_eval_results": result,
            }
        )
        print(f"[eval] Completed {checkpoint_path}")

    output_payload = {
        "framework": "lm_eval",
        "model_backend": "hf",
        "tasks": list(args.tasks),
        "num_fewshot": args.fewshot,
        "batch_size": args.batch_size,
        "results": all_results,
    }
    print(json.dumps(output_payload, indent=2, sort_keys=True, default=str))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(output_payload, handle, indent=2, sort_keys=True, default=str)
        print(f"[eval] Results written to {output_path}")


if __name__ == "__main__":
    main()