"""CLI for evaluating SparseAtt checkpoints with the EleutherAI LM Evaluation Harness."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from typing import Any, cast
import fcntl
import json
import os
from pathlib import Path
import sys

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


# DEFAULT_TASKS = ["mmlu", "hellaswag", "arc_easy", "arc_challenge", "piqa"]
TASK_FEWSHOT_CONFIG = {
    # --- Local / commonsense (original set) ---
    "mmlu": [0, 5],
    "hellaswag": [0, 10],
    "arc_easy": [0, 25],
    "arc_challenge": [0, 25],
    "piqa": [0],
    # --- Tier 1: long-range / sensitive probes ---
    # LAMBADA: final-word prediction that requires the WHOLE passage, not local
    # context — the canonical long-range-dependency probe. Reports acc + perplexity.
    "lambada_openai": [0],
    "lambada_standard": [0],
    # wikitext: corpus-level perplexity (word/byte). Sensitive instrument that
    # downstream multiple-choice accuracy cannot match. NOTE: this is aggregate
    # perplexity; the position-binned long-context ppl SWEEP (ppl vs context length)
    # is a separate custom analysis, not an lm-eval task.
    "wikitext": [0],
    # --- Tier 2: long-range / binding accuracy within a ~1B model's reach ---
    "winogrande": [0, 5],   # coreference / pronoun binding
    "race": [0],            # passage-based reading comprehension (longer contexts)
    "boolq": [0],           # passage + yes/no; integrate a full passage
    "openbookqa": [0],      # multi-fact composition
}
TSV_HEADER = [
    "label", "checkpoint", "task", "fewshot", "status",
    "acc", "acc_norm", "perplexity", "word_perplexity", "json_path",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SparseAtt checkpoints with the EleutherAI LM Evaluation Harness.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional label written into TSV summary rows. Defaults to the checkpoint run directory name.",
    )
    parser.add_argument(
        "--batch-root",
        type=str,
        default="SparseAtt/eval/results",
        help="Optional directory under which a batch_<timestamp> folder is created automatically with raw_json/, evals.tsv, and batch-local hf_exports/offload/ paths.",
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
        default=list(TASK_FEWSHOT_CONFIG),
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
        default=None,
        help="Optional override for the number of in-context examples passed to lm-eval. If omitted, per-task values are taken from TASK_FEWSHOT_CONFIG.",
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
        default="SparseAtt/eval/results/hf_exports",
        help="Directory where checkpoint-specific HF eval bundles are materialized.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save the aggregated lm-eval results as JSON.",
    )
    parser.add_argument(
        "--tsv-output",
        type=str,
        default=None,
        help="Optional path to save a batch-style TSV summary. Defaults to evals.tsv next to the JSON output, or the batch root when JSON is written under raw_json/.",
    )
    return parser.parse_args()


def _configure_cache_root(cache_root: str | None) -> None:
    if not cache_root:
        return

    cache_path = Path(cache_root).expanduser().resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_path)
    os.environ["HF_DATASETS_CACHE"] = str(cache_path / "datasets")
    os.environ["TRANSFORMERS_CACHE"] = str(cache_path / "transformers")
    os.environ["HF_HUB_CACHE"] = str(cache_path / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_path / "hub")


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


def _resolve_tsv_output_path(
    json_output_path: Path | None,
    explicit_tsv_output: str | None,
) -> Path | None:
    if explicit_tsv_output:
        return Path(explicit_tsv_output)
    if json_output_path is None:
        return None
    if json_output_path.parent.name == "raw_json":
        return json_output_path.parent.parent / "evals.tsv"
    return json_output_path.with_suffix(".tsv")


def _default_label_for_checkpoint(checkpoint_path: str) -> str:
    checkpoint = Path(checkpoint_path)
    if checkpoint.parent.name:
        return checkpoint.parent.name
    return checkpoint.name


def _sanitize_slug_component(value: str) -> str:
    sanitized = [character if character.isalnum() else "_" for character in value.strip()]
    slug = "".join(sanitized).strip("_")
    return slug or "eval"


def _build_batch_run_stem(label: str, task_name: str, fewshot: int) -> str:
    return f"{_sanitize_slug_component(label)}_{_sanitize_slug_component(task_name)}_{fewshot}shot"


def _create_batch_dir(batch_root: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    batch_dir = Path(batch_root) / f"batch_{timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    return batch_dir


def _write_json_output(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
    print(f"[eval] Results written to {output_path}")


def _resolve_task_runs(
    tasks: list[str],
    fewshot_override: int | None,
    *,
    force_per_task: bool,
) -> list[tuple[list[str], int]]:
    if fewshot_override is not None:
        if force_per_task:
            return [([task_name], fewshot_override) for task_name in tasks]
        return [(list(tasks), fewshot_override)]

    runs: list[tuple[list[str], int]] = []
    for task_name in tasks:
        configured_fewshots = TASK_FEWSHOT_CONFIG.get(task_name)
        if configured_fewshots is None:
            raise ValueError(
                f"Task '{task_name}' is missing from TASK_FEWSHOT_CONFIG. "
                "Add it to the config or pass --fewshot explicitly."
            )
        for fewshot_value in configured_fewshots:
            runs.append(([task_name], fewshot_value))
    return runs


def _extract_metric(metrics: dict[str, Any], metric_name: str) -> str:
    for key in (metric_name, f"{metric_name},none"):
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return str(value)
    return ""


def _row_key(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    return (
        row["label"],
        row["checkpoint"],
        row["task"],
        row["fewshot"],
        row["json_path"],
    )


def _build_tsv_rows(
    all_results: list[dict[str, Any]],
    label: str | None,
    json_output_path: Path | None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for checkpoint_result in all_results:
        checkpoint_path = str(checkpoint_result["checkpoint"])
        row_label = label or _default_label_for_checkpoint(checkpoint_path)
        fewshot = str(checkpoint_result["num_fewshot"])
        row_json_path = checkpoint_result.get("output_json_path")
        if not isinstance(row_json_path, str):
            row_json_path = str(json_output_path) if json_output_path is not None else ""
        task_results = checkpoint_result["lm_eval_results"].get("results", {})
        for task_name, metrics in task_results.items():
            rows.append(
                {
                    "label": row_label,
                    "checkpoint": checkpoint_path,
                    "task": task_name,
                    "fewshot": fewshot,
                    "status": "success",
                    "acc": _extract_metric(metrics, "acc"),
                    "acc_norm": _extract_metric(metrics, "acc_norm"),
                    "perplexity": _extract_metric(metrics, "perplexity"),
                    "word_perplexity": _extract_metric(metrics, "word_perplexity"),
                    "json_path": row_json_path,
                }
            )

    return rows


def _write_tsv_summary(tsv_output_path: Path, rows: list[dict[str, str]]) -> None:
    tsv_output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = tsv_output_path.with_suffix(f"{tsv_output_path.suffix}.lock")
    with open(lock_path, "w", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)

        existing_rows: list[dict[str, str]] = []
        if tsv_output_path.exists():
            with open(
                tsv_output_path, "r", encoding="utf-8", newline=""
            ) as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                for row in reader:
                    if row:
                        existing_rows.append(
                            {
                                column: row.get(column, "")
                                for column in TSV_HEADER
                            }
                        )

        replacement_keys = {_row_key(row) for row in rows}
        merged_rows = [
            row
            for row in existing_rows
            if _row_key(row) not in replacement_keys
        ]
        merged_rows.extend(rows)

        with open(
            tsv_output_path, "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=TSV_HEADER, delimiter="\t"
            )
            writer.writeheader()
            writer.writerows(merged_rows)


def main() -> None:
    args = _parse_args()
    batch_dir = (
        _create_batch_dir(args.batch_root)
        if args.batch_root and args.output is None
        else None
    )
    json_output_path = Path(args.output) if args.output else None
    tsv_output_path = _resolve_tsv_output_path(json_output_path, args.tsv_output)
    if batch_dir is not None:
        tsv_output_path = Path(args.tsv_output) if args.tsv_output else batch_dir / "evals.tsv"
    _configure_cache_root(args.data_dir)

    import lm_eval

    runtime_device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    simple_evaluate = cast(Any, lm_eval.simple_evaluate)

    all_results = []
    for checkpoint_path in args.checkpoints:
        checkpoint_label = args.label or _default_label_for_checkpoint(checkpoint_path)
        task_runs = _resolve_task_runs(
            list(args.tasks),
            args.fewshot,
            force_per_task=batch_dir is not None or args.fewshot is None,
        )

        for task_group, num_fewshot in task_runs:
            run_stem = _build_batch_run_stem(checkpoint_label, task_group[0], num_fewshot)
            hf_export_dir = args.hf_export_dir
            if batch_dir is not None:
                hf_export_dir = str(batch_dir / "hf_exports" / run_stem)

            offload_folder = args.offload_folder
            if batch_dir is not None and offload_folder is None:
                offload_folder = str(batch_dir / "offload" / run_stem)

            run_json_output_path = json_output_path
            if batch_dir is not None:
                run_json_output_path = batch_dir / "raw_json" / f"{run_stem}.json"

            print(f"[eval] Exporting checkpoint bundle for {checkpoint_path}")
            hf_bundle_path = export_checkpoint_to_hf_bundle(
                checkpoint_path,
                args.tokenizer_path,
                hf_export_dir,
                force_dense=True,
            )
            model_args = build_lm_eval_model_args(
                str(hf_bundle_path),
                args.tokenizer_path,
                dtype=dtype,
                parallelize=args.parallelize,
                max_memory_per_gpu=args.max_memory_per_gpu,
                max_cpu_memory=args.max_cpu_memory,
                offload_folder=offload_folder,
            )
            print(f"[eval] Running lm-eval on {checkpoint_path}")
            result = cast(
                dict[str, Any],
                simple_evaluate(
                    model="hf",
                    model_args=model_args,
                    tasks=task_group,
                    num_fewshot=num_fewshot,
                    batch_size=args.batch_size,
                    device=str(runtime_device),
                    limit=args.limit,
                ),
            )
            _print_checkpoint_summary(checkpoint_path, result)

            checkpoint_result = {
                "checkpoint": checkpoint_path,
                "tokenizer_path": args.tokenizer_path,
                "hf_export_path": str(hf_bundle_path),
                "device": str(runtime_device),
                "parallelize": args.parallelize,
                "max_memory_per_gpu": args.max_memory_per_gpu,
                "max_cpu_memory": args.max_cpu_memory,
                "offload_folder": offload_folder,
                "dtype": args.dtype,
                "tasks": list(task_group),
                "num_fewshot": num_fewshot,
                "batch_size": args.batch_size,
                "lm_eval_results": result,
                "output_json_path": str(run_json_output_path) if run_json_output_path is not None else "",
            }
            all_results.append(checkpoint_result)

            if batch_dir is not None and run_json_output_path is not None:
                run_output_payload = {
                    "framework": "lm_eval",
                    "model_backend": "hf",
                    "tasks": list(task_group),
                    "num_fewshot": num_fewshot,
                    "batch_size": args.batch_size,
                    "results": [checkpoint_result],
                }
                _write_json_output(run_json_output_path, run_output_payload)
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
    if json_output_path is not None and batch_dir is None:
        _write_json_output(json_output_path, output_payload)
    if tsv_output_path is not None:
        tsv_rows = _build_tsv_rows(all_results, args.label, json_output_path)
        _write_tsv_summary(tsv_output_path, tsv_rows)
        print(f"[eval] TSV summary written to {tsv_output_path}")


if __name__ == "__main__":
    main()