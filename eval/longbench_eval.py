#!/usr/bin/env python3
"""Dense-deploy LongBench evaluation for SparseAtt trainer checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import re
import string
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.checkpoint import export_checkpoint_to_hf_bundle, parse_dtype, resolve_device


DEFAULT_TASKS = [
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "passage_retrieval_en",
]


def normalize_answer(value: str) -> str:
    value = value.lower()
    value = "".join(character for character in value if character not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def qa_f1(prediction: str, answer: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    answer_tokens = normalize_answer(answer).split()
    if not prediction_tokens or not answer_tokens:
        return float(prediction_tokens == answer_tokens)
    common = Counter(prediction_tokens) & Counter(answer_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(answer_tokens)
    return 2 * precision * recall / (precision + recall)


def retrieval_score(prediction: str, answer: str) -> float:
    match = re.search(r"Paragraph (\d+)", answer)
    if match is None:
        return 0.0
    predicted_numbers = re.findall(r"\d+", prediction)
    if not predicted_numbers:
        return 0.0
    return sum(number == match.group(1) for number in predicted_numbers) / len(
        predicted_numbers
    )


def score_prediction(task: str, prediction: str, answers: list[str]) -> float:
    scorer = retrieval_score if task == "passage_retrieval_en" else qa_f1
    return max(scorer(prediction, answer) for answer in answers)


def truncate_middle(token_ids: list[int], maximum: int) -> list[int]:
    if len(token_ids) <= maximum:
        return token_ids
    head = maximum // 2
    return token_ids[:head] + token_ids[-(maximum - head) :]


def length_bin(token_count: int) -> str:
    if token_count < 4096:
        return "0-4k"
    if token_count < 8192:
        return "4-8k"
    if token_count < 16384:
        return "8-16k"
    return "16k+"


def load_completed_predictions(path: Path) -> dict[int, dict]:
    completed = {}
    if not path.is_file():
        return completed
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid partial result at {path}:{line_number}"
                ) from error
            completed[int(row["sample_index"])] = row
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-context", type=int, default=30720)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--device")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--hf-export-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--completion-marker")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_context <= 0:
        raise ValueError("--max-context must be positive")

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(data_root / "config/dataset2prompt.json", encoding="utf-8") as handle:
        prompts = json.load(handle)
    with open(data_root / "config/dataset2maxlen.json", encoding="utf-8") as handle:
        maximum_generation = json.load(handle)

    records_by_task = {}
    for task in args.tasks:
        path = data_root / "data" / f"{task}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        records = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                records.append(json.loads(line))
                if args.max_examples and len(records) >= args.max_examples:
                    break
        records_by_task[task] = records

    if args.dry_run:
        manifest = {
            "label": args.label,
            "checkpoint": args.checkpoint,
            "tasks": {
                task: {
                    "examples": len(records),
                    "sample_prompt": prompts[task].format(**records[0])[:500],
                }
                for task, records in records_by_task.items()
            },
        }
        print(json.dumps(manifest, indent=2))
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    bundle = export_checkpoint_to_hf_bundle(
        args.checkpoint,
        args.tokenizer_path,
        args.hf_export_dir,
        force_dense=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        bundle,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    summaries = []
    for task, records in records_by_task.items():
        output_path = output_dir / f"{args.label}_{task}.jsonl"
        completed = load_completed_predictions(output_path)
        with open(output_path, "a", encoding="utf-8") as output:
            for sample_index, record in enumerate(records):
                if sample_index in completed:
                    continue
                prompt = prompts[task].format(**record)
                token_ids = tokenizer(
                    prompt, add_special_tokens=False
                )["input_ids"]
                generation_tokens = (
                    args.max_new_tokens
                    if args.max_new_tokens is not None
                    else int(maximum_generation[task])
                )
                if generation_tokens >= args.max_context:
                    raise ValueError(
                        f"{task} generation budget {generation_tokens} must be "
                        f"smaller than max context {args.max_context}"
                    )
                token_ids = truncate_middle(
                    token_ids, args.max_context - generation_tokens
                )
                input_ids = torch.tensor([token_ids], device=device)
                attention_mask = torch.ones_like(input_ids)
                with torch.no_grad():
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=generation_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                prediction = tokenizer.decode(
                    generated[0, input_ids.shape[1] :],
                    skip_special_tokens=True,
                ).strip()
                score = score_prediction(task, prediction, record["answers"])
                sample_bin = length_bin(len(token_ids))
                row = {
                    "sample_index": sample_index,
                    "id": record.get("_id"),
                    "task": task,
                    "prediction": prediction,
                    "answers": record["answers"],
                    "score": score,
                    "prompt_tokens": len(token_ids),
                    "length_bin": sample_bin,
                }
                output.write(json.dumps(row) + "\n")
                output.flush()
                completed[sample_index] = row
        ordered = [completed[index] for index in range(len(records))]
        scores = [row["score"] for row in ordered]
        scores_by_bin = {}
        for row in ordered:
            scores_by_bin.setdefault(row["length_bin"], []).append(row["score"])
        summaries.append(
            {
                "label": args.label,
                "checkpoint": args.checkpoint,
                "task": task,
                "examples": len(scores),
                "score": 100 * sum(scores) / len(scores),
                "scores_by_length": {
                    key: 100 * sum(values) / len(values)
                    for key, values in scores_by_bin.items()
                },
                "predictions": str(output_path),
            }
        )

    task_tag = "_".join(args.tasks)
    summary_json = output_dir / f"{args.label}_{task_tag}_summary.json"
    summary_json.write_text(json.dumps(summaries, indent=2) + "\n")
    summary_tsv = output_dir / f"{args.label}_{task_tag}_summary.tsv"
    with open(summary_tsv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["label", "checkpoint", "task", "examples", "score", "length_scores"]
        )
        for summary in summaries:
            writer.writerow(
                [
                    summary["label"],
                    summary["checkpoint"],
                    summary["task"],
                    summary["examples"],
                    summary["score"],
                    json.dumps(summary["scores_by_length"], sort_keys=True),
                ]
            )
    print(summary_json)
    print(summary_tsv)
    if args.completion_marker:
        marker = Path(args.completion_marker)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "checkpoint": args.checkpoint,
                    "tasks": args.tasks,
                    "summary": str(summary_tsv),
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
