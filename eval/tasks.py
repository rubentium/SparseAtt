"""Task specifications and prompt builders for downstream evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Iterable, Optional


ANSWER_LABELS = ["A", "B", "C", "D", "E", "F"]
NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class TaskSpec:
    """Metadata describing how to download and evaluate a benchmark task."""

    name: str
    dataset_name: str
    dataset_config: Optional[str]
    task_type: str
    default_fewshot: int
    eval_split_preferences: tuple[str, ...]
    fewshot_split_preferences: tuple[str, ...]


@dataclass(frozen=True)
class MultipleChoiceSample:
    """A multiple-choice evaluation prompt."""

    prompt: str
    options: tuple[str, ...]
    correct_index: int


@dataclass(frozen=True)
class GenerationSample:
    """A generation evaluation prompt."""

    prompt: str
    reference: str


TASK_SPECS = {
    "mmlu": TaskSpec(
        name="mmlu",
        dataset_name="cais/mmlu",
        dataset_config="all",
        task_type="multiple_choice",
        default_fewshot=5,
        eval_split_preferences=("test", "validation", "dev"),
        fewshot_split_preferences=("dev", "validation", "auxiliary_train", "train"),
    ),
    "arc_challenge": TaskSpec(
        name="arc_challenge",
        dataset_name="allenai/ai2_arc",
        dataset_config="ARC-Challenge",
        task_type="multiple_choice",
        default_fewshot=0,
        eval_split_preferences=("test", "validation", "train"),
        fewshot_split_preferences=("train", "validation"),
    ),
    "piqa": TaskSpec(
        name="piqa",
        dataset_name="nthngdy/piqa",
        dataset_config=None,
        task_type="multiple_choice",
        default_fewshot=0,
        eval_split_preferences=("validation", "test", "train"),
        fewshot_split_preferences=("train",),
    ),
    "gsm8k": TaskSpec(
        name="gsm8k",
        dataset_name="openai/gsm8k",
        dataset_config="main",
        task_type="generative",
        default_fewshot=8,
        eval_split_preferences=("test", "validation"),
        fewshot_split_preferences=("train",),
    ),
}

TASK_ALIASES = {
    "mlu": "mmlu",
    "mmlu": "mmlu",
    "arc": "arc_challenge",
    "arc_challenge": "arc_challenge",
    "gsm8k": "gsm8k",
    "piqa": "piqa",
}


def canonical_task_name(name: str) -> str:
    """Normalize a task name or alias to its canonical registry key."""
    key = name.strip().lower()
    if key not in TASK_ALIASES:
        valid = ", ".join(sorted(TASK_ALIASES))
        raise KeyError(f"Unknown task '{name}'. Expected one of: {valid}")
    return TASK_ALIASES[key]


def get_task_spec(name: str) -> TaskSpec:
    """Lookup a task specification by name or alias."""
    return TASK_SPECS[canonical_task_name(name)]


def list_supported_tasks() -> list[str]:
    """Return the canonical task names supported by this framework."""
    return sorted(TASK_SPECS)


def choose_split_name(available_splits: Iterable[str], preferences: tuple[str, ...]) -> str:
    """Choose the first preferred split that exists in the dataset."""
    available = list(available_splits)
    available_set = set(available)
    for split_name in preferences:
        if split_name in available_set:
            return split_name
    if not available:
        raise ValueError("Dataset has no available splits")
    return available[0]


def build_fewshot_index(task_name: str, dataset) -> Any:
    """Build a task-specific few-shot lookup structure."""
    if dataset is None:
        return None
    if task_name == "mmlu":
        by_subject = {}
        for row in dataset:
            by_subject.setdefault(row.get("subject", ""), []).append(row)
        return by_subject
    return list(dataset)


def select_fewshot_examples(task_name: str, fewshot_index: Any, example: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """Select few-shot examples for a single evaluation example."""
    if count <= 0 or fewshot_index is None:
        return []
    if task_name == "mmlu":
        subject_examples = fewshot_index.get(example.get("subject", ""), [])
        return subject_examples[:count]
    return fewshot_index[:count]


def build_task_sample(task_name: str, example: dict[str, Any], fewshot_examples: list[dict[str, Any]]):
    """Build the evaluation prompt for a single dataset row."""
    if task_name == "mmlu":
        return _build_mmlu_sample(example, fewshot_examples)
    if task_name == "arc_challenge":
        return _build_arc_sample(example, fewshot_examples)
    if task_name == "piqa":
        return _build_piqa_sample(example, fewshot_examples)
    if task_name == "gsm8k":
        return _build_gsm8k_sample(example, fewshot_examples)
    raise KeyError(f"Unsupported task builder: {task_name}")


def _build_mmlu_sample(example: dict[str, Any], fewshot_examples: list[dict[str, Any]]) -> MultipleChoiceSample:
    subject = str(example.get("subject", "")).replace("_", " ").strip()
    header = "The following are multiple choice questions"
    if subject:
        header += f" about {subject}"
    header += ".\n\n"
    shots_text = "".join(_render_mmlu_example(row, include_answer=True) + "\n\n" for row in fewshot_examples)
    prompt = header + shots_text + _render_mmlu_example(example, include_answer=False)
    choices = example["choices"]
    options = tuple(f" {ANSWER_LABELS[index]}" for index in range(len(choices)))
    return MultipleChoiceSample(
        prompt=prompt,
        options=options,
        correct_index=int(example["answer"]),
    )


def _render_mmlu_example(example: dict[str, Any], include_answer: bool) -> str:
    lines = [f"Question: {example['question'].strip()}"]
    for index, choice in enumerate(example["choices"]):
        lines.append(f"{ANSWER_LABELS[index]}. {str(choice).strip()}")
    answer_line = "Answer:"
    if include_answer:
        answer_line += f" {ANSWER_LABELS[int(example['answer'])]}"
    lines.append(answer_line)
    return "\n".join(lines)


def _build_arc_sample(example: dict[str, Any], fewshot_examples: list[dict[str, Any]]) -> MultipleChoiceSample:
    header = "Answer the following science multiple choice questions.\n\n"
    shots_text = "".join(_render_arc_example(row, include_answer=True) + "\n\n" for row in fewshot_examples)
    prompt = header + shots_text + _render_arc_example(example, include_answer=False)
    labels, _texts = _extract_arc_choices(example)
    answer_key = str(example["answerKey"]).strip()
    return MultipleChoiceSample(
        prompt=prompt,
        options=tuple(f" {label}" for label in labels),
        correct_index=labels.index(answer_key),
    )


def _render_arc_example(example: dict[str, Any], include_answer: bool) -> str:
    labels, texts = _extract_arc_choices(example)
    lines = [f"Question: {example['question'].strip()}"]
    for label, text in zip(labels, texts):
        lines.append(f"{label}. {text}")
    answer_line = "Answer:"
    if include_answer:
        answer_line += f" {str(example['answerKey']).strip()}"
    lines.append(answer_line)
    return "\n".join(lines)


def _extract_arc_choices(example: dict[str, Any]) -> tuple[list[str], list[str]]:
    choice_block = example["choices"]
    labels = [str(label).strip() for label in choice_block["label"]]
    texts = [str(text).strip() for text in choice_block["text"]]
    return labels, texts


def _build_piqa_sample(example: dict[str, Any], fewshot_examples: list[dict[str, Any]]) -> MultipleChoiceSample:
    header = "Choose the solution that best accomplishes the goal.\n\n"
    shots_text = "".join(_render_piqa_example(row, include_answer=True) + "\n\n" for row in fewshot_examples)
    prompt = header + shots_text + _render_piqa_example(example, include_answer=False)
    return MultipleChoiceSample(
        prompt=prompt,
        options=(" A", " B"),
        correct_index=int(example["label"]),
    )


def _render_piqa_example(example: dict[str, Any], include_answer: bool) -> str:
    lines = [
        f"Goal: {str(example['goal']).strip()}",
        f"A. {str(example['sol1']).strip()}",
        f"B. {str(example['sol2']).strip()}",
    ]
    answer_line = "Answer:"
    if include_answer:
        answer_line += f" {ANSWER_LABELS[int(example['label'])]}"
    lines.append(answer_line)
    return "\n".join(lines)


def _build_gsm8k_sample(example: dict[str, Any], fewshot_examples: list[dict[str, Any]]) -> GenerationSample:
    header = "Solve the following grade school math problems. Show your reasoning, then give the final answer.\n\n"
    shots_text = "".join(_render_gsm8k_example(row, include_answer=True) + "\n\n" for row in fewshot_examples)
    prompt = header + shots_text + _render_gsm8k_example(example, include_answer=False)
    return GenerationSample(
        prompt=prompt,
        reference=extract_final_number(str(example["answer"])) or "",
    )


def _render_gsm8k_example(example: dict[str, Any], include_answer: bool) -> str:
    lines = [f"Question: {str(example['question']).strip()}"]
    answer_line = "Answer:"
    if include_answer:
        answer_line += f" {str(example['answer']).strip()}"
    lines.append(answer_line)
    return "\n".join(lines)


def extract_final_number(text: str) -> Optional[str]:
    """Extract the final numeric answer from GSM8K-style reasoning text."""
    candidate = text.split("####")[-1] if "####" in text else text
    matches = NUMBER_RE.findall(candidate)
    if not matches:
        matches = NUMBER_RE.findall(text)
    if not matches:
        return None
    return normalize_number_string(matches[-1])


def normalize_number_string(value: str) -> str:
    """Canonicalize a numeric string for exact-match comparison."""
    cleaned = value.replace(",", "").replace("$", "").strip()
    cleaned = cleaned.rstrip(".")
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return cleaned
    normalized = format(number.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return "0" if normalized in {"", "-0"} else normalized