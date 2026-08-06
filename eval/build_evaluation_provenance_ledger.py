#!/usr/bin/env python3
"""Build an evaluation-to-training provenance ledger from result manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
RESULTS = REPO / "eval/results"
CHECKPOINT_PATTERN = re.compile(
    r"/mloscratch/homes/navasard/sparse/checkpoints/[^\s\"']+/checkpoint-\d+"
)
STEP_PATTERN = re.compile(r"checkpoint-(\d+)$")
TOTAL_STEPS_PATTERN = re.compile(r"Total optimizer steps:\s+(\d+)")
FAMILIES = ("resampled", "mixed", "fixed", "moba", "dense")
OUTPUT_PREFIX = "evaluation-provenance-ledger-20260726"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flatten_wandb_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except Exception:
        return {}
    flattened = {}
    for key, value in raw.items():
        if isinstance(value, dict) and set(value) == {"value"}:
            flattened[key] = value["value"]
        else:
            flattened[key] = value
    return flattened


def wandb_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for root in (
        BASE / "wandb",
        BASE / "SparseAtt/wandb",
        BASE / "SparseAtt-baselines/wandb",
    ):
        if not root.is_dir():
            continue
        for directory in root.glob("run-*-*"):
            run_id = directory.name.rsplit("-", 1)[-1]
            if run_id:
                index[run_id].append(directory)
    for directories in index.values():
        directories.sort(key=lambda path: path.stat().st_mtime)
    return index


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def checkpoint_step(path: Path) -> int | None:
    match = STEP_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def complete_checkpoint(path: Path) -> bool:
    required = (path / "config.json", path / "model.pt", path / "training_state.pt")
    return all(item.is_file() and item.stat().st_size > 0 for item in required)


def run_latest_step(run_dir: Path) -> int | None:
    steps = [
        step
        for checkpoint in run_dir.glob("checkpoint-*")
        if complete_checkpoint(checkpoint)
        for step in [checkpoint_step(checkpoint)]
        if step is not None
    ]
    return max(steps) if steps else None


def find_wandb_evidence(
    run_id: str, index: dict[str, list[Path]]
) -> tuple[dict[str, Any], str, str, list[Path]]:
    directories = index.get(run_id, [])
    merged: dict[str, Any] = {}
    config_path = ""
    names = []
    total_steps = []
    for directory in directories:
        candidate = directory / "files/config.yaml"
        config = flatten_wandb_config(candidate)
        if config:
            merged.update(config)
            config_path = str(candidate)
            if config.get("wandb_name"):
                names.append(str(config["wandb_name"]))
        output_log = directory / "files/output.log"
        if output_log.is_file():
            text = output_log.read_text(errors="ignore")
            total_steps.extend(int(value) for value in TOTAL_STEPS_PATTERN.findall(text))
    if total_steps:
        merged["_recovered_total_steps"] = max(total_steps)
    return merged, config_path, names[-1] if names else "", directories


def nonempty_mixed_set(config: dict[str, Any]) -> bool:
    value = config.get("sparse_mixed_nrb_set", config.get("mixed_nrb_set"))
    return isinstance(value, (list, tuple)) and len(value) > 1


def actual_family(checkpoint: dict[str, Any], wandb: dict[str, Any]) -> tuple[str, str]:
    attention = checkpoint.get("attention_type") or wandb.get("attention_type")
    dense_mode = wandb.get("dense_mode")
    pool = checkpoint.get(
        "sparse_mask_pool_size", wandb.get("sparse_mask_pool_size")
    )
    if attention == "dense":
        return "dense", "checkpoint attention_type=dense"
    if dense_mode is True:
        return "dense", "W&B dense_mode=true"
    if attention == "moba":
        return "moba", "checkpoint attention_type=moba"
    if nonempty_mixed_set(wandb):
        return "mixed", "W&B sparse_mixed_nrb_set"
    if pool == 1:
        return "fixed", "checkpoint pool=1 with dense_mode not true"
    if isinstance(pool, int) and pool > 1:
        return "resampled", "checkpoint pool>1 without mixed schedule"
    return "unknown", "insufficient attention evidence"


def evidence_conflicts(
    checkpoint: dict[str, Any], wandb: dict[str, Any]
) -> list[str]:
    conflicts = []
    for field in (
        "attention_type",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "head_dim",
        "sparse_block_size",
        "sparse_num_random_blocks",
        "sparse_mask_pool_size",
        "sparse_mask_seed",
    ):
        checkpoint_value = checkpoint.get(field)
        wandb_value = wandb.get(field)
        if (
            checkpoint_value is not None
            and wandb_value is not None
            and checkpoint_value != wandb_value
        ):
            conflicts.append(
                f"{field}: checkpoint={checkpoint_value!r}, W&B={wandb_value!r}"
            )
    return conflicts


def actual_scale(config: dict[str, Any]) -> str:
    hidden = config.get("hidden_size")
    layers = config.get("num_hidden_layers")
    if isinstance(hidden, int):
        if hidden <= 1024:
            return "365m"
        if hidden <= 1792:
            return "1p2b"
        if hidden >= 2048 and (not isinstance(layers, int) or layers >= 32):
            return "3b"
    return "unknown"


def actual_context(
    checkpoint: dict[str, Any], wandb: dict[str, Any], run_dir: Path
) -> tuple[str, str]:
    length = wandb.get("max_seq_length")
    if isinstance(length, int):
        if length >= 30000:
            return "native30k", "W&B max_seq_length"
        if 7000 <= length <= 9000:
            return "8k", "W&B max_seq_length"
    path = str(run_dir).lower()
    if "l30k" in path:
        return "native30k", "run path fallback"
    if "l8k" in path:
        return "8k", "run path fallback"
    nrb = checkpoint.get("sparse_num_random_blocks")
    if nrb in {22, 31}:
        return "8k", "checkpoint block budget fallback"
    if nrb == 120:
        return "native30k", "checkpoint block budget fallback"
    return "unknown", "insufficient context evidence"


def command_option(command: list[str], option: str) -> str:
    prefix = option + "="
    for value in command:
        if value.startswith(prefix):
            return value[len(prefix) :]
    try:
        return command[command.index(option) + 1]
    except (ValueError, IndexError):
        return ""


def claim_text(job: dict[str, Any], suite: str) -> str:
    command = [str(value) for value in job.get("command", [])]
    label = command_option(command, "--label")
    if label:
        return f"{suite}_{label}".lower()
    if job.get("arm"):
        return f"{suite}_{job['arm']}".lower()
    return f"{suite}_{job.get('name', '')}".lower()


def claimed_family(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", text.lower())
    found = []
    for family in FAMILIES:
        match = re.search(rf"(^|_){family}(?:\d+)?($|_)", normalized)
        if match:
            found.append((match.start(), family))
    return min(found)[1] if found else "unknown"


def claimed_scale(text: str) -> str:
    normalized = text.lower()
    if "365m" in normalized:
        return "365m"
    if any(value in normalized for value in ("1p2b", "1.2b", "1_2b")):
        return "1p2b"
    if re.search(r"(^|[^0-9])3b([^0-9]|$)", normalized):
        return "3b"
    return "unknown"


def claimed_context(text: str) -> str:
    normalized = text.lower()
    if "native30" in normalized or "native_30" in normalized:
        return "native30k"
    if "8ktrained" in normalized or re.search(
        r"(^|_)8k($|_)", re.sub(r"[^a-z0-9]+", "_", normalized)
    ):
        return "8k"
    return "unknown"


def selector(command: list[str], name: str) -> str:
    selected = command_option(command, "--selector")
    if selected:
        return selected
    normalized = name.lower()
    for candidate in (
        "sink_local",
        "sliding",
        "quest",
        "h2o",
        "topk",
        "random",
        "dense",
    ):
        if candidate in normalized:
            return candidate
    return "unknown"


def run_target_steps(
    wandb: dict[str, Any], latest_step: int | None
) -> tuple[int | None, str]:
    max_steps = wandb.get("max_steps")
    if isinstance(max_steps, int) and max_steps > 0:
        return max_steps, "W&B max_steps"
    recovered = wandb.get("_recovered_total_steps")
    if isinstance(recovered, int) and recovered > 0:
        return recovered, "W&B output total optimizer steps"
    return latest_step, "latest complete checkpoint fallback"


def match_value(claimed: str, actual: str) -> str:
    if claimed in {"unknown", "ambiguous"} or actual == "unknown":
        return "unknown"
    return "yes" if claimed == actual else "no"


def verdict(row: dict[str, Any]) -> tuple[str, str]:
    notes = []
    if row["excluded_invalid_suite"] == "yes":
        return "excluded", "invalid/archived suite"
    if row["checkpoint_complete"] != "yes":
        return "error", "checkpoint core state missing"
    if row["run_eligible_75pct"] == "no":
        return "ignored", "run below 75% of configured target"
    if row["evidence_conflicts"]:
        return "mismatch", "checkpoint/W&B conflict: " + row["evidence_conflicts"]
    for field, label in (
        ("family_match", "model family"),
        ("scale_match", "model scale"),
        ("context_match", "training context"),
    ):
        if row[field] == "no":
            notes.append(f"{label} mismatch")
    if notes:
        return "mismatch", "; ".join(notes)
    if not row["wandb_id"]:
        notes.append("missing W&B ID")
    if row["family_match"] == "unknown":
        notes.append("model-family claim not parsed")
    if row["scale_match"] == "unknown":
        notes.append("model-scale claim not parsed")
    if any(
        row[field] == "unknown"
        for field in ("actual_family", "actual_scale", "actual_train_context")
    ):
        notes.append("one or more actual training attributes unresolved")
    return ("unresolved", "; ".join(notes)) if notes else ("verified", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()

    wandb_runs = wandb_index()
    manifests = sorted(args.results_root.rglob("manifest*.json"))
    checkpoint_cache: dict[str, dict[str, Any]] = {}
    rows = []

    for manifest in manifests:
        data = read_json(manifest)
        jobs = data.get("jobs")
        if not isinstance(jobs, list):
            continue
        suite = manifest.parent.name
        invalid_suite = (
            "INVALID" in str(manifest).upper()
            or "ARCHIV" in str(manifest).upper()
        )
        for job in jobs:
            serialized = json.dumps(job)
            checkpoints = list(dict.fromkeys(CHECKPOINT_PATTERN.findall(serialized)))
            command = [str(value) for value in job.get("command", [])]
            output = Path(str(job.get("output", "")))
            claim = claim_text(job, suite)
            for checkpoint_text in checkpoints:
                if checkpoint_text not in checkpoint_cache:
                    checkpoint = Path(checkpoint_text)
                    run_dir = checkpoint.parent
                    checkpoint_config_path = checkpoint / "config.json"
                    checkpoint_config = read_json(checkpoint_config_path)
                    run_id_path = run_dir / "wandb_run_id.txt"
                    run_id = (
                        run_id_path.read_text().strip()
                        if run_id_path.is_file()
                        else ""
                    )
                    wandb, wandb_config_path, wandb_name, wandb_directories = (
                        find_wandb_evidence(run_id, wandb_runs)
                    )
                    family, family_source = actual_family(
                        checkpoint_config, wandb
                    )
                    conflicts = evidence_conflicts(checkpoint_config, wandb)
                    context, context_source = actual_context(
                        checkpoint_config, wandb, run_dir
                    )
                    latest = run_latest_step(run_dir)
                    target, target_source = run_target_steps(wandb, latest)
                    ratio = (
                        latest / target
                        if latest is not None and target not in (None, 0)
                        else None
                    )
                    checkpoint_cache[checkpoint_text] = {
                        "checkpoint_path": checkpoint_text,
                        "checkpoint_step": checkpoint_step(checkpoint),
                        "checkpoint_complete": (
                            "yes" if complete_checkpoint(checkpoint) else "no"
                        ),
                        "checkpoint_config_sha256": (
                            sha256(checkpoint_config_path)
                            if checkpoint_config_path.is_file()
                            else ""
                        ),
                        "model_bytes": (
                            (checkpoint / "model.pt").stat().st_size
                            if (checkpoint / "model.pt").is_file()
                            else 0
                        ),
                        "training_state_bytes": (
                            (checkpoint / "training_state.pt").stat().st_size
                            if (checkpoint / "training_state.pt").is_file()
                            else 0
                        ),
                        "run_dir": str(run_dir),
                        "run_latest_complete_step": latest,
                        "run_target_steps": target,
                        "target_source": target_source,
                        "run_completion_ratio": (
                            f"{ratio:.6f}" if ratio is not None else ""
                        ),
                        "run_eligible_75pct": (
                            "yes"
                            if ratio is not None and ratio >= 0.75
                            else ("no" if ratio is not None else "unknown")
                        ),
                        "wandb_id": run_id,
                        "wandb_name": wandb_name,
                        "wandb_config_path": wandb_config_path,
                        "wandb_segments": len(wandb_directories),
                        "evidence_conflicts": "; ".join(conflicts),
                        "actual_family": family,
                        "family_evidence": family_source,
                        "actual_scale": actual_scale(checkpoint_config),
                        "actual_train_context": context,
                        "context_evidence": context_source,
                        "attention_type": checkpoint_config.get(
                            "attention_type", wandb.get("attention_type", "")
                        ),
                        "dense_mode": wandb.get("dense_mode", ""),
                        "sparse_num_random_blocks": checkpoint_config.get(
                            "sparse_num_random_blocks",
                            wandb.get("sparse_num_random_blocks", ""),
                        ),
                        "sparse_mask_pool_size": checkpoint_config.get(
                            "sparse_mask_pool_size",
                            wandb.get("sparse_mask_pool_size", ""),
                        ),
                        "sparse_mask_seed": checkpoint_config.get(
                            "sparse_mask_seed",
                            wandb.get("sparse_mask_seed", ""),
                        ),
                        "sparse_mixed_nrb_set": json.dumps(
                            wandb.get(
                                "sparse_mixed_nrb_set",
                                wandb.get("mixed_nrb_set", ""),
                            )
                        ),
                    }

                base = dict(checkpoint_cache[checkpoint_text])
                base.update(
                    {
                        "suite": suite,
                        "manifest_path": str(manifest),
                        "job_name": str(job.get("name", "")),
                        "output_path": str(output),
                        "artifact_complete": (
                            "yes"
                            if output.is_file() and output.stat().st_size > 0
                            else "no"
                        ),
                        "excluded_invalid_suite": "yes" if invalid_suite else "no",
                        "claim_source": claim,
                        "claimed_family": claimed_family(claim),
                        "claimed_scale": claimed_scale(claim),
                        "claimed_train_context": claimed_context(claim),
                        "selector": selector(
                            command, str(job.get("name", ""))
                        ),
                    }
                )
                base["family_match"] = match_value(
                    base["claimed_family"], base["actual_family"]
                )
                base["scale_match"] = match_value(
                    base["claimed_scale"], base["actual_scale"]
                )
                base["context_match"] = match_value(
                    base["claimed_train_context"],
                    base["actual_train_context"],
                )
                base["verdict"], base["notes"] = verdict(base)
                rows.append(base)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = args.output_dir / f"{OUTPUT_PREFIX}.tsv"
    json_path = args.output_dir / f"{OUTPUT_PREFIX}.json"
    md_path = args.output_dir / f"{OUTPUT_PREFIX}.md"
    checkpoint_tsv_path = args.output_dir / f"{OUTPUT_PREFIX}-checkpoints.tsv"
    issues_tsv_path = args.output_dir / f"{OUTPUT_PREFIX}-issues.tsv"

    group_targets: dict[tuple[str, str], int] = {}
    for item in checkpoint_cache.values():
        key = (item["actual_scale"], item["actual_train_context"])
        candidate = item["run_target_steps"] or item["run_latest_complete_step"]
        if candidate:
            group_targets[key] = max(group_targets.get(key, 0), int(candidate))
    for item in checkpoint_cache.values():
        if item["target_source"] == "latest complete checkpoint fallback":
            key = (item["actual_scale"], item["actual_train_context"])
            grouped_target = group_targets.get(key)
            if grouped_target:
                item["run_target_steps"] = grouped_target
                item["target_source"] = "matched scale/context target fallback"
                latest = item["run_latest_complete_step"]
                ratio = latest / grouped_target if latest is not None else None
                item["run_completion_ratio"] = (
                    f"{ratio:.6f}" if ratio is not None else ""
                )
                item["run_eligible_75pct"] = (
                    "yes"
                    if ratio is not None and ratio >= 0.75
                    else ("no" if ratio is not None else "unknown")
                )
    for row in rows:
        updated = checkpoint_cache[row["checkpoint_path"]]
        for key in (
            "run_target_steps",
            "target_source",
            "run_completion_ratio",
            "run_eligible_75pct",
        ):
            row[key] = updated[key]
        row["verdict"], row["notes"] = verdict(row)

    fieldnames = list(rows[0]) if rows else []
    with tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2) + "\n")

    verdict_counts = Counter(row["verdict"] for row in rows)
    completed_rows = [row for row in rows if row["artifact_complete"] == "yes"]
    completed_verdicts = Counter(row["verdict"] for row in completed_rows)
    mismatches = [row for row in completed_rows if row["verdict"] == "mismatch"]
    unresolved = [
        row for row in completed_rows if row["verdict"] == "unresolved"
    ]
    ignored = [row for row in rows if row["verdict"] == "ignored"]
    unique_checkpoints = {row["checkpoint_path"]: row for row in rows}
    checkpoint_rows = []
    for path, representative in sorted(unique_checkpoints.items()):
        references = [row for row in rows if row["checkpoint_path"] == path]
        checkpoint_rows.append(
            {
                key: representative[key]
                for key in (
                    "checkpoint_path",
                    "checkpoint_step",
                    "checkpoint_complete",
                    "checkpoint_config_sha256",
                    "model_bytes",
                    "training_state_bytes",
                    "run_dir",
                    "run_latest_complete_step",
                    "run_target_steps",
                    "target_source",
                    "run_completion_ratio",
                    "run_eligible_75pct",
                    "wandb_id",
                    "wandb_name",
                    "wandb_config_path",
                    "wandb_segments",
                    "evidence_conflicts",
                    "actual_family",
                    "family_evidence",
                    "actual_scale",
                    "actual_train_context",
                    "context_evidence",
                    "attention_type",
                    "dense_mode",
                    "sparse_num_random_blocks",
                    "sparse_mask_pool_size",
                    "sparse_mask_seed",
                    "sparse_mixed_nrb_set",
                )
            }
            | {
                "evaluation_rows": len(references),
                "completed_artifact_rows": sum(
                    row["artifact_complete"] == "yes" for row in references
                ),
                "claimed_families": ",".join(
                    sorted({row["claimed_family"] for row in references})
                ),
                "verdicts": ",".join(
                    sorted({row["verdict"] for row in references})
                ),
            }
        )
    if checkpoint_rows:
        with checkpoint_tsv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(checkpoint_rows[0]), delimiter="\t"
            )
            writer.writeheader()
            writer.writerows(checkpoint_rows)
    issue_rows = [
        row
        for row in rows
        if row["verdict"] in {"mismatch", "unresolved", "ignored", "error"}
    ]
    with issues_tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(issue_rows)

    lines = [
        "# Evaluation provenance ledger — 2026-07-26",
        "",
        "Generated from every `manifest*.json` under `eval/results`.",
        "Empty runs and runs below 75% of configured target runtime are ignored.",
        "",
        "## Summary",
        "",
        f"- Manifests: **{len(manifests)}**",
        f"- Evaluation jobs: **{sum(len(read_json(path).get('jobs', [])) for path in manifests)}**",
        f"- Ledger rows (one per job/checkpoint): **{len(rows)}**",
        f"- Unique checkpoints: **{len(unique_checkpoints)}**",
        f"- Completed artifact rows: **{len(completed_rows)}**",
        f"- Completed verified: **{completed_verdicts['verified']}**",
        f"- Completed mismatches: **{completed_verdicts['mismatch']}**",
        f"- Completed unresolved: **{completed_verdicts['unresolved']}**",
        f"- Ignored sub-75% run rows: **{len(ignored)}**",
        "",
        "All-row verdicts: "
        + ", ".join(
            f"`{key}`={value}" for key, value in sorted(verdict_counts.items())
        ),
        "",
        "## Completed mismatches",
        "",
    ]
    if mismatches:
        lines.extend(
            [
                "| Suite | Job | Claimed | Actual | Checkpoint | Reason |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in mismatches:
            lines.append(
                "| {suite} | {job_name} | {claimed_family}/{claimed_scale}/"
                "{claimed_train_context} | {actual_family}/{actual_scale}/"
                "{actual_train_context} | `{checkpoint_path}` | {notes} |".format(
                    **row
                )
            )
    else:
        lines.append("None.")
    lines.extend(["", "## Completed unresolved mappings", ""])
    if unresolved:
        lines.extend(
            [
                "| Suite | Job | Checkpoint | W&B | Reason |",
                "|---|---|---|---|---|",
            ]
        )
        for row in unresolved[:200]:
            lines.append(
                f"| {row['suite']} | {row['job_name']} | "
                f"`{row['checkpoint_path']}` | {row['wandb_id'] or '—'} | "
                f"{row['notes']} |"
            )
        if len(unresolved) > 200:
            lines.append(
                f"\nOnly the first 200 of {len(unresolved)} unresolved rows are shown."
            )
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- Full TSV: `{tsv_path.name}`",
            f"- Full JSON: `{json_path.name}`",
            f"- Unique checkpoint/W&B mapping: `{checkpoint_tsv_path.name}`",
            f"- Mismatch/unresolved/ignored rows: `{issues_tsv_path.name}`",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "manifests": len(manifests),
                "rows": len(rows),
                "unique_checkpoints": len(unique_checkpoints),
                "completed_rows": len(completed_rows),
                "completed_verdicts": dict(completed_verdicts),
                "all_verdicts": dict(verdict_counts),
                "outputs": [
                    str(tsv_path),
                    str(json_path),
                    str(checkpoint_tsv_path),
                    str(issues_tsv_path),
                    str(md_path),
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
