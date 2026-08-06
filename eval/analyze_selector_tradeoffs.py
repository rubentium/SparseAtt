#!/usr/bin/env python3
"""Analyze selector quality tradeoffs from completed selector-evaluation TSVs.

The analysis intentionally keeps perplexity and retrieval accuracy separate:
no composite score is computed. Partial result trees are accepted, malformed
or incomplete TSVs are reported, and rerunning the script safely refreshes only
the dedicated analysis directory.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


DEFAULT_RESULTS_ROOT = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results"
)
DEFAULT_ANALYSIS_NAME = "SELECTOR_TRADEOFF_ANALYSIS_20260725"
EXPECTED_SUITES = (
    "HELDOUT_SELECTORS_1P2B_20260725",
    "MULTISEED_365M_SELECTORS_20260725",
    "MAINTRACK_20260722",
    "FIVESEED_365M_HELDOUT_20260725",
    "NATIVE30K_CORE_SELECTORS_20260725",
    "MOBA_HELDOUT_CONTROLS_20260725",
)
EVAL_LENGTHS = {8: 8192, 16: 16384, 30: 30720}
PAIR_SELECTORS = ("quest", "sliding", "h2o", "sink_local")


@dataclass
class ParseState:
    warnings: list[str]
    files_seen: int = 0
    files_read: int = 0
    rows_read: int = 0
    rows_kept: int = 0


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def write_delimited(
    path: Path, rows: Sequence[dict[str, object]], delimiter: str
) -> None:
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter=delimiter,
            extrasaction="ignore",
            lineterminator="\n",
        )
        if columns:
            writer.writeheader()
            writer.writerows(rows)
    partial.replace(path)


def write_csv_and_tsv(
    stem: Path, rows: Sequence[dict[str, object]]
) -> tuple[Path, Path]:
    csv_path = stem.with_suffix(".csv")
    tsv_path = stem.with_suffix(".tsv")
    write_delimited(csv_path, rows, ",")
    write_delimited(tsv_path, rows, "\t")
    return csv_path, tsv_path


def safe_float(value: object) -> float | None:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def safe_int(value: object) -> int | None:
    number = safe_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def infer_suite(path: Path, results_root: Path) -> str:
    try:
        relative = path.relative_to(results_root)
    except ValueError:
        return path.parent.name
    return relative.parts[0] if len(relative.parts) > 1 else path.parent.name


def infer_length(path: Path) -> int | None:
    matches = re.findall(r"(?:^|_)(8|16|30)k(?:_|\.|$)", path.name.lower())
    return EVAL_LENGTHS.get(int(matches[-1])) if matches else None


def infer_dataset(path: Path) -> str:
    lower = path.stem.lower()
    for dataset in ("fineweb", "pg19", "arxiv"):
        if re.search(rf"(?:^|_){dataset}(?:_|$)", lower):
            return dataset
    return ""


def parse_label(label: str) -> dict[str, object]:
    lower = label.lower().strip()
    match = re.search(
        r"(?P<scale>\d+(?:p\d+)?[mb])_"
        r"(?P<native>native30k_)?"
        r"(?P<arm>dense|mixed|fixed|resampled|moba)"
        r"(?:_s(?P<seed>\d+))?",
        lower,
    )
    if not match:
        return {
            "model_scale": "",
            "model_arm": "",
            "seed": "",
            "training_context": "",
            "native30k": False,
        }
    native = bool(match.group("native"))
    seed = match.group("seed")
    return {
        "model_scale": match.group("scale"),
        "model_arm": match.group("arm"),
        "seed": int(seed) if seed else 42,
        "training_context": 30720 if native else 8192,
        "native30k": native,
    }


def discover_tsvs(results_root: Path, output_dir: Path) -> list[Path]:
    if not results_root.is_dir():
        return []
    output_resolved = output_dir.resolve()
    files = []
    for path in results_root.rglob("*.tsv"):
        try:
            path.resolve().relative_to(output_resolved)
            continue
        except ValueError:
            pass
        if any(part in {"logs", ".claims"} for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def parse_result_files(
    paths: Iterable[Path], results_root: Path, state: ParseState
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path in paths:
        state.files_seen += 1
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                fields = set(reader.fieldnames or ())
                if not {"label", "selector", "deploy_topk"}.issubset(fields):
                    continue
                if "perplexity" in fields:
                    metric_kind = "ppl"
                elif "exact_match" in fields:
                    metric_kind = "retrieval"
                else:
                    continue
                state.files_read += 1
                file_length = infer_length(path)
                suite = infer_suite(path, results_root)
                dataset = infer_dataset(path)
                for line_number, row in enumerate(reader, 2):
                    state.rows_read += 1
                    label = (row.get("label") or "").strip()
                    selector = (row.get("selector") or "").strip().lower()
                    topk = safe_int(row.get("deploy_topk"))
                    density = safe_float(row.get("budget_fraction"))
                    if not label or not selector or topk is None or density is None:
                        state.warnings.append(
                            f"{path}:{line_number}: skipped row with incomplete key"
                        )
                        continue
                    metadata = parse_label(label)
                    if not metadata["model_arm"]:
                        state.warnings.append(
                            f"{path}:{line_number}: could not parse label {label!r}"
                        )
                    common = {
                        "source_suite": suite,
                        "source_file": str(path),
                        "label": label,
                        **metadata,
                        "selector": selector,
                        "eval_length": file_length or "",
                        "deploy_topk": topk,
                        "budget_fraction": density,
                        "density_percent": 100.0 * density,
                    }
                    if metric_kind == "ppl":
                        value = safe_float(row.get("perplexity"))
                        if value is None:
                            state.warnings.append(
                                f"{path}:{line_number}: invalid perplexity"
                            )
                            continue
                        records.append(
                            {
                                **common,
                                "metric": "perplexity",
                                "context": dataset or "unknown_dataset",
                                "depth": "",
                                "value": value,
                                "weight": safe_int(row.get("tokens")) or 1,
                            }
                        )
                    else:
                        value = safe_float(row.get("exact_match"))
                        if value is None:
                            state.warnings.append(
                                f"{path}:{line_number}: invalid exact_match"
                            )
                            continue
                        task = (row.get("task") or "").strip().lower()
                        metric = (
                            "passkey_exact_match"
                            if task == "passkey" or path.parent.name == "passkey"
                            else "ruler_exact_match"
                        )
                        records.append(
                            {
                                **common,
                                "metric": metric,
                                "context": task or "unknown_task",
                                "depth": safe_float(row.get("depth"))
                                if row.get("depth")
                                else "",
                                "value": value,
                                "weight": safe_int(row.get("n")) or 1,
                            }
                        )
                    state.rows_kept += 1
        except (OSError, csv.Error, UnicodeError) as error:
            state.warnings.append(f"{path}: could not read TSV: {error}")
    return records


def aggregate_records(
    records: Sequence[dict[str, object]]
) -> list[dict[str, object]]:
    key_columns = (
        "source_suite",
        "label",
        "model_scale",
        "model_arm",
        "seed",
        "training_context",
        "native30k",
        "selector",
        "eval_length",
        "deploy_topk",
        "budget_fraction",
        "density_percent",
        "metric",
        "context",
    )
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for record in records:
        groups[tuple(record[column] for column in key_columns)].append(record)
    output = []
    for key, members in sorted(groups.items(), key=lambda item: str(item[0])):
        row = dict(zip(key_columns, key))
        weights = np.asarray([float(item["weight"]) for item in members])
        values = np.asarray([float(item["value"]) for item in members])
        row["value"] = float(np.average(values, weights=weights))
        row["observations"] = len(members)
        row["total_weight"] = int(weights.sum())
        row["depth_count"] = len(
            {item["depth"] for item in members if item["depth"] != ""}
        )
        row["source_files"] = ";".join(
            sorted({str(item["source_file"]) for item in members})
        )
        output.append(row)
    return output


def canonical_key(row: dict[str, object]) -> tuple[object, ...]:
    return (
        row["source_suite"],
        row["label"],
        row["selector"],
        row["eval_length"],
        row["deploy_topk"],
        round(float(row["budget_fraction"]), 9),
    )


def classify_regime(row: dict[str, object]) -> str:
    length = safe_int(row.get("eval_length"))
    training_context = safe_int(row.get("training_context"))
    density = safe_float(row.get("budget_fraction"))
    if length is not None and training_context is not None and length <= training_context:
        return "in_distribution_length"
    if density is not None and density >= 0.25:
        return "moderate_sparsity_extrapolation"
    return "aggressive_sparsity_extrapolation"


def build_matched_rows(
    aggregated: Sequence[dict[str, object]]
) -> list[dict[str, object]]:
    grouped: dict[
        tuple[object, ...], dict[str, list[dict[str, object]]]
    ] = defaultdict(lambda: defaultdict(list))
    for row in aggregated:
        grouped[canonical_key(row)][str(row["metric"])].append(row)

    matched = []
    for _, metric_rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        for ppl in metric_rows.get("perplexity", []):
            rulers = metric_rows.get("ruler_exact_match", []) or [None]
            passkeys = metric_rows.get("passkey_exact_match", []) or [None]
            for ruler in rulers:
                for passkey in passkeys:
                    base = {
                        key: ppl[key]
                        for key in (
                            "source_suite",
                            "label",
                            "model_scale",
                            "model_arm",
                            "seed",
                            "training_context",
                            "native30k",
                            "selector",
                            "eval_length",
                            "deploy_topk",
                            "budget_fraction",
                            "density_percent",
                        )
                    }
                    base.update(
                        {
                            "regime": classify_regime(ppl),
                            "ppl_dataset": ppl["context"],
                            "perplexity": ppl["value"],
                            "ruler_task": ruler["context"] if ruler else "",
                            "ruler_exact_match": ruler["value"] if ruler else "",
                            "passkey_exact_match": (
                                passkey["value"] if passkey else ""
                            ),
                            "retrieval_match_status": (
                                "ruler+passkey"
                                if ruler and passkey
                                else "ruler_only"
                                if ruler
                                else "passkey_only"
                                if passkey
                                else "no_retrieval_at_matched_density"
                            ),
                        }
                    )
                    matched.append(base)
    return matched


def paired_effect_rows(
    aggregated: Sequence[dict[str, object]],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> list[dict[str, object]]:
    eligible = [
        row
        for row in aggregated
        if row["selector"] in PAIR_SELECTORS
        and row["model_arm"] in {"dense", "mixed"}
        and row["seed"] != ""
    ]
    grouping_columns = (
        "model_scale",
        "native30k",
        "selector",
        "metric",
        "context",
        "eval_length",
        "deploy_topk",
        "budget_fraction",
    )
    groups: dict[
        tuple[object, ...], dict[int, dict[str, list[float]]]
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    suites: dict[tuple[object, ...], set[str]] = defaultdict(set)
    for row in eligible:
        key = tuple(row[column] for column in grouping_columns)
        seed = int(row["seed"])
        groups[key][seed][str(row["model_arm"])].append(float(row["value"]))
        suites[key].add(str(row["source_suite"]))

    rng = np.random.default_rng(bootstrap_seed)
    output = []
    for key, by_seed in sorted(groups.items(), key=lambda item: str(item[0])):
        pairs = []
        seeds = []
        for seed, arms in sorted(by_seed.items()):
            if arms["dense"] and arms["mixed"]:
                dense = float(np.mean(arms["dense"]))
                mixed = float(np.mean(arms["mixed"]))
                metric = key[3]
                benefit = (
                    dense - mixed
                    if metric == "perplexity"
                    else mixed - dense
                )
                pairs.append((dense, mixed, benefit))
                seeds.append(seed)
        if not pairs:
            continue
        benefits = np.asarray([item[2] for item in pairs], dtype=float)
        mean_benefit = float(benefits.mean())
        if len(benefits) >= 2 and float(benefits.std(ddof=1)) > 0:
            effect_dz = mean_benefit / float(benefits.std(ddof=1))
        else:
            effect_dz = math.nan

        indices = rng.integers(
            0, len(benefits), size=(bootstrap_samples, len(benefits))
        )
        boot = benefits[indices]
        boot_means = boot.mean(axis=1)
        if len(benefits) >= 2:
            boot_sd = boot.std(axis=1, ddof=1)
            boot_dz = np.divide(
                boot_means,
                boot_sd,
                out=np.full_like(boot_means, np.nan),
                where=boot_sd > 0,
            )
            finite_dz = boot_dz[np.isfinite(boot_dz)]
        else:
            finite_dz = np.asarray([])
        low, high = np.quantile(boot_means, [0.025, 0.975])
        row = dict(zip(grouping_columns, key))
        row.update(
            {
                "source_suites": ";".join(sorted(suites[key])),
                "paired_seeds": ",".join(map(str, seeds)),
                "n_pairs": len(pairs),
                "dense_mean": float(np.mean([item[0] for item in pairs])),
                "mixed_mean": float(np.mean([item[1] for item in pairs])),
                "benefit_definition": (
                    "dense_minus_mixed"
                    if key[3] == "perplexity"
                    else "mixed_minus_dense"
                ),
                "paired_mean_benefit": mean_benefit,
                "paired_mean_benefit_ci95_low": float(low),
                "paired_mean_benefit_ci95_high": float(high),
                "paired_effect_dz": effect_dz if math.isfinite(effect_dz) else "",
                "paired_effect_dz_ci95_low": (
                    float(np.quantile(finite_dz, 0.025))
                    if len(finite_dz)
                    else ""
                ),
                "paired_effect_dz_ci95_high": (
                    float(np.quantile(finite_dz, 0.975))
                    if len(finite_dz)
                    else ""
                ),
                "bootstrap_samples": bootstrap_samples,
            }
        )
        output.append(row)
    return output


def dense_baseline_comparisons(
    aggregated: Sequence[dict[str, object]]
) -> tuple[list[dict[str, object]], list[str]]:
    dense_index: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)

    def comparison_key(row: dict[str, object]) -> tuple[object, ...]:
        return (
            row["source_suite"],
            row["label"],
            row["metric"],
            row["context"],
            row["eval_length"],
        )

    for row in aggregated:
        if row["selector"] == "dense":
            dense_index[comparison_key(row)].append(row)

    output = []
    warnings = []
    for row in aggregated:
        if row["selector"] == "dense":
            continue
        candidates = dense_index.get(comparison_key(row), [])
        if not candidates:
            continue
        baseline = min(
            candidates,
            key=lambda item: abs(float(item["budget_fraction"]) - 1.0),
        )
        dense_value = float(baseline["value"])
        sparse_value = float(row["value"])
        result = {
            key: row[key]
            for key in (
                "source_suite",
                "label",
                "model_scale",
                "model_arm",
                "seed",
                "selector",
                "metric",
                "context",
                "eval_length",
                "deploy_topk",
                "budget_fraction",
            )
        }
        result["absolute_value"] = sparse_value
        result["dense_baseline_value"] = dense_value
        if row["metric"] != "perplexity" and dense_value == 0.0:
            result["relative_degradation"] = ""
            result["relative_status"] = "undefined_dense_retrieval_baseline_zero"
            warnings.append(
                "Relative retrieval degradation is undefined because the dense "
                f"baseline is zero: {row['label']} {row['metric']} "
                f"{row['context']} length={row['eval_length']}."
            )
        elif dense_value == 0.0:
            result["relative_degradation"] = ""
            result["relative_status"] = "undefined_dense_baseline_zero"
            warnings.append(
                "Relative degradation is undefined because the dense baseline "
                f"is zero: {row['label']} {row['metric']} {row['context']}."
            )
        else:
            if row["metric"] == "perplexity":
                degradation = (sparse_value - dense_value) / abs(dense_value)
            else:
                degradation = (dense_value - sparse_value) / abs(dense_value)
            result["relative_degradation"] = degradation
            result["relative_status"] = "defined"
        output.append(result)
    return output, sorted(set(warnings))


def svg_scatter(
    path: Path,
    rows: Sequence[dict[str, object]],
    retrieval_column: str,
    title: str,
) -> bool:
    points = []
    for row in rows:
        x = safe_float(row.get("perplexity"))
        y = safe_float(row.get(retrieval_column))
        if x is not None and y is not None:
            points.append((x, y, row))
    if not points:
        atomic_write_text(
            path,
            "\n".join(
                [
                    '<svg xmlns="http://www.w3.org/2000/svg" width="1000" '
                    'height="680" viewBox="0 0 1000 680">',
                    '<rect width="100%" height="100%" fill="white"/>',
                    f'<text x="500" y="60" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="22">'
                    f"{html.escape(title)}</text>",
                    '<text x="500" y="340" text-anchor="middle" '
                    'font-family="sans-serif" font-size="18" fill="#555">'
                    "No matched completed PPL/retrieval rows are available yet."
                    "</text>",
                    "</svg>",
                ]
            )
            + "\n",
        )
        return True

    width, height = 1000, 680
    left, right, top, bottom = 90, 30, 65, 85
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = [item[0] for item in points]
    ys = [item[1] for item in points]
    x_pad = max((max(xs) - min(xs)) * 0.08, max(abs(max(xs)), 1.0) * 0.01)
    y_pad = max((max(ys) - min(ys)) * 0.08, 0.02)
    x_min, x_max = min(xs) - x_pad, max(xs) + x_pad
    y_min, y_max = min(ys) - y_pad, max(ys) + y_pad

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    palette = {
        "dense": "#1f77b4",
        "mixed": "#d62728",
        "fixed": "#2ca02c",
        "resampled": "#9467bd",
        "moba": "#ff7f0e",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" '
        f'font-family="sans-serif" font-size="22">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        fraction = tick / 5
        x = left + fraction * plot_w
        x_value = x_min + fraction * (x_max - x_min)
        y = top + fraction * plot_h
        y_value = y_max - fraction * (y_max - y_min)
        parts.extend(
            [
                f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" '
                f'y2="{top+plot_h}" stroke="#e5e5e5"/>',
                f'<text x="{x:.1f}" y="{top+plot_h+25}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12">{x_value:.3g}</text>',
                f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" '
                f'y2="{y:.1f}" stroke="#e5e5e5"/>',
                f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="12">{y_value:.3f}</text>',
            ]
        )
    parts.extend(
        [
            f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" '
            f'y2="{top+plot_h}" stroke="black"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" '
            f'stroke="black"/>',
            f'<text x="{left+plot_w/2}" y="{height-28}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="16">Absolute perplexity</text>',
            f'<text x="24" y="{top+plot_h/2}" text-anchor="middle" '
            f'transform="rotate(-90 24 {top+plot_h/2})" '
            f'font-family="sans-serif" font-size="16">'
            f'{html.escape(retrieval_column.replace("_", " "))}</text>',
        ]
    )
    for x_value, y_value, row in points:
        arm = str(row["model_arm"])
        color = palette.get(arm, "#555555")
        label = (
            f"{row['label']} | {row['selector']} | "
            f"L={row['eval_length']} | topk={row['deploy_topk']} | "
            f"density={float(row['budget_fraction']):.3f} | "
            f"PPL={x_value:.5g} | retrieval={y_value:.4f}"
        )
        parts.append(
            f'<circle cx="{sx(x_value):.2f}" cy="{sy(y_value):.2f}" r="5.5" '
            f'fill="{color}" fill-opacity="0.78" stroke="white">'
            f"<title>{html.escape(label)}</title></circle>"
        )
    legend_x = left + 12
    for index, arm in enumerate(sorted({str(item[2]["model_arm"]) for item in points})):
        y = top + 18 + index * 22
        color = palette.get(arm, "#555555")
        parts.extend(
            [
                f'<circle cx="{legend_x}" cy="{y}" r="5" fill="{color}"/>',
                f'<text x="{legend_x+10}" y="{y+4}" '
                f'font-family="sans-serif" font-size="12">{html.escape(arm)}</text>',
            ]
        )
    parts.append("</svg>")
    atomic_write_text(path, "\n".join(parts) + "\n")
    return True


def markdown_table(rows: Sequence[dict[str, object]], columns: Sequence[str]) -> str:
    if not rows:
        return "_No rows available._\n"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                values.append(f"{value:.5g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def build_summary(
    state: ParseState,
    results_root: Path,
    output_dir: Path,
    aggregated: Sequence[dict[str, object]],
    matched: Sequence[dict[str, object]],
    effects: Sequence[dict[str, object]],
    missing_suites: Sequence[str],
    zero_warnings: Sequence[str],
    plot_names: Sequence[str],
) -> str:
    regimes = defaultdict(int)
    for row in matched:
        regimes[str(row["regime"])] += 1
    selectors = sorted({str(row["selector"]) for row in aggregated})
    metrics = sorted({str(row["metric"]) for row in aggregated})
    lines = [
        "# Selector tradeoff analysis",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Perplexity and retrieval exact-match are reported as separate absolute "
        "metrics. **No composite score is computed.**",
        "",
        "## Coverage",
        "",
        f"- Results root: `{results_root}`",
        f"- Output directory: `{output_dir}`",
        f"- TSV files discovered/read: {state.files_seen}/{state.files_read}",
        f"- Input rows retained: {state.rows_kept}/{state.rows_read}",
        f"- Aggregated metric rows: {len(aggregated)}",
        f"- Matched PPL/retrieval rows: {len(matched)}",
        f"- Selectors: {', '.join(selectors) if selectors else 'none'}",
        f"- Metrics: {', '.join(metrics) if metrics else 'none'}",
        (
            "- Missing or not-yet-present requested suites: "
            + (", ".join(missing_suites) if missing_suites else "none")
        ),
        "",
        "## Regime tables",
        "",
        "Classification is explicit and deterministic: an evaluation at or below "
        "the inferred training context is `in_distribution_length`; extrapolated "
        "contexts at density >=25% are `moderate_sparsity_extrapolation`; lower "
        "densities are `aggressive_sparsity_extrapolation`. Native-30k labels are "
        "assigned a 30,720-token training context; other known labels use 8,192.",
        "",
    ]
    for regime in (
        "in_distribution_length",
        "moderate_sparsity_extrapolation",
        "aggressive_sparsity_extrapolation",
    ):
        lines.append(f"- `{regime}`: {regimes[regime]} matched rows")
    lines.extend(
        [
            "",
            "## Paired Dense-vs-Mixed effects",
            "",
            "Positive benefit favors Mixed: Dense−Mixed for perplexity, and "
            "Mixed−Dense for retrieval accuracy. `paired_effect_dz` is the paired "
            "standardized mean difference. Bootstrap intervals resample paired "
            "seeds. Quest/sliding and H2O/sink-local are included automatically "
            "when matching Dense and Mixed seeds exist.",
            "",
            markdown_table(
                list(effects)[:30],
                (
                    "selector",
                    "metric",
                    "context",
                    "eval_length",
                    "deploy_topk",
                    "n_pairs",
                    "paired_mean_benefit",
                    "paired_mean_benefit_ci95_low",
                    "paired_mean_benefit_ci95_high",
                    "paired_effect_dz",
                ),
            ).rstrip(),
            "",
            "## Dense retrieval baseline warnings",
            "",
        ]
    )
    if zero_warnings:
        lines.extend(f"- **WARNING:** {warning}" for warning in zero_warnings)
        lines.append(
            "- Relative degradation is left blank for these rows; absolute "
            "retrieval exact-match remains valid and is retained."
        )
    else:
        lines.append(
            "- No zero dense retrieval baseline was found in the available data."
        )
    lines.extend(
        [
            "",
            "## Plots",
            "",
            *(
                [f"- `{name}`" for name in plot_names]
                if plot_names
                else ["- No matched retrieval points were available for plotting."]
            ),
            "",
            "## Input warnings",
            "",
        ]
    )
    if state.warnings:
        lines.extend(f"- {warning}" for warning in state.warnings[:200])
        if len(state.warnings) > 200:
            lines.append(f"- ... {len(state.warnings) - 200} more warnings omitted")
    else:
        lines.append("- None.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze absolute selector PPL/retrieval tradeoffs."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Root containing selector result directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Analysis output directory (default: "
            "<results-root>/SELECTOR_TRADEOFF_ANALYSIS_20260725)."
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260725)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100")

    results_root = args.results_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else results_root / DEFAULT_ANALYSIS_NAME
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    state = ParseState(warnings=[])
    paths = discover_tsvs(results_root, output_dir)
    records = parse_result_files(paths, results_root, state)
    aggregated = aggregate_records(records)
    matched = build_matched_rows(aggregated)
    effects = paired_effect_rows(
        aggregated, args.bootstrap_samples, args.bootstrap_seed
    )
    comparisons, zero_warnings = dense_baseline_comparisons(aggregated)

    written: list[Path] = []
    written.extend(write_csv_and_tsv(output_dir / "absolute_metrics_tidy", aggregated))
    written.extend(write_csv_and_tsv(output_dir / "matched_ppl_retrieval", matched))
    written.extend(
        write_csv_and_tsv(output_dir / "paired_dense_vs_mixed_effects", effects)
    )
    written.extend(
        write_csv_and_tsv(output_dir / "dense_baseline_comparisons", comparisons)
    )
    for regime in (
        "in_distribution_length",
        "moderate_sparsity_extrapolation",
        "aggressive_sparsity_extrapolation",
    ):
        rows = [row for row in matched if row["regime"] == regime]
        written.extend(write_csv_and_tsv(output_dir / "tables" / regime, rows))

    plot_names = []
    plot_dir = output_dir / "plots"
    for column, filename, title in (
        (
            "ruler_exact_match",
            "absolute_ppl_vs_ruler.svg",
            "Absolute perplexity versus RULER exact-match (matched density)",
        ),
        (
            "passkey_exact_match",
            "absolute_ppl_vs_passkey.svg",
            "Absolute perplexity versus passkey exact-match (matched density)",
        ),
    ):
        plot_path = plot_dir / filename
        if svg_scatter(plot_path, matched, column, title):
            written.append(plot_path)
            plot_names.append(str(plot_path.relative_to(output_dir)))

    missing_suites = [
        suite for suite in EXPECTED_SUITES if not (results_root / suite).is_dir()
    ]
    summary = build_summary(
        state,
        results_root,
        output_dir,
        aggregated,
        matched,
        effects,
        missing_suites,
        zero_warnings,
        plot_names,
    )
    summary_path = output_dir / "README.md"
    atomic_write_text(summary_path, summary)
    written.append(summary_path)

    print(f"results_root={results_root}")
    print(f"output_dir={output_dir}")
    print(
        f"files_read={state.files_read} metric_rows={len(aggregated)} "
        f"matched_rows={len(matched)} paired_effects={len(effects)}"
    )
    if missing_suites:
        print("missing_suites=" + ",".join(missing_suites))
    if zero_warnings:
        print(
            f"WARNING: {len(zero_warnings)} zero dense retrieval baseline(s); "
            "relative degradation left undefined"
        )
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
