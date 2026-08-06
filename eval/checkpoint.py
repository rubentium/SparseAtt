"""Checkpoint loading helpers for downstream evaluation."""

from __future__ import annotations

import json
import fcntl
import os
import shutil
from pathlib import Path
from typing import Optional

import torch
from sparseatt import Qwen3Config, Qwen3ForCausalLM, load_tokenizer


DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

LM_EVAL_DTYPE_MAP = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}


def parse_dtype(name: str) -> torch.dtype:
    """Parse a CLI dtype string into a torch dtype."""
    key = name.strip().lower()
    if key not in DTYPE_MAP:
        valid = ", ".join(sorted(DTYPE_MAP))
        raise ValueError(f"Unsupported dtype '{name}'. Expected one of: {valid}")
    return DTYPE_MAP[key]


def resolve_device(device: Optional[str] = None) -> torch.device:
    """Resolve the runtime device for evaluation."""
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _normalize_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize checkpoint keys to match an unwrapped model instance."""
    if any(key.startswith("_orig_mod.") for key in state_dict):
        state_dict = {
            key.removeprefix("_orig_mod."): value
            for key, value in state_dict.items()
        }
    return {
        key: value
        for key, value in state_dict.items()
        if not key.endswith("._rt_pool")
    }


def dtype_to_lm_eval_string(dtype: torch.dtype) -> str:
    """Map a torch dtype to the string expected by lm-eval's HF backend."""
    if dtype not in LM_EVAL_DTYPE_MAP:
        valid = ", ".join(sorted(set(LM_EVAL_DTYPE_MAP.values())))
        raise ValueError(f"Unsupported lm-eval dtype '{dtype}'. Expected one of: {valid}")
    return LM_EVAL_DTYPE_MAP[dtype]


def _should_copy_support_file(path: Path) -> bool:
    if path.name in {"__pycache__", ".git"}:
        return False
    if path.is_dir():
        return True

    weight_suffixes = {".bin", ".pt", ".safetensors"}
    if path.suffix in weight_suffixes:
        return False
    return True


def _copy_hf_support_files(source_dir: Path, destination_dir: Path) -> None:
    for source_path in source_dir.rglob("*"):
        relative_path = source_path.relative_to(source_dir)
        if any(part in {"__pycache__", ".git"} for part in relative_path.parts):
            continue
        if not _should_copy_support_file(source_path):
            continue

        destination_path = destination_dir / relative_path
        if source_path.is_dir():
            destination_path.mkdir(parents=True, exist_ok=True)
            continue
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)


def _merged_hf_config(base_model_dir: Path, checkpoint_dir: Path, force_dense: bool) -> dict:
    base_config_path = base_model_dir / "config.json"
    checkpoint_config_path = checkpoint_dir / "config.json"
    if not base_config_path.exists():
        raise FileNotFoundError(f"Base model config not found: {base_config_path}")
    if not checkpoint_config_path.exists():
        raise FileNotFoundError(f"Checkpoint config not found: {checkpoint_config_path}")

    with open(base_config_path, "r", encoding="utf-8") as handle:
        merged = json.load(handle)
    with open(checkpoint_config_path, "r", encoding="utf-8") as handle:
        merged.update(json.load(handle))

    if force_dense:
        merged["attention_type"] = "dense"
        merged["sparse_layer_indices"] = None

    return merged


def export_checkpoint_to_hf_bundle(
    checkpoint_path: str,
    tokenizer_path: str,
    export_root: str,
    *,
    force_dense: bool = True,
) -> Path:
    """Create a lightweight HF-style directory for lm-eval from a trainer checkpoint."""
    checkpoint_dir = Path(checkpoint_path)
    tokenizer_dir = Path(tokenizer_path)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"Tokenizer/base-model directory not found: {tokenizer_dir}")

    export_dir = Path(export_root) / checkpoint_dir.parent.name / checkpoint_dir.name
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    required_files = (
        "config.json",
        "generation_config.json",
        "pytorch_model.bin",
        "eval_export_metadata.json",
    )

    def export_is_complete() -> bool:
        return all(
            (export_dir / filename).is_file()
            and (export_dir / filename).stat().st_size > 0
            for filename in required_files
        )

    lock_path = export_dir.parent / f".{export_dir.name}.export.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        if export_is_complete():
            return export_dir

        temporary_dir = export_dir.parent / f".{export_dir.name}.tmp-{os.getpid()}"
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        temporary_dir.mkdir(parents=True)

        try:
            _copy_hf_support_files(tokenizer_dir, temporary_dir)

            config = _merged_hf_config(
                tokenizer_dir, checkpoint_dir, force_dense=force_dense
            )
            with open(
                temporary_dir / "config.json", "w", encoding="utf-8"
            ) as handle:
                json.dump(config, handle, indent=2)

            generation_config = {
                key: config[key]
                for key in ("bos_token_id", "eos_token_id", "pad_token_id")
                if key in config
            }
            with open(
                temporary_dir / "generation_config.json",
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(generation_config, handle, indent=2)

            checkpoint_state = torch.load(
                checkpoint_dir / "model.pt",
                map_location="cpu",
                weights_only=True,
            )
            normalized_state = _normalize_state_dict(checkpoint_state)
            torch.save(normalized_state, temporary_dir / "pytorch_model.bin")

            metadata = {
                "source_checkpoint": str(checkpoint_dir.resolve()),
                "source_tokenizer": str(tokenizer_dir.resolve()),
                "force_dense": force_dense,
            }
            with open(
                temporary_dir / "eval_export_metadata.json",
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(metadata, handle, indent=2)

            if export_dir.exists():
                shutil.rmtree(export_dir)
            temporary_dir.rename(export_dir)
        finally:
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir)

    return export_dir


def build_lm_eval_model_args(
    pretrained_path: str,
    tokenizer_path: str,
    dtype: torch.dtype,
    *,
    trust_remote_code: bool = True,
    parallelize: bool = False,
    max_memory_per_gpu: str | int | None = None,
    max_cpu_memory: str | int | None = None,
    offload_folder: str | None = None,
) -> str:
    """Build the lm-eval model_args string for the HF backend."""
    entries = [
        ("pretrained", pretrained_path),
        ("tokenizer", tokenizer_path),
        ("dtype", dtype_to_lm_eval_string(dtype)),
        ("trust_remote_code", str(trust_remote_code)),
    ]
    if parallelize:
        entries.append(("parallelize", str(True)))
    if max_memory_per_gpu is not None:
        entries.append(("max_memory_per_gpu", str(max_memory_per_gpu)))
    if max_cpu_memory is not None:
        entries.append(("max_cpu_memory", str(max_cpu_memory)))
    if offload_folder:
        entries.append(("offload_folder", offload_folder))
    return ",".join(f"{key}={value}" for key, value in entries)


def load_checkpoint_for_eval(
    checkpoint_path: str,
    tokenizer_path: str,
    *,
    device: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
    force_dense: bool = True,
) -> tuple[Qwen3ForCausalLM, object]:
    """Load a trainer checkpoint and tokenizer for downstream evaluation."""
    checkpoint_dir = Path(checkpoint_path)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    config_path = checkpoint_dir / "config.json"
    model_path = checkpoint_dir / "model.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"Checkpoint config not found: {config_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint weights not found: {model_path}")

    runtime_device = resolve_device(device)
    config = Qwen3Config.from_json(str(config_path))
    model = Qwen3ForCausalLM(config)

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    state_dict = _normalize_state_dict(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"[eval-load] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("[eval-load] missing[:10]", missing[:10])
        if unexpected:
            print("[eval-load] unexpected[:10]", unexpected[:10])

    if force_dense and hasattr(model, "enable_dense_mode"):
        model.enable_dense_mode(True)

    model = model.to(device=runtime_device, dtype=dtype)
    model.eval()

    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer