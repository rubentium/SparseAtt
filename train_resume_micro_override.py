#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys

import train


def resume_micro_step_override() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", required=True)
    args, _ = parser.parse_known_args(sys.argv[1:])
    config = json.load(open(args.config, encoding="utf-8"))
    value = config["training"].get("resume_micro_step_override")
    if not isinstance(value, int) or value < 0:
        raise ValueError("training.resume_micro_step_override must be non-negative")
    return value


_load_checkpoint = train.load_checkpoint
_resume_micro_step = resume_micro_step_override()


def load_checkpoint_exact(
    checkpoint_path,
    model,
    optimizer,
    scheduler,
    device,
    rank,
    config=None,
):
    step, epoch, _, rng_state = _load_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        device,
        rank,
        config=None,
    )
    if train.is_main_process(rank):
        print(
            "Preserving checkpoint optimizer/scheduler state; "
            f"overriding resume micro-step to {_resume_micro_step}."
        )
    return step, epoch, _resume_micro_step, rng_state


train.load_checkpoint = load_checkpoint_exact


if __name__ == "__main__":
    train.main()
